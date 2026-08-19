"""Cleaning steps that turn the raw Kaggle export into a tidy analysis table.

Each function takes and returns a DataFrame so the steps can be inspected in
isolation or composed by :func:`clean_dataset`.
"""

from __future__ import annotations

import pandas as pd

from .sentiment_labels import SENTIMENT_MAP, normalize_label

INDEX_COLUMNS = ("Unnamed: 0", "Unnamed: 0.1")

#: Columns whose values are categories: whitespace-trimmed and title-cased so
#: that " usa " and "USA" collapse before the alias tables below are applied.
CATEGORY_COLUMNS = ("Platform", "Country", "Sentiment", "Hashtags", "User")

COUNTRY_ALIASES = {
    "United States": "USA",
    "Usa": "USA",
    "U.S.A.": "USA",
    "Uk": "UK",
    "United Kingdom": "UK",
    "Scotland": "UK",
    "Can": "Canada",
    "Aus": "Australia",
}

PLATFORM_ALIASES = {
    "Fb": "Facebook",
    "Insta": "Instagram",
    "X": "Twitter",
}


def drop_index_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the two unnamed row-number columns carried over from the export."""
    return df.drop(columns=list(INDEX_COLUMNS), errors="ignore")


def trim_text(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the padding whitespace the export uses inside every text field."""
    df = df.copy()
    df["Text"] = df["Text"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Trim and title-case the categorical columns, then apply the alias tables."""
    df = df.copy()
    for column in CATEGORY_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip().str.title()
    if "Country" in df.columns:
        df["Country"] = df["Country"].replace(COUNTRY_ALIASES)
    if "Platform" in df.columns:
        df["Platform"] = df["Platform"].replace(PLATFORM_ALIASES)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ``Timestamp`` and (re)derive the calendar columns from it.

    The export ships ``Year``/``Month``/``Day``/``Hour`` columns already; they
    are recomputed here so they cannot drift from ``Timestamp``.
    """
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Year"] = df["Timestamp"].dt.year
    df["Month"] = df["Timestamp"].dt.month
    df["Day"] = df["Timestamp"].dt.day
    df["Hour"] = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.day_name()
    return df


def add_sentiment_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add the normalized label and its coarse ``negative``/``neutral``/``positive`` class."""
    df = df.copy()
    df["Sentiment_clean"] = df["Sentiment"].map(normalize_label)
    df["Sentiment_grouped"] = df["Sentiment_clean"].map(SENTIMENT_MAP).astype("string")
    return df


def coerce_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """Make ``Likes`` and ``Retweets`` nullable integers."""
    df = df.copy()
    for column in ("Likes", "Retweets"):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
    return df


def normalize_hashtags(df: pd.DataFrame) -> pd.DataFrame:
    """Store hashtags as a lower-case, ``#``-free, space-separated token string.

    A plain string survives a CSV round trip, unlike a column of Python lists;
    :func:`explode_hashtags` turns it back into one row per tag.
    """
    df = df.copy()
    df["Hashtags_Clean"] = (
        df["Hashtags"]
        .astype("string")
        .str.lower()
        .str.replace("#", " ", regex=False)
        .str.split()
        .str.join(" ")
        .astype("string")
    )
    return df


def unmapped_sentiments(df: pd.DataFrame) -> pd.Series:
    """Count the normalized labels that the taxonomy does not cover yet."""
    unmapped = df.loc[df["Sentiment_grouped"].isna(), "Sentiment_clean"]
    return unmapped.value_counts()


def clean_dataset(df: pd.DataFrame, *, drop_unmapped: bool = True) -> pd.DataFrame:
    """Run every cleaning step in order.

    Args:
        df: The raw dataset as returned by :func:`social_sentiment.data.load_raw`.
        drop_unmapped: Drop rows whose raw sentiment is absent from the
            taxonomy. Keep them (as nulls) only when auditing coverage.
    """
    cleaned = (
        df.pipe(drop_index_columns)
        .pipe(trim_text)
        .pipe(normalize_categories)
        .pipe(add_time_features)
        .pipe(add_sentiment_groups)
        .pipe(coerce_engagement)
        .pipe(normalize_hashtags)
        .drop_duplicates(subset=["Text", "Timestamp", "User"])
    )
    if drop_unmapped:
        cleaned = cleaned[cleaned["Sentiment_grouped"].notna()]
    return cleaned.reset_index(drop=True)


def explode_hashtags(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per hashtag, with the tag in a ``Hashtag`` column."""
    exploded = df.assign(Hashtag=df["Hashtags_Clean"].fillna("").str.split()).explode("Hashtag")
    return exploded[exploded["Hashtag"].notna() & (exploded["Hashtag"] != "")]

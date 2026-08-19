from __future__ import annotations

import pandas as pd
import pytest

from social_sentiment.cleaning import clean_dataset
from social_sentiment.data import load_raw

RAW_ROWS = [
    {
        "Unnamed: 0": 0,
        "Unnamed: 0.1": 0,
        "Text": "  Enjoying a beautiful   day at the park!   ",
        "Sentiment": " Positive  ",
        "Timestamp": "2023-01-15 12:30:00",
        "User": " User123 ",
        "Platform": " Twitter ",
        "Hashtags": " #Nature #Park ",
        "Retweets": 15.0,
        "Likes": 30.0,
        "Country": " usa ",
        "Year": 2023,
        "Month": 1,
        "Day": 15,
        "Hour": 12,
    },
    {
        "Unnamed: 0": 1,
        "Unnamed: 0.1": 1,
        "Text": "Traffic was terrible this morning.",
        "Sentiment": " Frustration ",
        "Timestamp": "2023-02-16 08:45:00",
        "User": "CommuterX",
        "Platform": " fb ",
        "Hashtags": "#Traffic",
        "Retweets": 5.0,
        "Likes": 10.0,
        "Country": " united kingdom ",
        "Year": 2023,
        "Month": 2,
        "Day": 16,
        "Hour": 8,
    },
    {
        "Unnamed: 0": 2,
        "Unnamed: 0.1": 2,
        "Text": "Traffic was terrible this morning.",
        "Sentiment": " Frustration ",
        "Timestamp": "2023-02-16 08:45:00",
        "User": "CommuterX",
        "Platform": " fb ",
        "Hashtags": "#Traffic",
        "Retweets": 5.0,
        "Likes": 10.0,
        "Country": " united kingdom ",
        "Year": 2023,
        "Month": 2,
        "Day": 16,
        "Hour": 8,
    },
    {
        "Unnamed: 0": 3,
        "Unnamed: 0.1": 3,
        "Text": "Watching the clouds go by.",
        "Sentiment": "Contemplation",
        "Timestamp": "2023-03-17 20:05:00",
        "User": "SkyWatcher",
        "Platform": " Insta ",
        "Hashtags": "#Sky #Calm",
        "Retweets": 2.0,
        "Likes": 4.0,
        "Country": " Canada ",
        "Year": 2023,
        "Month": 3,
        "Day": 17,
        "Hour": 20,
    },
    {
        "Unnamed: 0": 4,
        "Unnamed: 0.1": 4,
        "Text": "No idea how to feel about this.",
        "Sentiment": "Zorbing",
        "Timestamp": "2023-04-18 06:00:00",
        "User": "Anon",
        "Platform": " X ",
        "Hashtags": "#Mystery",
        "Retweets": 0.0,
        "Likes": 1.0,
        "Country": " USA ",
        "Year": 2023,
        "Month": 4,
        "Day": 18,
        "Hour": 6,
    },
]


@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """A small hand-written frame covering the messy cases in the real export."""
    return pd.DataFrame(RAW_ROWS)


@pytest.fixture
def clean_sample(raw_sample: pd.DataFrame) -> pd.DataFrame:
    return clean_dataset(raw_sample)


@pytest.fixture(scope="session")
def real_raw() -> pd.DataFrame:
    """The dataset shipped in ``data/raw``; skipped if it is missing."""
    try:
        return load_raw()
    except FileNotFoundError as error:  # pragma: no cover - depends on checkout
        pytest.skip(str(error))


@pytest.fixture(scope="session")
def real_clean(real_raw: pd.DataFrame) -> pd.DataFrame:
    return clean_dataset(real_raw)

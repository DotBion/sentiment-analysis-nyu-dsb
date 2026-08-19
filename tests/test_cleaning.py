from __future__ import annotations

import pandas as pd

from social_sentiment.cleaning import (
    INDEX_COLUMNS,
    clean_dataset,
    explode_hashtags,
    unmapped_sentiments,
)


def test_index_columns_are_dropped(clean_sample):
    assert not set(INDEX_COLUMNS) & set(clean_sample.columns)


def test_text_whitespace_is_collapsed(clean_sample):
    assert clean_sample.loc[0, "Text"] == "Enjoying a beautiful day at the park!"


def test_country_and_platform_aliases_are_applied(clean_sample):
    assert set(clean_sample["Country"]) == {"USA", "UK", "Canada"}
    assert set(clean_sample["Platform"]) == {"Twitter", "Facebook", "Instagram"}


def test_time_features_are_derived_from_the_timestamp(clean_sample):
    row = clean_sample.loc[0]
    assert (row["Year"], row["Month"], row["Day"], row["Hour"]) == (2023, 1, 15, 12)
    assert row["DayOfWeek"] == "Sunday"


def test_exact_duplicate_posts_are_dropped(raw_sample, clean_sample):
    duplicated_text = "Traffic was terrible this morning."
    assert (raw_sample["Text"] == duplicated_text).sum() == 2
    assert (clean_sample["Text"] == duplicated_text).sum() == 1


def test_unmapped_rows_are_dropped_by_default(raw_sample):
    cleaned = clean_dataset(raw_sample)
    assert "Zorbing" not in set(cleaned["Sentiment"])
    assert cleaned["Sentiment_grouped"].notna().all()


def test_unmapped_rows_can_be_kept_for_auditing(raw_sample):
    audited = clean_dataset(raw_sample, drop_unmapped=False)
    assert audited["Sentiment_grouped"].isna().sum() == 1
    assert unmapped_sentiments(audited).index.tolist() == ["zorbing"]


def test_engagement_columns_are_nullable_integers(clean_sample):
    assert clean_sample["Likes"].dtype == "Int64"
    assert clean_sample["Retweets"].dtype == "Int64"


def test_hashtags_are_lowercased_tokens(clean_sample):
    assert clean_sample.loc[0, "Hashtags_Clean"] == "nature park"


def test_explode_hashtags_yields_one_row_per_tag(clean_sample):
    exploded = explode_hashtags(clean_sample)
    assert exploded["Hashtag"].tolist() == ["nature", "park", "traffic", "sky", "calm"]
    assert not exploded["Hashtag"].str.startswith("#").any()


def test_clean_dataset_does_not_mutate_its_input(raw_sample):
    before = raw_sample.copy()
    clean_dataset(raw_sample)
    pd.testing.assert_frame_equal(raw_sample, before)


def test_real_dataset_is_clean(real_clean):
    assert len(real_clean) > 500
    assert real_clean["Timestamp"].notna().all()
    assert real_clean["Likes"].min() >= 0
    assert set(real_clean["Sentiment_grouped"]) == {"negative", "neutral", "positive"}

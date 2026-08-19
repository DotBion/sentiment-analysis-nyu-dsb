from __future__ import annotations

import pytest

from social_sentiment.config import SENTIMENT_CLASSES
from social_sentiment.sentiment_labels import (
    NEGATIVE_LABELS,
    NEUTRAL_LABELS,
    POSITIVE_LABELS,
    SENTIMENT_MAP,
    group_label,
    normalize_label,
)


def test_every_label_maps_to_a_known_class():
    assert set(SENTIMENT_MAP.values()) == set(SENTIMENT_CLASSES)


def test_label_sets_do_not_overlap():
    assert not POSITIVE_LABELS & NEGATIVE_LABELS
    assert not POSITIVE_LABELS & NEUTRAL_LABELS
    assert not NEGATIVE_LABELS & NEUTRAL_LABELS


def test_labels_are_stored_normalized():
    for label in SENTIMENT_MAP:
        assert normalize_label(label) == label


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Positive  ", "positive"),
        ("Nature's Beauty", "positive"),
        ("Thrilling Journey 2", "positive"),
        ("Frustration", "negative"),
        ("Heartbreak!", "negative"),
        ("Contemplation", "neutral"),
        ("Whispers of the Past", "neutral"),
    ],
)
def test_group_label_handles_messy_input(raw, expected):
    assert group_label(raw) == expected


def test_unknown_label_is_none():
    assert group_label("Zorbing") is None


def test_ambiguous_duplicates_resolve_to_neutral():
    # Both appeared twice in the original notebook's flat dict.
    assert group_label("Boredom") == "neutral"
    assert group_label("Reflection") == "neutral"


def test_taxonomy_covers_the_shipped_dataset(real_clean):
    assert real_clean["Sentiment_grouped"].notna().all()

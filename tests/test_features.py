from __future__ import annotations

import numpy as np
import pytest

from social_sentiment.config import SENTIMENT_CLASSES, TABULAR_FEATURES
from social_sentiment.features import build_features, encode_target, text_stop_words
from social_sentiment.models import make_split
from social_sentiment.sentiment_labels import LABEL_TERMS


def test_target_encoding_order_is_pinned(real_clean):
    codes, class_names = encode_target(real_clean["Sentiment_grouped"])
    assert class_names == list(SENTIMENT_CLASSES)
    first_label = real_clean["Sentiment_grouped"].iloc[0]
    assert class_names[codes[0]] == first_label


def test_encode_target_rejects_unknown_classes(real_clean):
    labels = real_clean["Sentiment_grouped"].copy()
    labels.iloc[0] = "ecstatic"
    with pytest.raises(ValueError, match="unexpected sentiment classes"):
        encode_target(labels)


def test_feature_matrix_shape_and_names(real_clean):
    bundle = build_features(real_clean, max_features=50)
    assert bundle.X.shape == (len(real_clean), 50 + len(TABULAR_FEATURES))
    assert bundle.feature_names[-len(TABULAR_FEATURES) :] == list(TABULAR_FEATURES)
    assert bundle.n_text_features == 50


def test_features_are_non_negative_for_naive_bayes(real_clean):
    bundle = build_features(real_clean, max_features=50)
    assert bundle.X.min() >= 0


def test_masking_removes_emotion_words_from_the_vocabulary(real_clean):
    unmasked = build_features(real_clean, max_features=300)
    masked = build_features(real_clean, max_features=300, mask_label_terms=True)

    assert LABEL_TERMS & set(unmasked.vectorizer.get_feature_names_out())
    assert not LABEL_TERMS & set(masked.vectorizer.get_feature_names_out())


def test_stop_words_default_to_english_only():
    assert text_stop_words(mask_label_terms=False) == "english"
    assert "gratitude" in text_stop_words(mask_label_terms=True)


def test_missing_columns_raise(real_clean):
    with pytest.raises(KeyError, match="missing required columns"):
        build_features(real_clean.drop(columns=["Text"]))


def test_split_reuses_the_training_vocabulary(real_clean):
    split = make_split(real_clean, max_features=100)
    assert split.X_train.shape[1] == split.X_test.shape[1]
    assert len(split.y_train) + len(split.y_test) == len(real_clean)
    assert not np.isnan(split.X_train).any()


def test_split_is_stratified(real_clean):
    split = make_split(real_clean, max_features=50)
    train_share = np.bincount(split.y_train, minlength=3) / len(split.y_train)
    test_share = np.bincount(split.y_test, minlength=3) / len(split.y_test)
    assert np.allclose(train_share, test_share, atol=0.03)


def test_split_is_reproducible(real_clean):
    first = make_split(real_clean, max_features=50)
    second = make_split(real_clean, max_features=50)
    assert np.array_equal(first.y_test, second.y_test)
    assert np.allclose(first.X_train, second.X_train)

from __future__ import annotations

import numpy as np
import pytest

from social_sentiment.config import SENTIMENT_CLASSES
from social_sentiment.evaluation import (
    comparison_table,
    feature_importance_table,
    per_class_table,
    write_reports,
)
from social_sentiment.models import MODEL_BUILDERS, balance, build_model, make_split, train_models

FAST_MODELS = ("logistic_regression", "naive_bayes")


@pytest.fixture(scope="module")
def split(real_clean):
    return make_split(real_clean, max_features=120)


def test_every_registered_model_builds():
    for name in MODEL_BUILDERS:
        assert build_model(name) is not None


def test_unknown_model_name_is_rejected():
    with pytest.raises(KeyError, match="unknown model"):
        build_model("transformer")


def test_majority_baseline_matches_the_largest_class(split):
    largest = np.bincount(split.y_test, minlength=3).max() / len(split.y_test)
    assert split.majority_baseline() == pytest.approx(largest)


def test_models_beat_the_majority_class_baseline(split):
    baseline = split.majority_baseline()
    _, results = train_models(split, FAST_MODELS)
    assert len(results) == len(FAST_MODELS)
    for result in results:
        assert result.test_accuracy > baseline
        assert 0 <= result.macro_f1 <= 1


def test_smote_balances_the_training_classes(split):
    _, y_balanced = balance(split.X_train, split.y_train)
    counts = np.bincount(y_balanced, minlength=3)
    assert counts.min() == counts.max()


def test_reports_are_written(split, tmp_path):
    _, results = train_models(split, FAST_MODELS)

    table = comparison_table(results)
    assert list(table.columns) == [
        "model",
        "train_accuracy",
        "test_accuracy",
        "macro_f1",
        "weighted_f1",
        "overfit_gap",
    ]
    assert table["test_accuracy"].is_monotonic_decreasing

    per_class = per_class_table(results[0], split.class_names)
    assert per_class["class"].tolist() == list(SENTIMENT_CLASSES)

    written = write_reports(results, split.class_names, tmp_path)
    for path in written.values():
        assert path.exists() and path.stat().st_size > 0


def test_feature_importance_is_labelled(split):
    model, _ = train_models(split, ("random_forest",))
    importances = feature_importance_table(model["random_forest"], split.feature_names, top_n=10)
    assert len(importances) == 10
    assert set(importances["feature"]).issubset(split.feature_names)
    assert importances["importance"].is_monotonic_decreasing


@pytest.mark.slow
def test_full_model_zoo_runs(split):
    _, results = train_models(split)
    assert len(results) == len(MODEL_BUILDERS)

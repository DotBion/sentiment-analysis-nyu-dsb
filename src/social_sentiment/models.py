"""The model zoo, the train/test split and the training loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE, TFIDF_MAX_FEATURES
from .evaluation import ModelResult, score_model
from .features import FeatureBundle, build_features


@dataclass
class Split:
    """A train/test split whose text features were fitted on the training rows only."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    bundle: FeatureBundle

    def class_distribution(self) -> pd.Series:
        counts = pd.Series(self.y_train).value_counts().sort_index()
        counts.index = [self.class_names[index] for index in counts.index]
        return counts

    def majority_baseline(self) -> float:
        """Test accuracy of always predicting the most common training class."""
        majority = np.bincount(self.y_train, minlength=len(self.class_names)).argmax()
        return float((self.y_test == majority).mean())


def make_split(
    df: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    max_features: int = TFIDF_MAX_FEATURES,
    mask_label_terms: bool = False,
) -> Split:
    """Split rows first, then fit the vectorizer on the training rows only.

    Fitting TF-IDF on the full dataset before splitting -- as the original
    notebook did -- leaks test vocabulary into training and inflates the scores.
    """
    frame = df[df[TARGET_COLUMN].notna()].reset_index(drop=True)
    train_df, test_df = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame[TARGET_COLUMN],
    )

    train_bundle = build_features(
        train_df, max_features=max_features, mask_label_terms=mask_label_terms
    )
    test_bundle = build_features(
        test_df,
        max_features=max_features,
        vectorizer=train_bundle.vectorizer,
        encoders=train_bundle.encoders,
    )
    return Split(
        X_train=train_bundle.X,
        X_test=test_bundle.X,
        y_train=train_bundle.y,
        y_test=test_bundle.y,
        feature_names=train_bundle.feature_names,
        class_names=train_bundle.class_names,
        bundle=train_bundle,
    )


def logistic_regression() -> BaseEstimator:
    return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)


def linear_svm() -> BaseEstimator:
    return SVC(kernel="linear", random_state=RANDOM_STATE)


def random_forest() -> BaseEstimator:
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)


def naive_bayes() -> BaseEstimator:
    return MultinomialNB()


def xgboost() -> BaseEstimator:
    return XGBClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
        tree_method="hist",
    )


def stacking() -> BaseEstimator:
    """Stack the three strongest base learners under a logistic meta-model.

    ``stack_method="auto"`` feeds the SVM's decision function to the meta-model,
    which avoids the expensive Platt-scaling that ``SVC(probability=True)`` needs.
    """
    return StackingClassifier(
        estimators=[
            ("svm", linear_svm()),
            ("rf", random_forest()),
            ("xgb", xgboost()),
        ],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        n_jobs=None,
    )


MODEL_BUILDERS: dict[str, Callable[[], BaseEstimator]] = {
    "logistic_regression": logistic_regression,
    "linear_svm": linear_svm,
    "random_forest": random_forest,
    "naive_bayes": naive_bayes,
    "xgboost": xgboost,
    "stacking": stacking,
}

DEFAULT_MODELS = tuple(MODEL_BUILDERS)


def build_model(name: str) -> BaseEstimator:
    try:
        return MODEL_BUILDERS[name]()
    except KeyError:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}") from None


def balance(X: np.ndarray, y: np.ndarray, *, random_state: int = RANDOM_STATE):
    """Oversample the minority classes with SMOTE.

    ``neutral`` is roughly a fifth of the data, and every model handled it by
    predicting it rarely; oversampling trades a little accuracy for recall.
    """
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=random_state).fit_resample(X, y)


def fit_and_score(
    name: str, model: BaseEstimator, split: Split
) -> tuple[BaseEstimator, ModelResult]:
    """Fit one estimator on the split and score it on both halves."""
    model.fit(split.X_train, split.y_train)
    result = score_model(
        name=name,
        y_train=split.y_train,
        train_pred=model.predict(split.X_train),
        y_test=split.y_test,
        test_pred=model.predict(split.X_test),
        class_names=split.class_names,
        params={key: str(value) for key, value in model.get_params(deep=False).items()},
    )
    return model, result


def train_models(
    split: Split,
    names: tuple[str, ...] = DEFAULT_MODELS,
    *,
    use_smote: bool = False,
) -> tuple[dict[str, BaseEstimator], list[ModelResult]]:
    """Fit and score each named model, optionally on SMOTE-balanced training data."""
    if use_smote:
        X_train, y_train = balance(split.X_train, split.y_train)
        split = Split(
            X_train=X_train,
            X_test=split.X_test,
            y_train=y_train,
            y_test=split.y_test,
            feature_names=split.feature_names,
            class_names=split.class_names,
            bundle=split.bundle,
        )

    fitted: dict[str, BaseEstimator] = {}
    results: list[ModelResult] = []
    for name in names:
        model, result = fit_and_score(name, build_model(name), split)
        fitted[name] = model
        results.append(result)
    return fitted, results


SVM_PARAM_GRID: dict[str, list[Any]] = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"],
}


def tune_svm(
    split: Split,
    *,
    param_grid: dict[str, list[Any]] | None = None,
    scoring: str = "f1_macro",
    cv: int = 5,
) -> tuple[GridSearchCV, ModelResult]:
    """Grid-search the SVM hyper-parameters, scoring macro F1 by default.

    Macro F1 rather than accuracy, so the search cannot win by ignoring the
    ``neutral`` minority class.
    """
    search = GridSearchCV(
        estimator=SVC(random_state=RANDOM_STATE),
        param_grid=param_grid or SVM_PARAM_GRID,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
    )
    search.fit(split.X_train, split.y_train)
    result = score_model(
        name="linear_svm_tuned",
        y_train=split.y_train,
        train_pred=search.predict(split.X_train),
        y_test=split.y_test,
        test_pred=search.predict(split.X_test),
        class_names=split.class_names,
        params={"best_params": search.best_params_, "best_cv_score": search.best_score_},
    )
    return search, result

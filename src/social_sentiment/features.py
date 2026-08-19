"""Feature construction: TF-IDF over post text plus encoded metadata columns."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from .config import (
    CATEGORICAL_FEATURES,
    SENTIMENT_CLASSES,
    TABULAR_FEATURES,
    TARGET_COLUMN,
    TEXT_COLUMN,
    TFIDF_MAX_FEATURES,
)
from .sentiment_labels import LABEL_TERMS


@dataclass
class FeatureBundle:
    """A design matrix together with everything needed to interpret it."""

    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    vectorizer: TfidfVectorizer
    encoders: dict[str, LabelEncoder] = field(default_factory=dict)

    @property
    def n_text_features(self) -> int:
        return self.X.shape[1] - len(TABULAR_FEATURES)


def encode_target(labels: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Encode the sentiment class as integers with a stable, documented order.

    ``LabelEncoder`` orders classes alphabetically, which is why the notebook's
    hand-written "0 = Neutral, 1 = Negative" report legend was wrong. The order
    is pinned to :data:`SENTIMENT_CLASSES` here and returned alongside the codes
    so every report can label its rows correctly.
    """
    class_names = list(SENTIMENT_CLASSES)
    lookup = {name: index for index, name in enumerate(class_names)}
    unknown = sorted(set(labels.dropna().unique()) - lookup.keys())
    if unknown:
        raise ValueError(f"unexpected sentiment classes: {unknown}")
    return labels.map(lookup).to_numpy(dtype=int), class_names


def text_stop_words(mask_label_terms: bool) -> str | list[str]:
    """English stop words, optionally extended with every sentiment label term."""
    if not mask_label_terms:
        return "english"
    return sorted(ENGLISH_STOP_WORDS | LABEL_TERMS)


def build_features(
    df: pd.DataFrame,
    *,
    max_features: int = TFIDF_MAX_FEATURES,
    mask_label_terms: bool = False,
    vectorizer: TfidfVectorizer | None = None,
    encoders: dict[str, LabelEncoder] | None = None,
) -> FeatureBundle:
    """Vectorize post text and stack the metadata columns beside it.

    Pass a fitted ``vectorizer``/``encoders`` to transform a held-out frame with
    the training vocabulary instead of refitting. Set ``mask_label_terms`` to
    drop the emotion words that most posts repeat verbatim from their own label.
    """
    missing = [
        column
        for column in (TEXT_COLUMN, TARGET_COLUMN, *TABULAR_FEATURES)
        if column not in df.columns
    ]
    if missing:
        raise KeyError(f"missing required columns: {missing}")

    frame = df[df[TARGET_COLUMN].notna()]
    text = frame[TEXT_COLUMN].fillna("").astype(str)

    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=max_features, stop_words=text_stop_words(mask_label_terms)
        )
        text_matrix = vectorizer.fit_transform(text).toarray()
    else:
        text_matrix = vectorizer.transform(text).toarray()

    encoders = dict(encoders or {})
    tabular = np.empty((len(frame), len(TABULAR_FEATURES)), dtype=float)
    for position, column in enumerate(TABULAR_FEATURES):
        values = frame[column]
        if column in CATEGORICAL_FEATURES:
            values = values.fillna("Unknown").astype(str)
            encoder = encoders.get(column)
            if encoder is None:
                encoder = LabelEncoder().fit(values)
                encoders[column] = encoder
            known = set(encoder.classes_)
            values = values.where(values.isin(known), encoder.classes_[0])
            tabular[:, position] = encoder.transform(values)
        else:
            tabular[:, position] = pd.to_numeric(values, errors="coerce").fillna(0).to_numpy()

    y, class_names = encode_target(frame[TARGET_COLUMN])
    feature_names = [*vectorizer.get_feature_names_out().tolist(), *TABULAR_FEATURES]

    return FeatureBundle(
        X=np.hstack([text_matrix, tabular]),
        y=y,
        feature_names=feature_names,
        class_names=class_names,
        vectorizer=vectorizer,
        encoders=encoders,
    )

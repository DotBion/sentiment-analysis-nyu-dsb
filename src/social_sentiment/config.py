"""Project paths and shared analysis constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 1000

SENTIMENT_CLASSES = ("negative", "neutral", "positive")

TABULAR_FEATURES = ("Platform", "Retweets", "Country", "Month", "Hour", "DayOfWeek")
CATEGORICAL_FEATURES = ("Platform", "Country", "DayOfWeek")

TEXT_COLUMN = "Text"
TARGET_COLUMN = "Sentiment_grouped"


def _default_root() -> Path:
    """Locate the project root, preferring an explicit override.

    Falls back to walking up from this file so the package works both from a
    source checkout and from an installed copy next to the data directory.
    """
    override = os.environ.get("SOCIAL_SENTIMENT_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd()


@dataclass(frozen=True)
class Paths:
    """Filesystem layout used by every stage of the pipeline."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def raw_dataset(self) -> Path:
        return self.raw / "sentimentdataset.csv"

    @property
    def clean_dataset(self) -> Path:
        return self.processed / "sentiment_clean.csv"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    def ensure_output_dirs(self) -> None:
        for directory in (self.processed, self.reports, self.figures):
            directory.mkdir(parents=True, exist_ok=True)


PATHS = Paths(root=_default_root())

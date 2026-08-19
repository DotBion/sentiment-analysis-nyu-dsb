"""Reading the raw dataset and reading/writing the cleaned dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PATHS

RAW_DATE_COLUMN = "Timestamp"


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the Kaggle export exactly as distributed."""
    csv_path = Path(path) if path is not None else PATHS.raw_dataset
    if not csv_path.exists():
        raise FileNotFoundError(
            f"raw dataset not found at {csv_path}. See docs/dataset.md for how to fetch it."
        )
    return pd.read_csv(csv_path)


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Load the cleaned dataset produced by ``social-sentiment clean``."""
    csv_path = Path(path) if path is not None else PATHS.clean_dataset
    if not csv_path.exists():
        raise FileNotFoundError(
            f"cleaned dataset not found at {csv_path}. Run `social-sentiment clean` first."
        )
    return pd.read_csv(csv_path, parse_dates=[RAW_DATE_COLUMN])


def save_clean(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    """Write the cleaned dataset, creating parent directories as needed."""
    csv_path = Path(path) if path is not None else PATHS.clean_dataset
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path

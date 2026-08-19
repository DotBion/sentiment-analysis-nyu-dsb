from __future__ import annotations

import json

import pytest

from social_sentiment.cli import main
from social_sentiment.config import PATHS


@pytest.fixture
def project(tmp_path, real_raw):
    """A throwaway project root holding the raw dataset."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    real_raw.to_csv(raw_dir / "sentimentdataset.csv", index=False)
    return tmp_path


def test_clean_writes_the_processed_dataset(project):
    assert main(["--root", str(project), "clean"]) == 0
    assert (project / "data" / "processed" / "sentiment_clean.csv").exists()


def test_eda_writes_figures(project):
    main(["--root", str(project), "-q", "clean"])
    assert main(["--root", str(project), "-q", "eda"]) == 0
    figures = list((project / "reports" / "figures").glob("*.png"))
    assert len(figures) >= 10


def test_train_writes_reports(project, capsys):
    main(["--root", str(project), "-q", "clean"])
    exit_code = main(
        [
            "--root",
            str(project),
            "-q",
            "train",
            "--models",
            "logistic_regression",
            "--max-features",
            "120",
        ]
    )
    assert exit_code == 0
    assert "logistic_regression" in capsys.readouterr().out

    metrics = json.loads((project / "reports" / "metrics.json").read_text())
    assert metrics["class_names"] == ["negative", "neutral", "positive"]
    assert metrics["models"][0]["test_accuracy"] > 0.5
    assert (project / "reports" / "model_comparison.csv").exists()
    assert (project / "reports" / "figures" / "model_comparison.png").exists()


def test_missing_input_is_reported_without_a_traceback(tmp_path):
    assert main(["--root", str(tmp_path), "clean"]) == 1


def test_default_root_contains_the_raw_dataset():
    assert PATHS.raw_dataset.name == "sentimentdataset.csv"

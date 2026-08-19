"""Scoring helpers and report tables shared by every model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score


@dataclass
class ModelResult:
    """Metrics for one fitted estimator."""

    name: str
    train_accuracy: float
    test_accuracy: float
    macro_f1: float
    weighted_f1: float
    report: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "train_accuracy": round(self.train_accuracy, 4),
            "test_accuracy": round(self.test_accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "overfit_gap": round(self.train_accuracy - self.test_accuracy, 4),
        }


def score_model(
    name: str,
    y_train: np.ndarray,
    train_pred: np.ndarray,
    y_test: np.ndarray,
    test_pred: np.ndarray,
    class_names: list[str],
    params: dict[str, Any] | None = None,
) -> ModelResult:
    """Build a :class:`ModelResult` from train and test predictions."""
    return ModelResult(
        name=name,
        train_accuracy=float(accuracy_score(y_train, train_pred)),
        test_accuracy=float(accuracy_score(y_test, test_pred)),
        macro_f1=float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        report=classification_report(
            y_test,
            test_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        params=params or {},
    )


def comparison_table(results: list[ModelResult]) -> pd.DataFrame:
    """Rank models by test accuracy."""
    table = pd.DataFrame([result.as_row() for result in results])
    return table.sort_values("test_accuracy", ascending=False).reset_index(drop=True)


def per_class_table(result: ModelResult, class_names: list[str]) -> pd.DataFrame:
    """Precision/recall/F1 per sentiment class for one model."""
    rows = [
        {"class": name, **{key: round(value, 4) for key, value in result.report[name].items()}}
        for name in class_names
        if name in result.report
    ]
    return pd.DataFrame(rows)


def feature_importance_table(
    model: Any, feature_names: list[str], top_n: int = 20
) -> pd.DataFrame | None:
    """Return the ``top_n`` most important features, when the model exposes them."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        coefficients = getattr(model, "coef_", None)
        if coefficients is None:
            return None
        importances = np.abs(np.asarray(coefficients)).mean(axis=0)
    importances = np.asarray(importances, dtype=float)
    order = np.argsort(importances)[::-1][:top_n]
    return pd.DataFrame(
        {
            "feature": [feature_names[index] for index in order],
            "importance": importances[order].round(6),
        }
    )


def write_reports(
    results: list[ModelResult], class_names: list[str], reports_dir: Path
) -> dict[str, Path]:
    """Persist the comparison table, per-class metrics and raw metrics JSON."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    comparison_path = reports_dir / "model_comparison.csv"
    comparison_table(results).to_csv(comparison_path, index=False)
    written["comparison"] = comparison_path

    per_class = pd.concat(
        [per_class_table(result, class_names).assign(model=result.name) for result in results],
        ignore_index=True,
    )
    per_class_path = reports_dir / "per_class_metrics.csv"
    per_class[["model", "class", "precision", "recall", "f1-score", "support"]].to_csv(
        per_class_path, index=False
    )
    written["per_class"] = per_class_path

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "class_names": class_names,
                "models": [
                    {
                        "name": result.name,
                        "params": result.params,
                        **result.as_row(),
                        "report": result.report,
                    }
                    for result in results
                ],
            },
            indent=2,
            default=str,
        )
    )
    written["metrics"] = metrics_path
    return written

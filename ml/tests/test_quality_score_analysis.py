"""The committed score analysis: validation only, current, and computed with the backend's own formula."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.scripts import quality_score_analysis
from pixeliq.schemas.analysis import quality_score

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "ml/reports/quality_score"


def _result() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(REPORT.with_suffix(".json").read_text("utf-8"))
    return data


def test_the_ordinal_definition_is_the_backend_formula() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.0, 1.0, 0.0]])
    expected = [quality_score(dict(zip(quality_score_analysis.CLASSES, row, strict=True))) for row in probabilities]
    assert quality_score_analysis.DEFINITIONS["ordinal"](probabilities).tolist() == expected


def test_report_is_validation_only_and_current() -> None:
    result = _result()
    metadata = json.loads((ROOT / "ml/artifacts/release/metadata.json").read_text("utf-8"))
    assert result["split"] == "validation" and result["test_split_used"] is False
    assert result["model_version"] == metadata["model_version"]
    assert result["n"] == metadata["dataset"]["validation"]["samples"]
    assert quality_score_analysis.report(result) == REPORT.with_suffix(".md").read_text("utf-8")


def test_ordinal_score_orders_the_classes_better_than_the_legacy_score() -> None:
    legacy, ordinal = _result()["definitions"]["legacy"], _result()["definitions"]["ordinal"]
    assert ordinal["spearman_with_true_class"] > legacy["spearman_with_true_class"]
    assert ordinal["auc_degraded_vs_defective"] > 0.9
    medians = [ordinal["by_true_class"][c]["median"] for c in quality_score_analysis.CLASSES]
    assert medians == sorted(medians, reverse=True)

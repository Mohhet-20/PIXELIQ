"""The hand-rule baseline: rule fitting on constructed data, and the committed report's consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.scripts import rule_baseline

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "ml/reports/rule_baseline"


def test_choose_rule_finds_the_informative_feature_and_its_direction() -> None:
    rng = np.random.default_rng(0)
    truth = (rng.random(400) < 0.3).astype(np.int8)
    informative = np.where(truth == 1, rng.normal(0.0, 1.0, 400), rng.normal(5.0, 1.0, 400))  # low = defect
    features = np.column_stack([rng.normal(size=400), informative, rng.normal(size=400)])
    rule = rule_baseline.choose_rule(features, truth, ["a", "b", "c"])
    assert rule["feature"] == "b" and rule["direction"] == -1.0 and rule["train_f1"] > 0.9


def test_severity_cuts_are_ordered_and_start_at_the_presence_threshold() -> None:
    score = np.linspace(0.0, 10.0, 200)
    level = np.digitize(score, [2.0, 5.0, 8.0]).astype(np.int64)
    cuts = rule_baseline.fit_severity_cuts(score, level, presence_threshold=2.0)
    assert cuts[0] == 2.0 and cuts[0] <= cuts[1] < cuts[2]
    predicted = rule_baseline.predict_severity(score, cuts)
    assert (predicted == level).mean() > 0.95


def test_group_f1_is_undefined_without_positives() -> None:
    assert rule_baseline._f1(np.zeros(5, dtype=np.int8), np.array([True, False, False, False, False])) is None
    assert rule_baseline._f1(np.array([1, 0], dtype=np.int8), np.array([True, False])) == 1.0


@pytest.fixture(scope="module")
def result() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(REPORT.with_suffix(".json").read_text("utf-8"))
    return data


def test_report_uses_train_and_validation_only_and_matches_the_release(result: dict[str, Any]) -> None:
    metadata = json.loads((ROOT / "ml/artifacts/release/metadata.json").read_text("utf-8"))
    assert result["test_split_used"] is False
    assert (result["fitted_on"], result["evaluated_on"]) == ("train", "validation")
    assert result["model_version"] == metadata["model_version"]
    assert result["n_validation"] == metadata["dataset"]["validation"]["samples"]
    assert result["macro"]["model_f1"] == pytest.approx(metadata["validation"]["defects"]["macro_f1"], abs=1e-4)


def test_markdown_report_is_current(result: dict[str, Any]) -> None:
    assert rule_baseline.report(result) == REPORT.with_suffix(".md").read_text("utf-8")

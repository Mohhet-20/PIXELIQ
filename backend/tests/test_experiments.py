"""The two comparison experiments: their rules, and that the committed reports match their JSON.

Neither experiment changes the application. These tests run without the dataset: they check the decision
rules on made-up values and re-render the committed reports from the committed JSON.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
RELATIVE_REPORT = ROOT / "ml/reports/localization_relative"
FAMILY_REPORT = ROOT / "ml/reports/model_family_experiment"


@pytest.fixture(scope="module")
def relative() -> ModuleType:
    sys.path.insert(0, str(ROOT / "backend/scripts"))
    spec = importlib.util.spec_from_file_location("localization_relative_experiment",
                                                  ROOT / "backend/scripts/localization_relative_experiment.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_directed_z_flags_the_odd_tile_in_the_defect_direction(relative: ModuleType) -> None:
    values = [100.0] * 16
    values[5] = 10.0  # one much less sharp tile
    low = relative.directed_z(values, "low", True, 0.25)
    assert relative.flagged(low, 3.0) == [5]
    assert relative.flagged(relative.directed_z(values, "high", True, 0.25), 3.0) == []
    # A flat image does not divide by zero: the floor bounds every z.
    flat = relative.directed_z([50.0] * 16, "high", False, 4.0)
    assert np.all(flat == 0.0)


def test_k_is_the_smallest_grid_value_within_the_clean_budget(relative: ModuleType) -> None:
    def baseline(odd: float) -> dict[str, object]:
        values = [100.0] * 16
        values[0] = odd
        return {"kind": "baseline", "maps": {"sharpness": values}}

    rows = [baseline(100.0)] * 18 + [baseline(60.0), baseline(30.0)]  # two clean images with one softer tile
    k = relative.choose_k(rows, "blur", 0.05)
    assert relative.clean_flag_rate(rows, "blur", k) <= 0.05
    smaller = [g for g in relative.K_GRID if g < k]
    assert not smaller or relative.clean_flag_rate(rows, "blur", smaller[-1]) > 0.05


def test_relative_report_is_current_and_used_no_test_data(relative: ModuleType) -> None:
    result = json.loads(RELATIVE_REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["selection_split"] == "train" and result["evaluation_split"] == "validation"
    assert result["test_split_used"] is False
    assert relative.report(result) == RELATIVE_REPORT.with_suffix(".md").read_text("utf-8")


def test_model_family_report_is_current_and_reproduces_the_production_figure() -> None:
    from ml.scripts import model_family_experiment as experiment

    result = json.loads(FAMILY_REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["splits_loaded"] == ["train", "validation"]
    assert result["reference_check"]["reproduced"] is True
    selection = json.loads((ROOT / "ml/reports/model_selection.json").read_text("utf-8"))
    recorded = next(r["validation_macro_f1"] for r in selection["defects"]["families"]
                    if r["family"] == "hist_gradient_boosting")
    assert result["reference_check"]["recorded_macro_f1"] == recorded
    assert experiment.render(result) == FAMILY_REPORT.with_suffix(".md").read_bytes().decode("utf-8")


READINESS_REPORT = ROOT / "ml/reports/readiness_audit"


@pytest.fixture(scope="module")
def probe() -> ModuleType:
    sys.path.insert(0, str(ROOT / "backend/scripts"))
    spec = importlib.util.spec_from_file_location("readiness_probe", ROOT / "backend/scripts/readiness_probe.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_transformations_do_what_they_say(probe: ModuleType) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(40, 200, size=(64, 64, 3), dtype=np.uint8)
    assert set(probe.CONDITIONS) >= {"clean", "motion 5 px, 0 deg", "motion 25 px, 90 deg", "saturation x2.5"}
    assert np.array_equal(probe.CONDITIONS["clean"](image), image)
    stripes = np.zeros((64, 64, 3), dtype=np.uint8)
    stripes[:, ::2] = 255  # vertical stripes: horizontal blur smooths them, vertical blur does not
    horizontal = probe.CONDITIONS["motion 9 px, 0 deg"](stripes).astype(int)
    vertical = probe.CONDITIONS["motion 9 px, 90 deg"](stripes).astype(int)
    assert np.abs(np.diff(horizontal[:, 10:54], axis=1)).mean() < np.abs(np.diff(vertical[:, 10:54], axis=1)).mean()

    import cv2

    before = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 1].mean()
    after = cv2.cvtColor(probe.saturate(image, 1.8), cv2.COLOR_RGB2HSV)[..., 1].mean()
    assert after > before
    low, high = probe.wilson(45, 90)
    assert low < 0.5 < high


def test_readiness_report_is_current_validation_only_and_not_human_labelled(probe: ModuleType) -> None:
    result = json.loads(READINESS_REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["split"] == "validation" and result["test_split_used"] is False
    assert result["human_labelled"] is False
    assert all(c["n"] == result["sources"] for c in result["conditions"].values())
    text = READINESS_REPORT.with_suffix(".md").read_text("utf-8")
    assert "not human-labelled real-world accuracy" in text
    assert probe.report(result) == text

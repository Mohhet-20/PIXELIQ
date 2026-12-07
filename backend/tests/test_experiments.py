"""The validation experiments: their rules, and that the committed reports match their JSON.

No experiment changes the application. These tests run without the dataset: they check the decision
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


ROBUSTNESS_REPORT = ROOT / "ml/reports/robustness"


@pytest.fixture(scope="module")
def robustness() -> ModuleType:
    sys.path.insert(0, str(ROOT / "backend/scripts"))
    spec = importlib.util.spec_from_file_location("robustness_probe", ROOT / "backend/scripts/robustness_probe.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_robustness_orientations_only_rearrange_pixels(robustness: ModuleType) -> None:
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(30, 50, 3), dtype=np.uint8)
    pixels = np.sort(image.reshape(-1, 3), axis=0)
    for name, change in robustness.ORIENTATIONS.items():
        changed = change(image)
        assert changed.flags["C_CONTIGUOUS"], name
        assert np.array_equal(np.sort(changed.reshape(-1, 3), axis=0), pixels), name  # same pixels, moved
    assert robustness.ORIENTATIONS["rotate 90"](image).shape == (50, 30, 3)
    assert np.array_equal(robustness.ORIENTATIONS["rotate 180"](image)[0, 0], image[-1, -1])
    assert np.array_equal(robustness.ORIENTATIONS["mirror"](image)[0, 0], image[0, -1])


def test_robustness_resize_and_crop_geometry(robustness: ModuleType) -> None:
    image = np.full((600, 900, 3), 128, dtype=np.uint8)
    assert robustness.downscale(image, 300).shape == (200, 300, 3)
    assert robustness.downscale(image, 1024) is image  # never upscaled
    assert robustness.downscale(image, 300).dtype == np.uint8
    assert robustness.centre_crop(image, (1, 1)).shape == (600, 600, 3)
    assert robustness.centre_crop(image, (2, 1)).shape == (450, 900, 3)
    assert robustness.centre_crop(image, (1, 2)).shape == (600, 300, 3)
    marked = image.copy()
    marked[300, 450] = 0  # the centre survives every crop
    for ratio in robustness.ASPECTS.values():
        assert (robustness.centre_crop(marked, ratio) == 0).any()


def test_robustness_directional_energy_sees_blur_direction(robustness: ModuleType) -> None:
    from ml.data_engineering import degradations as deg

    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    x0, y0 = robustness.directional_energy(image)
    x1, y1 = robustness.directional_energy(deg.motion_blur(image, 9, 0.0))
    assert x1 / x0 < 0.5 * (y1 / y0)  # a horizontal blur removes horizontal gradients far more
    x2, y2 = robustness.directional_energy(deg.motion_blur(image, 9, 90.0))
    assert y2 / y0 < 0.5 * (x2 / x0)
    assert robustness.f1([True, False, True], [True, True, False]) == 0.5
    assert robustness.rate([True, False, False, False]) == {"k": 1, "n": 4, "rate": 0.25,
                                                            "ci": robustness.wilson(1, 4)}


def test_robustness_report_is_current_validation_only_and_not_human_labelled(robustness: ModuleType) -> None:
    result = json.loads(ROBUSTNESS_REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["split"] == "validation" and result["test_split_used"] is False
    assert result["human_labelled"] is False
    assert all(entry["n"] == result["samples"] for entry in result["orientation"].values())
    assert result["repeatability"]["bit_identical"] == result["repeatability"]["analyses"]
    by_op = result["corruption_by_operation"]
    assert set(by_op) == set(robustness.ORIENTATIONS)
    assert sum(entry["n"] for entry in by_op["identity"].values()) == 89  # the validation corruption variants
    assert all(by_op[name][op]["n"] == by_op["identity"][op]["n"] for name in by_op for op in by_op[name])
    text = ROBUSTNESS_REPORT.with_suffix(".md").read_text("utf-8")
    assert "not human-labelled real-world accuracy" in text
    assert robustness.report(result) == text

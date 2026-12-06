"""The distribution-shift stress test: condition functions and the committed report (no dataset needed)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image

from .images import scene

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "ml" / "reports" / "stress_test"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("stress_test", ROOT / "backend/scripts/stress_test.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stress() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(REPORT.with_suffix(".json").read_text("utf-8"))
    return data


def test_conditions_produce_decodable_same_size_images_deterministically(script: ModuleType) -> None:
    image = scene(128, 160, seed=1)
    for name, (_group, _description, encode) in script.CONDITIONS.items():
        data = encode(image, 7)
        assert data == encode(image, 7), name
        decoded = Image.open(io.BytesIO(data))
        assert decoded.size == (160, 128), name
        expected = "WEBP" if name.startswith("webp") else "PNG"
        assert decoded.format == expected, name
    clean = np.asarray(Image.open(io.BytesIO(script.CONDITIONS["clean"][2](image, 0))))
    assert np.array_equal(clean, image)


def test_dead_zone_conditions_lie_between_the_training_bands(script: ModuleType) -> None:
    for name, (group, description, _) in script.CONDITIONS.items():
        if name.startswith("jpeg_q") and group == "dead_zone":
            assert 46 <= int(name.removeprefix("jpeg_q")) <= 87, description


def test_committed_report_is_validation_only_and_complete(script: ModuleType, stress: dict[str, Any]) -> None:
    assert stress["test_split_used"] is False and stress["sources"] == 90
    assert list(stress["conditions"]) == list(script.CONDITIONS)
    for row in stress["conditions"].values():
        assert row["n"] == stress["sources"]
        for rate in (*row["detected_rate"].values(), *row["reliability_rate"].values()):
            assert 0.0 <= rate <= 1.0
        assert sum(row["reliability_rate"].values()) == pytest.approx(1.0, abs=1e-3)
    assert script.report(stress) == REPORT.with_suffix(".md").read_text("utf-8")


def test_recorded_findings(stress: dict[str, Any]) -> None:
    c = stress["conditions"]
    # The compression head responds gradually through the JPEG dead zone (documented in
    # docs/calibration-and-reliability.md §3.1).
    chain = [c[f"jpeg_q{q}"]["mean_presence"]["compression"] for q in (88, 80, 70, 60, 50, 46)]
    assert chain == sorted(chain)
    # The out-of-distribution rule does not flag these unfamiliar degradations (§3.3, services/limitations.py).
    for name in ("haze", "colour_cast", "vignette", "gamma_1.8", "webp_q40"):
        assert c[name]["reliability_rate"]["out_of_distribution"] == 0.0

"""The localisation evaluation: patch geometry, damage tiles and the committed report (no dataset needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "ml/reports/localization"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("localization_eval", ROOT / "backend/scripts/localization_eval.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_patches_are_contiguous_blocks_inside_the_grid(script: ModuleType) -> None:
    rng = np.random.default_rng(0)
    for block in (1, 2):
        for _ in range(50):
            tiles = script.patch_tiles(block, rng)
            rows, cols = {t // script.GRID for t in tiles}, {t % script.GRID for t in tiles}
            assert len(tiles) == block * block and len(rows) == block and len(cols) == block
            assert max(rows) - min(rows) == block - 1 and max(cols) - min(cols) == block - 1


def test_paste_changes_only_the_patch_and_damage_finds_it(script: ModuleType) -> None:
    clean = np.full((256, 320, 3), 100, dtype=np.uint8)
    degraded = np.zeros_like(clean)
    patched = script.paste(clean, degraded, [5])
    changed = np.argwhere((patched != clean).any(axis=2))
    assert changed[:, 0].min() == 64 and changed[:, 0].max() == 127  # tile row 1 of a 256-px height
    assert changed[:, 1].min() == 80 and changed[:, 1].max() == 159  # tile column 1 of a 320-px width
    assert script.damaged_tiles(clean, patched) == [5]


def test_report_uses_validation_only_and_is_current(script: ModuleType) -> None:
    result: dict[str, Any] = json.loads(REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["split"] == "validation" and result["test_split_used"] is False
    assert len(result["patches"]) == len(script.DEFECTS) * 2 * len(script.SIZES)
    for patch in result["patches"].values():
        assert patch["n"] == result["sources"]
        assert 0.0 <= patch["map_pointing"] <= 1.0 and patch["chance_pointing"] in (1 / 16, 4 / 16)
    assert script.report(result) == REPORT.with_suffix(".md").read_text("utf-8")

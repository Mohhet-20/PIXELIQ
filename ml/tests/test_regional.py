"""Regional measurement maps and their clean-training thresholds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.features import extract_features_from_array
from ml.features.context import AnalysisContext
from ml.features.preprocessing import PreprocessingConfig, prepare_array
from ml.features.schema import schema_fingerprint
from ml.reference.regional import (
    CLEAN_TRAIN_QUANTILE,
    REGIONAL_REFERENCE_FORMAT_VERSION,
    RULES,
    flag_rates,
    flagged_tiles,
    image_extreme,
    thresholds_from_clean,
)
from ml.regional.maps import GRID, MAP_NAMES, regional_maps

from .conftest import synthetic_image

REFERENCE = Path(__file__).resolve().parents[1] / "artifacts" / "reference" / "regional_reference.json"


def _maps_and_features(image: np.ndarray) -> tuple[dict[str, tuple[float, ...]], dict[str, float]]:
    config = PreprocessingConfig()
    prepared = prepare_array(image, config)
    maps = regional_maps(AnalysisContext(prepared.analysis_rgb, native_rgb=prepared.rgb))
    result = extract_features_from_array(image, config)
    assert result.ok and result.features is not None
    return maps.values, result.features


@pytest.mark.parametrize(("seed", "height", "width"), [(1, 192, 288), (7, 600, 400), (11, 768, 1280)])
def test_map_aggregates_equal_the_model_features(seed: int, height: int, width: int) -> None:
    image = synthetic_image(seed, height=height, width=width)
    rng = np.random.default_rng(seed)
    image = np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)  # some noise, some clipping
    image[: height // 5, : width // 5] = 255
    image[-height // 6:, -width // 6:] = 0
    values, features = _maps_and_features(image)
    assert set(values) == set(MAP_NAMES) and all(len(v) == GRID * GRID for v in values.values())
    sharp, lum = np.array(values["sharpness"]), np.array(values["brightness"])
    assert sharp.min() == features["sharp_tile_min"] and sharp.max() == features["sharp_tile_max"]
    assert float(np.median(sharp)) == pytest.approx(features["sharp_tile_median"], rel=1e-12)
    assert lum.min() == features["region_lum_tile_min"] and lum.max() == features["region_lum_tile_max"]
    assert float(lum.std()) == pytest.approx(features["region_lum_tile_std"], rel=1e-9)
    assert max(values["highlight_clip"]) == features["region_highlight_clip_tile_max"]
    assert max(values["shadow_clip"]) == features["region_shadow_clip_tile_max"]
    assert all(v >= 0 for v in values["noise"])


def test_tiles_cover_the_analysis_image_without_overlap() -> None:
    prepared = prepare_array(synthetic_image(3, height=300, width=500), PreprocessingConfig())
    maps = regional_maps(AnalysisContext(prepared.analysis_rgb, native_rgb=prepared.rgb))
    covered = np.zeros((maps.height, maps.width), dtype=int)
    for x0, y0, x1, y1 in maps.tiles:
        covered[y0:y1, x0:x1] += 1
    assert (covered == 1).all()


def test_thresholds_leave_at_most_the_quantile_share_beyond() -> None:
    rng = np.random.default_rng(0)
    extremes = {rule.name: list(rng.normal(size=1000)) for rule in RULES}
    thresholds = thresholds_from_clean(extremes)
    rates = flag_rates(extremes, thresholds)
    for rule in RULES:
        assert 0 < rates[rule.name] <= CLEAN_TRAIN_QUANTILE
    assert rates["any"] <= len(RULES) * CLEAN_TRAIN_QUANTILE


def test_flags_use_strict_comparisons_and_the_rule_direction() -> None:
    thresholds = {rule.name: 1.0 for rule in RULES}
    maps = {name: [1.0] * (GRID * GRID) for name in MAP_NAMES}
    assert flagged_tiles(maps, thresholds) == []  # equal to the threshold is not beyond it
    maps["sharpness"] = [1.0] * 15 + [0.5]
    maps["noise"] = [2.0] + [1.0] * 15
    assert flagged_tiles(maps, thresholds) == [("low_detail", 15), ("noisy_region", 0)]
    assert image_extreme([3.0, 1.0, 2.0], "low") == 1.0 and image_extreme([3.0, 1.0, 2.0], "high") == 3.0


def test_reference_artifact_is_consistent_with_the_code() -> None:
    raw = json.loads(REFERENCE.read_text("utf-8"))
    assert raw["reference_format_version"] == REGIONAL_REFERENCE_FORMAT_VERSION
    assert raw["grid"] == GRID and raw["feature_fingerprint"] == schema_fingerprint()
    assert raw["dataset"]["test_split_used"] is False
    assert set(raw["maps"]) == set(MAP_NAMES)
    for rule in RULES:
        entry = raw["rules"][rule.name]
        assert (entry["map"], entry["direction"]) == (rule.map, rule.direction)
        assert entry["train_clean_flag_rate"] <= CLEAN_TRAIN_QUANTILE


def test_a_localised_dark_patch_is_flagged_in_its_tile_only() -> None:
    thresholds = {name: rule["threshold"] for name, rule in json.loads(REFERENCE.read_text("utf-8"))["rules"].items()}
    image = synthetic_image(5, height=768, width=1024)
    clean, _ = _maps_and_features(image)
    assert not [hit for hit in flagged_tiles(clean, thresholds) if hit[0] in ("dark_region", "crushed_shadows")]
    patched = image.copy()
    patched[192:384, 256:512] = 0  # exactly tile (row 1, col 1) at analysis resolution
    values, _ = _maps_and_features(patched)
    hits = [hit for hit in flagged_tiles(values, thresholds) if hit[0] in ("dark_region", "crushed_shadows")]
    assert hits and all(index == 1 * GRID + 1 for _, index in hits)

"""Load, override and validate the dataset configuration (ml/configs/dataset.toml)."""

from __future__ import annotations

import copy
import itertools
import math
import tomllib
from pathlib import Path
from typing import Any

from .fileio import sha256_json
from .labeling import BAND_NAMES, DEFECTS, PHOTOMETRIC_DEFECTS

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "dataset.toml"
SUPPORTED_OUTPUT_FORMATS = ("png", "webp")

# Operation name -> (defect, band key). The single registry of which operation produces which label.
OPERATIONS: dict[str, tuple[str, str]] = {
    "gaussian_blur": ("blur", "gaussian_blur"),
    "motion_blur": ("blur", "motion_blur"),
    "defocus_blur": ("blur", "defocus_blur"),
    "underexpose": ("underexposure", "underexposure"),
    "overexpose": ("overexposure", "overexposure"),
    "gaussian_noise": ("noise", "gaussian_noise"),
    "salt_pepper_noise": ("noise", "salt_pepper_noise"),
    "jpeg_compression": ("compression", "jpeg_quality"),
    "jpeg_truncation": ("corruption", "corruption_area"),
    "block_shuffle": ("corruption", "corruption_area"),
    "band_loss": ("corruption", "corruption_area"),
    "channel_dropout": ("corruption", "corruption_area"),
}


class ConfigError(ValueError):
    """Raised when the dataset configuration is invalid."""


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config_path = path or DEFAULT_CONFIG_PATH
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    if overrides:
        config = deep_merge(config, overrides)
    validate_config(config)
    return config


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def config_fingerprint(config: dict[str, Any]) -> str:
    return sha256_json(config)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _validate_bands(name: str, band: dict[str, Any]) -> None:
    _require(isinstance(band.get("param"), str), f"bands.{name}.param must be a string")
    _require(band.get("dtype") in ("int", "float"), f"bands.{name}.dtype must be 'int' or 'float'")
    intervals: list[tuple[float, float, str]] = []
    for level in BAND_NAMES:
        interval = band.get(level)
        if not (isinstance(interval, list) and len(interval) == 2):
            raise ConfigError(f"bands.{name}.{level} must be a [low, high) pair")
        low, high = float(interval[0]), float(interval[1])
        _require(math.isfinite(low) and math.isfinite(high), f"bands.{name}.{level} must be finite")
        _require(low < high, f"bands.{name}.{level}: low must be < high")
        intervals.append((low, high, level))
    intervals.sort()
    for (_, high_a, level_a), (low_b, _, level_b) in itertools.pairwise(intervals):
        _require(high_a <= low_b, f"bands.{name}: {level_a} overlaps {level_b}")


def validate_config(config: dict[str, Any]) -> None:
    try:
        dataset = config["dataset"]
        split = config["split"]
        variants = config["variants"]
        bands = config["bands"]
        operations = config["operations"]
    except KeyError as exc:
        raise ConfigError(f"missing config section: {exc.args[0]}") from exc

    seed = dataset.get("master_seed")
    _require(isinstance(seed, int) and seed >= 0, "dataset.master_seed must be a non-negative int")
    side = dataset.get("canonical_long_side")
    _require(isinstance(side, int) and side >= 64, "dataset.canonical_long_side must be an int >= 64")
    _require(
        dataset.get("output_format") in SUPPORTED_OUTPUT_FORMATS,
        f"dataset.output_format must be one of {SUPPORTED_OUTPUT_FORMATS}",
    )

    ratios = [split.get(name) for name in ("train", "validation", "test")]
    _require(
        all(isinstance(r, (int, float)) and r > 0 for r in ratios),
        "split ratios must be positive numbers",
    )
    _require(abs(sum(float(r) for r in ratios if r is not None) - 1.0) < 1e-9, "split ratios must sum to 1")

    for key in ("clean", "benign", "single_per_defect", "corruption", "pairs", "compound"):
        value = variants.get(key)
        _require(isinstance(value, int) and value >= 0, f"variants.{key} must be a non-negative int")
    for pair in variants.get("pair_candidates", []):
        _require(
            isinstance(pair, list) and len(pair) == 2 and len(set(pair)) == 2,
            f"invalid pair candidate {pair!r}",
        )
        _require(all(d in PHOTOMETRIC_DEFECTS for d in pair), f"pair {pair!r} uses a non-photometric defect")
        _require(
            set(pair) != {"underexposure", "overexposure"},
            "underexposure and overexposure cannot be combined",
        )
    if variants["pairs"] > 0:
        _require(bool(variants.get("pair_candidates")), "variants.pair_candidates is empty")
    levels = variants.get("severity_levels", [])
    _require(
        bool(levels) and all(level in (1, 2, 3) for level in levels) and len(set(levels)) == len(levels),
        "variants.severity_levels must be a non-empty subset of [1, 2, 3] without repeats",
    )
    count = variants.get("compound_defect_count", 0)
    _require(isinstance(count, int) and 2 <= count <= 4, "variants.compound_defect_count must be 2..4")
    severities = variants.get("compound_severities", [])
    _require(
        bool(severities) and all(s in (1, 2, 3) for s in severities),
        "variants.compound_severities must be a non-empty subset of [1, 2, 3]",
    )

    for name, band in bands.items():
        _validate_bands(name, band)

    for defect in DEFECTS:
        weights = operations.get(defect)
        _require(isinstance(weights, dict) and bool(weights), f"operations.{defect} must list operations")
        for op_name, weight in weights.items():
            _require(op_name in OPERATIONS, f"unknown operation {op_name!r}")
            _require(OPERATIONS[op_name][0] == defect, f"operation {op_name!r} does not produce {defect!r}")
            _require(isinstance(weight, (int, float)) and weight > 0, f"weight of {op_name} must be > 0")
            _require(OPERATIONS[op_name][1] in bands, f"missing bands.{OPERATIONS[op_name][1]}")

    benign = config.get("benign", {})
    stops = float(benign.get("exposure_stops_max", 0.0))
    for band_key in ("underexposure", "overexposure"):
        none_high = float(bands[band_key]["none"][1])
        _require(stops < none_high, f"benign.exposure_stops_max must be inside bands.{band_key}.none")
    quality = benign.get("jpeg_quality", [])
    _require(isinstance(quality, list) and len(quality) == 2, "benign.jpeg_quality must be [low, high)")
    none_q = bands["jpeg_quality"]["none"]
    _require(
        none_q[0] <= quality[0] and quality[1] <= none_q[1],
        "benign.jpeg_quality must be inside bands.jpeg_quality.none",
    )

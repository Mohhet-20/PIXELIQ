"""Load and validate the training configuration (ml/configs/training.toml)."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

from ml.data_engineering.fileio import sha256_json

DEFAULT_TRAINING_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.toml"
MODEL_FAMILIES: tuple[str, ...] = ("dummy", "logistic_regression", "random_forest", "hist_gradient_boosting")
CALIBRATION_METHODS: tuple[str, ...] = ("none", "sigmoid", "isotonic")


class TrainingConfigError(ValueError):
    """Raised when the training configuration is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrainingConfigError(message)


def validate_training_config(config: dict[str, Any]) -> None:
    training, cv, selection = config.get("training", {}), config.get("cv", {}), config.get("selection", {})
    _require(isinstance(training.get("seed"), int), "training.seed must be an integer")
    fingerprint = training.get("feature_schema_fingerprint")
    _require(isinstance(fingerprint, str) and len(fingerprint) == 64,
             "training.feature_schema_fingerprint must be a SHA-256 hex digest")
    _require(isinstance(cv.get("n_splits"), int) and cv["n_splits"] >= 2, "cv.n_splits must be an integer >= 2")
    _require(cv.get("group_key") in ("group_id", "source_id"), "cv.group_key must be group_id or source_id")
    _require(cv.get("stratify_on") == "overall_quality", "cv.stratify_on must be overall_quality")
    _require(isinstance(selection.get("tie_margin"), float) and selection["tie_margin"] >= 0.0,
             "selection.tie_margin must be a non-negative float")
    _require(sorted(selection.get("simplicity_order", [])) == sorted(MODEL_FAMILIES),
             f"selection.simplicity_order must list exactly {MODEL_FAMILIES}")
    _require(config.get("thresholds", {}).get("objective") == "f1", "thresholds.objective must be 'f1'")
    calibration = config.get("calibration", {})
    methods = calibration.get("methods", [])
    _require(bool(methods) and "none" in methods and set(methods) <= set(CALIBRATION_METHODS),
             f"calibration.methods must include 'none' and be a subset of {CALIBRATION_METHODS}")
    _require(isinstance(calibration.get("min_brier_improvement"), float), "calibration.min_brier_improvement")
    _require(isinstance(calibration.get("ece_bins"), int) and calibration["ece_bins"] >= 2, "calibration.ece_bins")
    severity = config.get("severity", {})
    _require(set(severity.get("approaches", [])) <= {"multiclass", "ordinal"} and bool(severity.get("approaches")),
             "severity.approaches must be a non-empty subset of multiclass, ordinal")
    _require(set(severity.get("families", [])) <= set(MODEL_FAMILIES) and "dummy" in severity.get("families", []),
             "severity.families must include dummy and only known families")
    pairs = {f"{f}/{a}" for f in severity.get("families", []) for a in severity.get("approaches", [])
             if not (f == "dummy" and a == "ordinal")}
    _require(pairs <= set(severity.get("simplicity_order", [])),
             "severity.simplicity_order must list every family/approach pair")
    _require(isinstance(config.get("explainability", {}).get("permutation_repeats"), int),
             "explainability.permutation_repeats must be an integer")
    candidates = config.get("candidates", {})
    unknown = set(candidates) - set(MODEL_FAMILIES)
    _require(not unknown, f"unknown candidate families: {unknown}")
    _require("dummy" in candidates, "a dummy baseline is required")
    for family, grid in candidates.items():
        _require(isinstance(grid, list) and bool(grid) and all(isinstance(g, dict) for g in grid),
                 f"candidates.{family} must be a non-empty array of tables")


def load_training_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with (path or DEFAULT_TRAINING_CONFIG).open("rb") as handle:
        config: dict[str, Any] = tomllib.load(handle)
    if overrides:
        config = _merge(config, overrides)
    validate_training_config(config)
    return config


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def training_config_sha256(config: dict[str, Any]) -> str:
    return sha256_json(config)

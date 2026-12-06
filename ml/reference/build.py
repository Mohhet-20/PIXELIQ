"""Build ``feature_reference.json`` for the frozen release.

Contents and how each part is derived:

* **Feature ranges.** For every feature, the 0.5th and 99.5th percentiles of the train split (all 4,628
  training images, degraded ones included, so a badly degraded but supported image stays inside the range).
* **Out-of-distribution rule.** An image is flagged when at least ``k`` of its 60 features fall outside their
  range. ``k`` is the smallest count whose flag rate on the validation split is at most ``TARGET_RATE``.
  Validation images come from the same generator as training, so this fixes the false-alarm rate on supported
  inputs; nothing about the rate of detecting genuinely unsupported inputs is claimed or measured.
* **Training conditions.** Facts about the training images (resolution, aspect ratio, colour, alpha, frames),
  from the Phase 2 extraction log. They let the service say when an upload is unlike every training image.
* **Evidence.** For each defect head, the features with the largest validation permutation importance
  (``ml/reports/model_selection.json``: a global property of the model, not of one image), and their
  train-split percentiles among images without and with that defect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.fileio import read_json, read_jsonl, sha256_file
from ml.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, FEATURE_SPECS, schema_fingerprint
from ml.training.bundle import METADATA_FILE, MODEL_FILE
from ml.training.data import SplitData
from ml.training.targets import DEFECTS

REFERENCE_FORMAT_VERSION = "1.0"
RANGE_QUANTILES = (0.005, 0.995)
TARGET_RATE = 0.01
EVIDENCE_MAX_FEATURES = 4
EVIDENCE_MIN_RELATIVE_IMPORTANCE = 0.10  # keep features with at least 10 % of the head's top importance
EVIDENCE_QUANTILES = (0.05, 0.50, 0.95)

F64 = NDArray[np.float64]


def _round(value: float) -> float:
    return float(f"{value:.6g}")


def feature_ranges(train: F64) -> dict[str, dict[str, float]]:
    low = np.quantile(train, RANGE_QUANTILES[0], axis=0)
    high = np.quantile(train, RANGE_QUANTILES[1], axis=0)
    return {name: {"low": _round(low[j]), "high": _round(high[j]), "min": _round(train[:, j].min()),
                   "max": _round(train[:, j].max()), "median": _round(float(np.median(train[:, j])))}
            for j, name in enumerate(FEATURE_NAMES)}


def outside_counts(features: F64, ranges: Mapping[str, Mapping[str, float]]) -> NDArray[np.int64]:
    """Per row, the number of features strictly outside their [low, high] range."""
    low = np.array([ranges[name]["low"] for name in FEATURE_NAMES])
    high = np.array([ranges[name]["high"] for name in FEATURE_NAMES])
    counts: NDArray[np.int64] = ((features < low) | (features > high)).sum(axis=1).astype(np.int64)
    return counts


def choose_k(validation_counts: NDArray[np.int64], target_rate: float = TARGET_RATE) -> dict[str, Any]:
    """Smallest k >= 1 such that the share of validation rows with count >= k is at most ``target_rate``."""
    n = len(validation_counts)
    rates = {k: float(np.mean(validation_counts >= k)) for k in range(1, len(FEATURE_NAMES) + 1)}
    k = next(k for k in sorted(rates) if rates[k] <= target_rate)
    distribution = {str(c): int(np.sum(validation_counts == c)) for c in range(int(validation_counts.max()) + 1)}
    return {"k": k, "target_rate": target_rate, "validation_samples": n, "validation_flag_rate": round(rates[k], 4),
            "validation_flag_rate_by_k": {str(key): round(value, 4) for key, value in rates.items() if key <= k + 3},
            "validation_outside_count_distribution": distribution}


def training_conditions(train_ids: Sequence[str], extraction_log: Path) -> dict[str, Any]:
    wanted = set(train_ids)
    metadata = [r["metadata"] for r in read_jsonl(extraction_log) if r.get("sample_id") in wanted and r.get("ok")]
    if len(metadata) != len(wanted):
        raise ValueError(f"extraction log has metadata for {len(metadata)} of {len(wanted)} train samples")
    long_sides = [max(m["width"], m["height"]) for m in metadata]
    short_sides = [min(m["width"], m["height"]) for m in metadata]
    aspects = [max(m["width"], m["height"]) / min(m["width"], m["height"]) for m in metadata]
    return {
        "samples": len(metadata),
        "long_side": {"min": min(long_sides), "max": max(long_sides)},
        "short_side": {"min": min(short_sides), "max": max(short_sides)},
        "aspect_ratio": {"min": round(min(aspects), 4), "max": round(max(aspects), 4)},
        "analysis_scale": {"min": min(m["analysis_scale"] for m in metadata),
                           "max": max(m["analysis_scale"] for m in metadata)},
        "grayscale_samples": sum(bool(m["grayscale_content"]) for m in metadata),
        "alpha_samples": sum(bool(m["has_alpha"]) for m in metadata),
        "multi_frame_samples": sum(int(m["n_frames"]) > 1 for m in metadata),
        "formats": sorted({m["format"] for m in metadata}),
    }


def _percentiles(values: F64) -> dict[str, float | int]:
    if len(values) == 0:
        return {"n": 0}
    q = np.quantile(values, EVIDENCE_QUANTILES)
    return {"n": len(values), "p05": _round(q[0]), "p50": _round(q[1]), "p95": _round(q[2])}


def evidence(train: SplitData, importances: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    specs = {spec.name: spec for spec in FEATURE_SPECS}
    result: dict[str, Any] = {}
    for j, defect in enumerate(DEFECTS):
        ranked = sorted(importances[defect], key=lambda item: -float(item["mean_ap_drop"]))
        top = float(ranked[0]["mean_ap_drop"])
        chosen = [item for item in ranked if float(item["mean_ap_drop"]) > 0
                  and float(item["mean_ap_drop"]) >= EVIDENCE_MIN_RELATIVE_IMPORTANCE * top][:EVIDENCE_MAX_FEATURES]
        present = train.defects[:, j] == 1
        features = []
        for item in chosen:
            name = str(item["name"])
            column = train.features[:, FEATURE_NAMES.index(name)]
            features.append({
                "name": name, "family": specs[name].family, "unit": specs[name].unit,
                "description": specs[name].description,
                "validation_permutation_importance": float(item["mean_ap_drop"]),
                "train_without_defect": _percentiles(column[~present]),
                "train_with_defect": _percentiles(column[present]),
            })
        result[defect] = {"features": features}
    return result


def build_reference(*, train: SplitData, validation: SplitData, release_dir: Path, selection_report: Path,
                    extraction_log: Path, samples_manifest: Path, features_csv: Path) -> dict[str, Any]:
    metadata = read_json(release_dir / METADATA_FILE)
    report = read_json(selection_report)
    if report.get("model_version") != metadata.get("model_version"):
        raise ValueError("model_selection.json belongs to a different model version than the release")
    if metadata["features"]["schema_fingerprint"] != schema_fingerprint():
        raise ValueError("the release was trained on a different feature schema than the running extractor")
    ranges = feature_ranges(train.features)
    rule = choose_k(outside_counts(validation.features, ranges))
    train_counts = outside_counts(train.features, ranges)
    rule["train_flag_rate"] = round(float(np.mean(train_counts >= rule["k"])), 4)
    return {
        "reference_format_version": REFERENCE_FORMAT_VERSION,
        "builder": "python -m ml.scripts.build_feature_reference",
        "model_version": metadata["model_version"],
        "model_sha256": sha256_file(release_dir / MODEL_FILE),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_fingerprint": schema_fingerprint(),
        "dataset": {"samples_manifest_sha256": sha256_file(samples_manifest),
                    "features_csv_sha256": sha256_file(features_csv),
                    "train_samples": len(train), "validation_samples": len(validation),
                    "splits_read": ["train", "validation"]},
        "feature_ranges": {"quantiles": list(RANGE_QUANTILES), "source": "train split", "features": ranges},
        "ood_rule": {"method": "count of features outside the train 0.5-99.5 percentile range; flagged when "
                               "the count is at least k", "k_selection": f"smallest k with validation flag rate "
                               f"<= {TARGET_RATE}", **rule},
        "training_conditions": training_conditions(train.sample_ids, extraction_log),
        "evidence": {"importance_source": "ml/reports/model_selection.json: validation permutation importance "
                                          "(mean drop in average precision); global, not per image",
                     "max_features": EVIDENCE_MAX_FEATURES,
                     "min_relative_importance": EVIDENCE_MIN_RELATIVE_IMPORTANCE,
                     "defects": evidence(train, report["explainability"]["feature_permutation"]["defects"])},
    }

"""Reliability of one analysis: is the input like the images the model was trained on?

Two independent checks, both derived from training data (``ml/artifacts/reference/feature_reference.json``):

1. **Feature ranges (out of distribution).** Each of the 60 features is compared with its train-split
   0.5-99.5 percentile range. The input is flagged ``out_of_distribution`` when at least ``k`` features are
   outside; ``k`` was chosen on the validation split so that at most 1 % of supported (validation) images are
   flagged. This is a count, not a probability. Its ability to catch genuinely unsupported images has not
   been measured, because no labelled unsupported images exist.
2. **Input conditions.** Facts about the upload that no (or almost no) training image shared: smaller than
   the 1024-px training resolution, an aspect ratio beyond the training range, grayscale content,
   transparency, several frames, and a JPEG quantised between the training's compression bands (quality
   46-87, read from the file's own tables; ``pixeliq.ml.jpeg``, ``ml/reports/jpeg_reliability.md``).
   Downscaling from a larger original is reported as information.

A low-quality image is *not* out of distribution: the training data is mostly degraded images, so heavy
blur or noise stays inside the ranges. Predictions are always returned; the status qualifies them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.fileio import read_json
from ml.features.schema import FEATURE_NAMES, schema_fingerprint
from pixeliq.core.errors import ModelLoadError
from pixeliq.ml.jpeg import (
    TRAINING_COMPRESSED_MAX_QUALITY,
    TRAINING_NONE_MIN_QUALITY,
    JpegQuantisation,
)
from pixeliq.ml.registry import ModelRelease

REFERENCE_FORMAT_VERSION = "1.0"

Status = Literal["supported", "limited", "out_of_distribution"]
JPEG_GAP_CONDITION = "jpeg_quality_between_training_bands"
Level = Literal["warning", "info"]


@dataclass(frozen=True)
class Condition:
    code: str
    level: Level
    message: str


@dataclass(frozen=True)
class OutsideFeature:
    name: str
    value: float
    low: float
    high: float
    direction: Literal["below", "above"]


@dataclass(frozen=True)
class ReliabilityAssessment:
    status: Status
    outside_features: tuple[OutsideFeature, ...]
    k: int
    validation_flag_rate: float
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class FeatureReference:
    """The parsed reference, verified against the loaded release."""

    raw: dict[str, Any]
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    k: int
    validation_flag_rate: float
    conditions: dict[str, Any]

    @property
    def evidence(self) -> dict[str, Any]:
        defects: dict[str, Any] = self.raw["evidence"]["defects"]
        return defects

    def range_of(self, name: str) -> dict[str, float]:
        ranges: dict[str, float] = self.raw["feature_ranges"]["features"][name]
        return ranges

    def assess(self, vector: NDArray[np.float64], metadata: dict[str, Any]) -> ReliabilityAssessment:
        below, above = vector < self.low, vector > self.high
        outside = tuple(
            OutsideFeature(name=name, value=float(vector[j]), low=float(self.low[j]), high=float(self.high[j]),
                           direction="below" if below[j] else "above")
            for j, name in enumerate(FEATURE_NAMES) if below[j] or above[j])
        conditions = tuple(self._conditions(metadata))
        if len(outside) >= self.k:
            status: Status = "out_of_distribution"
        elif any(condition.level == "warning" for condition in conditions):
            status = "limited"
        else:
            status = "supported"
        return ReliabilityAssessment(status=status, outside_features=outside, k=self.k,
                                     validation_flag_rate=self.validation_flag_rate, conditions=conditions)

    def _conditions(self, metadata: dict[str, Any]) -> list[Condition]:
        training = self.conditions
        found: list[Condition] = []
        width, height = int(metadata["width"]), int(metadata["height"])
        long_side, short_side = max(width, height), min(width, height)
        train_long = int(training["long_side"]["min"])
        if long_side < train_long:
            found.append(Condition("below_training_resolution", "warning",
                                   f"The image is {long_side} px on its long side; every training image was "
                                   f"{train_long} px. It was measured at its own, smaller scale, so sharpness, "
                                   "noise and texture statistics are not directly comparable with training."))
        elif float(metadata["analysis_scale"]) < 1.0:
            found.append(Condition("downscaled_for_analysis", "info",
                                   f"The image was downscaled from {long_side} px to {train_long} px before "
                                   "measurement (the training resolution). Fine noise and slight blur in the "
                                   "full-resolution file are attenuated by downscaling and may be under-reported."))
        aspect = long_side / short_side
        if aspect > float(training["aspect_ratio"]["max"]):
            found.append(Condition("aspect_ratio_outside_training", "warning",
                                   f"Aspect ratio {aspect:.2f} exceeds the training maximum of "
                                   f"{float(training['aspect_ratio']['max']):.2f}."))
        if metadata.get("grayscale_content"):
            found.append(Condition("grayscale_image", "warning",
                                   f"The image has no colour; {training['grayscale_samples']} of "
                                   f"{training['samples']} training images were grayscale. Colour-based "
                                   "measurements (for example chroma noise and colour cast) are uninformative."))
        if metadata.get("has_alpha") and float(metadata.get("alpha_transparent_fraction", 0.0)) > 0.0:
            found.append(Condition("transparency", "warning",
                                   "The image has transparent pixels; they were composited over white before "
                                   "measurement. No training image had transparency."))
        if int(metadata.get("n_frames", 1)) > 1:
            found.append(Condition("multiple_frames", "warning",
                                   f"The file has {metadata['n_frames']} frames; only the first was analysed."))
        jpeg = metadata.get("jpeg_quantisation")
        if isinstance(jpeg, JpegQuantisation) and jpeg.between_training_bands:
            found.append(Condition(
                JPEG_GAP_CONDITION, "warning",
                f"This JPEG was compressed at about quality {jpeg.estimated_quality} (estimated from the quantisation "
                f"tables stored in the file). Training images were compressed at quality "
                f"{TRAINING_NONE_MIN_QUALITY} or above (labelled no compression) or {TRAINING_COMPRESSED_MAX_QUALITY} "
                f"or below (labelled compressed); qualities {TRAINING_COMPRESSED_MAX_QUALITY + 1}-"
                f"{TRAINING_NONE_MIN_QUALITY - 1}, common in messaging apps and on the web, never occurred. The "
                "compression result, and the overall quality class that depends on it, are extrapolated for this "
                "file and can change a lot between similar files. This does not mean the image is defective."))
        if metadata.get("format") == "WEBP":
            found.append(Condition("webp_compression", "info",
                                   "Compression in the training data was JPEG only. WebP compression artifacts "
                                   "have a different structure and were never seen in training."))
        return found


def load_reference(path: Path, release: ModelRelease) -> FeatureReference:
    """Load the reference and refuse it unless it was built for exactly this release and feature schema."""
    if not path.is_file():
        raise ModelLoadError(f"feature reference {path} does not exist; build it with "
                             "python -m ml.scripts.build_feature_reference")
    raw: dict[str, Any] = read_json(path)
    if raw.get("reference_format_version") != REFERENCE_FORMAT_VERSION:
        raise ModelLoadError(f"feature reference format {raw.get('reference_format_version')!r} is not supported")
    if raw.get("feature_fingerprint") != schema_fingerprint() or raw.get("feature_fingerprint") != \
            release.feature_fingerprint:
        raise ModelLoadError("feature reference was built for a different feature schema")
    if raw.get("model_sha256") != release.model_sha256 or raw.get("model_version") != release.model_version:
        raise ModelLoadError("feature reference was built for a different model release")
    features = raw.get("feature_ranges", {}).get("features", {})
    if set(features) != set(FEATURE_NAMES):
        raise ModelLoadError("feature reference does not cover the feature schema")
    try:
        low = np.array([float(features[name]["low"]) for name in FEATURE_NAMES])
        high = np.array([float(features[name]["high"]) for name in FEATURE_NAMES])
        k = int(raw["ood_rule"]["k"])
        rate = float(raw["ood_rule"]["validation_flag_rate"])
        conditions = dict(raw["training_conditions"])
        evidence = raw["evidence"]["defects"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelLoadError(f"feature reference is malformed: {exc}") from exc
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high)) and np.all(low <= high)):
        raise ModelLoadError("feature reference ranges are invalid")
    if not 1 <= k <= len(FEATURE_NAMES):
        raise ModelLoadError("feature reference k is out of range")
    if set(evidence) != set(release.bundle.defects):
        raise ModelLoadError("feature reference evidence does not cover the six defects")
    return FeatureReference(raw=raw, low=low, high=high, k=k, validation_flag_rate=rate, conditions=conditions)

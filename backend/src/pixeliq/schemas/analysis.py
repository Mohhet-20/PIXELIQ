"""The analysis result: the response of ``POST /api/v1/analyze`` and ``GET /api/v1/analyses/{id}``.

Every value says where it comes from (``source``):

* ``measurement``: a Phase 2 feature computed from the pixels; deterministic, no confidence.
* ``ml_model``: an output of the frozen model. Presence and quality probabilities are calibrated (on
  synthetic validation data); severity probabilities are **not** calibrated and are labelled so.
* ``reference``: a comparison with training-data statistics (ranges, percentiles); no confidence.

Presence and severity come from independent models. Both are returned unchanged; ``agreement`` states
whether they agree. Nothing is reconciled.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DefectType = Literal["blur", "underexposure", "overexposure", "noise", "compression", "corruption"]
SeverityLabel = Literal["none", "mild", "moderate", "severe"]
QualityClass = Literal["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
AgreementStatus = Literal["consistent_present", "consistent_absent", "presence_without_severity",
                          "severity_without_presence"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ImageInfo(Schema):
    filename: str | None = Field(description="Sanitised display name supplied by the client; never used as a path")
    format: str = Field(description="Format identified from the file signature (not the extension)")
    file_size_bytes: int
    sha256: str
    width: int = Field(description="Width after EXIF orientation")
    height: int
    stored_width: int
    stored_height: int
    exif_orientation: int
    analysis_width: int = Field(description="Width of the image the features were computed on (long side <= 1024)")
    analysis_height: int
    analysis_scale: float
    has_alpha: bool
    alpha_transparent_fraction: float
    grayscale_content: bool
    n_frames: int


QUALITY_SCORE_DEFINITION = (
    "100 x P(ACCEPTABLE) + 50 x P(DEGRADED) from the calibrated quality classifier: the expected quality class on "
    "a 0-100 scale (ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0). The weight 50 is a chosen equal spacing of the "
    "ordered classes, not a measured value. A model output calibrated on synthetic validation data; not a human "
    "perceptual quality rating.")
# Definition used until 2026-12-06 (decision #30). Results stored with it are re-scored on read (decision #37).
LEGACY_SCORE_DEFINITION = (
    "100 x the calibrated probability of the ACCEPTABLE quality class. A model output on a 0-100 scale, "
    "calibrated on synthetic validation data; not a human perceptual quality rating.")


def quality_score(probabilities: dict[str, float]) -> float:
    """The overall 0-100 score: the expected quality class with ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0."""
    return 100.0 * float(probabilities["ACCEPTABLE"]) + 50.0 * float(probabilities["DEGRADED"])


class QualityResult(Schema):
    source: Literal["ml_model"] = "ml_model"
    predicted_class: QualityClass
    probabilities: dict[QualityClass, float]
    calibrated: Literal[True] = True
    calibration_method: str
    score: float = Field(ge=0.0, le=100.0, description="Overall quality score: 100 x probabilities.ACCEPTABLE + "
                                                       "50 x probabilities.DEGRADED. Derived from the quality "
                                                       "classifier; see score_definition")
    score_definition: Literal[
        "100 x P(ACCEPTABLE) + 50 x P(DEGRADED) from the calibrated quality classifier: the expected quality class on "
        "a 0-100 scale (ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0). The weight 50 is a chosen equal spacing of the "
        "ordered classes, not a measured value. A model output calibrated on synthetic validation data; not a human "
        "perceptual quality rating."
    ] = QUALITY_SCORE_DEFINITION  # type: ignore[assignment]

    @model_validator(mode="before")
    @classmethod
    def _derive_score(cls, data: Any) -> Any:
        """The score is always derived from the probabilities. It is filled in when absent (results stored before
        the score existed), re-scored when it carries the legacy definition and equals 100 x P(ACCEPTABLE)
        (results stored before decision #37), and refused when a supplied value matches neither."""
        if not isinstance(data, dict) or not isinstance(data.get("probabilities"), dict):
            return data
        probabilities = data["probabilities"]
        if not all(isinstance(probabilities.get(k), int | float) for k in ("ACCEPTABLE", "DEGRADED")):
            return data
        expected = quality_score(probabilities)
        if "score" not in data:
            return {**data, "score": expected, "score_definition": QUALITY_SCORE_DEFINITION}
        if (data.get("score_definition") == LEGACY_SCORE_DEFINITION
                and math.isclose(float(data["score"]), 100.0 * float(probabilities["ACCEPTABLE"]),
                                 rel_tol=0.0, abs_tol=1e-9)):
            return {**data, "score": expected, "score_definition": QUALITY_SCORE_DEFINITION}
        if not math.isclose(float(data["score"]), expected, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("score must equal 100 x probabilities.ACCEPTABLE + 50 x probabilities.DEGRADED")
        return data


class PresenceResult(Schema):
    source: Literal["ml_model"] = "ml_model"
    probability: float = Field(description="Calibrated probability that the defect is present")
    threshold: float = Field(description="Frozen decision threshold for this defect")
    detected: bool = Field(description="probability >= threshold")
    calibrated: Literal[True] = True
    calibration_method: str


class SeverityResult(Schema):
    source: Literal["ml_model"] = "ml_model"
    level: int = Field(ge=0, le=3)
    label: SeverityLabel
    probabilities: dict[SeverityLabel, float] = Field(
        description="Model scores over the four levels; they sum to 1 but are NOT calibrated probabilities")
    calibrated: Literal[False] = False


class Agreement(Schema):
    status: AgreementStatus
    consistent: bool
    message: str


class ReferenceRange(Schema):
    n: int
    p05: float | None = None
    p50: float | None = None
    p95: float | None = None


class EvidenceItem(Schema):
    source: Literal["measurement"] = "measurement"
    feature: str
    family: str
    unit: str
    description: str
    value: float
    global_importance: float = Field(
        description="Mean drop in validation average precision when this feature is permuted: how much the "
                    "model relies on it for this defect overall. Not specific to this image.")
    train_without_defect: ReferenceRange
    train_with_defect: ReferenceRange


class SensitivityChange(Schema):
    features: list[str] = Field(description="Evidence features replaced by their reference value")
    values: list[float] = Field(description="This image's values of those features")
    reference_values: list[float] = Field(description="Median in training images without the defect")
    probability: float = Field(description="Calibrated presence probability with the replaced values")
    change: float = Field(description="probability minus the actual presence probability")
    detected: bool = Field(description="Whether the replaced vector would reach the frozen threshold")


class PresenceSensitivity(Schema):
    """How this image's presence probability responds to its evidence measurements. Not a causal explanation."""

    source: Literal["ml_model"] = "ml_model"
    method: str
    note: str
    single: list[SensitivityChange] = Field(description="One evidence feature replaced at a time")
    combined: SensitivityChange | None = Field(description="All evidence features replaced together "
                                                           "(absent when the defect has one evidence feature)")


class DefectResult(Schema):
    type: DefectType
    presence: PresenceResult
    severity: SeverityResult
    agreement: Agreement
    evidence: list[EvidenceItem]
    sensitivity: PresenceSensitivity | None = Field(
        default=None, description="Controlled perturbation of the evidence features; absent in older results")
    limitations: list[str]


class FeatureValue(Schema):
    source: Literal["measurement"] = "measurement"
    name: str
    family: str
    unit: str
    value: float
    training_low: float = Field(description="0.5th percentile on the train split")
    training_high: float = Field(description="99.5th percentile on the train split")
    outside_training_range: bool


class OutsideFeature(Schema):
    name: str
    value: float
    low: float
    high: float
    direction: Literal["below", "above"]


class ReliabilityCondition(Schema):
    code: str
    level: Literal["warning", "info"]
    message: str


class Reliability(Schema):
    source: Literal["reference"] = "reference"
    status: Literal["supported", "limited", "out_of_distribution"]
    features_outside_training_range: list[OutsideFeature]
    out_of_distribution_threshold: int = Field(description="Flagged when at least this many features are outside")
    validation_flag_rate: float = Field(description="Share of validation images flagged by the same rule")
    conditions: list[ReliabilityCondition]
    notes: list[str]


class ModelInfo(Schema):
    version: str
    model_sha256: str
    feature_schema_version: str
    feature_fingerprint: str
    presence_model: str
    severity_model: str
    quality_model: str


RegionalMapName = Literal["sharpness", "brightness", "highlight_clip", "shadow_clip", "noise"]
RegionalRuleName = Literal["low_detail", "dark_region", "bright_region", "clipped_highlights", "crushed_shadows",
                           "noisy_region"]


class RegionalMap(Schema):
    name: RegionalMapName
    unit: str
    description: str
    feature_link: str = Field(description="How the map relates to the 60 model features")
    values: list[float] = Field(description="One value per tile, row-major (grid x grid)")
    clean_train_tiles: dict[str, float] = Field(
        description="Percentiles of this measurement over all tiles of clean training images")


class RegionalRule(Schema):
    name: RegionalRuleName
    map: RegionalMapName
    direction: Literal["low", "high"]
    label: str
    related_defects: list[DefectType]
    threshold: float = Field(description="1st (low) or 99th (high) percentile of the clean training images' "
                                         "tile minimum (low) or maximum (high)")
    train_clean_flag_rate: float
    clean_validation_flag_rate: float


class RegionalFlag(Schema):
    rule: RegionalRuleName
    map: RegionalMapName
    tile: int
    row: int
    col: int
    value: float
    threshold: float


class RegionalAnalysis(Schema):
    """Per-tile measurements and thresholds from clean training images. Not model outputs, not detections."""

    source: Literal["measurement"] = "measurement"
    grid: int
    analysis_width: int
    analysis_height: int
    tiles: list[list[int]] = Field(description="Tile bounds [x0, y0, x1, y1] in analysis pixels, row-major")
    maps: list[RegionalMap]
    rules: list[RegionalRule]
    flags: list[RegionalFlag] = Field(description="Tiles beyond a rule's clean-training threshold")
    train_clean_any_flag_rate: float = Field(description="Share of clean training images with at least one flag")
    clean_validation_any_flag_rate: float = Field(
        description="Share of clean validation images with at least one flag")
    notes: list[str]


class AnalysisSummary(Schema):
    detected_defects: list[DefectType]
    disagreements: list[DefectType]


class AnalysisResult(Schema):
    id: str
    created_at: dt.datetime
    status: Literal["completed"] = "completed"
    image: ImageInfo
    quality: QualityResult
    defects: list[DefectResult]
    summary: AnalysisSummary
    features: list[FeatureValue]
    reliability: Reliability
    regions: RegionalAnalysis | None = Field(
        default=None, description="Regional measurement maps; absent in results stored before they existed")
    model: ModelInfo
    processing_time_ms: float
    timings_ms: dict[str, float]

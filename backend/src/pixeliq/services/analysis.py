"""One analysis: uploaded bytes -> Phase 2 extraction -> frozen bundle ``predict()`` -> reliability -> result.

Nothing here re-implements feature extraction or the model: decoding, validation and the 60 features come
from ``ml.features.extract_features_from_bytes``; every prediction comes from
``QualityModelBundle.predict`` unchanged.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.features import FEATURE_NAMES, FEATURE_SPECS
from ml.features.extractor import ExtractionResult, _extract_prepared
from ml.features.preprocessing import PreparedImage, PreprocessingConfig, prepare_bytes
from ml.training.bundle import BundlePrediction
from pixeliq.core.errors import AppError, ImageRejectedError
from pixeliq.ml.jpeg import read_quantisation
from pixeliq.ml.regional import RegionalReference
from pixeliq.ml.registry import SEVERITY_LEVEL_NAMES, ModelRelease
from pixeliq.ml.reliability import JPEG_GAP_CONDITION, FeatureReference, ReliabilityAssessment
from pixeliq.ml.threads import inference_thread_limit
from pixeliq.schemas.analysis import (
    Agreement,
    AnalysisResult,
    AnalysisSummary,
    DefectResult,
    EvidenceItem,
    FeatureValue,
    ImageInfo,
    ModelInfo,
    OutsideFeature,
    PresenceResult,
    PresenceSensitivity,
    QualityResult,
    ReferenceRange,
    RegionalAnalysis,
    Reliability,
    ReliabilityCondition,
    SensitivityChange,
    SeverityResult,
    quality_score,
)
from pixeliq.services.limitations import DEFECT_LIMITATIONS, GENERAL_NOTES, JPEG_GAP_COMPRESSION_NOTE
from pixeliq.services.sensitivity import (
    SENSITIVITY_METHOD,
    SENSITIVITY_NOTE,
    DefectSensitivity,
    Perturbation,
    presence_sensitivity,
)

logger = logging.getLogger(__name__)

# Extractor error code -> (API code, HTTP status, safe message). Decoder exception text is never returned.
_REJECTIONS: dict[str, tuple[str, int, str]] = {
    "empty_input": ("EMPTY_FILE", 400, "The uploaded file is empty."),
    "file_too_large": ("FILE_TOO_LARGE", 413, "The upload exceeds the maximum allowed size."),
    "unknown_format": ("UNSUPPORTED_MEDIA_TYPE", 415,
                       "The file is not a supported image. The format is identified from the file contents, "
                       "not its name."),
    "format_not_allowed": ("UNSUPPORTED_MEDIA_TYPE", 415, "This image format is not accepted."),
    "decode_failed": ("IMAGE_DECODE_FAILED", 422,
                      "The image could not be decoded. The file may be truncated or malformed."),
    "image_too_small": ("IMAGE_TOO_SMALL", 422, "The image is smaller than the minimum supported size."),
    "image_too_large": ("IMAGE_TOO_LARGE_PIXELS", 422,
                        "The image has more pixels than the service accepts."),
    "unsupported_dimensions": ("UNSUPPORTED_DIMENSIONS", 422, "The image's aspect ratio is not supported."),
    "feature_computation_failed": ("IMAGE_NOT_MEASURABLE", 422, "The image could not be measured."),
    "non_finite_feature": ("IMAGE_NOT_MEASURABLE", 422, "The image could not be measured."),
}

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_filename(name: str | None, max_length: int = 200) -> str | None:
    """A display name only: no directories, no control characters, bounded length."""
    if not name:
        return None
    base = re.split(r"[\\/]", name)[-1]
    cleaned = _CONTROL.sub("", base).strip()
    return cleaned[:max_length] or None


def _limits(config: PreprocessingConfig, code: str) -> dict[str, Any]:
    table: dict[str, dict[str, Any]] = {
        "file_too_large": {"max_upload_bytes": config.max_file_bytes},
        "unknown_format": {"allowed_formats": list(config.allowed_formats)},
        "format_not_allowed": {"allowed_formats": list(config.allowed_formats)},
        "image_too_small": {"min_side": config.min_side},
        "image_too_large": {"max_pixels": config.max_pixels},
        "unsupported_dimensions": {"max_aspect_ratio": config.max_aspect_ratio},
    }
    return table.get(code, {})


def _limitations(defect: str, assessment: ReliabilityAssessment) -> list[str]:
    """The defect's standing limitations, plus a note for this image when its JPEG quality was never trained on."""
    notes = list(DEFECT_LIMITATIONS[defect])
    if defect == "compression" and any(c.code == JPEG_GAP_CONDITION for c in assessment.conditions):
        notes.insert(0, JPEG_GAP_COMPRESSION_NOTE)
    return notes


def _agreement(detected: bool, level: int) -> Agreement:
    if detected and level >= 1:
        return Agreement(status="consistent_present", consistent=True,
                         message="The presence model and the severity model both indicate this defect.")
    if not detected and level == 0:
        return Agreement(status="consistent_absent", consistent=True,
                         message="Neither the presence model nor the severity model indicates this defect.")
    if detected:
        return Agreement(status="presence_without_severity", consistent=False,
                         message="The presence model detects this defect, but the separate severity model "
                                 "predicts level 0 (none). The two models disagree; both outputs are shown.")
    return Agreement(status="severity_without_presence", consistent=False,
                     message="The severity model predicts a level above none, but the presence probability is "
                             "below its threshold. The two models disagree; both outputs are shown.")


def _extract(data: bytes, config: PreprocessingConfig) -> tuple[ExtractionResult, PreparedImage | None]:
    """``extract_features_from_bytes``, keeping the decoded image for the regional maps (one decode)."""
    captured: list[PreparedImage] = []

    def prepare() -> PreparedImage:
        captured.append(prepare_bytes(data, config))
        return captured[0]

    result = _extract_prepared(prepare, config, {}, time.perf_counter())
    return result, (captured[0] if captured else None)


@dataclass(frozen=True)
class Analyzer:
    release: ModelRelease
    reference: FeatureReference
    preprocessing: PreprocessingConfig
    regional: RegionalReference | None = None
    inference_threads: int = 1  # OpenMP threads per model call; 0 = library default (pixeliq.ml.threads)

    def _model_info(self) -> ModelInfo:
        metadata = self.release.metadata
        severity = metadata["severity_model"]
        return ModelInfo(
            version=self.release.model_version,
            model_sha256=self.release.model_sha256,
            feature_schema_version=self.release.feature_schema_version,
            feature_fingerprint=self.release.feature_fingerprint,
            presence_model=f"{metadata['defect_model']['family']} (calibration: "
                           f"{metadata['defect_model']['calibration']})",
            severity_model=f"{severity['family']} {severity['approach']} (uncalibrated)",
            quality_model=f"{metadata['quality_model']['family']} (calibration: "
                          f"{metadata['quality_model']['calibration']})",
        )

    def analyze(self, data: bytes, filename: str | None) -> AnalysisResult:
        started = time.perf_counter()
        extraction, prepared = _extract(data, self.preprocessing)
        if not extraction.ok or extraction.features is None or extraction.metadata is None:
            assert extraction.error is not None
            code, status, message = _REJECTIONS.get(extraction.error.code,
                                                    ("IMAGE_NOT_MEASURABLE", 422, "The image could not be analysed."))
            logger.info("upload rejected: %s (%s)", extraction.error.code, code)
            raise ImageRejectedError(message, code=code, status_code=status,
                                     details=_limits(self.preprocessing, extraction.error.code))
        vector = extraction.vector()
        inference_started = time.perf_counter()
        try:
            with inference_thread_limit(self.inference_threads):
                prediction = self.release.bundle.predict(vector[None, :])
        except Exception as exc:
            logger.exception("model inference failed")
            raise AppError("The model could not analyse this image.", code="INFERENCE_FAILED") from exc
        _require_finite(prediction)
        inference_ms = round((time.perf_counter() - inference_started) * 1000.0, 3)
        jpeg = read_quantisation(data) if extraction.metadata.get("format") == "JPEG" else None
        assessment = self.reference.assess(vector, {**extraction.metadata, "jpeg_quantisation": jpeg})
        timings = {**extraction.timings_ms, "inference": inference_ms}
        sensitivity = self._sensitivity(vector, timings)
        regions = self._regions(prepared, timings)
        result = self._result(data, filename, extraction.features, extraction.metadata, prediction, assessment,
                              regions, sensitivity, timings=timings, started=started)
        return result

    def _sensitivity(self, vector: np.ndarray[Any, np.dtype[np.float64]],
                     timings: dict[str, float]) -> dict[str, DefectSensitivity] | None:
        """Supplementary, like the regional maps: on failure the analysis is returned without it."""
        started = time.perf_counter()
        try:
            with inference_thread_limit(self.inference_threads):
                result = presence_sensitivity(self.release.bundle, vector, self.reference.evidence)
        except (ValueError, ArithmeticError, MemoryError, KeyError) as exc:
            logger.warning("sensitivity unavailable: %s: %s", type(exc).__name__, exc)
            return None
        timings["sensitivity"] = round((time.perf_counter() - started) * 1000.0, 3)
        return result

    def _regions(self, prepared: PreparedImage | None, timings: dict[str, float]) -> RegionalAnalysis | None:
        """Regional maps are supplementary: if they cannot be computed the analysis is returned without them."""
        if self.regional is None or prepared is None:
            return None
        regional_started = time.perf_counter()
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
                regions = self.regional.analyse(prepared)
        except (ValueError, ArithmeticError, MemoryError) as exc:
            logger.warning("regional maps unavailable: %s: %s", type(exc).__name__, exc)
            return None
        timings["regional"] = round((time.perf_counter() - regional_started) * 1000.0, 3)
        return regions

    def _result(self, data: bytes, filename: str | None, features: dict[str, float], metadata: dict[str, Any],
                prediction: BundlePrediction, assessment: ReliabilityAssessment,
                regions: RegionalAnalysis | None, sensitivity: dict[str, DefectSensitivity] | None, *,
                timings: dict[str, float],
                started: float) -> AnalysisResult:
        metadata_model = self.release.metadata
        defects: list[DefectResult] = []
        for j, defect in enumerate(prediction.defect_names):
            detected = bool(prediction.defect_decisions[0, j])
            level = int(prediction.severity[0, j])
            evidence = [
                EvidenceItem(feature=item["name"], family=item["family"], unit=item["unit"],
                             description=item["description"], value=features[item["name"]],
                             global_importance=item["validation_permutation_importance"],
                             train_without_defect=ReferenceRange(**item["train_without_defect"]),
                             train_with_defect=ReferenceRange(**item["train_with_defect"]))
                for item in self.reference.evidence[defect]["features"]]
            defects.append(DefectResult(
                type=defect,
                presence=PresenceResult(probability=float(prediction.defect_probabilities[0, j]),
                                        threshold=float(self.release.bundle.thresholds[j]), detected=detected,
                                        calibration_method=str(metadata_model["defect_model"]["calibration"])),
                severity=SeverityResult(level=level, label=SEVERITY_LEVEL_NAMES[level],
                                        probabilities={name: float(p) for name, p in
                                                       zip(SEVERITY_LEVEL_NAMES,
                                                           prediction.severity_probabilities[0, j], strict=True)}),
                agreement=_agreement(detected, level),
                evidence=evidence,
                sensitivity=_sensitivity_result(sensitivity[defect], float(self.release.bundle.thresholds[j]))
                if sensitivity else None,
                limitations=_limitations(defect, assessment),
            ))
        specs = {spec.name: spec for spec in FEATURE_SPECS}
        outside = {item.name for item in assessment.outside_features}
        feature_values = [
            FeatureValue(name=name, family=specs[name].family, unit=specs[name].unit, value=features[name],
                         training_low=self.reference.range_of(name)["low"],
                         training_high=self.reference.range_of(name)["high"], outside_training_range=name in outside)
            for name in FEATURE_NAMES]
        quality_probabilities = {name: float(p) for name, p in
                                 zip(prediction.quality_classes, prediction.quality_probabilities[0], strict=True)}
        image = ImageInfo(
            filename=sanitize_filename(filename), format=str(metadata["format"]),
            file_size_bytes=int(metadata["file_size_bytes"]), sha256=hashlib.sha256(data).hexdigest(),
            width=int(metadata["width"]), height=int(metadata["height"]),
            stored_width=int(metadata["stored_width"]), stored_height=int(metadata["stored_height"]),
            exif_orientation=int(metadata["exif_orientation"]),
            analysis_width=int(metadata["analysis_width"]), analysis_height=int(metadata["analysis_height"]),
            analysis_scale=float(metadata["analysis_scale"]), has_alpha=bool(metadata["has_alpha"]),
            alpha_transparent_fraction=float(metadata["alpha_transparent_fraction"]),
            grayscale_content=bool(metadata["grayscale_content"]), n_frames=int(metadata["n_frames"]))
        reliability = Reliability(
            status=assessment.status,
            features_outside_training_range=[OutsideFeature(name=f.name, value=f.value, low=f.low, high=f.high,
                                                            direction=f.direction)
                                             for f in assessment.outside_features],
            out_of_distribution_threshold=assessment.k, validation_flag_rate=assessment.validation_flag_rate,
            conditions=[ReliabilityCondition(code=c.code, level=c.level, message=c.message)
                        for c in assessment.conditions],
            notes=list(GENERAL_NOTES))
        summary = AnalysisSummary(detected_defects=[d.type for d in defects if d.presence.detected],
                                  disagreements=[d.type for d in defects if not d.agreement.consistent])
        return AnalysisResult(
            id=str(uuid.uuid4()),
            created_at=dt.datetime.now(dt.UTC),
            image=image,
            quality=QualityResult(predicted_class=prediction.quality_class[0],
                                  probabilities=quality_probabilities,
                                  calibration_method=str(metadata_model["quality_model"]["calibration"]),
                                  score=quality_score(quality_probabilities)),
            defects=defects,
            summary=summary,
            features=feature_values,
            reliability=reliability,
            regions=regions,
            model=self._model_info(),
            processing_time_ms=round((time.perf_counter() - started) * 1000.0, 3),
            timings_ms=timings,
        )



def _change(perturbation: Perturbation, baseline: float, threshold: float) -> SensitivityChange:
    return SensitivityChange(features=list(perturbation.features), values=list(perturbation.values),
                             reference_values=list(perturbation.reference_values),
                             probability=perturbation.probability, change=perturbation.probability - baseline,
                             detected=perturbation.probability >= threshold)


def _sensitivity_result(item: DefectSensitivity, threshold: float) -> PresenceSensitivity:
    base = item.baseline_probability
    return PresenceSensitivity(method=SENSITIVITY_METHOD, note=SENSITIVITY_NOTE,
                               single=[_change(p, base, threshold) for p in item.single],
                               combined=_change(item.combined, base, threshold) if item.combined else None)


def _require_finite(prediction: BundlePrediction) -> None:
    arrays = (prediction.defect_probabilities, prediction.severity_probabilities, prediction.quality_probabilities)
    if not all(bool(np.all(np.isfinite(array))) for array in arrays):
        logger.error("model produced a non-finite output")
        raise AppError("The model produced an invalid output for this image.", code="INFERENCE_FAILED")

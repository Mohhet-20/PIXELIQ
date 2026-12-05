"""Feature extraction entry points: bytes, files and arrays -> :class:`ExtractionResult`.

An extraction either succeeds with a complete, finite feature vector in schema order, or fails with a
stable error code and no feature vector. Nothing is imputed: an image that cannot be decoded or measured
produces no features, so a downstream model can never be fed fabricated values.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ml.features.context import AnalysisContext
from ml.features.preprocessing import (
    PreparedImage,
    PreprocessingConfig,
    PreprocessingError,
    prepare_array,
    prepare_bytes,
)
from ml.features.schema import (
    FAMILY_MODULES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    SchemaError,
    schema_fingerprint,
    validate_features,
)

logger = logging.getLogger(__name__)

# Stable, machine-readable failure codes. Input problems come from preprocessing; the last two indicate
# that a decodable image could not be measured (expected never to occur; reported, never imputed).
ERROR_CODES: tuple[str, ...] = (
    "unreadable_file",
    "empty_input",
    "file_too_large",
    "unknown_format",
    "format_not_allowed",
    "decode_failed",
    "invalid_array",
    "image_too_small",
    "image_too_large",
    "unsupported_dimensions",
    "feature_computation_failed",
    "non_finite_feature",
)


@dataclass(frozen=True)
class ExtractionError:
    code: str
    message: str


@dataclass(frozen=True)
class ExtractionResult:
    """Outcome of one extraction. ``features`` and ``metadata`` are None exactly when ``ok`` is False."""

    ok: bool
    features: dict[str, float] | None = None
    metadata: dict[str, Any] | None = None
    error: ExtractionError | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def vector(self) -> NDArray[np.float64]:
        """Features as a float64 array in schema order. Raises ValueError for a failed extraction."""
        if self.features is None:
            raise ValueError(f"no features: extraction failed ({self.error})")
        return np.array([self.features[name] for name in FEATURE_NAMES], dtype=np.float64)


def _failure(code: str, message: str, timings: dict[str, float]) -> ExtractionResult:
    if code not in ERROR_CODES:
        raise ValueError(f"unknown error code {code!r}")
    return ExtractionResult(ok=False, error=ExtractionError(code, message), timings_ms=timings)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def compute_features(prepared: PreparedImage, timings: dict[str, float]) -> dict[str, float]:
    """Run every feature family in schema order. Floating-point errors raise instead of producing NaN."""
    context = AnalysisContext(prepared.analysis_rgb, native_rgb=prepared.rgb)
    features: dict[str, float] = {}
    with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
        for module in FAMILY_MODULES:
            start = time.perf_counter()
            compute: Callable[[AnalysisContext], dict[str, float]] = module.compute
            for name, value in compute(context).items():
                features[name] = float(value) + 0.0  # + 0.0 normalises -0.0 to 0.0
            timings[module.FAMILY] = _elapsed_ms(start)
    return features


def _extract_prepared(prepare: Callable[[], PreparedImage], config: PreprocessingConfig,
                      timings: dict[str, float], started: float) -> ExtractionResult:
    start = time.perf_counter()
    try:
        prepared = prepare()
    except PreprocessingError as exc:
        timings["total"] = _elapsed_ms(started)
        logger.info("input rejected: %s: %s", exc.code, exc)
        return _failure(exc.code, str(exc), timings)
    timings["preprocess"] = _elapsed_ms(start)
    try:
        features = compute_features(prepared, timings)
    except (ValueError, ArithmeticError, MemoryError, cv2.error) as exc:
        timings["total"] = _elapsed_ms(started)
        logger.warning("feature computation failed: %s: %s", type(exc).__name__, exc)
        return _failure("feature_computation_failed", f"{type(exc).__name__}: {exc}", timings)
    try:
        validate_features(features)
    except SchemaError as exc:
        timings["total"] = _elapsed_ms(started)
        logger.warning("invalid feature vector: %s", exc)
        return _failure("non_finite_feature", str(exc), timings)
    metadata = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "schema_fingerprint": schema_fingerprint(config.analysis_long_side),
        "analysis_long_side": config.analysis_long_side,
        **prepared.metadata,
    }
    timings["total"] = _elapsed_ms(started)
    return ExtractionResult(ok=True, features=features, metadata=metadata, timings_ms=timings)


def extract_features_from_bytes(data: bytes, config: PreprocessingConfig | None = None) -> ExtractionResult:
    """Validate, strictly decode and measure encoded image bytes (format identified by magic bytes)."""
    config = config or PreprocessingConfig()
    started = time.perf_counter()
    return _extract_prepared(lambda: prepare_bytes(data, config), config, {}, started)


def extract_features_from_file(path: Path, config: PreprocessingConfig | None = None) -> ExtractionResult:
    config = config or PreprocessingConfig()
    started = time.perf_counter()
    try:
        size = path.stat().st_size
        if size > config.max_file_bytes:  # refuse before reading the file into memory
            return _failure("file_too_large", f"{size} bytes exceeds {config.max_file_bytes}",
                            {"total": _elapsed_ms(started)})
        data = path.read_bytes()
    except OSError as exc:
        logger.info("unreadable file %s: %s", path, exc)
        return _failure("unreadable_file", f"{type(exc).__name__}: {exc}", {"total": _elapsed_ms(started)})
    timings = {"read": _elapsed_ms(started)}
    return _extract_prepared(lambda: prepare_bytes(data, config), config, timings, started)


def extract_features_from_array(array: Any, config: PreprocessingConfig | None = None) -> ExtractionResult:
    """Measure an in-memory uint8 image: (H, W) gray, (H, W, 1), (H, W, 3) RGB or (H, W, 4) RGBA."""
    config = config or PreprocessingConfig()
    started = time.perf_counter()
    return _extract_prepared(lambda: prepare_array(array, config), config, {}, started)

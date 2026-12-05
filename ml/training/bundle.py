"""The persisted inference bundle, its metadata, checksum-verified loading, freezing and the test guard.

A bundle directory holds:

  model.joblib    the complete :class:`QualityModelBundle`: preprocessing + estimator pipelines for the six
                  presence heads, the six severity heads and the quality classifier, the calibrators and the
                  decision thresholds
  metadata.json   everything needed to audit and reproduce it, including the SHA-256 of model.joblib
  freeze.json     (release only) written by ``freeze_model`` after a reproduction check

``model.joblib`` is a pickle. Unpickling runs code, so :func:`load_bundle` verifies its SHA-256 against
metadata.json *before* loading it, and refuses a bundle whose feature schema differs from the running code.
Load only bundles produced by this repository.

Test-split guard: :func:`authorize_test_evaluation` is the only issuer of the
:class:`~ml.training.data.TestSplitAccess` needed to load the test split. It requires a frozen release whose
files still match the checksums recorded at freeze time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from ml.data_engineering.fileio import read_json, sha256_file, write_json
from ml.features import FEATURE_NAMES
from ml.features.schema import schema_fingerprint
from ml.training.calibration import MulticlassCalibrator, ProbabilityCalibrator
from ml.training.data import TestSplitAccess
from ml.training.models import class_probabilities, positive_probability
from ml.training.severity import SeverityModel
from ml.training.targets import SEVERITY_LEVELS

logger = logging.getLogger(__name__)

BUNDLE_FORMAT_VERSION = "2.0"  # 2.0: severity heads, predict() / BundlePrediction, model_version
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
FREEZE_FILE = "freeze.json"
F64 = NDArray[np.float64]
RUNTIME_PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "opencv-python-headless", "pillow")


class BundleError(RuntimeError):
    """Raised when a bundle is missing, altered, incompatible or not frozen."""


def runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in RUNTIME_PACKAGES:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def array_sha256(values: NDArray[Any]) -> str:
    """SHA-256 of an array's dtype, shape and exact bytes (used to prove predictions are reproduced)."""
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class BundlePrediction:
    """Everything the bundle predicts for ``n`` images. Arrays are row-aligned with the input.

    defect_names                 the six defects, the column order of every per-defect array
    defect_probabilities         (n, 6) float64 in [0, 1]: P(defect present); calibrated as recorded in metadata
    defect_decisions             (n, 6) int8 0/1: defect_probabilities >= the frozen per-defect threshold
    severity                     (n, 6) int64 in {0, 1, 2, 3}: predicted level (0 none, 1 mild, 2 moderate,
                                 3 severe) from the independent severity heads (arg-max of severity_probabilities)
    severity_probabilities       (n, 6, 4) float64, rows sum to 1; not post-hoc calibrated
    quality_classes              ("ACCEPTABLE", "DEGRADED", "DEFECTIVE"), the column order of quality_probabilities
    quality_probabilities        (n, 3) float64, rows sum to 1; calibrated as recorded in metadata
    quality_class                n class names (arg-max of quality_probabilities)
    model_version, feature_schema_fingerprint   identify the bundle that produced the prediction

    Presence and severity come from separate models and can disagree (decision 1 with severity 0, or the
    reverse). The bundle reports both as they are; the evaluation reports how often they agree.
    """

    defect_names: tuple[str, ...]
    defect_probabilities: F64
    defect_decisions: NDArray[np.int8]
    severity: NDArray[np.int64]
    severity_probabilities: F64
    quality_classes: tuple[str, ...]
    quality_probabilities: F64
    quality_class: tuple[str, ...]
    model_version: str
    feature_schema_fingerprint: str


@dataclass
class QualityModelBundle:
    """Six presence heads, six ordinal severity heads and a 3-class quality classifier over the 60 features."""

    feature_names: tuple[str, ...]
    feature_schema_fingerprint: str
    defects: tuple[str, ...]
    defect_models: list[Pipeline]
    defect_calibrators: list[ProbabilityCalibrator]
    thresholds: tuple[float, ...]
    severity_models: list[SeverityModel]
    quality_classes: tuple[str, ...]
    quality_model: Pipeline
    quality_calibrator: MulticlassCalibrator
    severity_levels: tuple[int, ...] = SEVERITY_LEVELS
    model_version: str = ""
    description: dict[str, Any] = field(default_factory=dict)

    def features_from_mapping(self, features: Mapping[str, float]) -> F64:
        """(1, 60) matrix from a name -> value mapping (e.g. ``ExtractionResult.features``).

        Raises ValueError for missing names, unknown names or non-finite values; nothing is imputed.
        """
        missing = [n for n in self.feature_names if n not in features]
        unknown = sorted(set(features) - set(self.feature_names))
        if missing or unknown:
            raise ValueError(f"feature mapping does not match the schema: missing {missing[:5]}, unknown {unknown[:5]}")
        return self._checked(np.array([[float(features[n]) for n in self.feature_names]], dtype=np.float64))

    def _checked(self, features: F64) -> F64:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError(f"expected (n, {len(self.feature_names)}) features in schema order, got {matrix.shape}")
        if not np.isfinite(matrix).all():
            raise ValueError("features contain NaN or infinite values; the extractor never produces them")
        return matrix

    def defect_probabilities(self, features: F64) -> F64:
        """(n, 6) calibrated (if a calibrator was selected) probabilities of each defect being present."""
        matrix = self._checked(features)
        columns = [calibrator.transform(positive_probability(model, matrix))
                   for model, calibrator in zip(self.defect_models, self.defect_calibrators, strict=True)]
        return np.column_stack(columns) if columns else np.zeros((matrix.shape[0], 0))

    def defect_predictions(self, features: F64) -> NDArray[np.int8]:
        """(n, 6) 0/1 decisions: probability >= the head's frozen threshold."""
        return (self.defect_probabilities(features) >= np.asarray(self.thresholds)[None, :]).astype(np.int8)

    def quality_probabilities(self, features: F64) -> F64:
        matrix = self._checked(features)
        raw = class_probabilities(self.quality_model, matrix, len(self.quality_classes))
        return self.quality_calibrator.transform(raw)

    def severity_probabilities(self, features: F64) -> F64:
        """(n, 6, 4) probabilities of severity 0..3 per defect."""
        matrix = self._checked(features)
        return np.stack([m.probabilities(matrix) for m in self.severity_models], axis=1)

    def severity_predictions(self, features: F64) -> NDArray[np.int64]:
        """(n, 6) predicted severity levels 0..3 (arg-max per defect)."""
        levels: NDArray[np.int64] = np.argmax(self.severity_probabilities(features), axis=2).astype(np.int64)
        return levels

    def predict(self, features: F64) -> BundlePrediction:
        """All outputs for an (n, 60) feature matrix in schema order. Raises ValueError on invalid input."""
        matrix = self._checked(features)
        defect_p = self.defect_probabilities(matrix)
        severity_p = self.severity_probabilities(matrix)
        quality_p = self.quality_probabilities(matrix)
        return BundlePrediction(
            defect_names=self.defects,
            defect_probabilities=defect_p,
            defect_decisions=(defect_p >= np.asarray(self.thresholds)[None, :]).astype(np.int8),
            severity=np.argmax(severity_p, axis=2).astype(np.int64),
            severity_probabilities=severity_p,
            quality_classes=self.quality_classes,
            quality_probabilities=quality_p,
            quality_class=tuple(self.quality_classes[k] for k in np.argmax(quality_p, axis=1)),
            model_version=self.model_version,
            feature_schema_fingerprint=self.feature_schema_fingerprint,
        )

    def quality_predictions(self, features: F64) -> NDArray[np.int64]:
        """Class indices into ``quality_classes`` (arg-max of the quality probabilities)."""
        indices: NDArray[np.int64] = np.argmax(self.quality_probabilities(features), axis=1).astype(np.int64)
        return indices


def save_bundle(bundle: QualityModelBundle, directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write model.joblib and metadata.json (with the model's SHA-256). Returns the written metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILE
    joblib.dump(bundle, model_path, compress=3)
    full = {**metadata, "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "artifacts": {MODEL_FILE: {"sha256": sha256_file(model_path), "bytes": model_path.stat().st_size}}}
    write_json(directory / METADATA_FILE, full)
    return full


def load_bundle(directory: Path) -> tuple[QualityModelBundle, dict[str, Any]]:
    """Verify checksums and schema, then load. Raises BundleError on any mismatch."""
    metadata_path, model_path = directory / METADATA_FILE, directory / MODEL_FILE
    if not metadata_path.is_file() or not model_path.is_file():
        raise BundleError(f"{directory} does not contain {METADATA_FILE} and {MODEL_FILE}")
    metadata: dict[str, Any] = read_json(metadata_path)
    if metadata.get("bundle_format_version") != BUNDLE_FORMAT_VERSION:
        raise BundleError(f"bundle format {metadata.get('bundle_format_version')!r} is not supported "
                          f"(expected {BUNDLE_FORMAT_VERSION}); retrain with this code")
    expected = metadata.get("artifacts", {}).get(MODEL_FILE, {}).get("sha256")
    if expected != sha256_file(model_path):
        raise BundleError(f"{model_path} does not match the SHA-256 recorded in {METADATA_FILE}; refusing to load")
    running = schema_fingerprint()
    if metadata.get("features", {}).get("schema_fingerprint") != running:
        raise BundleError("bundle was trained on a different feature schema than the running extractor")
    recorded = metadata.get("runtime", {}).get("scikit-learn")
    current = runtime_versions()["scikit-learn"]
    if recorded != current:
        logger.warning("bundle was saved with scikit-learn %s; running %s", recorded, current)
    bundle = joblib.load(model_path)
    if not isinstance(bundle, QualityModelBundle):
        raise BundleError(f"{model_path} does not contain a QualityModelBundle")
    if bundle.feature_names != tuple(FEATURE_NAMES) or bundle.feature_schema_fingerprint != running:
        raise BundleError("bundle feature names or fingerprint differ from the running feature schema")
    return bundle, metadata


def freeze_record(directory: Path, run_id: str, reproduction: dict[str, Any]) -> dict[str, Any]:
    """Write freeze.json: checksums of the frozen files and the reproduction evidence."""
    record = {
        "frozen": True,
        "run_id": run_id,
        "model_sha256": sha256_file(directory / MODEL_FILE),
        "metadata_sha256": sha256_file(directory / METADATA_FILE),
        "reproduction": reproduction,
    }
    write_json(directory / FREEZE_FILE, record)
    return record


def authorize_test_evaluation(release_dir: Path) -> tuple[QualityModelBundle, dict[str, Any], dict[str, Any],
                                                          TestSplitAccess]:
    """Load a frozen release for the single test evaluation, and issue the test-split access token."""
    freeze_path = release_dir / FREEZE_FILE
    if not freeze_path.is_file():
        raise BundleError(f"{release_dir} is not frozen: run train_models, then freeze_model, before evaluate_test")
    record: dict[str, Any] = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not record.get("frozen"):
        raise BundleError(f"{freeze_path} does not mark the bundle as frozen")
    if sha256_file(release_dir / MODEL_FILE) != record.get("model_sha256") or \
            sha256_file(release_dir / METADATA_FILE) != record.get("metadata_sha256"):
        raise BundleError("release files changed after freezing; re-freeze before evaluating")
    if not record.get("reproduction", {}).get("validation_predictions_reproduced"):
        raise BundleError("freeze record does not confirm reproduced validation predictions")
    bundle, metadata = load_bundle(release_dir)
    access = TestSplitAccess(record["model_sha256"], _issued_by_guard=True)
    return bundle, metadata, record, access

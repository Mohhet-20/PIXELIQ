"""Load and verify the frozen Phase 3 release once, at startup.

The release directory must hold the three files written by ``ml.scripts.freeze_model``. Loading refuses the
release unless:

* ``freeze.json`` marks it frozen and its checksums match ``model.joblib`` and ``metadata.json`` byte for byte
  (an edited threshold or a swapped model is caught here);
* ``ml.training.bundle.load_bundle`` accepts it: bundle format 2.0, the model checksum recorded in the
  metadata, and the feature schema fingerprint of the *running* extractor;
* the bundle and the metadata agree on the model version, the feature schema version and the output heads.

``model.joblib`` is a pickle, i.e. code. It is only ever loaded from the configured local directory, and only
after the checksum has been verified (inside ``load_bundle``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.data_engineering.fileio import read_json, sha256_file
from ml.features.schema import FEATURE_SCHEMA_VERSION, schema_fingerprint
from ml.training.bundle import (
    FREEZE_FILE,
    METADATA_FILE,
    MODEL_FILE,
    BundleError,
    QualityModelBundle,
    load_bundle,
)
from ml.training.targets import DEFECTS, QUALITY_CLASSES
from pixeliq.core.errors import ModelLoadError

logger = logging.getLogger(__name__)

SEVERITY_LEVEL_NAMES: tuple[str, ...] = ("none", "mild", "moderate", "severe")


@dataclass(frozen=True)
class ModelRelease:
    """A verified release: the bundle plus the facts the API reports about it."""

    bundle: QualityModelBundle
    metadata: dict[str, Any]
    directory: Path
    model_sha256: str
    metadata_sha256: str

    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def feature_fingerprint(self) -> str:
        return self.bundle.feature_schema_fingerprint

    @property
    def feature_schema_version(self) -> str:
        return str(self.metadata["features"]["schema_version"])


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModelLoadError(message)


def load_release(directory: Path) -> ModelRelease:
    """Verify and load the release in ``directory``. Raises ModelLoadError with the reason."""
    _require(directory.is_dir(), f"model directory {directory} does not exist")
    files = {name: directory / name for name in (MODEL_FILE, METADATA_FILE, FREEZE_FILE)}
    missing = [name for name, path in files.items() if not path.is_file()]
    _require(not missing, f"model release in {directory} is incomplete: missing {missing}")

    freeze: dict[str, Any] = read_json(files[FREEZE_FILE])
    _require(freeze.get("frozen") is True, "the model release is not frozen (freeze.json)")
    model_sha256 = sha256_file(files[MODEL_FILE])
    metadata_sha256 = sha256_file(files[METADATA_FILE])
    _require(freeze.get("model_sha256") == model_sha256, "model.joblib changed after freezing; refusing to load")
    _require(freeze.get("metadata_sha256") == metadata_sha256,
             "metadata.json changed after freezing; refusing to load")
    _require(bool(freeze.get("reproduction", {}).get("validation_predictions_reproduced")),
             "freeze.json does not record a successful reproduction of the validation predictions")

    try:
        bundle, metadata = load_bundle(directory)
    except BundleError as exc:
        raise ModelLoadError(f"model bundle rejected: {exc}") from exc

    _require(freeze.get("run_id") == metadata.get("run_id"), "freeze.json and metadata.json name different runs")
    _require(bool(bundle.model_version) and bundle.model_version == metadata.get("model_version"),
             "bundle and metadata disagree on the model version")
    _require(metadata.get("features", {}).get("schema_version") == FEATURE_SCHEMA_VERSION,
             "bundle feature schema version differs from the running extractor")
    _require(bundle.feature_schema_fingerprint == schema_fingerprint(),
             "bundle feature fingerprint differs from the running extractor")
    _require(tuple(bundle.defects) == DEFECTS, "bundle defect heads differ from the expected six defects")
    _require(len(bundle.defect_models) == len(DEFECTS) and len(bundle.thresholds) == len(DEFECTS),
             "bundle does not hold one presence model and threshold per defect")
    _require(len(bundle.severity_models) == len(DEFECTS), "bundle does not hold one severity model per defect")
    _require(tuple(bundle.severity_levels) == (0, 1, 2, 3), "bundle severity levels are not 0..3")
    _require(tuple(bundle.quality_classes) == QUALITY_CLASSES, "bundle quality classes differ from the expected")

    logger.info("model release loaded: %s (model sha256 %s, feature fingerprint %s)", bundle.model_version,
                model_sha256[:12], bundle.feature_schema_fingerprint[:12])
    return ModelRelease(bundle=bundle, metadata=metadata, directory=directory, model_sha256=model_sha256,
                        metadata_sha256=metadata_sha256)

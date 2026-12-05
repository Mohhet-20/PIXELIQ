"""Deterministic computer-vision feature extraction (measurements only; no predictions, no labels).

Public API::

    from ml.features import extract_features_from_file, FEATURE_NAMES
    result = extract_features_from_file(path)
    if result.ok:
        vector = result.vector()        # float64, schema order
    else:
        print(result.error.code)        # stable error code; no features are produced

See docs/feature-extraction.md for every feature's definition.
"""

from ml.features.extractor import (
    ERROR_CODES,
    ExtractionError,
    ExtractionResult,
    extract_features_from_array,
    extract_features_from_bytes,
    extract_features_from_file,
)
from ml.features.preprocessing import PreprocessingConfig
from ml.features.schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    FEATURE_SPECS,
    feature_schema,
    schema_fingerprint,
)

__all__ = [
    "ERROR_CODES",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "FEATURE_SPECS",
    "ExtractionError",
    "ExtractionResult",
    "PreprocessingConfig",
    "extract_features_from_array",
    "extract_features_from_bytes",
    "extract_features_from_file",
    "feature_schema",
    "schema_fingerprint",
]

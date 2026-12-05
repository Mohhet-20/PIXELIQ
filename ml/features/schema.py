"""The versioned feature schema: a fixed, ordered list of named measurements with units.

Versioning (semantic):

* MAJOR - a feature is renamed, removed, reordered, or its computation or analysis resolution changes
  (old and new vectors are not comparable; models must be retrained).
* MINOR - features are appended at the end (consumers selecting columns by name keep working).
* PATCH - documentation or implementation changes that leave every value unchanged.

The fingerprint is a SHA-256 over the version, the *processing contract* (decoder rules, EXIF, colour and
bit-depth conversion, alpha background, analysis resolution, interpolation, border handling, luma and
linear-luminance conversion, percentile method, ...) and every feature's name, family, unit and description
(descriptions state the parameters). The contract is built from the same constants the code uses, so
changing one of them changes the fingerprint. A model trained on one fingerprint must refuse vectors
carrying another; ``ml/tests/test_features_schema.py`` pins it so an unintended change fails the tests.

Runtime library versions are recorded next to the schema (:func:`runtime_versions`) but are deliberately
*not* part of the fingerprint: the fingerprint identifies the feature definition, which must stay stable
across machines and patch upgrades. Numerical drift caused by a library change is detected by the
golden-vector tests (``ml/tests/test_features_golden.py``) instead, and the recorded versions let a
consumer see which environment produced a table.
"""

from __future__ import annotations

import math
import platform
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import PIL

from ml.data_engineering import image_validator
from ml.data_engineering.fileio import sha256_json
from ml.features import color, compression, context, contrast, corruption, exposure, noise, preprocessing, sharpness
from ml.features.spec import FeatureSpec

FEATURE_SCHEMA_VERSION = "1.0.0"
DEFAULT_ANALYSIS_LONG_SIDE = 1024

# Computation and column order. Appending a family or feature is a MINOR change; reordering is MAJOR.
FAMILY_MODULES: tuple[ModuleType, ...] = (sharpness, exposure, contrast, noise, compression, corruption, color)

FEATURE_SPECS: tuple[FeatureSpec, ...] = tuple(spec for module in FAMILY_MODULES for spec in module.FEATURES)
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FAMILIES: tuple[str, ...] = tuple(module.FAMILY for module in FAMILY_MODULES)


class SchemaError(ValueError):
    """A feature mapping does not conform to the schema."""


def _check_registry() -> None:
    if len(set(FEATURE_NAMES)) != len(FEATURE_NAMES):
        raise SchemaError("duplicate feature names in the schema")
    for module in FAMILY_MODULES:
        if any(spec.family != module.FAMILY for spec in module.FEATURES):
            raise SchemaError(f"feature in module {module.__name__} declares a different family")


_check_registry()


_OPENCV_NAMES = {
    ("border", cv2.BORDER_CONSTANT): "BORDER_CONSTANT", ("border", cv2.BORDER_REPLICATE): "BORDER_REPLICATE",
    ("border", cv2.BORDER_REFLECT): "BORDER_REFLECT", ("border", cv2.BORDER_REFLECT_101): "BORDER_REFLECT_101",
    ("inter", cv2.INTER_NEAREST): "INTER_NEAREST", ("inter", cv2.INTER_LINEAR): "INTER_LINEAR",
    ("inter", cv2.INTER_CUBIC): "INTER_CUBIC", ("inter", cv2.INTER_AREA): "INTER_AREA",
    ("inter", cv2.INTER_LANCZOS4): "INTER_LANCZOS4",
}


def _opencv_flag(kind: str, value: int) -> dict[str, Any]:
    """An OpenCV enum as name and numeric value (the value is hashed even if the name is unknown)."""
    return {"name": _OPENCV_NAMES.get((kind, int(value)), "unknown"), "value": int(value)}


def processing_contract(analysis_long_side: int = DEFAULT_ANALYSIS_LONG_SIDE) -> dict[str, Any]:
    """Every preprocessing and shared processing rule that can change feature values.

    Values are read from the constants the code uses (``image_validator``, ``preprocessing``, ``context``),
    so editing one of those constants changes this document and therefore the schema fingerprint.
    """
    return {
        "decoder": {
            "library": "Pillow",
            "format_detection": "magic bytes (never the file extension)",
            "supported_formats": list(preprocessing.SUPPORTED_FORMATS),
            "strictness": "truncated or malformed data and decompression-bomb warnings are errors; no partial decode",
            "frames": "first frame only",
            "colour_management": "embedded ICC profiles ignored; values treated as sRGB",
        },
        "exif_orientation": "PIL.ImageOps.exif_transpose before any conversion",
        "rgb_conversion": "PIL Image.convert('RGB') for every mode without alpha (L, P, CMYK, YCbCr, ...)",
        "grayscale": "single-channel data replicated to three identical channels",
        "alpha": {
            "modes": ["RGBA", "LA", "PA", "P with transparency", "uint8 (H, W, 4) arrays"],
            "method": "PIL Image.alpha_composite over an opaque background",
            "background_rgb": list(image_validator.ALPHA_BACKGROUND),
        },
        "bit_depth": {
            "I;16": f"round(v / {image_validator.SIXTEEN_BIT_PEAK:g} * 255)",
            "I": "round(v / max(image maximum, 1) * 255)",
            "F": "round(v * 255) if image maximum <= 1 else round(v)",
            "rounding": "numpy round half to even, then clip to [0, 255]",
        },
        "analysis_image": {
            "long_side": analysis_long_side,
            "interpolation": _opencv_flag("inter", context.RESIZE_INTERPOLATION),
            "upscale": False,
            "size": "(max(1, round(width * s)), max(1, round(height * s))), s = long_side / current long side",
        },
        "native_grid_crop": {"max_side": context.NATIVE_CROP, "origin": "central, rounded down to a multiple of 8",
                             "used_by": ["compression"]},
        "border": {
            "mode": _opencv_flag("border", context.BORDER_MODE),
            "exceptions": "cv2.medianBlur replicates edge pixels; cv2.Canny uses OpenCV's internal handling",
        },
        "luma": {"name": "BT.601 Y' on gamma-encoded RGB", "computation": "(299 R + 587 G + 114 B) / 1000",
                 "weights": list(context.BT601), "dtype": "float64",
                 "u8_rounding": "np.rint (half to even) for the 8-bit luma used by the histogram and Canny"},
        "linear_luminance": {"name": "sRGB (IEC 61966-2-1) decoded, Rec. 709 weights", "weights": list(context.REC709)},
        "percentile_method": context.PERCENTILE_METHOD,
        "median_filter": "cv2.medianBlur, 3x3, on float32 luma",
        "sobel_scale": context.SOBEL_SCALE,
        "floating_point": "divide/invalid/overflow raise (no NaN produced); -0.0 normalised to 0.0",
    }


def runtime_versions() -> dict[str, str]:
    """Library versions of the running environment (recorded beside, not inside, the fingerprint)."""
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "pillow": PIL.__version__}


def feature_schema(analysis_long_side: int = DEFAULT_ANALYSIS_LONG_SIDE) -> dict[str, Any]:
    """JSON-serialisable description of the schema; its canonical hash is the fingerprint."""
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "analysis_long_side": analysis_long_side,
        "processing": processing_contract(analysis_long_side),
        "feature_count": len(FEATURE_SPECS),
        "features": [
            {"index": index, "name": spec.name, "family": spec.family, "unit": spec.unit, "dtype": "float64",
             "description": spec.description}
            for index, spec in enumerate(FEATURE_SPECS)
        ],
    }


def schema_fingerprint(analysis_long_side: int = DEFAULT_ANALYSIS_LONG_SIDE) -> str:
    return sha256_json(feature_schema(analysis_long_side))


def validate_features(features: Mapping[str, float]) -> None:
    """Raise SchemaError unless ``features`` has exactly the schema names, in order, all finite floats."""
    names = tuple(features)
    if names != FEATURE_NAMES:
        missing = sorted(set(FEATURE_NAMES) - set(names))
        extra = sorted(set(names) - set(FEATURE_NAMES))
        detail = f"missing={missing} extra={extra}" if missing or extra else "order differs"
        raise SchemaError(f"feature names do not match schema {FEATURE_SCHEMA_VERSION}: {detail}")
    bad = [name for name, value in features.items() if not isinstance(value, float) or not math.isfinite(value)]
    if bad:
        raise SchemaError(f"non-finite or non-float feature values: {bad}")

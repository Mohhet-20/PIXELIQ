"""Golden-vector regression tests: pinned numerical values for deterministic synthetic PNG images.

Directional tests only prove that a feature moves the right way; these tests prove that every one of the
60 values is still what it was when the schema was pinned. Any change to decoding, preprocessing,
feature code or a library that alters a value beyond floating-point noise fails here.

Fixtures are built with integer arithmetic only (no random generator, no trigonometry, no OpenCV), so the
pixels themselves cannot drift with library versions; their SHA-256 is pinned too. PNG is lossless, so the
decoded pixels equal the generated ones exactly.

Tolerance: |actual - expected| <= 1e-9 + 1e-6 * |expected|. Every feature is computed in float64 from
integer pixels; the only legitimate variation is summation order (SIMD paths, OpenCV/NumPy builds), which
moves values by ~1e-12 relative. 1e-6 leaves six orders of margin for that, while any definitional change
(a stabiliser, a window, a threshold, interpolation, border mode, alpha background) moves at least one
pinned value by far more.

To re-pin deliberately (after a reviewed schema change): set PIXELIQ_UPDATE_GOLDEN=1 and run this file.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.features import FEATURE_NAMES, extract_features_from_bytes, schema_fingerprint

GOLDEN_PATH = Path(__file__).with_name("golden_features.json")
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9


def _hash_noise(height: int, width: int, seed: int, amplitude: int) -> np.ndarray:
    """Deterministic integer pseudo-noise in [-amplitude, amplitude] (integer hash, no RNG)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.uint64)
    value = (xx * np.uint64(73856093)) ^ (yy * np.uint64(19349663)) ^ np.uint64(seed * 83492791)
    value = (value * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return (value % np.uint64(2 * amplitude + 1)).astype(np.int64) - amplitude


def scene() -> np.ndarray:
    """240x320 RGB: sky gradient, coloured blocks, diagonal and checker texture, mild noise, dark corner."""
    height, width = 240, 320
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width, 3), np.int64)
    image[:, :, 0] = 40 + yy * 100 // height
    image[:, :, 1] = 90 + yy * 80 // height
    image[:, :, 2] = 200 - yy * 60 // height
    image[100:180, 40:140] = (200, 60, 40)
    image[120:220, 180:300] = (60, 160, 70)
    texture = np.abs(((xx + yy) % 16) - 8) * 6 - 24  # diagonal triangle wave
    image[120:220, 180:300] += texture[120:220, 180:300, None]
    checker = ((xx // 3 + yy // 3) % 2) * 50 - 25
    image[100:180, 40:140] += checker[100:180, 40:140, None]
    image[200:240, 0:60] = (6, 5, 4)
    image[10:30, 250:310] = (255, 255, 250)
    image += _hash_noise(height, width, 1, 3)[:, :, None]
    return np.clip(image, 0, 255).astype(np.uint8)


def blocky_damaged() -> np.ndarray:
    """960x1280 tiled scene with 8x8 block-mean quantisation, a mid-grey band and a zeroed green patch.

    Larger than the 1024-px analysis size, so it also pins the area downscale (scale 0.8) and the
    native-resolution crop used by the blockiness features.
    """
    image = np.tile(scene().astype(np.int64), (4, 4, 1))
    image += _hash_noise(*image.shape[:2], 2, 2)[:, :, None]
    height, width = image.shape[:2]
    blocks = image.reshape(height // 8, 8, width // 8, 8, 3).sum(axis=(1, 3)) // 64
    image = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)
    image[600:704] = 128
    image[80:280, 120:440, 1] = 0
    return np.clip(image, 0, 255).astype(np.uint8)


def gray_alpha() -> np.ndarray:
    """96x160 grey + alpha (LA): ramp with a bright stripe; left quarter fully transparent, a soft edge."""
    height, width = 96, 160
    yy, xx = np.mgrid[0:height, 0:width]
    gray = 30 + xx * 180 // width + (yy % 12 < 2) * 40
    alpha = np.full((height, width), 255, np.int64)
    alpha[:, :40] = 0
    alpha[:, 40:56] = (xx[:, 40:56] - 40) * 16
    return np.stack([np.clip(gray, 0, 255), np.clip(alpha, 0, 255)], axis=2).astype(np.uint8)


FIXTURES = {"scene_rgb": scene, "blocky_damaged_rgb": blocky_damaged, "gray_alpha_la": gray_alpha}


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")  # mode inferred: (H, W, 3) RGB, (H, W, 2) LA
    return buffer.getvalue()


def _current() -> dict[str, dict[str, object]]:
    entries: dict[str, dict[str, object]] = {}
    for name, build in FIXTURES.items():
        array = build()
        result = extract_features_from_bytes(_png(array))
        assert result.ok and result.features is not None, result.error
        entries[name] = {"pixels_sha256": hashlib.sha256(array.tobytes()).hexdigest(), "features": result.features}
    return entries


def test_golden_vectors() -> None:
    current = _current()
    if os.environ.get("PIXELIQ_UPDATE_GOLDEN") == "1":
        document = {"schema_fingerprint": schema_fingerprint(), "relative_tolerance": RELATIVE_TOLERANCE,
                    "absolute_tolerance": ABSOLUTE_TOLERANCE, "fixtures": current}
        GOLDEN_PATH.write_bytes((json.dumps(document, indent=1, sort_keys=False) + "\n").encode("utf-8"))
        pytest.skip(f"golden vectors re-pinned in {GOLDEN_PATH.name}")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["schema_fingerprint"] == schema_fingerprint(), "schema changed: review, then re-pin"
    mismatches = []
    for name, entry in golden["fixtures"].items():
        assert current[name]["pixels_sha256"] == entry["pixels_sha256"], f"fixture {name} pixels changed"
        actual = current[name]["features"]
        assert isinstance(actual, dict) and list(actual) == list(FEATURE_NAMES) == list(entry["features"])
        for feature, expected in entry["features"].items():
            value = actual[feature]
            if not math.isclose(value, expected, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE):
                mismatches.append(f"{name}.{feature}: expected {expected!r}, got {value!r}")
    assert not mismatches, "\n".join(mismatches)


def test_golden_fixtures_exercise_the_intended_paths() -> None:
    """Guards the fixtures themselves: each one must keep covering what it was designed to cover."""
    blocky = extract_features_from_bytes(_png(blocky_damaged()))
    assert blocky.metadata is not None and blocky.metadata["analysis_scale"] == 0.8
    alpha = extract_features_from_bytes(_png(gray_alpha()))
    assert alpha.metadata is not None and alpha.metadata["has_alpha"] and alpha.metadata["grayscale_content"]
    damaged = extract_features_from_bytes(_png(blocky_damaged())).features
    clean = extract_features_from_bytes(_png(scene())).features
    assert damaged is not None and clean is not None
    assert damaged["compression_blockiness_mean"] > clean["compression_blockiness_mean"]
    assert damaged["corrupt_uniform_midtone_row_fraction"] > 0.1
    assert damaged["corrupt_dead_channel_fraction"] > clean["corrupt_dead_channel_fraction"]

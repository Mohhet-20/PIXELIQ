"""The real-world inference script's helpers and its variants (no photographs or server needed)."""

from __future__ import annotations

import importlib.util
import io
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("real_world_inference",
                                                  ROOT / "backend/scripts/real_world_inference.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _photo(tmp_path: Path, quality: int) -> Path:
    rng = np.random.default_rng(quality)
    pixels = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    path = tmp_path / f"q{quality}.jpg"
    Image.fromarray(pixels).save(path, "JPEG", quality=quality)
    return path


@pytest.mark.parametrize("quality", [20, 40, 75, 90, 95])
def test_jpeg_quality_is_recovered_from_the_quantisation_tables(script: ModuleType, tmp_path: Path,
                                                                quality: int) -> None:
    with Image.open(_photo(tmp_path, quality)) as image:
        assert abs(script.estimate_jpeg_quality(image) - quality) <= 1


def test_png_has_no_jpeg_quality(script: ModuleType) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")
    with Image.open(buffer) as image:
        assert script.estimate_jpeg_quality(image) is None


def test_qualities_map_to_the_training_bands(script: ModuleType) -> None:
    bands = script.jpeg_bands(Counter({95: 1, 88: 1, 87: 2, 46: 1, 45: 1, 15: 1, 14: 1}))
    assert bands == {"none": 2, "gap": 3, "mild": 1, "moderate": 1, "severe": 1}


def test_lossless_and_rotated_variants_display_the_same_pixels(script: ModuleType, tmp_path: Path) -> None:
    path = _photo(tmp_path, 90)
    with Image.open(path) as image:
        reference = np.asarray(image.convert("RGB"))
    found = script.variants(path)
    assert set(found) == {"png", "rotated", "webp", "q95", "q40", "q20"}
    for name in ("png", "rotated", "webp"):
        with Image.open(io.BytesIO(found[name])) as image:
            if name == "rotated":
                assert image.getexif().get(0x0112) == 6
                assert image.size == (reference.shape[0], reference.shape[1])  # stored rotated
            shown = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        assert np.array_equal(shown, reference), name

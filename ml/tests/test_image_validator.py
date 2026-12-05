from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.data_engineering.image_validator import (
    ImageDecodeError,
    check_image_bytes,
    check_image_file,
    decode_rgb,
    sniff_format,
)

ALLOWED = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")
LIMIT = 50_000_000


def _encode(image: Image.Image, fmt: str, **kwargs: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


@pytest.fixture
def pil_image(rgb_image: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb_image)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP", "TIFF"])
def test_formats_are_sniffed_from_content(pil_image: Image.Image, fmt: str) -> None:
    data = _encode(pil_image, fmt)
    assert sniff_format(data[:16]) == fmt
    check = check_image_bytes(data, allowed_formats=ALLOWED, max_pixels=LIMIT)
    assert check.ok and check.format == fmt and (check.width, check.height) == pil_image.size


def test_extension_is_ignored(tmp_path: Path, pil_image: Image.Image) -> None:
    path = tmp_path / "actually_png.jpg"
    path.write_bytes(_encode(pil_image, "PNG"))
    check = check_image_file(path, allowed_formats=("JPEG",), max_pixels=LIMIT)
    assert not check.ok and check.reason == "format_not_allowed" and check.format == "PNG"


@pytest.mark.parametrize("data,reason", [
    (b"", "empty_file"),
    (os.urandom(4096), "unknown_format"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "decode_failed"),
    (b"\xff\xd8\xff\xe0" + b"garbage" * 20, "decode_failed"),
])
def test_invalid_bytes_are_rejected_without_exceptions(data: bytes, reason: str) -> None:
    check = check_image_bytes(data, allowed_formats=ALLOWED, max_pixels=LIMIT)
    assert not check.ok and check.reason == reason


def test_truncated_jpeg_is_rejected_by_strict_decoder(pil_image: Image.Image) -> None:
    data = _encode(pil_image, "JPEG", quality=90)
    check = check_image_bytes(data[: len(data) // 2], allowed_formats=ALLOWED, max_pixels=LIMIT)
    assert not check.ok and check.reason == "decode_failed"
    with pytest.raises(ImageDecodeError):
        decode_rgb(data[: len(data) // 2], max_pixels=LIMIT)


def test_pixel_limit_guards_against_decompression_bombs(pil_image: Image.Image) -> None:
    data = _encode(pil_image, "PNG")
    check = check_image_bytes(data, allowed_formats=ALLOWED, max_pixels=1000)
    assert not check.ok and check.reason == "decode_failed"


def test_file_size_and_dimension_limits(pil_image: Image.Image) -> None:
    data = _encode(pil_image, "PNG")
    too_large = check_image_bytes(data, allowed_formats=ALLOWED, max_pixels=LIMIT, max_file_bytes=10)
    assert too_large.reason == "file_too_large"
    assert check_image_bytes(data, allowed_formats=ALLOWED, max_pixels=LIMIT,
                             min_dimension=10_000).reason == "dimensions_too_small"


def test_unreadable_path_is_reported(tmp_path: Path) -> None:
    check = check_image_file(tmp_path / "missing.png", allowed_formats=ALLOWED, max_pixels=LIMIT)
    assert not check.ok and check.reason == "unreadable_file"


def test_alpha_is_composited_over_white() -> None:
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    decoded = decode_rgb(_encode(rgba, "PNG"), max_pixels=LIMIT)
    assert decoded.shape == (8, 8, 3) and (decoded == 255).all()


def test_sixteen_bit_images_are_scaled_to_eight_bits() -> None:
    array = np.full((6, 6), 65535, dtype=np.uint16)
    array[0, 0] = 0
    decoded = decode_rgb(_encode(Image.fromarray(array), "PNG"), max_pixels=LIMIT)
    assert decoded.dtype == np.uint8
    assert decoded[1, 1].tolist() == [255, 255, 255] and decoded[0, 0].tolist() == [0, 0, 0]


def test_exif_orientation_is_applied() -> None:
    image = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    decoded = decode_rgb(_encode(image, "JPEG", exif=exif.tobytes()), max_pixels=LIMIT)
    assert decoded.shape[:2] == (40, 20)

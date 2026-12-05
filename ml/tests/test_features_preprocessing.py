"""Input handling of the feature extractor: formats, colour modes, orientation, limits and integrity errors."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.features import ERROR_CODES, PreprocessingConfig, extract_features_from_array, extract_features_from_bytes
from ml.features import extract_features_from_file as extract_file

from .conftest import synthetic_image


def encode(array: np.ndarray, fmt: str, **kwargs: object) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    return synthetic_image(7, height=240, width=320)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "BMP", "TIFF"])
def test_supported_formats_are_measured(photo: np.ndarray, fmt: str) -> None:
    result = extract_features_from_bytes(encode(photo, fmt))
    assert result.ok, result.error
    assert result.metadata is not None and result.metadata["format"] == fmt
    assert (result.metadata["width"], result.metadata["height"]) == (320, 240)


def test_grayscale_input_is_replicated_and_flagged(photo: np.ndarray) -> None:
    gray = photo[:, :, 1]
    from_bytes = extract_features_from_bytes(encode(gray, "PNG"))
    from_array = extract_features_from_array(gray)
    assert from_bytes.ok and from_array.ok
    assert from_bytes.metadata is not None and from_bytes.metadata["mode"] == "L"
    assert from_bytes.metadata["grayscale_content"] is True
    assert from_bytes.features == from_array.features
    assert from_bytes.features is not None and from_bytes.features["color_saturation_mean"] == 0.0


def test_rgba_is_composited_over_white_identically_for_bytes_and_arrays(photo: np.ndarray) -> None:
    alpha = np.full(photo.shape[:2], 255, dtype=np.uint8)
    alpha[:, :100] = 0
    rgba = np.dstack([photo, alpha])
    from_bytes = extract_features_from_bytes(encode(rgba, "PNG"))
    from_array = extract_features_from_array(rgba)
    assert from_bytes.ok and from_array.ok
    assert from_bytes.features == from_array.features
    assert from_bytes.metadata is not None and from_bytes.metadata["has_alpha"] is True
    assert from_bytes.metadata["alpha_transparent_fraction"] == pytest.approx(100 / 320)
    # The transparent third became white: the image is brighter than the opaque original.
    opaque = extract_features_from_array(photo)
    assert opaque.features is not None and from_bytes.features is not None
    assert from_bytes.features["lum_mean"] > opaque.features["lum_mean"]


def test_exif_orientation_is_applied_and_stored_size_preserved(photo: np.ndarray) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    buffer = io.BytesIO()
    Image.fromarray(photo).save(buffer, format="JPEG", quality=95, exif=exif.tobytes())
    result = extract_features_from_bytes(buffer.getvalue())
    assert result.ok and result.metadata is not None
    assert result.metadata["exif_orientation"] == 6
    assert (result.metadata["stored_width"], result.metadata["stored_height"]) == (320, 240)
    assert (result.metadata["width"], result.metadata["height"]) == (240, 320)


def test_large_image_is_downscaled_for_analysis_with_scale_recorded() -> None:
    large = synthetic_image(3, height=1500, width=2400)
    result = extract_features_from_array(large)
    assert result.ok and result.metadata is not None
    assert (result.metadata["analysis_width"], result.metadata["analysis_height"]) == (1024, 640)
    assert result.metadata["analysis_scale"] == pytest.approx(1024 / 2400)
    assert (result.metadata["width"], result.metadata["height"]) == (2400, 1500)


def test_small_images_are_not_upscaled(photo: np.ndarray) -> None:
    result = extract_features_from_array(photo)
    assert result.metadata is not None and result.metadata["analysis_scale"] == 1.0


def test_sixteen_bit_png_is_measured() -> None:
    ramp = (np.linspace(0, 65535, 128 * 96).reshape(96, 128)).astype(np.uint16)
    buffer = io.BytesIO()
    Image.fromarray(ramp).save(buffer, format="PNG")
    result = extract_features_from_bytes(buffer.getvalue())
    assert result.ok and result.metadata is not None
    assert result.metadata["mode"].startswith("I")


# ------------------------------------------------------------------------------------------------ errors


def _error_code(result: object) -> str:
    error = getattr(result, "error", None)
    assert error is not None and getattr(result, "features", 1) is None and getattr(result, "metadata", 1) is None
    code: str = error.code
    assert code in ERROR_CODES
    return code


def test_empty_input() -> None:
    assert _error_code(extract_features_from_bytes(b"")) == "empty_input"


def test_unknown_and_unsupported_formats(photo: np.ndarray) -> None:
    assert _error_code(extract_features_from_bytes(b"not an image at all")) == "unknown_format"
    assert _error_code(extract_features_from_bytes(encode(photo, "GIF"))) == "unknown_format"
    png_only = PreprocessingConfig(allowed_formats=("PNG",))
    assert _error_code(extract_features_from_bytes(encode(photo, "JPEG"), png_only)) == "format_not_allowed"


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_truncated_files_are_rejected_not_measured(photo: np.ndarray, fmt: str) -> None:
    data = encode(photo, fmt)
    assert _error_code(extract_features_from_bytes(data[: len(data) // 2])) == "decode_failed"


def test_malformed_body_with_valid_signature(photo: np.ndarray) -> None:
    data = bytearray(encode(photo, "PNG"))
    data[40:200] = bytes(160)  # corrupt the IDAT stream after a valid header
    assert _error_code(extract_features_from_bytes(bytes(data))) == "decode_failed"


def test_dimension_limits(photo: np.ndarray) -> None:
    assert _error_code(extract_features_from_array(np.zeros((63, 200, 3), np.uint8))) == "image_too_small"
    assert _error_code(extract_features_from_array(np.zeros((64, 2000, 3), np.uint8))) == "unsupported_dimensions"
    tight = PreprocessingConfig(max_pixels=200 * 200)
    assert _error_code(extract_features_from_array(photo, tight)) == "image_too_large"
    assert _error_code(extract_features_from_bytes(encode(photo, "PNG"), tight)) == "image_too_large"


def test_file_size_limit(photo: np.ndarray, tmp_path: Path) -> None:
    data = encode(photo, "PNG")
    config = PreprocessingConfig(max_file_bytes=len(data) - 1)
    assert _error_code(extract_features_from_bytes(data, config)) == "file_too_large"
    path = tmp_path / "big.png"
    path.write_bytes(data)
    assert _error_code(extract_file(path, config)) == "file_too_large"


def test_unreadable_file(tmp_path: Path) -> None:
    assert _error_code(extract_file(tmp_path / "missing.png")) == "unreadable_file"
    assert _error_code(extract_file(tmp_path)) == "unreadable_file"  # a directory


@pytest.mark.parametrize("array", [
    np.zeros((100, 100, 3), np.float32),
    np.zeros((100, 100, 3), np.uint16),
    np.zeros((100, 100, 2), np.uint8),
    np.zeros((100, 100, 5), np.uint8),
    np.zeros((2, 100, 100, 3), np.uint8),
    np.zeros((100,), np.uint8),
    [[0, 1], [2, 3]],
])
def test_invalid_arrays(array: object) -> None:
    assert _error_code(extract_features_from_array(array)) == "invalid_array"


def test_zero_size_array() -> None:
    assert _error_code(extract_features_from_array(np.zeros((0, 100, 3), np.uint8))) == "image_too_small"


def test_random_bytes_never_raise() -> None:
    rng = np.random.default_rng(0)
    for length in (1, 7, 64, 4096):
        result = extract_features_from_bytes(rng.integers(0, 256, length, dtype=np.uint8).tobytes())
        assert not result.ok


def test_failed_extraction_has_no_vector() -> None:
    result = extract_features_from_bytes(b"")
    with pytest.raises(ValueError, match="no features"):
        result.vector()


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(min_side=8)
    with pytest.raises(ValueError):
        PreprocessingConfig(analysis_long_side=32)
    with pytest.raises(ValueError):
        PreprocessingConfig(allowed_formats=("GIF",))

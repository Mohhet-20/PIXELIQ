"""Input validation and conversion to the canonical analysis representation.

Every input (file bytes or an in-memory array) becomes a :class:`PreparedImage`:

* ``rgb``: (H, W, 3) uint8 at *native* resolution after EXIF orientation and alpha compositing.
* ``analysis_rgb``: ``rgb`` downscaled with area interpolation so its long side is at most
  ``analysis_long_side`` (never upscaled). Scale-dependent features are computed on this image, so
  the same scene at different upload sizes is measured at the same scale.
* ``metadata``: facts about the input (format, original dimensions, alpha, orientation, scale) kept
  separate from the feature vector.

Alpha is composited over opaque white, the same rule the Phase 1 dataset decoder uses; the fraction of
non-opaque pixels is recorded so consumers can tell when the composite dominates the measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ml.data_engineering.image_validator import (
    ALPHA_BACKGROUND,
    ImageDecodeError,
    ImageTooLargeError,
    decode_image,
    sniff_format,
)
from ml.features.context import RESIZE_INTERPOLATION

U8 = NDArray[np.uint8]

SUPPORTED_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Resource limits and analysis resolution. Defaults are safety limits, not quality thresholds."""

    analysis_long_side: int = 1024
    min_side: int = 64
    max_pixels: int = 50_000_000
    max_file_bytes: int = 50 * 1024 * 1024
    max_aspect_ratio: float = 20.0
    allowed_formats: tuple[str, ...] = SUPPORTED_FORMATS

    def __post_init__(self) -> None:
        if self.analysis_long_side < self.min_side:
            raise ValueError("analysis_long_side must be >= min_side")
        if self.min_side < 16:
            raise ValueError("min_side must be >= 16 (block statistics need at least two 8-px blocks)")
        if self.max_pixels <= 0 or self.max_file_bytes <= 0 or self.max_aspect_ratio < 1.0:
            raise ValueError("resource limits must be positive and max_aspect_ratio >= 1")
        unknown = set(self.allowed_formats) - set(SUPPORTED_FORMATS)
        if unknown:
            raise ValueError(f"unsupported formats in allowed_formats: {sorted(unknown)}")


class PreprocessingError(ValueError):
    """An input that cannot be turned into a valid analysis image. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PreparedImage:
    rgb: U8
    analysis_rgb: U8
    metadata: dict[str, Any]


def _check_dimensions(height: int, width: int, config: PreprocessingConfig) -> None:
    if min(height, width) < config.min_side:
        raise PreprocessingError("image_too_small",
                                 f"{width}x{height} is below the minimum side of {config.min_side} px")
    if height * width > config.max_pixels:
        raise PreprocessingError("image_too_large", f"{width}x{height} exceeds {config.max_pixels} pixels")
    if max(height, width) / min(height, width) > config.max_aspect_ratio:
        raise PreprocessingError("unsupported_dimensions",
                                 f"aspect ratio of {width}x{height} exceeds {config.max_aspect_ratio}")


def to_analysis_resolution(rgb: U8, long_side: int) -> tuple[U8, float]:
    """Area-downscale so the long side is at most ``long_side``. Returns (image, scale <= 1)."""
    height, width = rgb.shape[:2]
    current = max(height, width)
    if current <= long_side:
        return rgb, 1.0
    scale = long_side / current
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(rgb, size, interpolation=RESIZE_INTERPOLATION)
    return np.ascontiguousarray(resized, dtype=np.uint8), scale


def _is_grayscale_content(rgb: U8) -> bool:
    """True when all three channels are identical (a grey image stored as RGB, or a grey source)."""
    return bool(np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 1], rgb[:, :, 2]))


def _finish(rgb: U8, metadata: dict[str, Any], config: PreprocessingConfig) -> PreparedImage:
    height, width = rgb.shape[:2]
    _check_dimensions(height, width, config)
    analysis, scale = to_analysis_resolution(rgb, config.analysis_long_side)
    metadata.update({
        "width": width,
        "height": height,
        "analysis_width": int(analysis.shape[1]),
        "analysis_height": int(analysis.shape[0]),
        "analysis_scale": scale,
        "grayscale_content": _is_grayscale_content(rgb),
    })
    return PreparedImage(rgb=rgb, analysis_rgb=analysis, metadata=metadata)


def prepare_bytes(data: bytes, config: PreprocessingConfig) -> PreparedImage:
    """Validate and strictly decode file bytes. Raises PreprocessingError with a stable code."""
    if len(data) == 0:
        raise PreprocessingError("empty_input", "input is empty")
    if len(data) > config.max_file_bytes:
        raise PreprocessingError("file_too_large", f"{len(data)} bytes exceeds {config.max_file_bytes}")
    sniffed = sniff_format(data[:16])
    if sniffed is None:
        raise PreprocessingError("unknown_format", "file signature is not a supported image format")
    if sniffed not in config.allowed_formats:
        raise PreprocessingError("format_not_allowed", f"{sniffed} is not in the allowed formats")
    try:
        decoded = decode_image(data, max_pixels=config.max_pixels)
    except ImageTooLargeError as exc:
        raise PreprocessingError("image_too_large", str(exc)) from exc
    except ImageDecodeError as exc:
        raise PreprocessingError("decode_failed", str(exc)) from exc
    metadata: dict[str, Any] = {
        "input_kind": "bytes",
        "format": sniffed,
        "mode": decoded.mode,
        "file_size_bytes": len(data),
        "stored_width": decoded.stored_width,
        "stored_height": decoded.stored_height,
        "exif_orientation": decoded.exif_orientation,
        "has_alpha": decoded.has_alpha,
        "alpha_transparent_fraction": decoded.alpha_transparent_fraction,
        "n_frames": decoded.n_frames,
    }
    return _finish(decoded.rgb, metadata, config)


def prepare_array(array: Any, config: PreprocessingConfig) -> PreparedImage:
    """Validate an in-memory image: uint8, shape (H, W), (H, W, 1), (H, W, 3) RGB or (H, W, 4) RGBA."""
    if not isinstance(array, np.ndarray):
        raise PreprocessingError("invalid_array", f"expected numpy.ndarray, got {type(array).__name__}")
    if array.dtype != np.uint8:
        raise PreprocessingError("invalid_array", f"expected dtype uint8, got {array.dtype}")
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 2:
        channels, mode = 1, "L"
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        channels, mode = int(array.shape[2]), ("RGB" if array.shape[2] == 3 else "RGBA")
    else:
        raise PreprocessingError("invalid_array", f"unsupported array shape {array.shape}")
    height, width = int(array.shape[0]), int(array.shape[1])
    if height == 0 or width == 0:
        raise PreprocessingError("image_too_small", f"array has zero size {array.shape}")
    _check_dimensions(height, width, config)
    transparent = 0.0
    if channels == 1:
        rgb = np.repeat(array[:, :, None], 3, axis=2)
    elif channels == 4:
        # Same compositing path as the file decoder, so bytes and arrays give identical pixels.
        transparent = float((array[:, :, 3] < 255).mean())
        rgba = Image.fromarray(np.ascontiguousarray(array))  # (H, W, 4) uint8 is inferred as RGBA
        background = Image.new("RGBA", rgba.size, (*ALPHA_BACKGROUND, 255))
        rgb = np.asarray(Image.alpha_composite(background, rgba).convert("RGB"), dtype=np.uint8)
    else:
        rgb = array
    metadata: dict[str, Any] = {
        "input_kind": "array",
        "format": None,
        "mode": mode,
        "file_size_bytes": None,
        "stored_width": width,
        "stored_height": height,
        "exif_orientation": 1,
        "has_alpha": channels == 4,
        "alpha_transparent_fraction": transparent,
        "n_frames": 1,
    }
    return _finish(np.ascontiguousarray(rgb, dtype=np.uint8), metadata, config)

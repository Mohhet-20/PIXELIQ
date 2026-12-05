"""Safe image inspection and decoding.

The file format is determined from magic bytes, never from the extension. Decoding is bounded by a
pixel limit (decompression-bomb guard) and every decoder failure is converted into a structured
result instead of an exception escaping the pipeline.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

# Magic-byte signatures -> canonical format name.
_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"BM", "BMP"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
)


def sniff_format(header: bytes) -> str | None:
    """Identify the container format from the first bytes of a file."""
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "WEBP"
    for signature, name in _SIGNATURES:
        if header.startswith(signature):
            return name
    return None


@dataclass
class ImageCheck:
    ok: bool
    reason: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    file_size: int = 0
    notes: list[str] = field(default_factory=list)


class ImageDecodeError(ValueError):
    """Raised when bytes cannot be decoded into a valid image."""


def _open_strict(data: bytes, max_pixels: int) -> Image.Image:
    """Open and fully decode image bytes, treating truncation and bomb warnings as errors."""
    previous_limit = Image.MAX_IMAGE_PIXELS
    previous_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    Image.MAX_IMAGE_PIXELS = max_pixels
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            image.load()
            return image
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, EOFError) as exc:
        raise ImageDecodeError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
        ImageFile.LOAD_TRUNCATED_IMAGES = previous_truncated


def check_image_bytes(
    data: bytes,
    *,
    allowed_formats: tuple[str, ...] | list[str],
    max_pixels: int,
    min_dimension: int = 1,
    max_file_bytes: int | None = None,
) -> ImageCheck:
    size = len(data)
    if size == 0:
        return ImageCheck(ok=False, reason="empty_file", file_size=0)
    if max_file_bytes is not None and size > max_file_bytes:
        return ImageCheck(ok=False, reason="file_too_large", file_size=size)
    sniffed = sniff_format(data[:16])
    if sniffed is None:
        return ImageCheck(ok=False, reason="unknown_format", file_size=size)
    if sniffed not in allowed_formats:
        return ImageCheck(ok=False, reason="format_not_allowed", format=sniffed, file_size=size)
    try:
        image = _open_strict(data, max_pixels)
    except ImageDecodeError as exc:
        return ImageCheck(ok=False, reason="decode_failed", format=sniffed, file_size=size, notes=[str(exc)])
    if image.format is not None and image.format.upper().replace("MPO", "JPEG") != sniffed:
        return ImageCheck(ok=False, reason="format_mismatch", format=sniffed, file_size=size,
                          notes=[f"decoder reported {image.format}"])
    width, height = image.size
    check = ImageCheck(ok=True, format=sniffed, width=width, height=height, mode=image.mode, file_size=size)
    if min(width, height) < min_dimension:
        check.ok = False
        check.reason = "dimensions_too_small"
    if getattr(image, "n_frames", 1) > 1:
        check.notes.append("multi-frame image: first frame used")
    return check


def check_image_file(
    path: Path,
    *,
    allowed_formats: tuple[str, ...] | list[str],
    max_pixels: int,
    min_dimension: int = 1,
    max_file_bytes: int | None = None,
) -> ImageCheck:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ImageCheck(ok=False, reason="unreadable_file", notes=[str(exc)])
    return check_image_bytes(
        data,
        allowed_formats=allowed_formats,
        max_pixels=max_pixels,
        min_dimension=min_dimension,
        max_file_bytes=max_file_bytes,
    )


def _to_rgb_uint8(image: Image.Image) -> np.ndarray:
    mode = image.mode
    if mode in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
        array = np.asarray(image, dtype=np.float64)
        peak = 65535.0 if mode.startswith("I;16") else max(float(array.max()), 1.0)
        gray = np.clip(np.round(array / peak * 255.0), 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    if mode == "F":
        array = np.asarray(image, dtype=np.float64)
        gray = np.clip(np.round(array * 255.0 if array.max() <= 1.0 else array), 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(background, rgba).convert("RGB"), dtype=np.uint8)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def decode_rgb(data: bytes, *, max_pixels: int) -> np.ndarray:
    """Decode bytes to an RGB uint8 array (H, W, 3) with EXIF orientation applied.

    Alpha is composited over white; 16-bit images are scaled to 8 bits; only the first frame of
    multi-frame images is used. Raises ImageDecodeError on any failure.
    """
    image = _open_strict(data, max_pixels)
    try:
        image.seek(0)
        image = ImageOps.exif_transpose(image) or image
    except (OSError, ValueError) as exc:
        raise ImageDecodeError(f"orientation handling failed: {exc}") from exc
    rgb = _to_rgb_uint8(image)
    return np.ascontiguousarray(rgb)

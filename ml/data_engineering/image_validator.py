"""Safe image inspection and decoding.

The file format is determined from magic bytes, never from the extension. Decoding is bounded by a
pixel limit (decompression-bomb guard) and every decoder failure is converted into a structured
result instead of an exception escaping the pipeline.
"""

from __future__ import annotations

import io
import threading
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


class ImageTooLargeError(ImageDecodeError):
    """The declared pixel count exceeds the decoding limit (decompression-bomb guard)."""


# Pillow's pixel limit and truncation flag are process-global; the lock keeps concurrent strict
# decodes (e.g. a threaded API server) from observing each other's temporary settings.
_PIL_GLOBALS_LOCK = threading.Lock()


def _open_strict(data: bytes, max_pixels: int) -> Image.Image:
    """Open and fully decode image bytes, treating truncation and bomb warnings as errors."""
    with _PIL_GLOBALS_LOCK:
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
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageTooLargeError(f"{type(exc).__name__}: {exc}") from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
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


# Conversion contract (recorded in the feature schema, ml/features/schema.py): any change here changes
# decoded pixels and therefore the feature-schema fingerprint.
ALPHA_BACKGROUND: tuple[int, int, int] = (255, 255, 255)  # alpha is composited over opaque white
SIXTEEN_BIT_PEAK = 65535.0  # I;16* modes: value / 65535 * 255, rounded half to even, clipped
_SIXTEEN_BIT_MODES = ("I;16", "I;16L", "I;16B", "I;16N")
_ALPHA_MODES = ("RGBA", "LA", "PA")  # plus palette images with a transparency entry


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in _ALPHA_MODES or (image.mode == "P" and "transparency" in image.info)


def _convert_to_rgb(image: Image.Image) -> tuple[np.ndarray, float]:
    """RGB uint8 pixels plus the fraction of not fully opaque pixels (0.0 without alpha)."""
    mode = image.mode
    if mode in (*_SIXTEEN_BIT_MODES, "I"):
        array = np.asarray(image, dtype=np.float64)
        peak = SIXTEEN_BIT_PEAK if mode in _SIXTEEN_BIT_MODES else max(float(array.max()), 1.0)
        gray = np.clip(np.round(array / peak * 255.0), 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2), 0.0
    if mode == "F":
        array = np.asarray(image, dtype=np.float64)
        gray = np.clip(np.round(array * 255.0 if array.max() <= 1.0 else array), 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2), 0.0
    if _has_alpha(image):
        rgba = image.convert("RGBA")  # converted once; alpha statistics and compositing share it
        alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
        transparent = float((alpha < 255).mean()) if alpha.size else 0.0
        background = Image.new("RGBA", rgba.size, (*ALPHA_BACKGROUND, 255))
        return np.asarray(Image.alpha_composite(background, rgba).convert("RGB"), dtype=np.uint8), transparent
    return np.asarray(image.convert("RGB"), dtype=np.uint8), 0.0


@dataclass(frozen=True)
class DecodedImage:
    """A decoded image plus the facts about the container that decoding discarded.

    ``rgb`` is (H, W, 3) uint8 after EXIF orientation and alpha compositing. ``stored_width`` /
    ``stored_height`` are the dimensions as stored in the file; ``width`` / ``height`` are after
    orientation (they differ only for EXIF rotations of 90/270 degrees).
    """

    rgb: np.ndarray
    format: str | None
    mode: str
    stored_width: int
    stored_height: int
    exif_orientation: int
    has_alpha: bool
    alpha_transparent_fraction: float
    n_frames: int

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def _exif_orientation(image: Image.Image) -> int:
    try:
        value = image.getexif().get(0x0112, 1)
    except (OSError, ValueError, SyntaxError):
        return 1
    return int(value) if isinstance(value, int) and 1 <= value <= 8 else 1


def decode_image(data: bytes, *, max_pixels: int) -> DecodedImage:
    """Strictly decode bytes into a :class:`DecodedImage`. Raises ImageDecodeError on any failure.

    Same conversion rules as :func:`decode_rgb` (first frame, EXIF orientation, alpha over white,
    16-bit scaled to 8 bits); additionally reports the container facts needed as metadata.
    """
    image = _open_strict(data, max_pixels)
    try:
        image.seek(0)
        container_format = image.format
        orientation = _exif_orientation(image)
        stored_width, stored_height = image.size
        mode = image.mode
        n_frames = int(getattr(image, "n_frames", 1))
        has_alpha = _has_alpha(image)
        image = ImageOps.exif_transpose(image) or image
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageDecodeError(f"orientation handling failed: {exc}") from exc
    converted, transparent = _convert_to_rgb(image)
    rgb = np.ascontiguousarray(converted)
    return DecodedImage(rgb=rgb, format=container_format or sniff_format(data[:16]), mode=mode,
                        stored_width=stored_width, stored_height=stored_height, exif_orientation=orientation,
                        has_alpha=has_alpha, alpha_transparent_fraction=transparent, n_frames=n_frames)


def decode_rgb(data: bytes, *, max_pixels: int) -> np.ndarray:
    """Decode bytes to an RGB uint8 array (H, W, 3) with EXIF orientation applied.

    Alpha is composited over white; 16-bit images are scaled to 8 bits; only the first frame of
    multi-frame images is used. Raises ImageDecodeError on any failure.
    """
    return decode_image(data, max_pixels=max_pixels).rgb

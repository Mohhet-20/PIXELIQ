"""Controlled image degradation operators.

Every operator is a pure function of ``(image, params)``: any randomness (noise realisation, block
positions) is drawn from a seed stored *inside* ``params``. A recorded operation list therefore
reproduces a sample exactly. Inputs and outputs are RGB uint8 arrays of identical shape.

Corruption operators return ``(image, reference)`` where ``reference`` is the image the damage is
measured against (for truncation this is the fully decoded JPEG, so that compression differences
are not counted as damage).
"""

from __future__ import annotations

import io
import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFile

U8 = NDArray[np.uint8]
F64 = NDArray[np.float64]


# --------------------------------------------------------------------------- colour helpers

def srgb_to_linear(values: F64) -> F64:
    """IEC 61966-2-1 sRGB transfer function inverse; input/output in [0, 1]."""
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values: F64) -> F64:
    values = np.clip(values, 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * np.power(values, 1.0 / 2.4) - 0.055)


def _to_u8(values: F64) -> U8:
    return np.asarray(np.clip(np.rint(values), 0, 255), dtype=np.uint8)


def _u8(array: Any) -> U8:
    """Type-narrow an OpenCV result (typed as a generic MatLike) to an RGB uint8 array."""
    return np.asarray(array, dtype=np.uint8)


# --------------------------------------------------------------------------- blur

def gaussian_blur(image: U8, sigma: float) -> U8:
    if sigma <= 0:
        return image.copy()
    return _u8(cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                                borderType=cv2.BORDER_REFLECT_101))


def motion_kernel(length: int, angle_deg: float) -> F64:
    """Normalised linear motion kernel of the given length (pixels) and direction."""
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size), dtype=np.float64)
    centre = (size - 1) / 2.0
    half = (length - 1) / 2.0
    dx, dy = math.cos(math.radians(angle_deg)) * half, math.sin(math.radians(angle_deg)) * half
    # Sample the segment densely and splat bilinearly: sub-pixel accurate for any angle.
    for t in np.linspace(-1.0, 1.0, num=max(2, 8 * length)):
        x, y = centre + t * dx, centre + t * dy
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + ox, y0 + oy
            if 0 <= xi < size and 0 <= yi < size:
                kernel[yi, xi] += w
    return np.asarray(kernel / kernel.sum(), dtype=np.float64)


def motion_blur(image: U8, length: int, angle_deg: float) -> U8:
    if length < 2:
        return image.copy()
    return _u8(cv2.filter2D(image, -1, motion_kernel(int(length), float(angle_deg)),
                            borderType=cv2.BORDER_REFLECT_101))


def disk_kernel(radius: int) -> F64:
    """Normalised uniform disk (defocus point-spread function), 4x supersampled edges."""
    size = 2 * radius + 1
    sub = 4
    coords = (np.arange(size * sub) + 0.5) / sub - (size / 2.0)
    xx, yy = np.meshgrid(coords, coords)
    inside = (xx**2 + yy**2 <= radius**2 + 0.25).astype(np.float64)
    kernel = inside.reshape(size, sub, size, sub).mean(axis=(1, 3))
    return np.asarray(kernel / kernel.sum(), dtype=np.float64)


def defocus_blur(image: U8, radius: int) -> U8:
    if radius < 1:
        return image.copy()
    return _u8(cv2.filter2D(image, -1, disk_kernel(int(radius)), borderType=cv2.BORDER_REFLECT_101))


# --------------------------------------------------------------------------- exposure

def exposure_shift(image: U8, ev: float) -> U8:
    """Scale scene radiance by 2**ev in linear light, then clip and re-encode as sRGB.

    Negative ev underexposes (shadow detail is crushed by 8-bit quantisation); positive ev overexposes
    (values above white clip, as on a sensor).
    """
    linear = srgb_to_linear(image.astype(np.float64) / 255.0)
    shifted = linear * (2.0 ** float(ev))
    return _to_u8(linear_to_srgb(shifted) * 255.0)


def underexpose(image: U8, stops: float) -> U8:
    return exposure_shift(image, -abs(float(stops)))


def overexpose(image: U8, stops: float) -> U8:
    return exposure_shift(image, abs(float(stops)))


# --------------------------------------------------------------------------- noise

def gaussian_noise(image: U8, sigma: float, seed: int) -> U8:
    """Additive, signal-independent Gaussian noise, independent per channel (sigma on 0-255)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(sigma), size=image.shape)
    return _to_u8(image.astype(np.float64) + noise)


def salt_pepper_noise(image: U8, density: float, seed: int) -> U8:
    """Impulse noise: a ``density`` fraction of pixels set to black or white (all channels)."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    draws = rng.random((height, width))
    out = image.copy()
    out[draws < density / 2.0] = 0
    out[(draws >= density / 2.0) & (draws < density)] = 255
    return out


# --------------------------------------------------------------------------- compression

def jpeg_encode(image: U8, quality: int) -> bytes:
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                              [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return bytes(buffer.tobytes())


def jpeg_decode(data: bytes) -> U8:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))


def jpeg_compression(image: U8, quality: int) -> U8:
    """Re-encode with baseline JPEG (OpenCV/libjpeg, 4:2:0 chroma) at ``quality`` and decode."""
    return jpeg_decode(jpeg_encode(image, quality))


# --------------------------------------------------------------------------- corruption

def jpeg_truncation(image: U8, quality: int, keep_fraction: float) -> tuple[U8, U8]:
    """Encode as JPEG, cut the byte stream, and decode what remains (missing data is filled by the
    decoder). Simulates an interrupted transfer or partially written file."""
    data = jpeg_encode(image, quality)
    reference = jpeg_decode(data)
    cut = max(2, min(len(data) - 2, int(len(data) * float(keep_fraction))))
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with Image.open(io.BytesIO(data[:cut])) as truncated:
            truncated.load()
            damaged = np.asarray(truncated.convert("RGB"), dtype=np.uint8)
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous
    if damaged.shape != image.shape:
        raise RuntimeError("truncated decode changed image dimensions")
    return np.ascontiguousarray(damaged), reference


def block_shuffle(image: U8, target_fraction: float, block: int, seed: int) -> tuple[U8, U8]:
    """Swap a ``target_fraction`` of aligned blocks among themselves (scrambled tile data)."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    rows, cols = height // block, width // block
    total = rows * cols
    count = max(2, round(target_fraction * total))
    chosen = rng.choice(total, size=min(count, total), replace=False)
    shifted = np.roll(chosen, 1)  # cyclic permutation: every chosen block moves
    out = image.copy()
    for dst, src in zip(chosen, shifted, strict=True):
        dr, dc = divmod(int(dst), cols)
        sr, sc = divmod(int(src), cols)
        out[dr * block:(dr + 1) * block, dc * block:(dc + 1) * block] = \
            image[sr * block:(sr + 1) * block, sc * block:(sc + 1) * block]
    return out, image


def band_loss(image: U8, target_fraction: float, bands: int, fill: str, seed: int) -> tuple[U8, U8]:
    """Replace horizontal bands (total height ~ ``target_fraction``) with lost data.

    fill: "black" (zeroed), "gray" (mid-grey, as decoders fill missing data) or "garbage" (random bytes).
    (Row smearing is deliberately not offered: on vertically structured content the smeared band can be
    nearly identical to the original, so its damaged area cannot be measured reliably for labelling.)
    """
    rng = np.random.default_rng(seed)
    height = image.shape[0]
    total_rows = max(1, round(target_fraction * height))
    weights = rng.dirichlet(np.ones(bands))
    heights = np.maximum(1, np.round(weights * total_rows)).astype(int)
    out = image.copy()
    for band_height in heights:
        start = int(rng.integers(0, max(1, height - int(band_height))))
        stop = min(height, start + int(band_height))
        if fill == "black":
            out[start:stop] = 0
        elif fill == "gray":
            out[start:stop] = 128
        elif fill == "garbage":
            out[start:stop] = rng.integers(0, 256, size=out[start:stop].shape, dtype=np.uint8)
        else:
            raise ValueError(f"unknown fill {fill!r}")
    return out, image


def channel_dropout(image: U8, target_fraction: float, channel: int, seed: int) -> tuple[U8, U8]:
    """Zero one colour channel inside a rectangle covering ~``target_fraction`` of the image."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    area = target_fraction * height * width
    aspect = float(rng.uniform(0.5, 2.0))
    rect_w = int(min(width, max(8, round(math.sqrt(area * aspect)))))
    rect_h = int(min(height, max(8, round(area / rect_w))))
    top = int(rng.integers(0, height - rect_h + 1))
    left = int(rng.integers(0, width - rect_w + 1))
    out = image.copy()
    out[top:top + rect_h, left:left + rect_w, int(channel)] = 0
    return out, image


# --------------------------------------------------------------------------- geometry (label-free)

def hflip(image: U8) -> U8:
    return np.ascontiguousarray(image[:, ::-1])


# --------------------------------------------------------------------------- dispatcher

def apply_operation(image: U8, op: str, params: dict[str, Any]) -> tuple[U8, U8 | None]:
    """Apply a named operation. Returns ``(output, damage_reference)``; the reference is None for
    non-corruption operations."""
    if op == "gaussian_blur":
        return gaussian_blur(image, params["sigma"]), None
    if op == "motion_blur":
        return motion_blur(image, params["length"], params["angle_deg"]), None
    if op == "defocus_blur":
        return defocus_blur(image, params["radius"]), None
    if op == "underexpose":
        return underexpose(image, params["stops"]), None
    if op == "overexpose":
        return overexpose(image, params["stops"]), None
    if op == "gaussian_noise":
        return gaussian_noise(image, params["sigma"], params["seed"]), None
    if op == "salt_pepper_noise":
        return salt_pepper_noise(image, params["density"], params["seed"]), None
    if op == "jpeg_compression":
        return jpeg_compression(image, params["quality"]), None
    if op == "hflip":
        return hflip(image), None
    if op == "jpeg_truncation":
        return jpeg_truncation(image, params["quality"], params["keep_fraction"])
    if op == "block_shuffle":
        return block_shuffle(image, params["target_fraction"], params["block"], params["seed"])
    if op == "band_loss":
        return band_loss(image, params["target_fraction"], params["bands"], params["fill"], params["seed"])
    if op == "channel_dropout":
        return channel_dropout(image, params["target_fraction"], params["channel"], params["seed"])
    raise ValueError(f"unknown operation {op!r}")

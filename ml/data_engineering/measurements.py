"""Deterministic image measurements used for source screening, de-duplication and effect verification.

These are dataset-engineering measurements, not model features. Inputs are RGB uint8 arrays.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

U8 = NDArray[np.uint8]
F64 = NDArray[np.float64]

_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def gray(image: U8) -> F64:
    """Luma (ITU-R BT.601 weights, OpenCV convention) as float64 in [0, 255]."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)


def mean_luminance(image: U8) -> float:
    return float(gray(image).mean())


def laplacian_variance(luma: F64) -> float:
    return float(cv2.Laplacian(luma, cv2.CV_64F, ksize=3).var())


def tile_laplacian_variance(luma: F64, grid: int = 4) -> F64:
    height, width = luma.shape
    values = np.empty((grid, grid), dtype=np.float64)
    for row in range(grid):
        for col in range(grid):
            tile = luma[row * height // grid:(row + 1) * height // grid,
                        col * width // grid:(col + 1) * width // grid]
            values[row, col] = laplacian_variance(tile)
    return values


def clip_fractions(luma: F64, low: float = 2.0, high: float = 253.0) -> tuple[float, float]:
    total = float(luma.size)
    return float((luma <= low).sum()) / total, float((luma >= high).sum()) / total


def noise_sigma(luma: F64) -> float:
    """Immerkaer (1996) fast noise variance estimation; returns sigma on the 0-255 scale."""
    height, width = luma.shape
    if height < 3 or width < 3:
        return 0.0
    response = cv2.filter2D(luma, cv2.CV_64F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT)
    response = response[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2.0) * np.abs(response).sum() / (6.0 * (width - 2) * (height - 2)))


def noise_sigma_flat(luma: F64, block: int = 16, percentile: float = 10.0) -> float:
    """Noise sigma from the flattest image regions.

    The global Immerkaer estimate also responds to fine texture, so detailed but clean photographs
    look "noisy". Here the Immerkaer response is averaged per ``block`` x ``block`` cell and the
    ``percentile``-th lowest cell estimate is returned: texture-free cells measure noise only.
    """
    height, width = luma.shape
    if height < block + 2 or width < block + 2:
        return noise_sigma(luma)
    response = np.abs(cv2.filter2D(luma, cv2.CV_64F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT))
    rows, cols = height // block, width // block
    cells = response[: rows * block, : cols * block].reshape(rows, block, cols, block).mean(axis=(1, 3))
    return float(math.sqrt(math.pi / 2.0) / 6.0 * np.percentile(cells, percentile))


def psnr(reference: U8, test: U8) -> float:
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(255.0**2 / mse)


def damaged_fraction(reference: U8, test: U8, cell: int = 8, threshold: float = 20.0) -> float:
    """Fraction of cell x cell blocks whose mean absolute difference exceeds ``threshold``."""
    if reference.shape != test.shape:
        raise ValueError("reference and test must have the same shape")
    diff = np.abs(reference.astype(np.int16) - test.astype(np.int16)).mean(axis=2)
    rows, cols = diff.shape[0] // cell, diff.shape[1] // cell
    if rows == 0 or cols == 0:
        return float(diff.mean() > threshold)
    blocks = diff[: rows * cell, : cols * cell].reshape(rows, cell, cols, cell).mean(axis=(1, 3))
    return float((blocks > threshold).mean())


def difference_hash(image: U8) -> int:
    """64-bit difference hash (dHash) of the luma, robust to resizing and re-encoding."""
    small = cv2.resize(gray(image), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def is_grayscale(image: U8, tolerance: float = 2.0) -> bool:
    """True when all channels are (near-)identical, i.e. the image carries no colour."""
    as_int = image.astype(np.int16)
    rg = float(np.abs(as_int[:, :, 0] - as_int[:, :, 1]).mean())
    gb = float(np.abs(as_int[:, :, 1] - as_int[:, :, 2]).mean())
    return max(rg, gb) <= tolerance


def resize_long_side(image: U8, long_side: int) -> U8:
    """Downscale so the longer side equals ``long_side`` (INTER_AREA). Never upscales."""
    height, width = image.shape[:2]
    current = max(height, width)
    if current < long_side:
        raise ValueError(f"image long side {current} is smaller than {long_side}; refusing to upscale")
    if current == long_side:
        return image.copy()
    scale = long_side / current
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)

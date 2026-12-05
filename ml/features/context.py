"""Shared, lazily computed intermediate images for one analysis.

Several feature families need the same derived images (luma, Sobel gradients, the 3x3 median
residual, ...). :class:`AnalysisContext` computes each one on first use and caches it, so no
family repeats work and every family sees exactly the same intermediates.

Luma convention: Y' = 0.299 R' + 0.587 G' + 0.114 B' (ITU-R BT.601 weights) on the gamma-encoded
8-bit values, computed as (299 R' + 587 G' + 114 B') / 1000 so that grey pixels map exactly to their
level, and kept in float64 without rounding. Linear luminance (for exposure only) decodes sRGB to
linear light and uses Rec. 709 / sRGB weights Y = 0.2126 R + 0.7152 G + 0.0722 B.
"""

from __future__ import annotations

from functools import cached_property
from typing import Final, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

U8 = NDArray[np.uint8]
F64 = NDArray[np.float64]

BT601 = (0.299, 0.587, 0.114)
REC709 = (0.2126, 0.7152, 0.0722)
SOBEL_SCALE = 1.0 / 8.0  # 3x3 Sobel responds 8x to a unit ramp; scaling yields luma per pixel
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
IMMERKAER_FACTOR = float(np.sqrt(np.pi / 2.0) / 6.0)
NATIVE_CROP = 2048

# Processing contract shared by every family (recorded in the feature schema; see schema.py).
BORDER_MODE = cv2.BORDER_REFLECT  # all neighbourhood filters with a border option (fedcba|abcdefgh|hgfedcb)
RESIZE_INTERPOLATION = cv2.INTER_AREA  # all downscaling
# numpy's default percentile method (Hyndman & Fan type 7); the histogram path implements the same.
PERCENTILE_METHOD: Final[Literal["linear"]] = "linear"


LUMA_DENOMINATOR = 1000


def bt601_luma_scaled(rgb: U8) -> NDArray[np.int32]:
    """299 R' + 587 G' + 114 B' as exact integers (BT.601 luma times 1000)."""
    channels = rgb.astype(np.int32)
    weighted: NDArray[np.int32] = 299 * channels[:, :, 0] + 587 * channels[:, :, 1] + 114 * channels[:, :, 2]
    return weighted


def bt601_luma(rgb: U8) -> F64:
    """Float BT.601 luma in [0, 255]; exact for grey pixels (integer weighted sum, one division)."""
    luma: F64 = bt601_luma_scaled(rgb) / float(LUMA_DENOMINATOR)
    return luma


def percentiles_from_integers(values: NDArray[np.int32], percentiles: tuple[int, ...], scale: float) -> list[float]:
    """np.percentile(values / scale, q) with linear interpolation, computed exactly from a histogram.

    For non-negative integer data the k-th order statistic is read from the cumulative histogram: the same
    order statistics as sorting (results agree with np.percentile to ~1e-13), at a fraction of the cost.
    """
    if PERCENTILE_METHOD != "linear":
        raise NotImplementedError("the histogram percentile path implements linear interpolation only")
    counts = np.bincount(values.ravel())
    cumulative = np.cumsum(counts)
    n = int(cumulative[-1])
    results = []
    for q in percentiles:
        position = (n - 1) * q / 100.0
        lower = int(np.floor(position))
        upper = min(lower + 1, n - 1)
        low_value = int(np.searchsorted(cumulative, lower, side="right")) / scale
        high_value = int(np.searchsorted(cumulative, upper, side="right")) / scale
        results.append(low_value + (position - lower) * (high_value - low_value))
    return results


def srgb_to_linear(values: F64) -> F64:
    """IEC 61966-2-1 sRGB decoding of values in [0, 1]."""
    linear: F64 = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return linear


# 8-bit sRGB code value -> linear light, pre-multiplied by each channel's Rec. 709 weight (table lookups
# instead of evaluating the transfer function per pixel).
SRGB_TO_LINEAR_LUT: F64 = srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0)
_LINEAR_WEIGHTED_LUTS: tuple[F64, F64, F64] = (REC709[0] * SRGB_TO_LINEAR_LUT, REC709[1] * SRGB_TO_LINEAR_LUT,
                                                REC709[2] * SRGB_TO_LINEAR_LUT)
LUMA_PERCENTILES: tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)


def immerkaer_response(plane: F64) -> F64:
    """|Immerkaer (1996) noise operator| (difference of two Laplacians; suppresses linear structure)."""
    response: F64 = np.abs(cv2.filter2D(plane, cv2.CV_64F, _IMMERKAER, borderType=BORDER_MODE))
    return response


def cell_means(plane: F64, cell: int) -> F64:
    """Mean of ``plane`` over non-overlapping ``cell`` x ``cell`` blocks (trailing partial blocks dropped)."""
    rows, cols = plane.shape[0] // cell, plane.shape[1] // cell
    means: F64 = plane[: rows * cell, : cols * cell].reshape(rows, cell, cols, cell).mean(axis=(1, 3))
    return means


def tile_bounds(height: int, width: int, grid: int) -> list[tuple[slice, slice]]:
    """Row-major list of slices splitting an image into a ``grid`` x ``grid`` set of near-equal tiles."""
    return [(slice(r * height // grid, (r + 1) * height // grid), slice(c * width // grid, (c + 1) * width // grid))
            for r in range(grid) for c in range(grid)]


class AnalysisContext:
    """Intermediates for one image. ``rgb`` is the analysis-resolution image; ``native_rgb`` is the
    full-resolution image (used only by features that depend on the pixel grid, e.g. JPEG blocking)."""

    def __init__(self, rgb: U8, native_rgb: U8 | None = None) -> None:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("AnalysisContext expects an (H, W, 3) uint8 RGB image")
        self.rgb = rgb
        self.native_rgb = rgb if native_rgb is None else native_rgb

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rgb.shape[0]), int(self.rgb.shape[1])

    @cached_property
    def luma_scaled(self) -> NDArray[np.int32]:
        return bt601_luma_scaled(self.rgb)

    @cached_property
    def luma(self) -> F64:
        luma: F64 = self.luma_scaled / float(LUMA_DENOMINATOR)
        return luma

    @cached_property
    def channel_max(self) -> U8:
        """Per-pixel maximum over R, G, B."""
        red, green, blue = cv2.split(self.rgb)
        result: U8 = np.asarray(cv2.max(cv2.max(red, green), blue), dtype=np.uint8)
        return result

    @cached_property
    def luma_u8(self) -> U8:
        return np.clip(np.rint(self.luma), 0, 255).astype(np.uint8)

    @cached_property
    def gradients(self) -> tuple[F64, F64]:
        """Sobel (3x3) derivatives in luma per pixel."""
        gx = cv2.Sobel(self.luma, cv2.CV_64F, 1, 0, ksize=3, scale=SOBEL_SCALE, borderType=BORDER_MODE)
        gy = cv2.Sobel(self.luma, cv2.CV_64F, 0, 1, ksize=3, scale=SOBEL_SCALE, borderType=BORDER_MODE)
        return np.asarray(gx, dtype=np.float64), np.asarray(gy, dtype=np.float64)

    @cached_property
    def gradient_magnitude(self) -> F64:
        gx, gy = self.gradients
        magnitude: F64 = np.sqrt(gx * gx + gy * gy)
        return magnitude

    @cached_property
    def laplacian(self) -> F64:
        """4-neighbour Laplacian [[0,1,0],[1,-4,1],[0,1,0]] (OpenCV ksize=1)."""
        result: F64 = np.asarray(cv2.Laplacian(self.luma, cv2.CV_64F, ksize=1, borderType=BORDER_MODE),
                                 dtype=np.float64)
        return result

    @cached_property
    def median_residual(self) -> F64:
        """Y' minus its 3x3 median: near zero on smooth content and straight edges.

        OpenCV's medianBlur has no border option (it replicates edge pixels) and needs float32 input;
        both are part of the recorded processing contract.
        """
        median = cv2.medianBlur(self.luma.astype(np.float32), 3).astype(np.float64)
        residual: F64 = self.luma - median
        return residual

    @cached_property
    def abs_dx(self) -> F64:
        """|Y'(r, c+1) - Y'(r, c)|, shape (H, W-1): shared by the corruption and compression families."""
        result: F64 = np.abs(np.diff(self.luma, axis=1))
        return result

    @cached_property
    def abs_dy(self) -> F64:
        """|Y'(r+1, c) - Y'(r, c)|, shape (H-1, W)."""
        result: F64 = np.abs(np.diff(self.luma, axis=0))
        return result

    @property
    def native_is_analysis(self) -> bool:
        """True when the native-grid crop is exactly the analysis image (no resize, no crop)."""
        height, width = self.native_rgb.shape[:2]
        return self.native_rgb is self.rgb and height <= NATIVE_CROP and width <= NATIVE_CROP

    @cached_property
    def immerkaer_luma(self) -> F64:
        return immerkaer_response(self.luma)

    @cached_property
    def luma_percentiles(self) -> dict[int, float]:
        """Percentiles of Y' (linear interpolation), shared by the exposure and contrast families."""
        values = percentiles_from_integers(self.luma_scaled, LUMA_PERCENTILES, float(LUMA_DENOMINATOR))
        return dict(zip(LUMA_PERCENTILES, values, strict=True))

    @cached_property
    def linear_luminance(self) -> F64:
        red, green, blue = _LINEAR_WEIGHTED_LUTS
        luminance: F64 = red[self.rgb[:, :, 0]] + green[self.rgb[:, :, 1]] + blue[self.rgb[:, :, 2]]
        return luminance

    @cached_property
    def native_luma_crop(self) -> F64:
        """Luma of a central crop of the native-resolution image, at most NATIVE_CROP px per side.

        The crop origin is a multiple of 8, so an 8x8 coding grid anchored at the image origin keeps
        its phase. Bounding the crop bounds memory and time for very large inputs.
        """
        if self.native_is_analysis:
            return self.luma  # identical computation on identical pixels; avoid recomputing it
        height, width = self.native_rgb.shape[:2]
        crop_h, crop_w = min(height, NATIVE_CROP), min(width, NATIVE_CROP)
        top = ((height - crop_h) // 2) // 8 * 8
        left = ((width - crop_w) // 2) // 8 * 8
        return bt601_luma(self.native_rgb[top:top + crop_h, left:left + crop_w])

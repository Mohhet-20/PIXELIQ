"""Sharpness / blur measurements on the analysis-resolution luma.

Blur attenuates high spatial frequencies, so every feature here measures high-frequency content in a
different way (second derivative, first derivative, edge count, spectrum, scale comparison, tiles).
All of them are also proportional to scene contrast and texture: a sharp photograph of a plain wall
scores low. ``sharp_laplacian_var_norm`` and ``sharp_hf_energy_ratio`` divide out global contrast;
the tile features let a model separate "uniformly soft" from "one sharp subject on a smooth background".
Flat images yield 0 for every feature (no detail to measure), which is the correct measurement, not a
fill value.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from numpy.typing import NDArray

from ml.features.context import BORDER_MODE, F64, PERCENTILE_METHOD, RESIZE_INTERPOLATION, AnalysisContext, tile_bounds
from ml.features.spec import FRACTION, LUMA2, LUMA2_PER_PX2, LUMA_PER_PX, RATIO, FeatureSpec

FAMILY = "sharpness"
TILE_GRID = 4
CANNY_LOW, CANNY_HIGH = 50, 150
HF_BAND_START = 0.25  # cycles/pixel; Nyquist is 0.5
STABILIZER = 1.0  # luma^2; keeps ratios finite on flat images, negligible for photographic content

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("sharp_laplacian_var", FAMILY, LUMA2,
                "Variance of the 4-neighbour Laplacian of Y' (Pech-Pacheco et al., 2000)."),
    FeatureSpec("sharp_laplacian_var_norm", FAMILY, RATIO,
                "sharp_laplacian_var / (Var(Y') + 1): Laplacian energy relative to global contrast."),
    FeatureSpec("sharp_tenengrad_mean", FAMILY, LUMA2_PER_PX2,
                "Mean of squared Sobel gradient magnitude (Tenengrad), Sobel scaled to luma/px."),
    FeatureSpec("sharp_gradient_p50", FAMILY, LUMA_PER_PX, "Median Sobel gradient magnitude."),
    FeatureSpec("sharp_gradient_p90", FAMILY, LUMA_PER_PX, "90th percentile of Sobel gradient magnitude."),
    FeatureSpec("sharp_gradient_p99", FAMILY, LUMA_PER_PX, "99th percentile of Sobel gradient magnitude."),
    FeatureSpec("sharp_edge_density", FAMILY, FRACTION,
                f"Fraction of pixels marked by Canny (thresholds {CANNY_LOW}/{CANNY_HIGH}, L2 gradient) on Y'."),
    FeatureSpec("sharp_hf_energy_ratio", FAMILY, FRACTION,
                f"Share of Hann-windowed (zero-padded to an efficient FFT size) power spectrum, DC excluded, at "
                f"radial frequency >= {HF_BAND_START} cycles/px; 0 for a constant image."),
    FeatureSpec("sharp_multiscale_ratio", FAMILY, RATIO,
                "sharp_laplacian_var / (Laplacian variance of Y' area-downscaled by 2 + 1); falls when the "
                "finest scale has lost detail relative to the coarser scale."),
    FeatureSpec("sharp_tile_max", FAMILY, LUMA2, "Maximum Laplacian variance over a 4x4 grid of tiles."),
    FeatureSpec("sharp_tile_median", FAMILY, LUMA2, "Median Laplacian variance over a 4x4 grid of tiles."),
    FeatureSpec("sharp_tile_min", FAMILY, LUMA2, "Minimum Laplacian variance over a 4x4 grid of tiles."),
)


def laplacian_variance(luma: F64) -> float:
    return float(cv2.Laplacian(luma, cv2.CV_64F, ksize=1, borderType=BORDER_MODE).var())


@lru_cache(maxsize=16)
def _spectral_geometry(height: int, width: int, band_start: float) -> tuple[F64, NDArray[np.bool_]]:
    """Hann window for the image shape, and the high-frequency mask for its zero-padded FFT shape.

    The FFT size is padded up to OpenCV's next efficient size. The Hann window has already tapered the
    image to zero at its border, so zero padding only samples the same spectrum more finely.
    """
    window = np.asarray(cv2.createHanningWindow((width, height), cv2.CV_64F), dtype=np.float64)
    window.setflags(write=False)
    padded_h, padded_w = cv2.getOptimalDFTSize(height), cv2.getOptimalDFTSize(width)
    radius = np.sqrt(np.fft.fftfreq(padded_h)[:, None] ** 2 + np.fft.fftfreq(padded_w)[None, :] ** 2)
    high = radius >= band_start
    high.setflags(write=False)
    return window, high


def hf_energy_ratio(luma: F64, band_start: float = HF_BAND_START) -> float:
    """Fraction of the (Hann-windowed, mean-removed) power spectrum at radial frequency >= band_start."""
    if float(np.ptp(luma)) == 0.0:
        return 0.0  # constant image: no spectral energy outside DC (avoids dividing round-off by round-off)
    height, width = luma.shape
    window, high = _spectral_geometry(height, width, band_start)
    padded = np.zeros(high.shape, dtype=np.float64)
    padded[:height, :width] = (luma - luma.mean()) * window
    spectrum = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    power = spectrum[:, :, 0] ** 2 + spectrum[:, :, 1] ** 2
    total = float(power.sum()) - float(power[0, 0])  # exclude DC
    if total <= 0.0:
        return 0.0
    return float(power[high].sum()) / total


def compute(ctx: AnalysisContext) -> dict[str, float]:
    luma = ctx.luma
    lap_var = float(ctx.laplacian.var())
    magnitude = ctx.gradient_magnitude
    p50, p90, p99 = (float(v) for v in np.percentile(magnitude, [50, 90, 99], method=PERCENTILE_METHOD))
    edges = cv2.Canny(ctx.luma_u8, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    height, width = ctx.shape
    half_size = (max(1, width // 2), max(1, height // 2))
    half = np.asarray(cv2.resize(luma, half_size, interpolation=RESIZE_INTERPOLATION), dtype=np.float64)
    tiles = np.array([laplacian_variance(luma[rows, cols]) for rows, cols in tile_bounds(height, width, TILE_GRID)])
    return {
        "sharp_laplacian_var": lap_var,
        "sharp_laplacian_var_norm": lap_var / (float(luma.var()) + STABILIZER),
        "sharp_tenengrad_mean": float(np.mean(magnitude**2)),
        "sharp_gradient_p50": p50,
        "sharp_gradient_p90": p90,
        "sharp_gradient_p99": p99,
        "sharp_edge_density": float(np.count_nonzero(edges)) / edges.size,
        "sharp_hf_energy_ratio": hf_energy_ratio(luma),
        "sharp_multiscale_ratio": lap_var / (laplacian_variance(half) + STABILIZER),
        "sharp_tile_max": float(tiles.max()),
        "sharp_tile_median": float(np.median(tiles)),
        "sharp_tile_min": float(tiles.min()),
    }

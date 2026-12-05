"""Brightness / exposure, histogram shape and regional brightness measurements.

Tonal statistics use gamma-encoded BT.601 luma Y' (what a viewer perceives as brightness levels).
``exposure_key_ev`` uses linear-light luminance, because exposure is a multiplicative change of linear
light: one stop under-exposure halves linear luminance and lowers the key by exactly 1 EV (before
clipping), whereas the change in Y' depends on the tone curve.

Clipping is measured per channel on the 8-bit values: highlight clipping means at least one channel is
at the top of the range (detail lost in that channel); shadow clipping means all channels are at the
bottom (no detail left in any channel). These are measurements of where pixel values sit, not judgments
that the exposure is wrong.
"""

from __future__ import annotations

import numpy as np

from ml.features.context import AnalysisContext, tile_bounds
from ml.features.spec import BITS, DIMENSIONLESS, EV, FRACTION, LUMA, FeatureSpec

FAMILY = "exposure"
DARK_LEVEL = 32.0  # Y' below this is "dark" (lowest 1/8 of the range)
BRIGHT_LEVEL = 223.0  # Y' above this is "bright" (highest 1/8)
SHADOW_CLIP_LEVEL = 2  # all channels <= this
HIGHLIGHT_CLIP_LEVEL = 253  # any channel >= this
KEY_DELTA = 1e-4  # Reinhard et al. (2002) log-average offset; bounds log(0)
MID_GREY = 0.18  # linear reflectance of photographic mid-grey
VARIANCE_FLOOR = 1.0  # luma^2; skewness of a constant image is 0, not 0/0
TILE_GRID = 4

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("lum_mean", FAMILY, LUMA, "Mean of Y'."),
    FeatureSpec("lum_median", FAMILY, LUMA, "Median of Y'."),
    FeatureSpec("lum_p01", FAMILY, LUMA, "1st percentile of Y'."),
    FeatureSpec("lum_p05", FAMILY, LUMA, "5th percentile of Y'."),
    FeatureSpec("lum_p25", FAMILY, LUMA, "25th percentile of Y'."),
    FeatureSpec("lum_p75", FAMILY, LUMA, "75th percentile of Y'."),
    FeatureSpec("lum_p95", FAMILY, LUMA, "95th percentile of Y'."),
    FeatureSpec("lum_p99", FAMILY, LUMA, "99th percentile of Y'."),
    FeatureSpec("lum_dark_fraction", FAMILY, FRACTION, f"Fraction of pixels with Y' < {DARK_LEVEL:g}."),
    FeatureSpec("lum_bright_fraction", FAMILY, FRACTION, f"Fraction of pixels with Y' > {BRIGHT_LEVEL:g}."),
    FeatureSpec("exposure_shadow_clip_fraction", FAMILY, FRACTION,
                f"Fraction of pixels whose R, G and B are all <= {SHADOW_CLIP_LEVEL}."),
    FeatureSpec("exposure_highlight_clip_fraction", FAMILY, FRACTION,
                f"Fraction of pixels with at least one channel >= {HIGHLIGHT_CLIP_LEVEL}."),
    FeatureSpec("exposure_key_ev", FAMILY, EV,
                f"log2(exp(mean(ln({KEY_DELTA:g} + Y_linear))) / {MID_GREY}): log-average linear luminance "
                "relative to mid-grey; bounded below by log2(1e-4/0.18) ~ -10.8."),
    FeatureSpec("hist_entropy", FAMILY, BITS, "Shannon entropy of the 256-bin histogram of rounded Y'."),
    FeatureSpec("hist_skewness", FAMILY, DIMENSIONLESS,
                f"Third central moment of Y' / (variance + {VARIANCE_FLOOR:g})^1.5."),
    FeatureSpec("hist_occupied_fraction", FAMILY, FRACTION, "Fraction of the 256 Y' levels that occur."),
    FeatureSpec("region_lum_tile_min", FAMILY, LUMA, "Minimum mean Y' over a 4x4 grid of tiles."),
    FeatureSpec("region_lum_tile_max", FAMILY, LUMA, "Maximum mean Y' over a 4x4 grid of tiles."),
    FeatureSpec("region_lum_tile_std", FAMILY, LUMA, "Standard deviation of tile mean Y' over a 4x4 grid."),
    FeatureSpec("region_highlight_clip_tile_max", FAMILY, FRACTION,
                "Maximum over 4x4 tiles of the tile's highlight-clip fraction (localized clipping)."),
    FeatureSpec("region_shadow_clip_tile_max", FAMILY, FRACTION,
                "Maximum over 4x4 tiles of the tile's shadow-clip fraction (localized crushed shadows)."),
)


def compute(ctx: AnalysisContext) -> dict[str, float]:
    luma = ctx.luma
    q = ctx.luma_percentiles
    channel_max = ctx.channel_max
    shadow = channel_max <= SHADOW_CLIP_LEVEL  # all channels <= level  <=>  their maximum is
    highlight = channel_max >= HIGHLIGHT_CLIP_LEVEL  # any channel >= level  <=>  the maximum is
    key = float(np.exp(np.mean(np.log(KEY_DELTA + ctx.linear_luminance))))

    counts = np.bincount(ctx.luma_u8.ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    centred = luma - luma.mean()
    centred_sq = centred * centred  # explicit products: much faster than ** on large arrays
    variance = float(centred_sq.mean())
    third_moment = float((centred_sq * centred).mean())

    height, width = ctx.shape
    tiles = tile_bounds(height, width, TILE_GRID)
    tile_means = np.array([luma[rows, cols].mean() for rows, cols in tiles])
    return {
        "lum_mean": float(luma.mean()),
        "lum_median": q[50],
        "lum_p01": q[1],
        "lum_p05": q[5],
        "lum_p25": q[25],
        "lum_p75": q[75],
        "lum_p95": q[95],
        "lum_p99": q[99],
        "lum_dark_fraction": float(np.mean(luma < DARK_LEVEL)),
        "lum_bright_fraction": float(np.mean(luma > BRIGHT_LEVEL)),
        "exposure_shadow_clip_fraction": float(shadow.mean()),
        "exposure_highlight_clip_fraction": float(highlight.mean()),
        "exposure_key_ev": float(np.log2(key / MID_GREY)),
        "hist_entropy": float(-(probabilities * np.log2(probabilities)).sum()),
        "hist_skewness": third_moment / (variance + VARIANCE_FLOOR) ** 1.5,
        "hist_occupied_fraction": float(np.count_nonzero(counts)) / 256.0,
        "region_lum_tile_min": float(tile_means.min()),
        "region_lum_tile_max": float(tile_means.max()),
        "region_lum_tile_std": float(tile_means.std()),
        "region_highlight_clip_tile_max": max(float(highlight[rows, cols].mean()) for rows, cols in tiles),
        "region_shadow_clip_tile_max": max(float(shadow[rows, cols].mean()) for rows, cols in tiles),
    }

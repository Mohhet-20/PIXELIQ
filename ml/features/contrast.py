"""Global and local contrast measurements on Y'.

Global contrast: RMS (standard deviation) and robust percentile ranges that ignore the extreme 1-5 %
of pixels (specular highlights, small black areas). The Michelson-style ratio expresses the robust
range relative to the mean level, so a dim image with a given range counts as higher contrast than a
bright one. Local contrast is the mean standard deviation in 7x7 neighbourhoods: it falls under blur
and haze even when the global range is unchanged.
"""

from __future__ import annotations

import cv2
import numpy as np

from ml.features.context import BORDER_MODE, F64, AnalysisContext
from ml.features.spec import LUMA, RATIO, FeatureSpec

FAMILY = "contrast"
LOCAL_WINDOW = 7
MICHELSON_STABILIZER = 1.0  # luma; keeps the ratio finite for an all-black image

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("contrast_rms", FAMILY, LUMA, "Standard deviation of Y' (RMS contrast)."),
    FeatureSpec("contrast_range_p05_p95", FAMILY, LUMA, "95th minus 5th percentile of Y'."),
    FeatureSpec("contrast_range_p01_p99", FAMILY, LUMA, "99th minus 1st percentile of Y'."),
    FeatureSpec("contrast_michelson_p05_p95", FAMILY, RATIO,
                f"(p95 - p05) / (p95 + p05 + {MICHELSON_STABILIZER:g}) of Y' (robust Michelson contrast)."),
    FeatureSpec("contrast_local_mean", FAMILY, LUMA,
                f"Mean over pixels of the Y' standard deviation in a {LOCAL_WINDOW}x{LOCAL_WINDOW} window."),
)


def local_std(luma: F64, window: int = LOCAL_WINDOW) -> F64:
    """Per-pixel standard deviation over a ``window`` x ``window`` neighbourhood (reflected borders)."""
    centred = luma - luma.mean()  # centring reduces cancellation in E[x^2] - E[x]^2
    mean = cv2.boxFilter(centred, cv2.CV_64F, (window, window), borderType=BORDER_MODE)
    mean_sq = cv2.boxFilter(centred * centred, cv2.CV_64F, (window, window), borderType=BORDER_MODE)
    deviation: F64 = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))  # clamp round-off below zero
    return deviation


def compute(ctx: AnalysisContext) -> dict[str, float]:
    luma = ctx.luma
    percentiles = ctx.luma_percentiles
    p01, p05, p95, p99 = percentiles[1], percentiles[5], percentiles[95], percentiles[99]
    return {
        "contrast_rms": float(luma.std()),
        "contrast_range_p05_p95": p95 - p05,
        "contrast_range_p01_p99": p99 - p01,
        "contrast_michelson_p05_p95": (p95 - p05) / (p95 + p05 + MICHELSON_STABILIZER),
        "contrast_local_mean": float(local_std(luma).mean()),
    }

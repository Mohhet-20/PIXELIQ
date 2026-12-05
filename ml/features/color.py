"""Colour measurements on the gamma-encoded RGB values.

Exposure changes desaturate (overexposure pushes channels to white) and corruption can remove a
channel; colour statistics give a model the context to tell those apart from naturally muted scenes.
For grayscale content every feature here is 0, which is the true value (no chroma), not a fill value.
"""

from __future__ import annotations

import cv2
import numpy as np

from ml.features.context import AnalysisContext
from ml.features.spec import FRACTION, LUMA, RATIO, FeatureSpec

FAMILY = "color"
CAST_STABILIZER = 1.0  # per-channel offset so an all-black image has neutral chromaticity

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("color_saturation_mean", FAMILY, FRACTION, "Mean HSV saturation (max-min)/max, 0 where max = 0."),
    FeatureSpec("color_saturation_std", FAMILY, FRACTION, "Standard deviation of HSV saturation."),
    FeatureSpec("color_colorfulness", FAMILY, LUMA,
                "Hasler & Suesstrunk (2003): sqrt(sd_rg^2 + sd_yb^2) + 0.3 sqrt(mean_rg^2 + mean_yb^2), "
                "rg = R - G, yb = (R + G)/2 - B."),
    FeatureSpec("color_cast", FAMILY, RATIO,
                "Euclidean distance of the mean chromaticity ((mean_c + 1) / sum(mean + 1)) from neutral "
                "(1/3, 1/3, 1/3); gray-world colour cast."),
)


def _mean_std(plane: np.ndarray) -> tuple[float, float]:
    """Mean and population standard deviation (OpenCV accumulates in double precision)."""
    mean, std = cv2.meanStdDev(plane)
    return float(mean[0, 0]), float(std[0, 0])


def compute(ctx: AnalysisContext) -> dict[str, float]:
    red, green, blue = (plane.astype(np.float32) for plane in cv2.split(ctx.rgb))  # exact for 8-bit values
    saturation = cv2.cvtColor(ctx.rgb, cv2.COLOR_RGB2HSV_FULL)[:, :, 1]
    rg = red - green
    yb = 0.5 * (red + green) - blue  # multiples of 0.5 below 512: exact in float32
    rg_mean, rg_std = _mean_std(rg)
    yb_mean, yb_std = _mean_std(yb)
    sat_mean, sat_std = _mean_std(saturation)
    colorfulness = float(np.hypot(rg_std, yb_std) + 0.3 * np.hypot(rg_mean, yb_mean))
    means = np.array(cv2.mean(ctx.rgb)[:3], dtype=np.float64) + CAST_STABILIZER
    chromaticity = means / means.sum()
    return {
        "color_saturation_mean": sat_mean / 255.0,
        "color_saturation_std": sat_std / 255.0,
        "color_colorfulness": colorfulness,
        "color_cast": float(np.linalg.norm(chromaticity - 1.0 / 3.0)),
    }

"""JPEG-style blocking measured from pixels only (no container or quantization-table metadata).

Block-transform codecs quantize each 8x8 block independently, which leaves small steps at block
boundaries. Let D(c) be the mean over rows of |Y'(r, c+1) - Y'(r, c)|. On an 8x8 grid the boundary
columns all share one phase c mod 8. The horizontal blockiness is

    B_h = (max_p M(p) + s) / (mean_{q != p*} M(q) + s),   M(p) = mean of D(c) over c with c mod 8 == p,

with s = 0.1 luma, and analogously B_v for rows. Taking the maximum over phases makes the measure
independent of where the grid starts (cropping, EXIF rotation). Without blocking all phases are alike
and B is close to 1; a constant image gives exactly 1.

The measurement runs on the native-resolution image (central crop of at most 2048 px per side, origin
on the 8-px grid), because resampling destroys the 8-px periodicity. Consequently it detects blocking
only when the image was not resized after compression.

Ringing (oscillation next to edges) is not measured. Without a reference image, codec ringing is hard to
separate from sharp natural edges, fine texture and noise, and no ringing score was validated for this
project, so none is included.
"""

from __future__ import annotations

import numpy as np

from ml.features.context import F64, AnalysisContext
from ml.features.spec import RATIO, FeatureSpec

FAMILY = "compression"
BLOCK = 8
STABILIZER = 0.1  # luma

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("compression_blockiness_h", FAMILY, RATIO,
                "(max over the 8 column phases of mean |horizontal neighbour difference| + 0.1) / (mean of the other "
                "7 phases + 0.1): 8-px grid-boundary periodicity at vertical boundaries."),
    FeatureSpec("compression_blockiness_v", FAMILY, RATIO,
                "(max over the 8 row phases of mean |vertical neighbour difference| + 0.1) / (mean of the other "
                "7 phases + 0.1): 8-px grid-boundary periodicity at horizontal boundaries."),
    FeatureSpec("compression_blockiness_mean", FAMILY, RATIO, "Mean of the horizontal and vertical blockiness."),
)


def blockiness_from_profile(steps: F64, block: int = BLOCK) -> float:
    """Blockiness of a 1-D profile of mean neighbour differences (index = position of the step)."""
    usable = (steps.size // block) * block
    if usable < 2 * block:
        raise ValueError("blockiness needs at least two blocks along each axis")
    phase_means = steps[:usable].reshape(-1, block).mean(axis=0)
    peak = int(np.argmax(phase_means))
    others = np.delete(phase_means, peak).mean()
    return float((phase_means[peak] + STABILIZER) / (others + STABILIZER))


def directional_blockiness(luma: F64, axis: int, block: int = BLOCK) -> float:
    """Blockiness along ``axis`` (1: differences between columns, 0: between rows)."""
    return blockiness_from_profile(np.abs(np.diff(luma, axis=axis)).mean(axis=1 - axis), block)


def compute(ctx: AnalysisContext) -> dict[str, float]:
    if ctx.native_is_analysis:  # reuse the difference images the corruption family also needs
        horizontal = blockiness_from_profile(ctx.abs_dx.mean(axis=0))
        vertical = blockiness_from_profile(ctx.abs_dy.mean(axis=1))
    else:
        horizontal = directional_blockiness(ctx.native_luma_crop, axis=1)
        vertical = directional_blockiness(ctx.native_luma_crop, axis=0)
    return {
        "compression_blockiness_h": horizontal,
        "compression_blockiness_v": vertical,
        "compression_blockiness_mean": 0.5 * (horizontal + vertical),
    }

"""Pixel-level structural damage measurements (images that decoded, but whose content is damaged).

Files that cannot be decoded never reach this module: they are rejected during preprocessing with an
explicit error code. What remains are decodable images with damaged content, e.g. a partially
transferred JPEG decoded by a tolerant decoder (missing area filled with a constant), lost or garbage
rows, misplaced blocks, or a missing colour channel. Damage of this kind is structural: it creates
perfectly uniform rows/blocks, abrupt row-to-row changes that photographs rarely contain, or a colour
channel that is zero where the scene is not dark.

Uniform rows and blocks also occur legitimately (clipped sky, black borders), which is why the
mid-tone variants exclude regions near black or white. Rows are analysed because decoders fill missing
data in scan order (top to bottom); damage that is purely column-wise is only seen by the jump ratios.
"""

from __future__ import annotations

import numpy as np

from ml.features.context import F64, AnalysisContext, cell_means
from ml.features.spec import FRACTION, RATIO, FeatureSpec

FAMILY = "corruption"
UNIFORM_STD = 1.0  # luma; a row or block with less spread is treated as constant
MIDTONE_LOW, MIDTONE_HIGH = 16.0, 239.0
BLOCK = 8
DEAD_CHANNEL_LEVEL = 2
NON_DARK_LEVEL = 32.0
JUMP_STABILIZER = 1.0  # luma

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("corrupt_uniform_row_fraction", FAMILY, FRACTION,
                f"Fraction of rows whose Y' standard deviation is < {UNIFORM_STD:g}."),
    FeatureSpec("corrupt_uniform_midtone_row_fraction", FAMILY, FRACTION,
                f"Fraction of rows that are uniform and have mean Y' in [{MIDTONE_LOW:g}, {MIDTONE_HIGH:g}]."),
    FeatureSpec("corrupt_longest_uniform_run", FAMILY, FRACTION,
                "Longest run of consecutive uniform rows divided by the image height."),
    FeatureSpec("corrupt_constant_block_fraction", FAMILY, FRACTION,
                f"Fraction of {BLOCK}x{BLOCK} blocks whose Y' standard deviation is < {UNIFORM_STD:g}."),
    FeatureSpec("corrupt_constant_midtone_block_fraction", FAMILY, FRACTION,
                f"Fraction of {BLOCK}x{BLOCK} blocks that are constant with mean Y' in "
                f"[{MIDTONE_LOW:g}, {MIDTONE_HIGH:g}]."),
    FeatureSpec("corrupt_row_jump_ratio", FAMILY, RATIO,
                "max_r d(r) / (median_r d(r) + 1), d(r) = mean |Y'(r+1, c) - Y'(r, c)| over columns."),
    FeatureSpec("corrupt_col_jump_ratio", FAMILY, RATIO,
                "Same as corrupt_row_jump_ratio for differences between neighbouring columns."),
    FeatureSpec("corrupt_row_activity_jump_ratio", FAMILY, RATIO,
                "max_r |a(r+1) - a(r)| / (median_r a(r) + 1), a(r) = mean |Y'(r, c+1) - Y'(r, c)| "
                "(abrupt change of within-row detail, e.g. a band of garbage data)."),
    FeatureSpec("corrupt_dead_channel_fraction", FAMILY, FRACTION,
                f"Max over R, G, B of the fraction of pixels with Y' >= {NON_DARK_LEVEL:g} whose channel is "
                f"<= {DEAD_CHANNEL_LEVEL}."),
)


def _longest_true_run(flags: np.ndarray) -> int:
    longest = current = 0
    for flag in flags.tolist():
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def _jump_ratio(profile: F64) -> float:
    return float(profile.max()) / (float(np.median(profile)) + JUMP_STABILIZER)


def compute(ctx: AnalysisContext) -> dict[str, float]:
    luma = ctx.luma
    height = luma.shape[0]
    row_std, row_mean = luma.std(axis=1), luma.mean(axis=1)
    uniform = row_std < UNIFORM_STD
    midtone_rows = uniform & (row_mean >= MIDTONE_LOW) & (row_mean <= MIDTONE_HIGH)

    block_mean = cell_means(luma, BLOCK)
    block_std = np.sqrt(np.maximum(cell_means(luma * luma, BLOCK) - block_mean**2, 0.0))
    constant = block_std < UNIFORM_STD
    midtone_blocks = constant & (block_mean >= MIDTONE_LOW) & (block_mean <= MIDTONE_HIGH)

    row_steps = ctx.abs_dy.mean(axis=1)
    col_steps = ctx.abs_dx.mean(axis=0)
    activity = ctx.abs_dx.mean(axis=1)
    activity_jump = float(np.abs(np.diff(activity)).max()) / (float(np.median(activity)) + JUMP_STABILIZER)

    non_dark = luma >= NON_DARK_LEVEL
    dead = max(float(np.mean((ctx.rgb[:, :, c] <= DEAD_CHANNEL_LEVEL) & non_dark)) for c in range(3))
    return {
        "corrupt_uniform_row_fraction": float(uniform.mean()),
        "corrupt_uniform_midtone_row_fraction": float(midtone_rows.mean()),
        "corrupt_longest_uniform_run": _longest_true_run(uniform) / height,
        "corrupt_constant_block_fraction": float(constant.mean()),
        "corrupt_constant_midtone_block_fraction": float(midtone_blocks.mean()),
        "corrupt_row_jump_ratio": _jump_ratio(row_steps),
        "corrupt_col_jump_ratio": _jump_ratio(col_steps),
        "corrupt_row_activity_jump_ratio": activity_jump,
        "corrupt_dead_channel_fraction": dead,
    }

"""Regional measurement maps: the Phase 2 tile measurements, per tile instead of aggregated.

The Phase 2 feature engine already measures a 4x4 grid of tiles and keeps only aggregates (for example
``sharp_tile_min`` or ``region_highlight_clip_tile_max``). This module returns the per-tile values, computed
with the same helpers and constants, so that the minimum, maximum or median of a map equals the corresponding
model feature exactly (``ml/tests/test_regional.py``).

These maps are **measurements**, not model outputs. They are not inputs to the model, they do not change the
60-feature schema or its fingerprint, and they are not a learned localisation of defects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.features.context import IMMERKAER_FACTOR, PERCENTILE_METHOD, AnalysisContext, cell_means, tile_bounds
from ml.features.exposure import HIGHLIGHT_CLIP_LEVEL, SHADOW_CLIP_LEVEL
from ml.features.exposure import TILE_GRID as EXPOSURE_GRID
from ml.features.noise import CELL, FLAT_PERCENTILE
from ml.features.sharpness import TILE_GRID as SHARPNESS_GRID
from ml.features.sharpness import laplacian_variance

GRID = 4
assert GRID == SHARPNESS_GRID == EXPOSURE_GRID, "regional maps must use the feature engine's tile grid"


@dataclass(frozen=True)
class MapSpec:
    name: str
    unit: str
    description: str
    feature_link: str  # how the map relates to the 60 model features


MAP_SPECS: tuple[MapSpec, ...] = (
    MapSpec("sharpness", "luma²", "Laplacian variance of Y' in the tile (high-frequency detail).",
            "min / median / max over tiles = sharp_tile_min / sharp_tile_median / sharp_tile_max"),
    MapSpec("brightness", "luma", "Mean Y' (0-255) of the tile.",
            "min / max / std over tiles = region_lum_tile_min / region_lum_tile_max / region_lum_tile_std"),
    MapSpec("highlight_clip", "fraction",
            f"Fraction of the tile's pixels with at least one channel >= {HIGHLIGHT_CLIP_LEVEL}.",
            "max over tiles = region_highlight_clip_tile_max"),
    MapSpec("shadow_clip", "fraction",
            f"Fraction of the tile's pixels whose R, G and B are all <= {SHADOW_CLIP_LEVEL}.",
            "max over tiles = region_shadow_clip_tile_max"),
    MapSpec("noise", "luma",
            f"Noise estimate in the tile's flattest areas: {FLAT_PERCENTILE:g}th percentile of the Immerkaer sigma "
            f"over its {CELL}x{CELL} cells (as noise_sigma_flat_p10, but per tile).",
            "per-tile version of noise_sigma_flat_p10 (not an aggregate of it)"),
)
MAP_NAMES: tuple[str, ...] = tuple(spec.name for spec in MAP_SPECS)


@dataclass(frozen=True)
class RegionalMaps:
    """Row-major GRID x GRID values per map, and each tile's bounds (x0, y0, x1, y1) in analysis pixels."""

    grid: int
    width: int
    height: int
    tiles: tuple[tuple[int, int, int, int], ...]
    values: dict[str, tuple[float, ...]]


def regional_maps(ctx: AnalysisContext) -> RegionalMaps:
    """Per-tile measurements of one image at analysis resolution."""
    height, width = ctx.shape
    bounds = tile_bounds(height, width, GRID)
    luma = ctx.luma
    channel_max = ctx.channel_max
    highlight = channel_max >= HIGHLIGHT_CLIP_LEVEL
    shadow = channel_max <= SHADOW_CLIP_LEVEL
    response = ctx.immerkaer_luma

    def tile_noise(rows: slice, cols: slice) -> float:
        cells = cell_means(response[rows, cols], CELL)
        if cells.size == 0:  # a tile smaller than one cell (only for images near the minimum size)
            cells = np.array([float(response[rows, cols].mean())])
        return IMMERKAER_FACTOR * float(np.percentile(cells, FLAT_PERCENTILE, method=PERCENTILE_METHOD))

    values = {
        "sharpness": tuple(laplacian_variance(luma[rows, cols]) for rows, cols in bounds),
        "brightness": tuple(float(luma[rows, cols].mean()) for rows, cols in bounds),
        "highlight_clip": tuple(float(highlight[rows, cols].mean()) for rows, cols in bounds),
        "shadow_clip": tuple(float(shadow[rows, cols].mean()) for rows, cols in bounds),
        "noise": tuple(tile_noise(rows, cols) for rows, cols in bounds),
    }
    tiles = tuple((int(cols.start), int(rows.start), int(cols.stop), int(rows.stop)) for rows, cols in bounds)
    return RegionalMaps(grid=GRID, width=width, height=height, tiles=tiles,
                        values={name: tuple(v + 0.0 for v in vals) for name, vals in values.items()})

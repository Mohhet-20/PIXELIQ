"""Noise measurements designed so that image texture is not automatically counted as noise.

* ``noise_sigma_global``: Immerkaer (1996) estimator over the whole image. The operator cancels
  constant and linear structure (and pure horizontal/vertical stripes), but fine diagonal texture still
  raises it, so it is kept as a texture-sensitive reference.
* ``noise_sigma_flat_p10`` / ``noise_sigma_cells_p50``: the Immerkaer response averaged in 16x16 cells;
  the 10th percentile comes from the most texture-free cells, so it measures noise wherever an image has
  some smooth area. On an image that is textured everywhere it is still an upper bound, not a pure
  noise estimate.
* ``noise_mad_residual``: a robust (median absolute deviation) estimate of the 3x3-median residual in
  the 25 % of pixels with the lowest gradient magnitude, i.e. again restricted to smooth areas. It is
  proportional to, not calibrated as, the noise standard deviation.
* ``noise_impulse_fraction``: isolated pixels, brighter or darker than *all eight* neighbours by more than
  48 levels: the signature of impulse (salt-and-pepper, hot/dead pixel) noise. Lines and edges always have
  similar neighbours along them, so fine detail rarely qualifies. (An earlier definition, |Y' - median3x3|
  > 64, counted fine high-contrast detail as impulses; see docs/feature-extraction.md section 8.)
* ``noise_chroma_sigma_flat``: the flat-cell estimate on the colour-difference planes R'-Y' and B'-Y'
  (mean of the two); 0 for grayscale content, where chroma noise is not applicable but well defined.
"""

from __future__ import annotations

import cv2
import numpy as np

from ml.features.context import (
    BORDER_MODE,
    F64,
    IMMERKAER_FACTOR,
    PERCENTILE_METHOD,
    AnalysisContext,
    cell_means,
    immerkaer_response,
)
from ml.features.spec import FRACTION, LUMA, FeatureSpec

FAMILY = "noise"
CELL = 16
FLAT_PERCENTILE = 10.0
LOW_GRADIENT_QUANTILE = 25.0
MAD_TO_SIGMA = 1.4826  # MAD of a Gaussian times this equals its standard deviation
IMPULSE_LEVEL = 48.0  # luma; about 19 % of the range
_NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("noise_sigma_global", FAMILY, LUMA,
                "Immerkaer (1996) noise sigma of Y': sqrt(pi/2) / 6 * mean |Immerkaer response|."),
    FeatureSpec("noise_sigma_flat_p10", FAMILY, LUMA,
                f"10th percentile over {CELL}x{CELL} cells of the per-cell Immerkaer sigma (flattest cells)."),
    FeatureSpec("noise_sigma_cells_p50", FAMILY, LUMA,
                f"Median over {CELL}x{CELL} cells of the per-cell Immerkaer sigma."),
    FeatureSpec("noise_mad_residual", FAMILY, LUMA,
                "1.4826 * MAD of (Y' - median3x3(Y')) over pixels at or below the 25th percentile of "
                "gradient magnitude."),
    FeatureSpec("noise_impulse_fraction", FAMILY, FRACTION,
                f"Fraction of pixels whose Y' exceeds the maximum, or is below the minimum, of its 8 neighbours "
                f"by more than {IMPULSE_LEVEL:g} (isolated impulses)."),
    FeatureSpec("noise_chroma_sigma_flat", FAMILY, LUMA,
                "Mean of the flat-cell (p10) Immerkaer sigma of R'-Y' and B'-Y'."),
)


def flat_cell_sigma(plane: F64, response: F64 | None = None, percentile: float = FLAT_PERCENTILE) -> float:
    """Percentile of per-cell Immerkaer sigma estimates. Images are >= 64 px, so cells always exist."""
    response = immerkaer_response(plane) if response is None else response
    return IMMERKAER_FACTOR * float(np.percentile(cell_means(response, CELL), percentile, method=PERCENTILE_METHOD))


def impulse_fraction(luma: F64, level: float = IMPULSE_LEVEL) -> float:
    """Share of pixels that are isolated extremes relative to all eight neighbours."""
    neighbour_max = cv2.dilate(luma, _NEIGHBOURS, borderType=BORDER_MODE)
    neighbour_min = cv2.erode(luma, _NEIGHBOURS, borderType=BORDER_MODE)
    return float(np.mean((luma > neighbour_max + level) | (luma < neighbour_min - level)))


def _mad_low_gradient(residual: F64, gradient: F64) -> float:
    selected = residual[gradient <= np.percentile(gradient, LOW_GRADIENT_QUANTILE, method=PERCENTILE_METHOD)]
    return MAD_TO_SIGMA * float(np.median(np.abs(selected - np.median(selected))))


def compute(ctx: AnalysisContext) -> dict[str, float]:
    response = ctx.immerkaer_luma
    cells = IMMERKAER_FACTOR * cell_means(response, CELL)
    residual = ctx.median_residual
    channels = ctx.rgb.astype(np.float64)
    chroma = 0.5 * (flat_cell_sigma(channels[:, :, 0] - ctx.luma) + flat_cell_sigma(channels[:, :, 2] - ctx.luma))
    return {
        "noise_sigma_global": IMMERKAER_FACTOR * float(response.mean()),
        "noise_sigma_flat_p10": float(np.percentile(cells, FLAT_PERCENTILE, method=PERCENTILE_METHOD)),
        "noise_sigma_cells_p50": float(np.median(cells)),
        "noise_mad_residual": _mad_low_gradient(residual, ctx.gradient_magnitude),
        "noise_impulse_fraction": impulse_fraction(ctx.luma),
        "noise_chroma_sigma_flat": chroma,
    }

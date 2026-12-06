"""How coarsely an uploaded JPEG was quantised, compared with the JPEG qualities the model was trained on.

The training data were compressed with OpenCV's libjpeg encoder, whose quantisation tables are the standard
IJG tables scaled by the quality setting. ``ml/configs/dataset.toml`` labels quality 88-100 as no compression
and 3-45 as compression (mild 30-45, moderate 15-29, severe 3-14); qualities 46-87 never occurred.

A JPEG file stores its quantisation tables, so how coarse they are is read from the upload itself, not guessed.
The *quality number* is only an estimate: the IJG quality whose luminance table has the closest mean. Encoders
that use other tables (many cameras and apps) have no exact IJG quality. The comparison with training is made
on the mean luminance quantiser, which is defined for any table.

This module reads the file header only; it does not change the pixels, the features or any prediction.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

# ml/configs/dataset.toml, [bands.jpeg_quality]: none = [88, 101), mild = [30, 46). Checked by a test.
TRAINING_NONE_MIN_QUALITY = 88
TRAINING_COMPRESSED_MAX_QUALITY = 45

# IJG standard luminance table (ITU-T T.81 Annex K), the table libjpeg scales by quality.
IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                     92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def ijg_luma_mean(quality: int) -> float:
    """Mean of the libjpeg (baseline) luminance table at ``quality`` (1-100)."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality  # integer arithmetic, as in jcparam.c
    table = (IJG_LUMA.astype(np.int64) * scale + 50) // 100
    return float(np.clip(table, 1, 255).mean())


_IJG_MEANS = {quality: ijg_luma_mean(quality) for quality in range(1, 101)}
GAP_LOW_MEAN = _IJG_MEANS[TRAINING_NONE_MIN_QUALITY]  # coarser than this: below the "none" band
GAP_HIGH_MEAN = _IJG_MEANS[TRAINING_COMPRESSED_MAX_QUALITY]  # finer than this: above the compressed bands


@dataclass(frozen=True)
class JpegQuantisation:
    luma_mean: float
    estimated_quality: int
    between_training_bands: bool


def read_quantisation(data: bytes) -> JpegQuantisation | None:
    """The upload's luminance quantisation, or None for a non-JPEG or a JPEG without readable tables."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                return None
            tables = getattr(image, "quantization", None)
            if not tables or 0 not in tables:
                return None
            mean = float(np.mean(np.asarray(tables[0], dtype=np.float64)))
    except (OSError, ValueError, SyntaxError):
        return None
    estimated = min(_IJG_MEANS, key=lambda quality: (abs(_IJG_MEANS[quality] - mean), -quality))
    return JpegQuantisation(luma_mean=mean, estimated_quality=estimated,
                            between_training_bands=GAP_LOW_MEAN < mean < GAP_HIGH_MEAN)

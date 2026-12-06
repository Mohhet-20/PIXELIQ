"""Limitation statements shown with every result. Each is backed by a committed report.

Sources: ``ml/reports/test_evaluation.md`` (presence and quality, evaluation 1), ``ml/reports/test_evaluation_2.md``
(severity, evaluation 2, a declared extension on the same test split) and ``docs/model-training.md`` §7 and §10.
All figures are on synthetic degradations; none establishes real-world accuracy.
"""

from __future__ import annotations

GENERAL_NOTES: tuple[str, ...] = (
    "The models were trained and evaluated on synthetic degradations of curated photographs. Accuracy on "
    "real-world images has not been established.",
    "Presence and quality probabilities were calibrated on synthetic validation data. Severity scores are not "
    "calibrated: read them as a ranking of levels, not as probabilities.",
    "Presence and severity come from separate models and can disagree. Both are shown unchanged.",
    "The out-of-distribution status is a rule on training feature ranges, not a probability. It does not "
    "catch unfamiliar degradations: haze, colour casts, vignetting, gamma changes and WebP compression applied "
    "to validation images were all reported as supported (ml/reports/stress_test.md).",
)

# Added to the compression result when the upload's JPEG quality lies between the training bands
# (reliability condition "jpeg_quality_between_training_bands"; ml/reports/jpeg_reliability.md).
JPEG_GAP_COMPRESSION_NOTE = (
    "This file's JPEG quality lies in the 46-87 range that training never contained, so this compression "
    "probability is extrapolated: on validation images re-encoded at such qualities, the share detected varied "
    "widely with quality and upload size (ml/reports/jpeg_reliability.md). Read it as uncertain."
)

DEFECT_LIMITATIONS: dict[str, tuple[str, ...]] = {
    "blur": (
        "Sharpness is measured globally: shallow depth of field, smooth subjects or deliberately soft images "
        "can read as blur.",
        "On the synthetic test split, motion blur was detected less often (recall 0.86) than Gaussian or "
        "defocus blur (1.00).",
        "Blur severity is weak: moderate blur was recognised as moderate in 36 % of test cases.",
    ),
    "underexposure": (
        "Training photographs were screened to be well exposed; intentionally dark (low-key) photographs are "
        "likely to be flagged.",
    ),
    "overexposure": (
        "Training photographs were screened to be well exposed; intentionally bright (high-key) photographs are "
        "likely to be flagged. The head fired on 7 % of benign test images.",
        "Overexposure severity is weak for mild and moderate levels (test F1 0.49 and 0.44).",
    ),
    "noise": (
        "Noise is estimated in flat areas; fine texture can raise the estimate.",
        "The noise head fired on 11 % of JPEG-compressed test images that had no added noise.",
    ),
    "compression": (
        "Blockiness measures structure on an 8-pixel grid; it is evidence of block artifacts, not proof that "
        "the file was JPEG-compressed.",
        "Training covered JPEG quality 3-45 (compressed) and 88 or above (labelled none); qualities 46-87 never "
        "occurred, so behaviour on moderate compression is unknown.",
    ),
    "corruption": (
        "Corruption measurements react to natural content such as smooth skies, water, horizons and facades. "
        "The head fired on 2 % of clean test images and 8 % of clean validation images.",
        "Natural causes seen on real photographs: strongly saturated colours (a channel near zero reads as a "
        "dropped channel), large uniform black or white areas such as a dark surround (read as lost bands), and "
        "photographs of screens with moire (abrupt changes of detail between rows). 'Sensitivity to the "
        "evidence' shows which measurement drove this result (docs/real-world-evaluation.md).",
        "Block-shuffle damage was the hardest case (test recall 0.68).",
    ),
}

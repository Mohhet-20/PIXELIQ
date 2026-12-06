"""Regional flags: thresholds on per-tile measurements, derived from clean training images only.

A *regional flag* marks a tile whose measurement is more extreme than the corresponding tile extreme of 99 %
of clean training images (images with no applied degradation, train split). For a "low" rule the image-level
statistic is the minimum over the 16 tiles, for a "high" rule the maximum; the threshold is its 1st or 99th
percentile over the clean training images. By construction each rule flags at most 1 % of clean training
images; the validation split measures how often it flags clean and degraded images there.

Flags are measurement outliers relative to clean training data. They are not model detections, they do not
prove a defect (a dark doorway or a white sky can be flagged), and they do not change any model output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

REGIONAL_REFERENCE_FORMAT_VERSION = "1.0"
CLEAN_TRAIN_QUANTILE = 0.01  # per-rule share of clean training images allowed above (below) the threshold


@dataclass(frozen=True)
class Rule:
    name: str
    map: str
    direction: Literal["low", "high"]
    label: str
    related_defects: tuple[str, ...]


RULES: tuple[Rule, ...] = (
    Rule("low_detail", "sharpness", "low", "Very little fine detail in this region", ("blur",)),
    Rule("dark_region", "brightness", "low", "Region much darker than in clean training images", ("underexposure",)),
    Rule("bright_region", "brightness", "high", "Region much brighter than in clean training images",
         ("overexposure",)),
    Rule("clipped_highlights", "highlight_clip", "high", "Large share of clipped highlights in this region",
         ("overexposure",)),
    Rule("crushed_shadows", "shadow_clip", "high", "Large share of crushed (pure black) shadows in this region",
         ("underexposure",)),
    Rule("noisy_region", "noise", "high", "Noise estimate in this region's flat areas is unusually high",
         ("noise",)),
)
RULES_BY_NAME = {rule.name: rule for rule in RULES}


def image_extreme(values: Sequence[float], direction: str) -> float:
    return float(min(values)) if direction == "low" else float(max(values))


def thresholds_from_clean(extremes: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Per rule, the 1st (low rules) or 99th (high rules) percentile of the clean images' tile extreme."""
    result = {}
    for rule in RULES:
        column = np.asarray(extremes[rule.name], dtype=np.float64)
        # An observed value on the safe side ("lower" / "higher"), so that at most the quantile share of clean
        # training images lies strictly beyond the threshold (interpolating would let slightly more through).
        if rule.direction == "low":
            result[rule.name] = float(np.quantile(column, CLEAN_TRAIN_QUANTILE, method="lower"))
        else:
            result[rule.name] = float(np.quantile(column, 1.0 - CLEAN_TRAIN_QUANTILE, method="higher"))
    return result


def flagged_tiles(maps: Mapping[str, Sequence[float]], thresholds: Mapping[str, float]) -> list[tuple[str, int]]:
    """(rule, tile index) for every tile beyond its rule's threshold (strict comparison)."""
    found = []
    for rule in RULES:
        threshold = thresholds[rule.name]
        for index, value in enumerate(maps[rule.map]):
            if (value < threshold) if rule.direction == "low" else (value > threshold):
                found.append((rule.name, index))
    return found


def flag_rates(extremes: Mapping[str, Sequence[float]], thresholds: Mapping[str, float]) -> dict[str, float]:
    """Share of images with at least one flagged tile, per rule and for any rule."""
    n = len(next(iter(extremes.values())))
    if n == 0:
        return {**{rule.name: 0.0 for rule in RULES}, "any": 0.0}
    any_flag = np.zeros(n, dtype=bool)
    rates = {}
    for rule in RULES:
        column = np.asarray(extremes[rule.name], dtype=np.float64)
        hit = column < thresholds[rule.name] if rule.direction == "low" else column > thresholds[rule.name]
        any_flag |= hit
        rates[rule.name] = round(float(hit.mean()), 4)
    rates["any"] = round(float(any_flag.mean()), 4)
    return rates

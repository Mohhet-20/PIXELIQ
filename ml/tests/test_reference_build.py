"""The serving feature reference: ranges and the choice of the out-of-distribution count threshold."""

from __future__ import annotations

import numpy as np

from ml.features.schema import FEATURE_NAMES
from ml.reference.build import RANGE_QUANTILES, choose_k, feature_ranges, outside_counts


def test_ranges_are_train_percentiles() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(size=(2000, len(FEATURE_NAMES)))
    ranges = feature_ranges(train)
    first = ranges[FEATURE_NAMES[0]]
    assert first["low"] == float(f"{np.quantile(train[:, 0], RANGE_QUANTILES[0]):.6g}")
    assert first["min"] <= first["low"] < first["median"] < first["high"] <= first["max"]
    counts = outside_counts(train, ranges)
    # By construction about 1 % of the values of each feature lie outside its range.
    assert abs(counts.mean() / len(FEATURE_NAMES) - 0.01) < 0.002


def test_choose_k_is_the_smallest_count_meeting_the_target() -> None:
    counts = np.array([0] * 900 + [1] * 50 + [2] * 30 + [5] * 15 + [9] * 5)
    rule = choose_k(counts, target_rate=0.01)
    assert rule["k"] == 6 and rule["validation_flag_rate"] == 0.005
    assert choose_k(counts, target_rate=0.03)["k"] == 3
    assert rule["validation_outside_count_distribution"]["5"] == 15

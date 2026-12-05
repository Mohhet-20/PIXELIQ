from __future__ import annotations

from typing import Any

import pytest

from ml.data_engineering.labeling import (
    DEFECTS,
    LabelError,
    defects_present,
    labels_from_operations,
    overall_quality,
    severity_from_value,
)

BAND = {"param": "sigma", "none": [0.0, 0.4], "mild": [1.0, 1.8], "moderate": [1.8, 3.5], "severe": [3.5, 8.0]}


@pytest.mark.parametrize("value,expected", [(0.0, 0), (0.39, 0), (1.0, 1), (1.79, 1), (1.8, 2), (3.49, 2),
                                            (3.5, 3), (7.99, 3)])
def test_severity_from_value_uses_half_open_bands(value: float, expected: int) -> None:
    assert severity_from_value(value, BAND) == expected


@pytest.mark.parametrize("value", [0.4, 0.7, 0.99, 8.0, 100.0, -1.0])
def test_dead_zone_and_out_of_range_values_are_rejected(value: float) -> None:
    with pytest.raises(LabelError):
        severity_from_value(value, BAND)


def _op(defect: str | None, severity: int | None) -> dict[str, Any]:
    return {"op": "x", "defect": defect, "params": {}, "severity": severity, "label_basis": None, "measured": {}}


def test_no_operations_means_all_none() -> None:
    assert labels_from_operations([]) == dict.fromkeys(DEFECTS, 0)


def test_labels_take_maximum_per_defect_and_ignore_geometry() -> None:
    labels = labels_from_operations([_op(None, None), _op("blur", 1), _op("noise", 2), _op("blur", 3)])
    assert labels["blur"] == 3 and labels["noise"] == 2
    assert labels["corruption"] == 0
    assert defects_present(labels) == ["blur", "noise"]


@pytest.mark.parametrize("op", [_op("blur", 4), _op("blur", None), _op("glare", 1)])
def test_invalid_operations_raise(op: dict[str, Any]) -> None:
    with pytest.raises(LabelError):
        labels_from_operations([op])


def _labels(**values: int) -> dict[str, int]:
    labels = dict.fromkeys(DEFECTS, 0)
    labels.update(values)
    return labels


@pytest.mark.parametrize("labels,expected", [
    (_labels(), "ACCEPTABLE"),
    (_labels(blur=1), "DEGRADED"),
    (_labels(noise=2), "DEGRADED"),
    (_labels(blur=1, noise=1, compression=1), "DEGRADED"),
    (_labels(blur=2, noise=1), "DEGRADED"),
    (_labels(blur=3), "DEFECTIVE"),
    (_labels(blur=2, noise=2), "DEFECTIVE"),
    (_labels(corruption=1), "DEFECTIVE"),
])
def test_overall_quality_rules(labels: dict[str, int], expected: str) -> None:
    assert overall_quality(labels) == expected

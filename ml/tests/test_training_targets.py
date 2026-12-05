"""Target construction and label-integrity checks (Phase 3)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from ml.data_engineering.labeling import defects_present, labels_from_operations, overall_quality
from ml.training.targets import DEFECTS, QUALITY_CLASSES, defect_targets, label_issues, quality_targets


def _sample(operations: list[dict[str, Any]], sample_id: str = "s-v00") -> dict[str, Any]:
    labels = labels_from_operations(operations)
    return {"sample_id": sample_id, "operations": operations, "labels": labels,
            "defects_present": defects_present(labels), "overall_quality": overall_quality(labels)}


def _op(defect: str | None, severity: int, op: str = "x") -> dict[str, Any]:
    return {"op": op, "defect": defect, "severity": severity}


CLEAN = _sample([])
BENIGN = _sample([_op("compression", 0), _op("underexposure", 0), _op(None, 0, "hflip")])
SINGLE = _sample([_op("blur", 2)])
COMPOUND = _sample([_op("blur", 1), _op("noise", 3), _op("compression", 2)])
CORRUPT = _sample([_op("corruption", 1)])


def test_defect_targets_for_clean_benign_single_and_compound_samples() -> None:
    targets = defect_targets([CLEAN, BENIGN, SINGLE, COMPOUND, CORRUPT])
    assert targets.shape == (5, len(DEFECTS)) and targets.dtype == np.int8
    assert targets[0].sum() == 0 and targets[1].sum() == 0  # clean and benign are negative everywhere
    assert targets[2].tolist() == [1, 0, 0, 0, 0, 0]
    assert targets[3].tolist() == [1, 0, 0, 1, 1, 0]  # compound keeps every positive
    assert targets[4].tolist() == [0, 0, 0, 0, 0, 1]
    assert not label_issues([CLEAN, BENIGN, SINGLE, COMPOUND, CORRUPT])


def test_quality_targets_follow_the_manifest_classes() -> None:
    samples = [CLEAN, SINGLE, COMPOUND, CORRUPT, _sample([_op("blur", 2), _op("noise", 2)])]
    expected = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE", "DEFECTIVE", "DEFECTIVE"]
    assert [s["overall_quality"] for s in samples] == expected
    assert [QUALITY_CLASSES[k] for k in quality_targets(samples)] == expected
    assert QUALITY_CLASSES == ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")


def _broken(mutate: Any) -> dict[str, Any]:
    sample = copy.deepcopy(SINGLE)
    mutate(sample)
    return sample


@pytest.mark.parametrize(("mutate", "code"), [
    (lambda s: s.pop("labels"), "missing_labels"),
    (lambda s: s["labels"].pop("noise"), "missing_labels"),
    (lambda s: s["labels"].update(scratches=1), "unknown_defect"),
    (lambda s: s["labels"].update(blur=4), "invalid_severity"),
    (lambda s: s["labels"].update(blur=True), "invalid_severity"),
    (lambda s: s.update(defects_present=["blur", "lens_flare"]), "unknown_defect"),
    (lambda s: s.update(defects_present=[]), "inconsistent_multilabel"),
    (lambda s: s.update(overall_quality="EXCELLENT"), "invalid_quality"),
    (lambda s: s.update(overall_quality="ACCEPTABLE"), "inconsistent_quality"),
    (lambda s: s["operations"][0].update(severity=3), "labels_disagree_with_operations"),
    (lambda s: s["operations"][0].update(defect="glare"), "invalid_operation"),
    (lambda s: s.pop("operations"), "missing_labels"),
])
def test_label_problems_are_reported_with_a_code(mutate: Any, code: str) -> None:
    issues = label_issues([CLEAN, _broken(mutate)])
    assert code in issues.counts, issues.as_dict()
    assert issues.counts[code] == 1 and issues.examples[code][0].startswith("s-v00")


def test_label_problems_are_counted_not_dropped() -> None:
    broken = [_broken(lambda s: s.update(overall_quality="EXCELLENT")) for _ in range(7)]
    issues = label_issues([CLEAN, *broken])
    assert issues.counts == {"invalid_quality": 7}
    assert len(issues.examples["invalid_quality"]) == 5  # examples are capped, counts are not

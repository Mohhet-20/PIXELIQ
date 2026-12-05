"""Training targets from the Phase 1 sample manifest, and label-integrity checks.

Targets are derived only from fields the dataset generator wrote (docs/dataset-engineering.md §6):

* **Defect presence** (multi-label, six binary targets in :data:`DEFECTS` order): ``labels[d] >= 1``, where
  ``labels[d] ∈ {0, 1, 2, 3}`` is the generator's severity. Compound samples are positive for every defect
  they contain. Clean samples and benign samples (operations at severity 0, e.g. JPEG quality 93) are negative
  for all six.
* **Defect severity** (six ordinal targets in :data:`DEFECTS` order): ``labels[d]`` itself, ``0`` none,
  ``1`` mild, ``2`` moderate, ``3`` severe. It is the maximum severity over the operations that produce ``d``
  (parameter band, or measured damaged fraction for corruption). Absent defects are ``0``; compound samples
  keep the severity of every defect they contain. Severity is never derived from a predicted probability.
* **Overall quality** (3 classes, :data:`QUALITY_CLASSES` order): the manifest's ``overall_quality``.

Before targets are used, every sample is checked for internal consistency: the severities must be what
``labeling.labels_from_operations`` derives from the recorded operations, ``defects_present`` must equal the
defects with severity >= 1, and ``overall_quality`` must equal ``labeling.overall_quality(labels)``. Problems
are collected per code with counts; nothing is dropped or repaired.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.labeling import (
    DEFECTS,
    OVERALL_CLASSES,
    SEVERITY_NAMES,
    LabelError,
    defects_present,
    labels_from_operations,
    overall_quality,
)

QUALITY_CLASSES: tuple[str, ...] = OVERALL_CLASSES
SEVERITY_LEVELS: tuple[int, ...] = (0, 1, 2, 3)
SEVERITY_LABELS: tuple[str, ...] = SEVERITY_NAMES
MAX_EXAMPLES = 5

__all__ = ["DEFECTS", "QUALITY_CLASSES", "SEVERITY_LABELS", "SEVERITY_LEVELS", "DataIntegrityError", "IssueLog",
           "defect_targets", "label_issues", "quality_targets", "severity_targets"]


@dataclass
class IssueLog:
    """Integrity problems grouped by code: total count plus a few example messages per code."""

    counts: dict[str, int] = field(default_factory=dict)
    examples: dict[str, list[str]] = field(default_factory=dict)

    def add(self, code: str, message: str) -> None:
        self.counts[code] = self.counts.get(code, 0) + 1
        bucket = self.examples.setdefault(code, [])
        if len(bucket) < MAX_EXAMPLES:
            bucket.append(message)

    def extend(self, other: IssueLog) -> None:
        for code, count in other.counts.items():
            self.counts[code] = self.counts.get(code, 0) + count
            bucket = self.examples.setdefault(code, [])
            bucket.extend(other.examples.get(code, [])[: MAX_EXAMPLES - len(bucket)])

    def __bool__(self) -> bool:
        return bool(self.counts)

    def summary(self) -> str:
        return "; ".join(f"{code}: {count} (e.g. {self.examples[code][0]})"
                         for code, count in sorted(self.counts.items()))

    def as_dict(self) -> dict[str, Any]:
        return {code: {"count": self.counts[code], "examples": self.examples[code]} for code in sorted(self.counts)}


class DataIntegrityError(ValueError):
    """Raised when the training data fails integrity checks. ``issues`` holds every problem found."""

    def __init__(self, issues: IssueLog) -> None:
        super().__init__(f"training data failed integrity checks: {issues.summary()}")
        self.issues = issues


def _sample_label_issues(sample: Mapping[str, Any], log: IssueLog) -> None:
    sid = str(sample.get("sample_id"))
    labels = sample.get("labels")
    if not isinstance(labels, Mapping):
        log.add("missing_labels", f"{sid}: no labels")
        return
    missing = [d for d in DEFECTS if d not in labels]
    unknown = sorted(set(labels) - set(DEFECTS))
    if missing:
        log.add("missing_labels", f"{sid}: no label for {missing}")
    if unknown:
        log.add("unknown_defect", f"{sid}: unknown defect label(s) {unknown}")
    bad = {d: v for d, v in labels.items() if not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3)}
    if bad:
        log.add("invalid_severity", f"{sid}: severities {bad}")
    if missing or unknown or bad:
        return

    present = sample.get("defects_present")
    if not isinstance(present, list):
        log.add("missing_labels", f"{sid}: no defects_present")
    else:
        unknown_present = sorted(set(present) - set(DEFECTS))
        if unknown_present:
            log.add("unknown_defect", f"{sid}: defects_present has unknown {unknown_present}")
        elif present != defects_present(labels):
            log.add("inconsistent_multilabel", f"{sid}: defects_present {present} != severities {dict(labels)}")

    quality = sample.get("overall_quality")
    if quality not in QUALITY_CLASSES:
        log.add("invalid_quality", f"{sid}: overall_quality {quality!r}")
    elif quality != overall_quality(labels):
        log.add("inconsistent_quality", f"{sid}: overall_quality {quality} != rule {overall_quality(labels)}")

    operations = sample.get("operations")
    if not isinstance(operations, list):
        log.add("missing_labels", f"{sid}: no operations")
        return
    try:
        derived = labels_from_operations(operations)
    except LabelError as exc:
        log.add("invalid_operation", f"{sid}: {exc}")
        return
    if derived != dict(labels):
        log.add("labels_disagree_with_operations", f"{sid}: labels {dict(labels)} != operations {derived}")


def label_issues(samples: Sequence[Mapping[str, Any]]) -> IssueLog:
    """Every label problem in ``samples`` (empty log if all are consistent)."""
    log = IssueLog()
    for sample in samples:
        _sample_label_issues(sample, log)
    return log


def defect_targets(samples: Sequence[Mapping[str, Any]]) -> NDArray[np.int8]:
    """(n, 6) binary presence matrix in :data:`DEFECTS` order. Call only after :func:`label_issues` is empty."""
    rows = [[int(s["labels"][d] >= 1) for d in DEFECTS] for s in samples]
    return np.array(rows, dtype=np.int8).reshape(-1, len(DEFECTS))


def severity_targets(samples: Sequence[Mapping[str, Any]]) -> NDArray[np.int64]:
    """(n, 6) severities 0-3 in :data:`DEFECTS` order. Call only after :func:`label_issues` is empty."""
    rows = [[int(s["labels"][d]) for d in DEFECTS] for s in samples]
    return np.array(rows, dtype=np.int64).reshape(-1, len(DEFECTS))


def quality_targets(samples: Sequence[Mapping[str, Any]]) -> NDArray[np.int64]:
    """(n,) class indices into :data:`QUALITY_CLASSES`. Call only after :func:`label_issues` is empty."""
    return np.array([QUALITY_CLASSES.index(s["overall_quality"]) for s in samples], dtype=np.int64)

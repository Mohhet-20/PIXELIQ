"""Label schema and labelling rules.

Labels are derived ONLY from the recorded degradation operations (ground truth of generation), never
from model output. Rules (documented in docs/dataset-engineering.md §6):

* Per-defect severity: 0 none, 1 mild, 2 moderate, 3 severe. A defect's severity is the maximum
  severity of the operations that produce that defect. A sample with no such operation has severity 0.
* Operation severity: the band (in the config) that contains the operation's band parameter. For
  corruption operations the band parameter is the *measured* damaged fraction against the operation's
  input (the area actually damaged), not the requested target.
* Overall quality:
    DEFECTIVE  if corruption >= 1, or any defect is severe, or two or more defects are >= moderate;
    DEGRADED   otherwise, if any defect >= mild;
    ACCEPTABLE otherwise (all defects none).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

DEFECTS: tuple[str, ...] = (
    "blur",
    "underexposure",
    "overexposure",
    "noise",
    "compression",
    "corruption",
)
PHOTOMETRIC_DEFECTS: tuple[str, ...] = ("blur", "underexposure", "overexposure", "noise", "compression")
SEVERITY_NAMES: tuple[str, ...] = ("none", "mild", "moderate", "severe")
BAND_NAMES: tuple[str, ...] = SEVERITY_NAMES
OVERALL_CLASSES: tuple[str, ...] = ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")


class LabelError(ValueError):
    """Raised when a value cannot be labelled under the defined rules."""


def severity_from_value(value: float, band: Mapping[str, Any]) -> int:
    """Return the severity level whose [low, high) interval contains ``value``.

    Raises LabelError for values in a dead zone between bands: such samples must never be generated,
    and a stored sample with such a value is invalid.
    """
    for level, name in enumerate(SEVERITY_NAMES):
        low, high = band[name]
        if float(low) <= value < float(high):
            return level
    raise LabelError(f"value {value!r} of {band.get('param')!r} is outside every severity band")


def labels_from_operations(operations: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    labels = dict.fromkeys(DEFECTS, 0)
    for op in operations:
        defect = op.get("defect")
        if defect is None:
            continue  # geometric operations (e.g. horizontal flip) carry no quality label
        if defect not in labels:
            raise LabelError(f"unknown defect {defect!r}")
        severity = op.get("severity")
        if not isinstance(severity, int) or not 0 <= severity <= 3:
            raise LabelError(f"invalid severity {severity!r} for {op.get('op')!r}")
        labels[defect] = max(labels[defect], severity)
    return labels


def overall_quality(labels: Mapping[str, int]) -> str:
    if labels.get("corruption", 0) >= 1:
        return "DEFECTIVE"
    severities = [labels[d] for d in DEFECTS]
    if any(s == 3 for s in severities) or sum(1 for s in severities if s >= 2) >= 2:
        return "DEFECTIVE"
    if any(s >= 1 for s in severities):
        return "DEGRADED"
    return "ACCEPTABLE"


def defects_present(labels: Mapping[str, int]) -> list[str]:
    return [d for d in DEFECTS if labels.get(d, 0) >= 1]

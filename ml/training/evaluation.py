"""Evaluate a bundle on one split: overall metrics plus breakdowns by degradation operation and combination.

The same function evaluates the validation split during training and the test split once after freezing, so
the two reports are computed identically.

Per-operation breakdown (required by docs/feature-extraction.md §4.5): samples with exactly one labelled
degradation are grouped by that operation (e.g. ``block_shuffle``); clean and benign samples form their own
groups; samples with two or three defects are grouped as ``pair`` / ``compound``. For each group the report
gives every head's predicted-positive rate next to its true-positive rate, so a compression head firing on
block-shuffle samples, or a corruption head missing them, is visible.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.training.bundle import QualityModelBundle
from ml.training.data import SplitData
from ml.training.metrics import (
    multiclass_metrics,
    multilabel_metrics,
    ordinal_metrics,
    reliability_table,
    severity_summary,
)

F64 = NDArray[np.float64]


def operation_group(sample: Mapping[str, Any]) -> str:
    """``clean``, ``benign``, the single labelled operation's name, or ``pair`` / ``compound``."""
    kind = str(sample["variant_kind"])
    if kind in ("clean", "benign"):
        return kind
    labelled = [op["op"] for op in sample["operations"] if op.get("defect") is not None and op["severity"] >= 1]
    if len(labelled) == 1:
        return str(labelled[0])
    return "compound" if len(sample["defects_present"]) >= 3 else "pair"


def per_operation_rates(samples: Sequence[Mapping[str, Any]], truth: NDArray[np.int8], predicted: NDArray[np.int8],
                        defects: Sequence[str]) -> list[dict[str, Any]]:
    members: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        members[operation_group(sample)].append(index)
    fixed = ("clean", "benign", "pair", "compound")
    order = ["clean", "benign", *sorted(g for g in members if g not in fixed), "pair", "compound"]
    rows = []
    for group in order:
        if group not in members:
            continue
        idx = np.asarray(members[group])
        rows.append({
            "group": group,
            "samples": int(idx.size),
            "true_rate": {d: round(float(truth[idx, j].mean()), 4) for j, d in enumerate(defects)},
            "predicted_rate": {d: round(float(predicted[idx, j].mean()), 4) for j, d in enumerate(defects)},
        })
    return rows


def by_defect_count(truth: NDArray[np.int8], predicted: NDArray[np.int8]) -> list[dict[str, Any]]:
    counts = truth.sum(axis=1)
    rows = []
    for k in sorted(set(counts.tolist())):
        mask = counts == k
        t, p = truth[mask].astype(bool), predicted[mask].astype(bool)
        positives, negatives = int(t.sum()), int((~t).sum())
        rows.append({
            "true_defects": int(k),
            "samples": int(mask.sum()),
            "exact_match_ratio": round(float(np.all(t == p, axis=1).mean()), 4),
            "micro_recall": round(float((t & p).sum() / positives), 4) if positives else None,
            "false_positive_rate": round(float((p & ~t).sum() / negatives), 4) if negatives else None,
        })
    return rows


def quality_by_group(samples: Sequence[Mapping[str, Any]], truth: NDArray[np.int64], predicted: NDArray[np.int64]
                     ) -> list[dict[str, Any]]:
    members: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        members[operation_group(sample)].append(index)
    return [{"group": g, "samples": len(ix), "accuracy": round(float(np.mean(truth[ix] == predicted[ix])), 4)}
            for g, ix in sorted(members.items())]


def severity_by_group(samples: Sequence[Mapping[str, Any]], truth: NDArray[np.int64], predicted: NDArray[np.int64],
                      defects: Sequence[str]) -> list[dict[str, Any]]:
    """Per degradation group: mean |predicted - true| severity of each defect head."""
    members: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        members[operation_group(sample)].append(index)
    rows = []
    for group, ix in sorted(members.items()):
        idx = np.asarray(ix)
        rows.append({"group": group, "samples": int(idx.size),
                     "mean_true_severity": {d: round(float(truth[idx, j].mean()), 3) for j, d in enumerate(defects)},
                     "mae": {d: round(float(np.abs(predicted[idx, j] - truth[idx, j]).mean()), 3)
                             for j, d in enumerate(defects)}})
    return rows


def presence_severity_agreement(decisions: NDArray[np.int8], severity: NDArray[np.int64],
                                defects: Sequence[str]) -> dict[str, Any]:
    """How often the independent heads agree on presence: decision == 1 exactly when severity >= 1."""
    present = severity >= 1
    decided = decisions.astype(bool)
    return {d: {"agreement": round(float(np.mean(decided[:, j] == present[:, j])), 4),
                "decision_without_severity": int(np.sum(decided[:, j] & ~present[:, j])),
                "severity_without_decision": int(np.sum(~decided[:, j] & present[:, j]))}
            for j, d in enumerate(defects)}


def evaluate_bundle(bundle: QualityModelBundle, data: SplitData, *, ece_bins: int) -> dict[str, Any]:
    """Every metric for ``data`` with the bundle's frozen thresholds and calibrators."""
    defect_p = bundle.defect_probabilities(data.features)
    defect_hat = (defect_p >= np.asarray(bundle.thresholds)[None, :]).astype(np.int8)
    quality_p = bundle.quality_probabilities(data.features)
    quality_hat = np.argmax(quality_p, axis=1).astype(np.int64)
    severity_p = bundle.severity_probabilities(data.features)
    severity_hat = np.argmax(severity_p, axis=2).astype(np.int64)
    defects = multilabel_metrics(data.defects, defect_p, bundle.thresholds, bundle.defects, ece_bins=ece_bins)
    severity = {d: ordinal_metrics(data.severity[:, j], severity_p[:, j, :], ece_bins=ece_bins)
                for j, d in enumerate(bundle.defects)}
    return {
        "split": data.split,
        "samples": len(data),
        "groups": len(set(data.groups)),
        "sources": len(set(data.sources)),
        "defects": defects,
        "defect_reliability": {d: reliability_table(data.defects[:, j].astype(np.float64), defect_p[:, j], ece_bins)
                               for j, d in enumerate(bundle.defects)},
        "defects_by_operation": per_operation_rates(data.samples, data.defects, defect_hat, bundle.defects),
        "defects_by_defect_count": by_defect_count(data.defects, defect_hat),
        "severity": {"per_defect": severity, **severity_summary(severity)},
        "severity_by_group": severity_by_group(data.samples, data.severity, severity_hat, bundle.defects),
        "presence_severity_agreement": presence_severity_agreement(defect_hat, severity_hat, bundle.defects),
        "quality": multiclass_metrics(data.quality, quality_p, bundle.quality_classes, ece_bins=ece_bins),
        "quality_by_group": quality_by_group(data.samples, data.quality, quality_hat),
    }

"""Evaluation metrics with explicit handling of undefined values, and F1-optimal threshold selection.

A metric that is mathematically undefined is reported as ``None`` together with the reason in an
``undefined`` mapping. It is never silently replaced by 0:

* precision: undefined when nothing is predicted positive;
* recall: undefined when there are no positives;
* F1: undefined when there are no positives and nothing is predicted positive;
* ROC-AUC: undefined unless both classes are present;
* average precision: undefined when there are no positives.

Aggregates (macro and weighted means) are computed over the defined components only, and report how many
components they cover. Micro F1 pools the confusion counts of all six heads.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, cohen_kappa_score, log_loss, roc_auc_score

F64 = NDArray[np.float64]
Int = NDArray[np.integer[Any]]


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def _mean_defined(values: Sequence[float | None], weights: Sequence[float] | None = None) -> float | None:
    pairs = [(v, 1.0 if weights is None else weights[i]) for i, v in enumerate(values) if v is not None]
    total = sum(w for _, w in pairs)
    return None if not pairs or total == 0 else float(sum(v * w for v, w in pairs) / total)


def expected_calibration_error(outcome: F64, confidence: F64, bins: int) -> float:
    """Equal-width-bin ECE: sum over bins of (bin share) * |mean outcome - mean confidence|."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(float(outcome[mask].mean()) - float(confidence[mask].mean()))
    return float(error)


def reliability_table(outcome: F64, confidence: F64, bins: int) -> list[dict[str, float | int]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    rows: list[dict[str, float | int]] = []
    for b in range(bins):
        mask = index == b
        if mask.any():
            rows.append({"bin_low": round(float(edges[b]), 3), "bin_high": round(float(edges[b + 1]), 3),
                         "count": int(mask.sum()), "mean_confidence": round(float(confidence[mask].mean()), 4),
                         "observed_frequency": round(float(outcome[mask].mean()), 4)})
    return rows


def binary_metrics(truth: Int, probability: F64, threshold: float, *, ece_bins: int = 10) -> dict[str, Any]:
    y = np.asarray(truth).astype(bool)
    predicted = probability >= threshold
    tp, fp = int(np.sum(predicted & y)), int(np.sum(predicted & ~y))
    fn, tn = int(np.sum(~predicted & y)), int(np.sum(~predicted & ~y))
    positives, negatives = tp + fn, tn + fp
    undefined: dict[str, str] = {}
    precision = _ratio(tp, tp + fp)
    if precision is None:
        undefined["precision"] = "no predicted positives"
    recall = _ratio(tp, positives)
    if recall is None:
        undefined["recall"] = "no positive samples"
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    if f1 is None:
        undefined["f1"] = "no positives and no predicted positives"
    roc_auc: float | None = None
    if positives and negatives:
        roc_auc = float(roc_auc_score(y, probability))
    else:
        undefined["roc_auc"] = "only one class present"
    average_precision: float | None = None
    if positives:
        average_precision = float(average_precision_score(y, probability))
    else:
        undefined["average_precision"] = "no positive samples"
    return {
        "threshold": float(threshold),
        "support_positive": positives,
        "support_negative": negatives,
        "prevalence": _ratio(positives, positives + negatives),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": _ratio(tn, negatives),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "brier": float(np.mean((probability - y) ** 2)) if y.size else None,
        "ece": expected_calibration_error(y.astype(np.float64), probability, ece_bins) if y.size else None,
        "undefined": undefined,
    }


def multilabel_metrics(truth: Int, probabilities: F64, thresholds: Sequence[float], labels: Sequence[str],
                       *, ece_bins: int = 10) -> dict[str, Any]:
    """Per-label binary metrics plus macro / micro / weighted aggregates for a multi-label problem."""
    per_label = {label: binary_metrics(truth[:, j], probabilities[:, j], thresholds[j], ece_bins=ece_bins)
                 for j, label in enumerate(labels)}
    tp = sum(m["confusion"]["tp"] for m in per_label.values())
    fp = sum(m["confusion"]["fp"] for m in per_label.values())
    fn = sum(m["confusion"]["fn"] for m in per_label.values())
    f1s = [m["f1"] for m in per_label.values()]
    supports = [float(m["support_positive"]) for m in per_label.values()]
    predicted = probabilities >= np.asarray(thresholds)[None, :]
    exact = np.all(predicted == truth.astype(bool), axis=1)
    return {
        "per_label": per_label,
        "macro_f1": _mean_defined(f1s),
        "macro_f1_labels_defined": sum(f is not None for f in f1s),
        "micro_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "weighted_f1": _mean_defined(f1s, supports),
        "macro_precision": _mean_defined([m["precision"] for m in per_label.values()]),
        "macro_recall": _mean_defined([m["recall"] for m in per_label.values()]),
        "mean_roc_auc": _mean_defined([m["roc_auc"] for m in per_label.values()]),
        "mean_average_precision": _mean_defined([m["average_precision"] for m in per_label.values()]),
        "mean_brier": _mean_defined([m["brier"] for m in per_label.values()]),
        "mean_ece": _mean_defined([m["ece"] for m in per_label.values()]),
        "exact_match_ratio": float(exact.mean()) if exact.size else None,
        "hamming_loss": float(np.mean(predicted != truth.astype(bool))) if truth.size else None,
        "samples": int(truth.shape[0]),
    }


def multiclass_metrics(truth: Int, probabilities: F64, classes: Sequence[str], *, ece_bins: int = 10
                       ) -> dict[str, Any]:
    """Arg-max classification metrics, one-vs-rest ROC-AUC and probability quality for a multi-class problem."""
    y = np.asarray(truth, dtype=np.int64)
    n_classes = len(classes)
    predicted = np.argmax(probabilities, axis=1)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y, predicted), 1)
    per_class: dict[str, dict[str, Any]] = {}
    undefined: dict[str, str] = {}
    for k, name in enumerate(classes):
        tp = int(confusion[k, k])
        fp, fn = int(confusion[:, k].sum()) - tp, int(confusion[k, :].sum()) - tp
        support = int(confusion[k, :].sum())
        precision, recall, f1 = _ratio(tp, tp + fp), _ratio(tp, tp + fn), _ratio(2 * tp, 2 * tp + fp + fn)
        auc: float | None = None
        if 0 < support < y.size:
            auc = float(roc_auc_score(y == k, probabilities[:, k]))
        else:
            undefined[f"{name}.roc_auc_ovr"] = "only one class present"
        for metric, value in (("precision", precision), ("recall", recall), ("f1", f1)):
            if value is None:
                undefined[f"{name}.{metric}"] = "zero denominator"
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support,
                           "roc_auc_ovr": auc}
    supports = [float(per_class[c]["support"]) for c in classes]
    one_hot = np.eye(n_classes)[y] if y.size else np.zeros((0, n_classes))
    confidence = probabilities.max(axis=1) if y.size else np.zeros(0)
    present = sorted(set(y.tolist()))
    return {
        "accuracy": float(np.mean(predicted == y)) if y.size else None,
        "macro_precision": _mean_defined([per_class[c]["precision"] for c in classes]),
        "macro_recall": _mean_defined([per_class[c]["recall"] for c in classes]),
        "macro_f1": _mean_defined([per_class[c]["f1"] for c in classes]),
        "weighted_f1": _mean_defined([per_class[c]["f1"] for c in classes], supports),
        "macro_roc_auc_ovr": _mean_defined([per_class[c]["roc_auc_ovr"] for c in classes]),
        "per_class": per_class,
        "confusion": {"rows_true_cols_predicted": list(classes), "matrix": confusion.tolist()},
        "log_loss": float(log_loss(y, np.clip(probabilities, 1e-15, 1.0), labels=list(range(n_classes))))
        if len(present) > 1 else None,
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))) if y.size else None,
        "top_label_ece": expected_calibration_error((predicted == y).astype(np.float64), confidence, ece_bins)
        if y.size else None,
        "samples": int(y.size),
        "undefined": undefined,
    }


def ordinal_metrics(truth: Int, probabilities: F64, *, ece_bins: int = 10) -> dict[str, Any]:
    """Severity metrics for one defect: arg-max level vs the true level 0..3.

    * ``mae``: mean |predicted − true| level.
    * ``macro_mae``: MAE averaged over the true levels present (each level weighs equally, so the dominant
      level 0 cannot hide errors on mild / moderate / severe).
    * ``mae_when_present``: MAE over samples whose true level is >= 1.
    * ``quadratic_weighted_kappa``: agreement beyond chance with squared-distance penalties; undefined when
      truth or prediction is constant.
    * ``error_distance``: counts and shares of |predicted − true| = 0, 1, 2, 3.
    * per-level precision / recall / F1, macro F1 and the 4x4 confusion matrix (from :func:`multiclass_metrics`).
    """
    y = np.asarray(truth, dtype=np.int64)
    levels = probabilities.shape[1]
    predicted = np.argmax(probabilities, axis=1)
    base = multiclass_metrics(y, probabilities, [str(k) for k in range(levels)], ece_bins=ece_bins)
    distance = np.abs(predicted - y)
    per_level_mae = {str(k): float(distance[y == k].mean()) for k in range(levels) if np.any(y == k)}
    present = y >= 1
    kappa: float | None = None
    undefined = dict(base["undefined"])
    if np.unique(y).size > 1 and np.unique(predicted).size > 1:
        kappa = float(cohen_kappa_score(y, predicted, weights="quadratic", labels=list(range(levels))))
    else:
        undefined["quadratic_weighted_kappa"] = "truth or prediction is constant"
    counts = np.bincount(distance, minlength=levels)[:levels]
    return {
        "support": {str(k): int(np.sum(y == k)) for k in range(levels)},
        "predicted_distribution": {str(k): int(np.sum(predicted == k)) for k in range(levels)},
        "mae": float(distance.mean()) if y.size else None,
        "macro_mae": float(np.mean(list(per_level_mae.values()))) if per_level_mae else None,
        "mae_by_true_level": per_level_mae,
        "mae_when_present": float(distance[present].mean()) if present.any() else None,
        "quadratic_weighted_kappa": kappa,
        "error_distance": {"counts": {str(k): int(c) for k, c in enumerate(counts)},
                           "shares": {str(k): float(c / max(y.size, 1)) for k, c in enumerate(counts)}},
        "accuracy": base["accuracy"],
        "macro_f1": base["macro_f1"],
        "per_level": base["per_class"],
        "confusion": base["confusion"],
        "log_loss": base["log_loss"],
        "top_label_ece": base["top_label_ece"],
        "undefined": undefined,
    }


def severity_summary(per_defect: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Means over the defect heads of the main ordinal metrics (defined values only)."""
    keys = ("mae", "macro_mae", "mae_when_present", "quadratic_weighted_kappa", "macro_f1", "accuracy")
    return {f"mean_{k}": _mean_defined([m[k] for m in per_defect.values()]) for k in keys}


def best_f1_threshold(truth: Int, probability: F64) -> tuple[float, float]:
    """(threshold, F1) maximising F1 for the rule ``probability >= threshold``.

    Candidates are the distinct probabilities. The returned threshold is the midpoint between the chosen
    probability and the next lower distinct one, so the decision does not sit exactly on a training score.
    Ties in F1 go to the candidate closest to 0.5. Requires at least one positive.
    """
    y = np.asarray(truth).astype(bool)
    positives = int(y.sum())
    if positives == 0:
        raise ValueError("cannot choose an F1 threshold without positive samples")
    order = np.argsort(-probability, kind="stable")
    sorted_p, sorted_y = probability[order], y[order]
    tp, fp = np.cumsum(sorted_y), np.cumsum(~sorted_y)
    last_of_value = np.r_[sorted_p[1:] != sorted_p[:-1], True]  # rule p >= value predicts all up to here
    values, tp_at, fp_at = sorted_p[last_of_value], tp[last_of_value], fp[last_of_value]
    f1 = 2 * tp_at / (2 * tp_at + fp_at + (positives - tp_at))
    best = float(f1.max())
    candidates = np.flatnonzero(np.isclose(f1, best, rtol=0.0, atol=1e-12))
    chosen = candidates[np.argmin(np.abs(values[candidates] - 0.5))]
    lower = float(values[chosen + 1]) if chosen + 1 < values.size else 0.0
    return float((values[chosen] + lower) / 2.0), best

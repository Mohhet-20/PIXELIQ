"""Training-design audits, computed on the train split only (no validation or test data).

* :func:`fold_distribution`: per-fold photographers, sources, samples, defect positives and quality classes on
  both sides of every fold, plus the overlap counts (must be 0).
* :func:`stratification_alternatives`: compares the current stratification target (overall quality) with
  alternative targets for ``StratifiedGroupKFold``. Every alternative keeps photographer grouping. The measure is
  how far each fold's defect prevalence strays from the split's.
* :func:`imbalance_audit`: the same model with and without class weighting, on the same folds. Class weighting
  changes the training loss (and therefore the ranking and the score scale); a decision threshold only moves
  the operating point on a fixed ranking. Both are reported separately: per-fold average precision
  (threshold-free), recall/precision at 0.5, and recall/precision at the F1 threshold tuned on out-of-fold
  probabilities.
* :func:`learning_curve`: out-of-fold average precision when each fold's model sees only a fraction of the
  training photographers. Shows how much more data is worth, as evidence for the final-fit decision.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from ml.training.cv import Fold, fold_problems
from ml.training.data import SplitData
from ml.training.metrics import best_f1_threshold
from ml.training.models import fit_estimator, positive_probability
from ml.training.targets import DEFECTS, QUALITY_CLASSES

F64 = NDArray[np.float64]


def _side(data: SplitData, idx: NDArray[np.intp]) -> dict[str, Any]:
    return {
        "samples": int(idx.size),
        "photographers": len(set(np.asarray(data.groups)[idx])),
        "sources": len(set(np.asarray(data.sources)[idx])),
        "defect_positives": {d: int(data.defects[idx, j].sum()) for j, d in enumerate(DEFECTS)},
        "defect_prevalence": {d: round(float(data.defects[idx, j].mean()), 4) for j, d in enumerate(DEFECTS)},
        "quality_counts": {c: int(np.sum(data.quality[idx] == k)) for k, c in enumerate(QUALITY_CLASSES)},
    }


def fold_distribution(data: SplitData, folds: Sequence[Fold]) -> list[dict[str, Any]]:
    groups, sources = np.asarray(data.groups), np.asarray(data.sources)
    return [{"fold": i, "training_part": _side(data, train), "held_out_part": _side(data, held),
             "shared_photographers": len(set(groups[train]) & set(groups[held])),
             "shared_sources": len(set(sources[train]) & set(sources[held]))}
            for i, (train, held) in enumerate(folds)]


def _deviation(data: SplitData, folds: Sequence[Fold]) -> dict[str, Any]:
    overall = data.defects.mean(axis=0)
    per_defect = {d: round(float(max(abs(data.defects[held, j].mean() - overall[j]) for _, held in folds)), 4)
                  for j, d in enumerate(DEFECTS)}
    relative = {d: round(per_defect[d] / float(overall[j]), 4) for j, d in enumerate(DEFECTS)}
    quality = np.bincount(data.quality, minlength=len(QUALITY_CLASSES)) / len(data)
    quality_dev = max(float(np.abs(np.bincount(data.quality[held], minlength=len(QUALITY_CLASSES)) / held.size
                                   - quality).max()) for _, held in folds)
    sizes = [int(held.size) for _, held in folds]
    return {"max_abs_prevalence_deviation": per_defect, "max_relative_prevalence_deviation": relative,
            "mean_max_relative_deviation": round(float(np.mean(list(relative.values()))), 4),
            "max_quality_share_deviation": round(quality_dev, 4), "held_out_sizes": sizes}


def stratification_keys(data: SplitData) -> dict[str, NDArray[np.int64]]:
    pattern = data.defects.astype(np.int64) @ (1 << np.arange(len(DEFECTS)))
    _, pattern_codes = np.unique(pattern, return_inverse=True)
    corruption = data.defects[:, DEFECTS.index("corruption")].astype(np.int64)
    return {
        "overall_quality (current)": data.quality.astype(np.int64),
        "defect_combination": pattern_codes.astype(np.int64),
        "corruption_x_quality": corruption * len(QUALITY_CLASSES) + data.quality,
    }


def folds_for(data: SplitData, key: NDArray[np.int64], n_splits: int, seed: int) -> list[Fold]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(np.sort(a).astype(np.intp), np.sort(b).astype(np.intp))
            for a, b in splitter.split(np.zeros((len(data), 1)), key, groups=np.asarray(data.groups))]


def fold_scheme_sensitivity(data: SplitData, schemes: dict[str, Sequence[Fold]], family: str,
                            params: dict[str, Any], seed: int) -> dict[str, Any]:
    """Pooled out-of-fold AP and F1 thresholds of the same model under different fold schemes."""
    result: dict[str, Any] = {}
    for name, folds in schemes.items():
        oof, _ = _oof(data, folds, family, params, seed)
        result[name] = {d: {"pooled_average_precision": round(float(average_precision_score(data.defects[:, j],
                                                                                           oof[:, j])), 4),
                            "oof_threshold": round(best_f1_threshold(data.defects[:, j], oof[:, j])[0], 4)}
                        for j, d in enumerate(DEFECTS)}
    return result


def stratification_alternatives(data: SplitData, n_splits: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    for name, key in stratification_keys(data).items():
        folds = folds_for(data, key, n_splits, seed)
        problems = fold_problems(folds, data.groups, data.sources)
        rows.append({"stratify_on": name, "distinct_strata": int(np.unique(key).size),
                     "group_separation_problems": problems, **_deviation(data, folds)})
    return rows


def _oof(data: SplitData, folds: Sequence[Fold], family: str, params: dict[str, Any], seed: int,
         fraction: float = 1.0) -> tuple[F64, list[NDArray[np.intp]]]:
    oof = np.full(data.defects.shape, np.nan)
    rng = np.random.default_rng(seed)
    groups = np.asarray(data.groups)
    used: list[NDArray[np.intp]] = []
    for train, held in folds:
        if fraction < 1.0:
            names = np.unique(groups[train])
            keep = set(rng.choice(names, size=max(1, round(fraction * names.size)), replace=False).tolist())
            train = train[np.isin(groups[train], list(keep))]
        used.append(train)
        for j in range(len(DEFECTS)):
            model = fit_estimator(family, params, data.features[train], data.defects[train, j], seed)
            oof[held, j] = positive_probability(model, data.features[held])
    return oof, used


def _fold_rows(data: SplitData, folds: Sequence[Fold], oof: F64) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for j, defect in enumerate(DEFECTS):
        y = data.defects[:, j].astype(bool)
        threshold, _ = best_f1_threshold(data.defects[:, j], oof[:, j])
        per_fold = []
        for _, held in folds:
            t, p = y[held], oof[held, j]
            row: dict[str, Any] = {"positives": int(t.sum()), "prevalence": round(float(t.mean()), 4),
                                   "average_precision": round(float(average_precision_score(t, p)), 4)}
            for label, cut in (("at_0_5", 0.5), ("at_oof_threshold", threshold)):
                predicted = p >= cut
                tp = int((predicted & t).sum())
                row[f"recall_{label}"] = round(tp / int(t.sum()), 4)
                row[f"precision_{label}"] = round(tp / int(predicted.sum()), 4) if predicted.any() else None
            per_fold.append(row)
        result[defect] = {
            "oof_threshold": round(threshold, 4),
            "pooled_average_precision": round(float(average_precision_score(y, oof[:, j])), 4),
            "mean_fold_average_precision": round(float(np.mean([r["average_precision"] for r in per_fold])), 4),
            "min_fold_average_precision": round(float(np.min([r["average_precision"] for r in per_fold])), 4),
            "mean_fold_recall_at_oof_threshold": round(float(np.mean([r["recall_at_oof_threshold"]
                                                                      for r in per_fold])), 4),
            "mean_fold_recall_at_0_5": round(float(np.mean([r["recall_at_0_5"] for r in per_fold])), 4),
            "folds": per_fold,
        }
    return result


def imbalance_audit(data: SplitData, folds: Sequence[Fold], family: str, params: dict[str, Any], seed: int,
                    margin: float) -> dict[str, Any]:
    variants: dict[str, Any] = {}
    for name, extra in (("no_class_weight (current)", {}), ("class_weight_balanced", {"class_weight": "balanced"})):
        started = time.perf_counter()
        oof, _ = _oof(data, folds, family, {**params, **extra}, seed)
        variants[name] = {"params": {**params, **extra}, "seconds": round(time.perf_counter() - started, 1),
                          "per_defect": _fold_rows(data, folds, oof)}
        variants[name]["mean_pooled_average_precision"] = round(float(np.mean(
            [v["pooled_average_precision"] for v in variants[name]["per_defect"].values()])), 4)
    current, weighted = variants["no_class_weight (current)"], variants["class_weight_balanced"]
    gain = weighted["mean_pooled_average_precision"] - current["mean_pooled_average_precision"]
    worst = min(weighted["per_defect"][d]["pooled_average_precision"]
                - current["per_defect"][d]["pooled_average_precision"] for d in DEFECTS)
    switch = gain > margin
    return {
        "family": family, "variants": variants,
        "mean_ap_gain_of_weighting": round(gain, 4), "worst_head_ap_change_of_weighting": round(worst, 4),
        "decision_rule": f"adopt class weighting only if mean pooled out-of-fold AP improves by more than {margin}",
        "decision": "adopt class weighting" if switch else "keep current (no class weighting; per-defect thresholds)",
    }


def learning_curve(data: SplitData, folds: Sequence[Fold], family: str, params: dict[str, Any], seed: int,
                   fractions: Sequence[float]) -> list[dict[str, Any]]:
    rows = []
    for fraction in fractions:
        oof, used = _oof(data, folds, family, params, seed, fraction)
        aps = {d: round(float(average_precision_score(data.defects[:, j], oof[:, j])), 4)
               for j, d in enumerate(DEFECTS)}
        rows.append({"fraction_of_training_photographers": fraction,
                     "mean_training_samples_per_fold": round(float(np.mean([u.size for u in used])), 1),
                     "pooled_average_precision": aps,
                     "mean_average_precision": round(float(np.mean(list(aps.values()))), 4)})
    return rows

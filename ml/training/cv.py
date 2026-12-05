"""Photographer-grouped cross-validation folds on the train split.

Folds come from scikit-learn's ``StratifiedGroupKFold``. Groups are ``group_id``: the photographer, the same
unit the dataset split used. Each source belongs to exactly one group, so neither a photographer nor a
source (nor any variant of it) is ever on both sides of a fold. Stratification uses the 3-class overall
quality. Every source carries the same variant plan (clean, benign, five single degradations, one
corruption, two pairs, one compound), so per-fold defect prevalence follows from grouping by source and is
close to the split's. It is not guaranteed, so :func:`fold_summary` reports it for every fold.

The same folds are used for every candidate model and for both tasks, so the comparison is paired.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from ml.training.targets import DEFECTS, QUALITY_CLASSES

Fold = tuple[NDArray[np.intp], NDArray[np.intp]]


class FoldLeakageError(RuntimeError):
    """Raised when a group or source appears on both sides of a fold, or folds do not partition the data."""


def grouped_folds(groups: Sequence[str], sources: Sequence[str], stratify: NDArray[np.int64], n_splits: int,
                  seed: int) -> list[Fold]:
    """Deterministic grouped, stratified folds; verified with :func:`fold_problems` before return."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros((len(groups), 1))
    folds = [(np.sort(train).astype(np.intp), np.sort(held).astype(np.intp))
             for train, held in splitter.split(placeholder, stratify, groups=np.asarray(groups))]
    problems = fold_problems(folds, groups, sources)
    if problems:
        raise FoldLeakageError("; ".join(problems))
    return folds


def fold_problems(folds: Sequence[Fold], groups: Sequence[str], sources: Sequence[str]) -> list[str]:
    """Leakage and partition problems; empty when every fold is clean."""
    problems: list[str] = []
    n = len(groups)
    held_count = np.zeros(n, dtype=np.int64)
    group_array, source_array = np.asarray(groups), np.asarray(sources)
    for index, (train, held) in enumerate(folds):
        if np.intersect1d(train, held).size:
            problems.append(f"fold {index}: a sample is in both training and held-out parts")
        if np.union1d(train, held).size != n:
            problems.append(f"fold {index}: training and held-out parts do not cover the data")
        held_count[held] += 1
        shared_groups = set(group_array[train]) & set(group_array[held])
        shared_sources = set(source_array[train]) & set(source_array[held])
        if shared_groups:
            problems.append(f"fold {index}: {len(shared_groups)} group(s) on both sides, "
                            f"e.g. {sorted(shared_groups)[0]}")
        if shared_sources:
            problems.append(f"fold {index}: {len(shared_sources)} source(s) on both sides, "
                            f"e.g. {sorted(shared_sources)[0]}")
    if n and not np.all(held_count == 1):
        problems.append("every sample must be held out exactly once")
    return problems


def fold_summary(folds: Sequence[Fold], groups: Sequence[str], sources: Sequence[str],
                 defects: NDArray[np.int8], quality: NDArray[np.int64]) -> list[dict[str, Any]]:
    group_array, source_array = np.asarray(groups), np.asarray(sources)
    summary = []
    for index, (train, held) in enumerate(folds):
        summary.append({
            "fold": index,
            "train_samples": int(train.size),
            "held_out_samples": int(held.size),
            "held_out_groups": len(set(group_array[held])),
            "held_out_sources": len(set(source_array[held])),
            "shared_groups": len(set(group_array[train]) & set(group_array[held])),
            "shared_sources": len(set(source_array[train]) & set(source_array[held])),
            "held_out_defect_prevalence": {d: round(float(defects[held, j].mean()), 4) for j, d in enumerate(DEFECTS)},
            "held_out_quality_counts": {c: int(np.sum(quality[held] == k)) for k, c in enumerate(QUALITY_CLASSES)},
        })
    return summary

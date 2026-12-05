"""Group-aware, reproducible train/validation/test assignment of SOURCE images.

Splitting happens on sources, before any degraded variant exists. All sources that share a
``group_id`` (e.g. the same photographer, where scenes and styles repeat) go to the same split, and
every generated variant inherits its source's split, so no source or group crosses partitions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .metadata import SPLITS


def assign_group_splits(group_sizes: Mapping[str, int], ratios: Mapping[str, float], seed: int) -> dict[str, str]:
    """Assign each group to a split so per-split *image* counts approach the target ratios.

    Groups are visited in a seeded random order (sorted first, so the result does not depend on input
    order). Each group goes to the split with the largest remaining deficit (target - current).
    """
    total = sum(group_sizes.values())
    targets = {split: ratios[split] * total for split in SPLITS}
    current = dict.fromkeys(SPLITS, 0)
    groups = sorted(group_sizes)
    order = np.random.default_rng(seed).permutation(len(groups))
    assignment: dict[str, str] = {}
    for index in order:
        group = groups[int(index)]
        split = max(SPLITS, key=lambda s: (targets[s] - current[s], -SPLITS.index(s)))
        assignment[group] = split
        current[split] += group_sizes[group]
    return assignment


def assign_source_splits(
    sources: Iterable[Mapping[str, Any]], ratios: Mapping[str, float], seed: int
) -> dict[str, str]:
    """Return ``{source_id: split}`` using group-aware assignment over ``group_id``."""
    source_list = list(sources)
    group_sizes = Counter(str(s["group_id"]) for s in source_list)
    group_split = assign_group_splits(group_sizes, ratios, seed)
    return {str(s["source_id"]): group_split[str(s["group_id"])] for s in source_list}


def find_leakage(records: Iterable[Mapping[str, Any]], key: str) -> dict[str, list[str]]:
    """Return values of ``key`` that occur in more than one split, with the splits they occur in."""
    splits_by_value: dict[str, set[str]] = defaultdict(set)
    for record in records:
        splits_by_value[str(record[key])].add(str(record["split"]))
    return {value: sorted(splits) for value, splits in splits_by_value.items() if len(splits) > 1}

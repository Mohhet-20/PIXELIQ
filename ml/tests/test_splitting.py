from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from ml.data_engineering.fileio import read_jsonl
from ml.data_engineering.splitting import assign_group_splits, assign_source_splits, find_leakage

RATIOS = {"train": 0.7, "validation": 0.15, "test": 0.15}


def _sources(n: int, group_size: int = 1) -> list[dict[str, str]]:
    return [{"source_id": f"s{i:04d}", "group_id": f"g{i // group_size:04d}"} for i in range(n)]


def test_ratios_are_close_to_target() -> None:
    assignment = assign_source_splits(_sources(1000), RATIOS, seed=1)
    counts = Counter(assignment.values())
    assert counts == {"train": 700, "validation": 150, "test": 150}


def test_groups_are_never_split() -> None:
    sources = _sources(600, group_size=3)
    assignment = assign_source_splits(sources, RATIOS, seed=3)
    records = [{**s, "split": assignment[s["source_id"]]} for s in sources]
    assert find_leakage(records, "group_id") == {}
    assert sum(1 for split in assignment.values() if split == "train") / 600 == pytest.approx(0.7, abs=0.02)


def test_assignment_is_deterministic_and_order_independent() -> None:
    sources = _sources(200, group_size=2)
    first = assign_source_splits(sources, RATIOS, seed=11)
    second = assign_source_splits(list(reversed(sources)), RATIOS, seed=11)
    assert first == second


def test_different_seeds_give_different_partitions() -> None:
    sources = _sources(200)
    assert assign_source_splits(sources, RATIOS, seed=1) != assign_source_splits(sources, RATIOS, seed=2)


def test_unequal_group_sizes_still_balance() -> None:
    sizes = {f"g{i}": (10 if i % 10 == 0 else 1) for i in range(300)}
    assignment = assign_group_splits(sizes, RATIOS, seed=4)
    images = Counter()
    for group, split in assignment.items():
        images[split] += sizes[group]
    total = sum(sizes.values())
    assert abs(images["train"] / total - 0.7) < 0.03


def test_find_leakage_detects_cross_split_values() -> None:
    records = [{"source_id": "a", "split": "train"}, {"source_id": "a", "split": "test"},
               {"source_id": "b", "split": "train"}]
    assert find_leakage(records, "source_id") == {"a": ["test", "train"]}


def test_generated_dataset_has_no_source_or_group_leakage(built_dataset: Path) -> None:
    sources = read_jsonl(built_dataset / "manifests" / "sources.jsonl")
    samples = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    assert find_leakage(samples, "source_id") == {}
    assert find_leakage(samples, "group_id") == {}
    assert find_leakage(sources, "group_id") == {}
    split_of = {s["source_id"]: s["split"] for s in sources}
    assert all(r["split"] == split_of[r["source_id"]] for r in samples)
    assert all(f"generated/{r['split']}/" in r["relative_path"] for r in samples)
    assert {s["split"] for s in sources} == {"train", "validation", "test"}

"""Feature-table + manifest loading: integrity checks, schema checks, and the locked test split (Phase 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.features import FEATURE_NAMES
from ml.features.schema import schema_fingerprint
from ml.tests.training_fixtures import build_training_dataset, read_dataset, write_dataset
from ml.training.data import TRAINING_SPLITS, TestSplitAccess, load_splits
from ml.training.targets import DataIntegrityError

FINGERPRINT = schema_fingerprint()


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return build_training_dataset(tmp_path / "ds")


def _codes(root: Path) -> dict[str, int]:
    with pytest.raises(DataIntegrityError) as caught:
        load_splits(root, TRAINING_SPLITS, expected_fingerprint=FINGERPRINT)
    return caught.value.issues.counts


def test_loads_train_and_validation_aligned_with_the_manifest(dataset: Path) -> None:
    data, provenance = load_splits(dataset, TRAINING_SPLITS, expected_fingerprint=FINGERPRINT)
    samples, _, rows = read_dataset(dataset)
    by_id = {r[0]: [float(v) for v in r[1:]] for r in rows}
    for split in TRAINING_SPLITS:
        part = data[split]
        expected_ids = [s["sample_id"] for s in samples if s["split"] == split]
        assert list(part.sample_ids) == expected_ids
        assert part.features.shape == (len(expected_ids), len(FEATURE_NAMES))
        assert np.array_equal(part.features, np.array([by_id[i] for i in expected_ids]))
        assert part.defects.shape == (len(expected_ids), 6) and part.quality.shape == (len(expected_ids),)
        assert all(s["split"] == split for s in part.samples)
    assert provenance.feature_schema_fingerprint == FINGERPRINT and provenance.feature_names == tuple(FEATURE_NAMES)


def test_the_test_split_is_locked(dataset: Path) -> None:
    with pytest.raises(PermissionError, match="locked"):
        load_splits(dataset, ["train", "test"], expected_fingerprint=FINGERPRINT)
    with pytest.raises(PermissionError):
        TestSplitAccess("anything")  # only the frozen-bundle guard can issue access


def test_duplicate_and_mismatched_ids_are_reported(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    rows = [*rows, rows[3], ["ghost-v00", *rows[0][1:]]]  # duplicate feature record + feature without sample
    samples = [*samples, dict(samples[5])]  # duplicate sample id
    del rows[10]  # sample without features
    write_dataset(dataset, samples, sources, rows)
    codes = _codes(dataset)
    assert codes["duplicate_feature_record"] == 1
    assert codes["feature_without_sample"] == 1
    assert codes["duplicate_sample_id"] == 1
    assert codes["sample_without_features"] == 1


def test_non_finite_features_are_reported(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    rows[0][5], rows[1][7] = "nan", "inf"
    write_dataset(dataset, samples, sources, rows)
    assert _codes(dataset) == {"non_finite_features": 2}


def test_wrong_fingerprint_is_refused(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    write_dataset(dataset, samples, sources, rows, fingerprint="0" * 64)
    assert _codes(dataset) == {"fingerprint_mismatch": 1}
    write_dataset(dataset, samples, sources, rows)
    with pytest.raises(DataIntegrityError, match="fingerprint_mismatch"):
        load_splits(dataset, TRAINING_SPLITS, expected_fingerprint="f" * 64)  # config pins another schema


def test_feature_order_is_enforced(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    header = ["sample_id", *FEATURE_NAMES]
    header[1], header[2] = header[2], header[1]
    write_dataset(dataset, samples, sources, rows, header=header)
    assert _codes(dataset) == {"feature_order_mismatch": 1}


def test_split_inconsistency_and_group_leakage_are_reported(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    train_sample = next(s for s in samples if s["split"] == "train")
    train_sample["split"] = "validation"  # sample disagrees with its source's split
    val_source = next(s for s in sources if s["split"] == "validation")
    train_group = next(s["group_id"] for s in sources if s["split"] == "train")
    val_source["group_id"] = train_group  # a photographer in two splits
    for sample in samples:
        if sample["source_id"] == val_source["source_id"]:
            sample["group_id"] = train_group
    write_dataset(dataset, samples, sources, rows)
    codes = _codes(dataset)
    assert codes["split_mismatch"] == 1
    assert codes["group_leakage"] >= 1 and codes["source_leakage"] == 1


def test_all_problems_are_collected_in_one_error(dataset: Path) -> None:
    samples, sources, rows = read_dataset(dataset)
    samples[0]["overall_quality"] = "EXCELLENT"
    samples[1]["defects_present"] = ["blur"]
    rows[2][4] = "nan"
    write_dataset(dataset, samples, sources, rows)
    codes = _codes(dataset)
    assert {"invalid_quality", "inconsistent_multilabel", "non_finite_features"} <= set(codes)

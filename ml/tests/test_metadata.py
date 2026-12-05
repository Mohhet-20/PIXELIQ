from __future__ import annotations

import copy
from pathlib import Path

import pytest

from ml.data_engineering.config import ConfigError, load_config
from ml.data_engineering.fileio import read_jsonl, sha256_file, write_jsonl
from ml.data_engineering.metadata import (
    SAMPLE_SCHEMA,
    SOURCE_SCHEMA,
    sample_id_for,
    sample_record_errors,
    source_record_errors,
)


def test_generated_records_satisfy_schemas(built_dataset: Path) -> None:
    sources = read_jsonl(built_dataset / "manifests" / "sources.jsonl")
    samples = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    assert sources and samples
    assert all(not source_record_errors(s) for s in sources)
    assert all(not sample_record_errors(r) for r in samples)
    assert set(samples[0]) == set(SAMPLE_SCHEMA)
    assert set(sources[0]) == set(SOURCE_SCHEMA)


def test_sample_metadata_has_required_provenance(built_dataset: Path) -> None:
    for record in read_jsonl(built_dataset / "manifests" / "samples.jsonl"):
        assert record["sample_id"] == sample_id_for(record["source_id"], record["variant_index"])
        assert record["source_license"] == "CC0"
        assert record["source_original_id"].startswith("test:")
        assert record["image_format"] == "PNG"
        assert record["width"] == 256 or record["height"] == 256
        assert record["file_size_bytes"] == (built_dataset / record["relative_path"]).stat().st_size
        assert record["file_sha256"] == sha256_file(built_dataset / record["relative_path"])
        assert record["generator_version"] and len(record["config_sha256"]) == 64


@pytest.fixture
def sample_record(built_dataset: Path) -> dict:
    return read_jsonl(built_dataset / "manifests" / "samples.jsonl")[3]


def test_missing_field_is_reported(sample_record: dict) -> None:
    broken = copy.deepcopy(sample_record)
    del broken["labels"]
    assert any("missing field 'labels'" in e for e in sample_record_errors(broken))


def test_boolean_is_not_accepted_as_int(sample_record: dict) -> None:
    broken = copy.deepcopy(sample_record)
    broken["width"] = True
    assert any("'width'" in e for e in sample_record_errors(broken))


@pytest.mark.parametrize("labels", [{"blur": 5}, {"blur": "1"}, {}])
def test_invalid_labels_are_reported(sample_record: dict, labels: dict) -> None:
    broken = copy.deepcopy(sample_record)
    broken["labels"] = {**{k: 0 for k in sample_record["labels"]}, **labels} if labels else {}
    assert sample_record_errors(broken)


def test_unexpected_field_and_bad_enum_are_reported(sample_record: dict) -> None:
    broken = copy.deepcopy(sample_record)
    broken["extra"] = 1
    broken["split"] = "holdout"
    errors = sample_record_errors(broken)
    assert any("unexpected field 'extra'" in e for e in errors)
    assert any("invalid split" in e for e in errors)


def test_jsonl_writes_are_byte_deterministic(tmp_path: Path) -> None:
    records = [{"b": 1, "a": [1, 2]}, {"z": None, "y": "é"}]
    write_jsonl(tmp_path / "a.jsonl", records)
    write_jsonl(tmp_path / "b.jsonl", [dict(reversed(list(r.items()))) for r in records])
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert read_jsonl(tmp_path / "a.jsonl") == records


@pytest.mark.parametrize("override", [
    {"split": {"train": 0.8, "validation": 0.15, "test": 0.15}},
    {"bands": {"gaussian_blur": {"mild": [1.0, 2.0], "moderate": [1.8, 3.5]}}},
    {"variants": {"pair_candidates": [["underexposure", "overexposure"]]}},
    {"variants": {"severity_levels": [0, 1]}},
    {"benign": {"jpeg_quality": [50, 96]}},
    {"dataset": {"output_format": "jpeg"}},
])
def test_invalid_configurations_are_rejected(override: dict) -> None:
    with pytest.raises(ConfigError):
        load_config(overrides=override)

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ml.data_engineering.fileio import read_json, read_jsonl, write_jsonl
from ml.data_engineering.validation import validate_dataset
from ml.scripts import dataset_report
from ml.scripts import validate_dataset as validate_cli


def _run(root: Path) -> dict[str, Any]:
    cfg = read_json(root / "manifests" / "pipeline_config.json")
    return validate_dataset(root, cfg, check_files=True, workers=1, log=lambda _: None)


def _status(report: dict[str, Any], name: str) -> str:
    return next(c["status"] for c in report["checks"] if c["name"] == name)


def _edit_samples(root: Path, edit: Callable[[list[dict[str, Any]]], None]) -> None:
    path = root / "manifests" / "samples.jsonl"
    records = read_jsonl(path)
    edit(records)
    write_jsonl(path, records)


def test_generated_dataset_is_valid(built_dataset: Path) -> None:
    report = _run(built_dataset)
    failed = [c for c in report["checks"] if c["status"] == "fail"]
    assert report["valid"], failed
    assert _status(report, "cross_partition_leakage") == "pass"
    assert _status(report, "labels_consistent") == "pass"
    assert _status(report, "degradation_parameters_valid") == "pass"
    assert _status(report, "generated_files_valid") == "pass"


def test_cli_exit_codes_and_report(built_dataset: Path, tmp_path: Path) -> None:
    assert validate_cli.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 0
    assert dataset_report.main(["--dataset-root", str(built_dataset), "--out-dir", str(tmp_path / "r")]) == 0
    card = (tmp_path / "r" / "dataset_card.md").read_text(encoding="utf-8")
    summary = read_json(tmp_path / "r" / "dataset_summary.json")
    assert summary["samples"]["total"] == len(read_jsonl(built_dataset / "manifests" / "samples.jsonl"))
    assert "Overall quality class" in card and "Validation" in card
    _edit_samples(built_dataset, lambda rs: rs[0]["labels"].__setitem__("blur", 3))
    assert validate_cli.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 1


def _set_label(records: list[dict[str, Any]]) -> None:
    target = next(r for r in records if r["variant_kind"] == "clean")
    target["labels"]["noise"] = 2


def _cross_split(records: list[dict[str, Any]]) -> None:
    record = records[0]
    record["split"] = "test" if record["split"] != "test" else "train"


def _param_out_of_band(records: list[dict[str, Any]]) -> None:
    record = next(r for r in records if r["variant_kind"] == "single" and r["operations"][0]["op"] == "gaussian_noise")
    record["operations"][0]["params"]["sigma"] = 2.5  # dead zone between none and mild


def _duplicate_id(records: list[dict[str, Any]]) -> None:
    records[1]["sample_id"] = records[0]["sample_id"]


def _missing_field(records: list[dict[str, Any]]) -> None:
    del records[2]["source_license"]


def _wrong_seed(records: list[dict[str, Any]]) -> None:
    records[4]["sample_seed"] += 1


@pytest.mark.parametrize("edit,check", [
    (_set_label, "labels_consistent"),
    (_cross_split, "cross_partition_leakage"),
    (_param_out_of_band, "degradation_parameters_valid"),
    (_duplicate_id, "duplicate_sample_ids"),
    (_missing_field, "sample_metadata_complete"),
    (_wrong_seed, "labels_consistent"),
])
def test_tampered_manifest_fails_the_right_check(built_dataset: Path, edit: Callable[..., None], check: str) -> None:
    records = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    if edit is _param_out_of_band and not any(
            r["variant_kind"] == "single" and r["operations"][0]["op"] == "gaussian_noise" for r in records):
        pytest.skip("fixture produced no single gaussian-noise variant")
    _edit_samples(built_dataset, edit)
    report = _run(built_dataset)
    assert not report["valid"]
    assert _status(report, check) == "fail"


def test_corrupted_generated_file_is_detected(built_dataset: Path) -> None:
    record = read_jsonl(built_dataset / "manifests" / "samples.jsonl")[5]
    path = built_dataset / record["relative_path"]
    path.write_bytes(path.read_bytes()[:200])
    report = _run(built_dataset)
    assert _status(report, "generated_files_valid") == "fail"


def test_missing_generated_file_is_detected(built_dataset: Path) -> None:
    record = read_jsonl(built_dataset / "manifests" / "samples.jsonl")[6]
    (built_dataset / record["relative_path"]).unlink()
    assert _status(_run(built_dataset), "generated_files_valid") == "fail"


def test_orphan_file_is_reported_as_warning(built_dataset: Path) -> None:
    (built_dataset / "generated" / "train" / "stray.png").write_bytes(b"not an image")
    report = _run(built_dataset)
    assert _status(report, "orphan_files") == "warn"
    assert report["valid"]


def test_duplicate_sources_are_detected(built_dataset: Path) -> None:
    path = built_dataset / "manifests" / "sources.jsonl"
    sources = read_jsonl(path)
    sources[1]["dhash"] = sources[0]["dhash"]
    write_jsonl(path, sources)
    assert _status(_run(built_dataset), "duplicate_source_images") == "fail"

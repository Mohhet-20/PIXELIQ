"""End-to-end extraction and validation-report CLIs on a small generated dataset; analysis helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.data_engineering.fileio import read_json, read_jsonl
from ml.features import FEATURE_NAMES
from ml.features.analysis import rank_auc, spearman
from ml.features.table import read_feature_table
from ml.scripts import extract_features, feature_report


def test_extraction_cli_is_complete_and_independent_of_worker_count(built_dataset: Path) -> None:
    samples = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    one, two = built_dataset / "features_w1", built_dataset / "features_w2"
    assert extract_features.main(["--dataset-root", str(built_dataset), "--out-dir", str(one), "--workers", "1"]) == 0
    assert extract_features.main(["--dataset-root", str(built_dataset), "--out-dir", str(two), "--workers", "2"]) == 0
    assert (one / "features.csv").read_bytes() == (two / "features.csv").read_bytes()
    ids, matrix = read_feature_table(one / "features.csv")
    assert ids == [s["sample_id"] for s in samples]
    assert matrix.shape == (len(samples), len(FEATURE_NAMES)) and np.isfinite(matrix).all()
    summary = read_json(one / "extraction_summary.json")
    assert summary["succeeded"] == len(samples) and summary["failed"] == 0
    log = read_jsonl(one / "extraction_log.jsonl")
    assert all(r["ok"] and "values" not in r and r["metadata"]["analysis_scale"] == 1.0 for r in log)


def test_extraction_cli_reports_files_that_differ_from_the_manifest(built_dataset: Path) -> None:
    sample = read_jsonl(built_dataset / "manifests" / "samples.jsonl")[0]
    path = built_dataset / sample["relative_path"]
    path.write_bytes(path.read_bytes() + b"tampered")
    out = built_dataset / "features"
    assert extract_features.main(["--dataset-root", str(built_dataset), "--workers", "1", "--limit", "3"]) == 1
    summary = read_json(out / "extraction_summary.json")
    assert summary["errors"] == {"manifest_hash_mismatch": 1} and summary["succeeded"] == 2
    ids, _ = read_feature_table(out / "features.csv")
    assert sample["sample_id"] not in ids


def test_feature_report_on_train_split(built_dataset: Path) -> None:
    assert extract_features.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 0
    assert feature_report.main(["--dataset-root", str(built_dataset), "--split", "train"]) == 0
    report = read_json(built_dataset / "features" / "report" / "feature_report_train.json")
    health, analysis = report["operational_health"], report["analysis"]
    assert health["table_non_finite_values"] == 0 and health["table_rows"] == health["extraction"]["succeeded"]
    assert analysis["split"] == "train" and analysis["non_finite_values"] == 0
    assert len(analysis["distributions"]) == len(FEATURE_NAMES)
    assert analysis["paired_directions"], "single-degradation pairs expected in the train split"
    assert all(0.0 <= row["agreement"] <= 1.0 for row in analysis["paired_directions"])
    markdown = (built_dataset / "features" / "report" / "feature_report_train.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Feature validation report (train split)")
    assert "Part 1 — Operational health (all splits" in markdown and "Part 2 — Analysis (train split only)" in markdown


def test_feature_report_analysis_uses_only_the_requested_split(built_dataset: Path) -> None:
    assert extract_features.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 0
    samples = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    report = feature_report.build_report(built_dataset, built_dataset / "features", "train")
    train_count = sum(s["split"] == "train" for s in samples)
    assert report["analysis"]["split_samples_with_features"] == train_count < len(samples)
    assert report["operational_health"]["table_rows"] == len(samples)
    with pytest.raises(ValueError, match="restricted"):
        feature_report.build_report(built_dataset, built_dataset / "features", "test")


def test_feature_report_refuses_the_test_split(built_dataset: Path) -> None:
    with pytest.raises(SystemExit):
        feature_report.main(["--dataset-root", str(built_dataset), "--split", "test"])


def test_rank_auc_and_spearman() -> None:
    assert rank_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert rank_auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert rank_auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert rank_auc(np.array([2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rank_auc(np.array([]), np.array([1.0]))
    x = np.arange(10.0)
    assert spearman(x, x**3) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert spearman(x, np.ones(10)) == 0.0

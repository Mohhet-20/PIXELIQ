"""End-to-end Phase 3 workflow on a small synthetic dataset: train, reproduce, save/load, freeze, test guard."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ml.data_engineering.fileio import read_json, sha256_file
from ml.features import FEATURE_NAMES
from ml.features.schema import schema_fingerprint
from ml.scripts import evaluate_test, train_models
from ml.tests.training_fixtures import TRAINING_TEST_CONFIG, build_training_dataset, read_dataset, write_dataset
from ml.training.bundle import FREEZE_FILE, MODEL_FILE, BundleError, load_bundle
from ml.training.config import load_training_config
from ml.training.data import TRAINING_SPLITS, load_splits
from ml.training.pipeline import evaluate_test_once, freeze_run, run_training
from ml.training.targets import DEFECTS, QUALITY_CLASSES


def _quiet(_message: str) -> None:
    return None


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, object]]:
    root = build_training_dataset(tmp_path_factory.mktemp("training") / "ds")
    config = load_training_config(overrides=TRAINING_TEST_CONFIG)
    run_dir = run_training(root, config, root / "runs", progress=_quiet)
    return root, run_dir, config


def _copy_dataset(root: Path, target: Path) -> Path:
    shutil.copytree(root / "manifests", target / "manifests")
    shutil.copytree(root / "features", target / "features")
    return target


def test_training_is_reproducible(trained: tuple[Path, Path, dict[str, object]], tmp_path: Path) -> None:
    root, run_dir, config = trained
    again = run_training(root, config, tmp_path / "runs", progress=_quiet)  # type: ignore[arg-type]
    first, second = read_json(run_dir / "metadata.json"), read_json(again / "metadata.json")
    for key in ("defect_probabilities_sha256", "quality_probabilities_sha256"):
        assert first["validation"][key] == second["validation"][key]
    assert first["defect_model"] == second["defect_model"] and first["quality_model"] == second["quality_model"]


def test_metadata_is_complete_and_consistent(trained: tuple[Path, Path, dict[str, object]]) -> None:
    root, run_dir, _ = trained
    metadata = read_json(run_dir / "metadata.json")
    bundle, _ = load_bundle(run_dir)
    assert metadata["features"]["schema_fingerprint"] == schema_fingerprint() == bundle.feature_schema_fingerprint
    assert metadata["features"]["names"] == list(FEATURE_NAMES) == list(bundle.feature_names)
    assert metadata["artifacts"][MODEL_FILE]["sha256"] == sha256_file(run_dir / MODEL_FILE)
    assert [metadata["defect_model"]["thresholds"][d] for d in DEFECTS] == list(bundle.thresholds)
    assert metadata["dataset"]["test_split_loaded"] is False
    assert metadata["dataset"]["samples_manifest_sha256"] == sha256_file(root / "manifests" / "samples.jsonl")
    assert metadata["dataset"]["train"]["samples"] == 24 * 10 and metadata["dataset"]["validation"]["samples"] == 80
    assert {"python", "numpy", "scikit-learn"} <= set(metadata["runtime"])
    assert metadata["seeds"]["training"] == metadata["training_config"]["training"]["seed"]
    results = read_json(run_dir / "training_results.json")
    assert all(f["shared_groups"] == 0 and f["shared_sources"] == 0 for f in results["cv"]["folds"])
    assert {r["family"] for r in results["defects"]["families"]} == set(TRAINING_TEST_CONFIG["candidates"])
    assert (run_dir / "model_selection.md").read_text("utf-8").startswith("# Model selection report")


def test_loaded_bundle_predicts_valid_probabilities(trained: tuple[Path, Path, dict[str, object]]) -> None:
    root, run_dir, _ = trained
    bundle, _ = load_bundle(run_dir)
    data, _ = load_splits(root, TRAINING_SPLITS, expected_fingerprint=schema_fingerprint())
    features = data["validation"].features
    defect_p = bundle.defect_probabilities(features)
    quality_p = bundle.quality_probabilities(features)
    assert defect_p.shape == (len(features), len(DEFECTS)) and quality_p.shape == (len(features), len(QUALITY_CLASSES))
    assert np.all((defect_p >= 0) & (defect_p <= 1)) and np.allclose(quality_p.sum(axis=1), 1.0)
    assert np.array_equal(bundle.defect_predictions(features),
                          (defect_p >= np.asarray(bundle.thresholds)[None, :]).astype(np.int8))
    assert np.array_equal(bundle.quality_predictions(features), quality_p.argmax(axis=1))
    with pytest.raises(ValueError, match="schema order"):
        bundle.defect_probabilities(features[:, :10])
    broken = features.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        bundle.quality_probabilities(broken)


def test_load_refuses_a_tampered_model(trained: tuple[Path, Path, dict[str, object]], tmp_path: Path) -> None:
    _, run_dir, _ = trained
    copy = tmp_path / "copy"
    shutil.copytree(run_dir, copy)
    with (copy / MODEL_FILE).open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(BundleError, match="SHA-256"):
        load_bundle(copy)


def test_freeze_and_the_test_evaluation_guard(trained: tuple[Path, Path, dict[str, object]], tmp_path: Path) -> None:
    root, run_dir, _ = trained
    release, reports = tmp_path / "release", tmp_path / "reports"
    with pytest.raises(BundleError, match="not frozen"):
        evaluate_test_once(release, reports, root)
    record = freeze_run(run_dir, release, reports, root)
    assert record["reproduction"]["validation_predictions_reproduced"] is True
    assert (reports / "model_selection.md").is_file() and (release / FREEZE_FILE).is_file()
    with pytest.raises(BundleError, match="already holds"):
        freeze_run(run_dir, release, reports, root)

    result = evaluate_test_once(release, reports, root)
    assert result["evaluation_number"] == 1 and result["model_sha256"] == sha256_file(release / MODEL_FILE)
    assert result["evaluation"]["split"] == "test" and result["evaluation"]["samples"] == 80
    assert (reports / "test_evaluation.md").read_text("utf-8").startswith("# Final test evaluation")
    first_report = (reports / "test_evaluation.json").read_bytes()
    with pytest.raises(BundleError, match="already evaluated"):
        evaluate_test_once(release, reports, root)
    with pytest.raises(BundleError, match="already evaluated"):  # an extension reason does not bypass a repeat
        evaluate_test_once(release, reports, root, extension_reason="same model")
    repeat = evaluate_test_once(release, reports, root, allow_repeat=True)
    assert repeat["evaluation_number"] == 2 and repeat["kind"] == "repeat"
    assert len(repeat["prior_test_evaluations"]) == 1
    assert (reports / "test_evaluation.json").read_bytes() == first_report  # earlier reports are never rewritten
    assert (reports / "test_evaluation_2.md").read_text("utf-8").startswith("# Test evaluation 2 (repeat)")

    metadata = json.loads((release / "metadata.json").read_text("utf-8"))
    metadata["defect_model"]["thresholds"]["blur"] = 0.01  # editing a frozen bundle invalidates the freeze
    (release / "metadata.json").write_bytes(json.dumps(metadata).encode("utf-8"))
    with pytest.raises(BundleError, match="changed after freezing"):
        evaluate_test_once(release, reports, root, allow_repeat=True)


def test_freeze_refuses_a_changed_dataset(trained: tuple[Path, Path, dict[str, object]], tmp_path: Path) -> None:
    root, run_dir, _ = trained
    other = _copy_dataset(root, tmp_path / "ds")
    samples, sources, rows = read_dataset(other)
    rows[0][1] = repr(float(rows[0][1]) + 1.0)
    write_dataset(other, samples, sources, rows)
    with pytest.raises(BundleError, match="dataset changed"):
        freeze_run(run_dir, tmp_path / "release", tmp_path / "reports", other)


def test_cli_reports_integrity_errors_and_refuses_unfrozen_test(tmp_path: Path) -> None:
    root = build_training_dataset(tmp_path / "ds")
    samples, sources, rows = read_dataset(root)
    samples[0]["overall_quality"] = "EXCELLENT"
    write_dataset(root, samples, sources, rows)
    assert train_models.main(["--dataset-root", str(root), "--runs-dir", str(tmp_path / "runs")]) == 1
    assert not (tmp_path / "runs").exists()
    assert evaluate_test.main(["--dataset-root", str(root), "--release-dir", str(tmp_path / "release"),
                               "--reports-dir", str(tmp_path / "reports")]) == 1

"""Severity targets, ordinal models and metrics, the expanded bundle interface and the extended test guard."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.data_engineering.fileio import read_json, read_jsonl, sha256_file
from ml.data_engineering.labeling import defects_present, labels_from_operations, overall_quality
from ml.features import FEATURE_NAMES
from ml.features.schema import schema_fingerprint
from ml.tests.training_fixtures import TRAINING_TEST_CONFIG, build_training_dataset
from ml.training.bundle import BundleError, BundlePrediction, load_bundle
from ml.training.config import load_training_config
from ml.training.data import TRAINING_SPLITS, load_splits
from ml.training.metrics import ordinal_metrics
from ml.training.pipeline import LEDGER_FILE, evaluate_test_once, freeze_run, run_training
from ml.training.pipeline import test_evaluation_ledger as read_ledger
from ml.training.severity import fit_severity_model
from ml.training.targets import DEFECTS, label_issues, severity_targets


def _sample(operations: list[dict[str, Any]]) -> dict[str, Any]:
    labels = labels_from_operations(operations)
    return {"sample_id": "s-v01", "operations": operations, "labels": labels,
            "defects_present": defects_present(labels), "overall_quality": overall_quality(labels)}


def _op(defect: str, severity: int) -> dict[str, Any]:
    return {"op": "x", "defect": defect, "severity": severity}


def test_severity_targets_for_clean_single_benign_and_compound_samples() -> None:
    samples = [_sample([]), _sample([_op("blur", 2)]), _sample([_op("compression", 0)]),
               _sample([_op("blur", 1), _op("noise", 3), _op("compression", 2), _op("blur", 3)])]
    targets = severity_targets(samples)
    assert targets.shape == (4, 6) and targets.dtype == np.int64
    assert targets[0].tolist() == [0, 0, 0, 0, 0, 0]
    assert targets[1].tolist() == [2, 0, 0, 0, 0, 0]
    assert targets[2].tolist() == [0, 0, 0, 0, 0, 0]  # benign: severity-0 operation is absent
    assert targets[3].tolist() == [3, 0, 0, 3, 2, 0]  # compound keeps every defect; blur takes the maximum
    assert not label_issues(samples)


def test_invalid_and_inconsistent_severity_is_reported() -> None:
    bad_value = _sample([_op("noise", 2)])
    bad_value["labels"]["noise"] = 5
    disagree = _sample([_op("noise", 2)])
    disagree["labels"]["noise"] = 1  # still "present", but not the severity the operation recorded
    disagree["overall_quality"] = overall_quality(disagree["labels"])
    codes = label_issues([bad_value, disagree]).counts
    assert codes["invalid_severity"] == 1 and codes["labels_disagree_with_operations"] == 1


def test_ordinal_metrics_known_values() -> None:
    truth = np.array([0, 0, 1, 2, 3, 3])
    predicted = np.array([0, 1, 1, 2, 1, 3])
    probabilities = np.eye(4)[predicted]
    m = ordinal_metrics(truth, probabilities)
    assert m["mae"] == pytest.approx(3 / 6)  # errors 0, 1, 0, 0, 2, 0
    assert m["mae_by_true_level"] == {"0": 0.5, "1": 0.0, "2": 0.0, "3": 1.0}
    assert m["macro_mae"] == pytest.approx(0.375) and m["mae_when_present"] == pytest.approx(0.5)
    assert m["error_distance"]["counts"] == {"0": 4, "1": 1, "2": 1, "3": 0}
    assert m["confusion"]["matrix"] == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]]
    assert m["support"] == {"0": 2, "1": 1, "2": 1, "3": 2}
    assert m["per_level"]["1"]["precision"] == pytest.approx(1 / 3) and m["per_level"]["1"]["recall"] == 1.0
    assert 0.0 < m["quadratic_weighted_kappa"] < 1.0


def test_ordinal_metrics_mark_undefined_values() -> None:
    m = ordinal_metrics(np.zeros(5, dtype=int), np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)))
    assert m["quadratic_weighted_kappa"] is None and "quadratic_weighted_kappa" in m["undefined"]
    assert m["mae"] == 0.0 and m["mae_when_present"] is None
    assert m["per_level"]["2"]["recall"] is None  # no true level-2 samples: undefined, not 0


@pytest.mark.parametrize("approach", ["multiclass", "ordinal"])
def test_severity_models_return_valid_level_distributions(approach: str) -> None:
    rng = np.random.default_rng(0)
    levels = rng.integers(0, 4, size=400)
    features = rng.normal(size=(400, 5)) + levels[:, None] * 1.5
    model = fit_severity_model(approach, "logistic_regression", {"C": 1.0}, features, levels, seed=0)
    probabilities = model.probabilities(features)
    assert probabilities.shape == (400, 4) and np.all(probabilities >= -1e-12)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    predicted = model.predict(features)
    assert set(predicted.tolist()) <= {0, 1, 2, 3} and np.mean(predicted == levels) > 0.6
    assert len(model.models) == (1 if approach == "multiclass" else 3)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = build_training_dataset(tmp_path_factory.mktemp("severity") / "ds")
    config = load_training_config(overrides=TRAINING_TEST_CONFIG)
    return root, run_training(root, config, root / "runs", progress=lambda _m: None)


def test_bundle_predict_interface(trained: tuple[Path, Path]) -> None:
    root, run_dir = trained
    bundle, metadata = load_bundle(run_dir)
    data, _ = load_splits(root, TRAINING_SPLITS, expected_fingerprint=schema_fingerprint())
    features = data["validation"].features
    prediction = bundle.predict(features)
    n = len(features)
    assert isinstance(prediction, BundlePrediction)
    assert prediction.defect_names == DEFECTS and prediction.quality_classes == ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
    assert prediction.defect_probabilities.shape == (n, 6) and prediction.defect_decisions.dtype == np.int8
    assert prediction.severity.shape == (n, 6) and set(np.unique(prediction.severity)) <= {0, 1, 2, 3}
    assert prediction.severity_probabilities.shape == (n, 6, 4)
    assert np.allclose(prediction.severity_probabilities.sum(axis=2), 1.0)
    assert np.array_equal(prediction.severity, prediction.severity_probabilities.argmax(axis=2))
    assert np.array_equal(prediction.defect_decisions, bundle.defect_predictions(features))
    assert len(prediction.quality_class) == n and set(prediction.quality_class) <= set(prediction.quality_classes)
    assert prediction.model_version == metadata["model_version"] != ""
    assert prediction.feature_schema_fingerprint == schema_fingerprint() == metadata["features"]["schema_fingerprint"]
    assert metadata["severity_model"]["approach"] in ("multiclass", "ordinal")
    assert metadata["bundle_format_version"] == "2.0"

    mapping = dict(zip(FEATURE_NAMES, features[0].tolist(), strict=True))
    single = bundle.predict(bundle.features_from_mapping(mapping))
    assert np.array_equal(single.severity[0], prediction.severity[0])
    with pytest.raises(ValueError, match="missing"):
        bundle.features_from_mapping({k: v for k, v in mapping.items() if k != FEATURE_NAMES[0]})
    with pytest.raises(ValueError, match="unknown"):
        bundle.features_from_mapping({**mapping, "made_up": 1.0})
    with pytest.raises(ValueError, match="NaN"):
        bundle.features_from_mapping({**mapping, FEATURE_NAMES[3]: float("nan")})


def test_expanded_bundle_reloads_and_reproduces(trained: tuple[Path, Path], tmp_path: Path) -> None:
    root, run_dir = trained
    data, _ = load_splits(root, TRAINING_SPLITS, expected_fingerprint=schema_fingerprint())
    first, _ = load_bundle(run_dir)
    second, _ = load_bundle(run_dir)
    features = data["validation"].features
    assert np.array_equal(first.severity_probabilities(features), second.severity_probabilities(features))
    record = freeze_run(run_dir, tmp_path / "release", tmp_path / "reports", root)
    assert record["reproduction"]["validation_predictions_reproduced"]
    assert "severity_probabilities_sha256" in record["reproduction"]


def test_old_bundle_format_is_refused(trained: tuple[Path, Path], tmp_path: Path) -> None:
    _, run_dir = trained
    copy_dir = tmp_path / "old"
    shutil.copytree(run_dir, copy_dir)
    metadata = read_json(copy_dir / "metadata.json")
    metadata["bundle_format_version"] = "1.0"
    (copy_dir / "metadata.json").write_bytes(json.dumps(metadata).encode("utf-8"))
    with pytest.raises(BundleError, match="format"):
        load_bundle(copy_dir)


def test_extension_guard_preserves_history(trained: tuple[Path, Path], tmp_path: Path) -> None:
    root, run_dir = trained
    reports, release = tmp_path / "reports", tmp_path / "release"
    reports.mkdir()
    legacy = {"evaluated_at": "2026-12-05T18:51:20+00:00", "model_sha256": "a" * 64, "model_version": "old",
              "evaluation_number": 1, "history": [], "evaluation": {}}
    (reports / "test_evaluation.json").write_bytes(json.dumps(legacy).encode("utf-8"))
    legacy_bytes = (reports / "test_evaluation.json").read_bytes()
    ledger = read_ledger(reports)
    assert len(ledger) == 1 and ledger[0]["model_sha256"] == "a" * 64 and ledger[0]["seeded_from_legacy_report"]

    freeze_run(run_dir, release, reports, root)
    with pytest.raises(BundleError, match="declared extension"):
        evaluate_test_once(release, reports, root)
    with pytest.raises(BundleError, match="declared extension"):
        evaluate_test_once(release, reports, root, extension_reason="   ")
    result = evaluate_test_once(release, reports, root, extension_reason="severity heads added")
    assert result["kind"] == "extension" and result["evaluation_number"] == 2
    assert result["prior_test_evaluations"][0]["model_sha256"] == "a" * 64
    assert result["model_sha256"] == sha256_file(release / "model.joblib")
    assert result["feature_schema_fingerprint"] == schema_fingerprint()
    assert "severity" in result["evaluation"] and result["tasks"] == ["defect_presence", "severity", "quality"]
    markdown = (reports / "test_evaluation_2.md").read_text("utf-8")
    assert "Disclosure: this test split had already been evaluated 1 time(s)" in markdown
    assert (reports / "test_evaluation.json").read_bytes() == legacy_bytes
    entries = read_jsonl(reports / LEDGER_FILE)
    assert [e["kind"] for e in entries] == ["first", "extension"]
    with pytest.raises(BundleError, match="already evaluated"):
        evaluate_test_once(release, reports, root, extension_reason="again")


def test_severity_training_is_reproducible(trained: tuple[Path, Path], tmp_path: Path) -> None:
    root, run_dir = trained
    config = load_training_config(overrides=copy.deepcopy(TRAINING_TEST_CONFIG))
    again = run_training(root, config, tmp_path / "runs", progress=lambda _m: None)
    first, second = read_json(run_dir / "metadata.json"), read_json(again / "metadata.json")
    assert first["validation"]["severity_probabilities_sha256"] == second["validation"]["severity_probabilities_sha256"]
    assert first["severity_model"] == second["severity_model"]

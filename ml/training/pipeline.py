"""End-to-end steps behind the three CLIs: train a run, freeze a run into the release, evaluate on test once.

1. :func:`run_training` loads train + validation (never test), runs :func:`selection.train_and_select`,
   evaluates the selected bundle on validation, computes explanations, and writes a run directory:
   ``model.joblib``, ``metadata.json``, ``training_results.json``, ``model_selection.md``.
2. :func:`freeze_run` reloads the run's bundle (checksum-verified), confirms the dataset is unchanged,
   reproduces the validation predictions bit for bit, then copies the bundle to the release directory with a
   ``freeze.json`` record and publishes the model-selection report.
3. :func:`evaluate_test_once` requires the frozen release (:func:`bundle.authorize_test_evaluation`), loads the
   test split with the access token, evaluates, and writes the test report. A second evaluation is refused
   unless explicitly allowed, and is then recorded as a repeat.
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ml.data_engineering.fileio import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from ml.features import FEATURE_NAMES
from ml.training.bundle import (
    FREEZE_FILE,
    METADATA_FILE,
    MODEL_FILE,
    BundleError,
    QualityModelBundle,
    array_sha256,
    authorize_test_evaluation,
    freeze_record,
    load_bundle,
    runtime_versions,
    save_bundle,
)
from ml.training.config import training_config_sha256
from ml.training.data import TRAINING_SPLITS, DatasetProvenance, SplitData, load_splits
from ml.training.evaluation import evaluate_bundle
from ml.training.explain import explain_bundle
from ml.training.report import render_model_selection, render_test_report
from ml.training.selection import train_and_select
from ml.training.targets import DEFECTS, QUALITY_CLASSES, SEVERITY_LABELS, SEVERITY_LEVELS

Progress = Callable[[str], None]
RESULTS_FILE = "training_results.json"
SELECTION_REPORT = "model_selection.md"
TEST_REPORT = "test_evaluation"
LEDGER_FILE = "test_evaluations.jsonl"
LEGACY_TASKS = ["defect_presence", "quality"]
CURRENT_TASKS = ["defect_presence", "severity", "quality"]

TARGET_DEFINITIONS = {
    "defects": {
        "names": list(DEFECTS),
        "definition": "binary presence: samples.jsonl labels[defect] >= 1 (generator severity 0-3); multi-label",
        "negatives": "clean and benign samples (all operations at severity 0) are negative for every defect",
    },
    "severity": {
        "names": list(DEFECTS),
        "levels": {str(level): name for level, name in zip(SEVERITY_LEVELS, SEVERITY_LABELS, strict=True)},
        "definition": "samples.jsonl labels[defect] (0-3), verified equal to labeling.labels_from_operations; "
                      "0 for absent defects; compound samples keep every defect's severity",
    },
    "quality": {
        "classes": list(QUALITY_CLASSES),
        "definition": "samples.jsonl overall_quality, verified equal to ml.data_engineering.labeling.overall_quality",
    },
}
PREPROCESSING = {
    "dummy": "none",
    "logistic_regression": "signed log1p (fixed) -> StandardScaler (fitted on training rows only)",
    "random_forest": "none (raw features)",
    "hist_gradient_boosting": "none (raw features; internal 255-bin quantisation fitted on training rows)",
}


def label_distribution(data: SplitData) -> dict[str, Any]:
    return {
        "samples": len(data),
        "sources": len(set(data.sources)),
        "groups": len(set(data.groups)),
        "defect_positives": {d: int(data.defects[:, j].sum()) for j, d in enumerate(DEFECTS)},
        "defect_prevalence": {d: round(float(data.defects[:, j].mean()), 4) for j, d in enumerate(DEFECTS)},
        "severity_counts": {d: {str(k): int(np.sum(data.severity[:, j] == k)) for k in SEVERITY_LEVELS}
                            for j, d in enumerate(DEFECTS)},
        "quality_counts": {c: int(np.sum(data.quality == k)) for k, c in enumerate(QUALITY_CLASSES)},
        "defects_per_sample": {str(k): v for k, v in sorted(Counter(data.defects.sum(axis=1).tolist()).items())},
        "variant_kinds": dict(sorted(Counter(str(s["variant_kind"]) for s in data.samples).items())),
    }


def _prediction_hashes(bundle: QualityModelBundle, data: SplitData) -> dict[str, str]:
    return {"defect_probabilities_sha256": array_sha256(bundle.defect_probabilities(data.features)),
            "severity_probabilities_sha256": array_sha256(bundle.severity_probabilities(data.features)),
            "quality_probabilities_sha256": array_sha256(bundle.quality_probabilities(data.features))}


def _test_split_identity(dataset_root: Path) -> dict[str, int]:
    """Counts of test-split identities only (no labels or features), for the dataset description."""
    samples = [s for s in read_jsonl(dataset_root / "manifests" / "samples.jsonl") if s.get("split") == "test"]
    return {"samples": len(samples), "sources": len({s["source_id"] for s in samples}),
            "groups": len({s["group_id"] for s in samples})}


def run_training(dataset_root: Path, config: dict[str, Any], runs_dir: Path, *, features_dir: Path | None = None,
                 progress: Progress = print) -> Path:
    """Train, select and document one run. Returns the run directory."""
    started = datetime.now(UTC)
    config_sha = training_config_sha256(config)
    data, provenance = load_splits(dataset_root, TRAINING_SPLITS, features_dir=features_dir,
                                   expected_fingerprint=config["training"]["feature_schema_fingerprint"])
    train, validation = data["train"], data["validation"]
    progress(f"[data] train {len(train)} samples / {len(set(train.groups))} groups; "
             f"validation {len(validation)} samples / {len(set(validation.groups))} groups; test not loaded")
    outcome = train_and_select(train, validation, config, progress)
    bundle = outcome.bundle
    bins = config["calibration"]["ece_bins"]
    validation_eval = evaluate_bundle(bundle, validation, ece_bins=bins)
    progress("[explain] permutation importance on validation")
    explanation = explain_bundle(bundle, train, validation, repeats=config["explainability"]["permutation_repeats"],
                                 seed=config["training"]["seed"])
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{config_sha[:8]}"
    defects_result, quality_result = outcome.results["defects"], outcome.results["quality"]
    severity_result = outcome.results["severity"]
    algorithms = dict.fromkeys([defects_result["selected_family"], severity_result["selected_family"],
                                quality_result["selected_family"]])
    model_version = f"pixeliq-{'+'.join(algorithms)}-{started:%Y%m%d}-{config_sha[:8]}"
    bundle.model_version = model_version
    validation_hashes = _prediction_hashes(bundle, validation)
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "run_id": run_id,
        "created_at": started.isoformat(timespec="seconds"),
        "targets": TARGET_DEFINITIONS,
        "defect_model": {
            "family": defects_result["selected_family"], "candidate": defects_result["selected_candidate"],
            "params": defects_result["selected_params"],
            "preprocessing": PREPROCESSING[defects_result["selected_family"]],
            "pipeline": repr(bundle.defect_models[0]), "calibration": defects_result["calibration_method"],
            "thresholds": defects_result["thresholds"],
            "threshold_objective": "max F1 on train out-of-fold probabilities",
        },
        "severity_model": {
            "family": severity_result["selected_family"], "approach": severity_result["selected_approach"],
            "candidate": severity_result["selected_candidate"], "params": severity_result["selected_params"],
            "preprocessing": PREPROCESSING[severity_result["selected_family"]],
            "pipeline": repr(bundle.severity_models[0].models[0]), "levels": list(SEVERITY_LEVELS),
            "level_names": list(SEVERITY_LABELS), "decision": severity_result["decision"],
            "calibration": "none (severity probabilities are not post-hoc calibrated; no calibrated confidence "
                           "is claimed)",
        },
        "quality_model": {
            "family": quality_result["selected_family"], "candidate": quality_result["selected_candidate"],
            "params": quality_result["selected_params"],
            "preprocessing": PREPROCESSING[quality_result["selected_family"]],
            "pipeline": repr(bundle.quality_model), "calibration": quality_result["calibration_method"],
            "decision": "arg-max of class probabilities",
        },
        "features": {"schema_version": provenance.feature_schema_version,
                     "schema_fingerprint": provenance.feature_schema_fingerprint, "names": list(FEATURE_NAMES)},
        "dataset": {**provenance.as_dict(), "splits_used_for_fitting": ["train"],
                    "splits_used_for_selection": ["validation"], "test_split_loaded": False,
                    "train": label_distribution(train), "validation": label_distribution(validation)},
        "cv": {k: v for k, v in outcome.results["cv"].items() if k != "folds"},
        "seeds": {"training": config["training"]["seed"], "cv": config["training"]["seed"]},
        "training_config": config,
        "training_config_sha256": config_sha,
        "runtime": runtime_versions(),
        "validation": {"note": "validation took part in model, threshold-free family and calibration selection; "
                               "these metrics are optimistic. The locked test evaluation is the unbiased estimate.",
                       "defects": {k: validation_eval["defects"][k] for k in ("macro_f1", "micro_f1", "weighted_f1",
                                                                              "mean_average_precision",
                                                                              "mean_roc_auc", "mean_brier")},
                       "quality": {k: validation_eval["quality"][k] for k in ("accuracy", "macro_f1", "weighted_f1",
                                                                              "macro_roc_auc_ovr", "brier")},
                       "severity": {k: v for k, v in validation_eval["severity"].items() if k != "per_defect"},
                       **validation_hashes},
    }
    run_dir = runs_dir / run_id
    metadata = save_bundle(bundle, run_dir, metadata)
    results = {
        "run_id": run_id,
        "model_version": model_version,
        "dataset": {**metadata["dataset"], "test": _test_split_identity(dataset_root)},
        "targets": TARGET_DEFINITIONS,
        **outcome.results,
        "validation_evaluation": validation_eval,
        "explainability": explanation,
        "artifacts": metadata["artifacts"],
        "wall_time_s": round((datetime.now(UTC) - started).total_seconds(), 1),
    }
    write_json(run_dir / RESULTS_FILE, results)
    (run_dir / SELECTION_REPORT).write_bytes(render_model_selection(results, metadata).encode("utf-8"))
    progress(f"[run] {run_dir}  ({results['wall_time_s']} s)")
    return run_dir


def _check_same_dataset(metadata: dict[str, Any], provenance: DatasetProvenance) -> None:
    recorded = metadata["dataset"]
    for key in ("samples_manifest_sha256", "sources_manifest_sha256", "features_csv_sha256",
                "feature_schema_fingerprint"):
        if recorded.get(key) != getattr(provenance, key):
            raise BundleError(f"dataset changed since training: {key} differs")


def freeze_run(run_dir: Path, release_dir: Path, reports_dir: Path, dataset_root: Path, *,
               features_dir: Path | None = None, replace: bool = False) -> dict[str, Any]:
    """Verify and copy a run into the release directory; publish its model-selection report."""
    if (release_dir / FREEZE_FILE).is_file() and not replace:
        raise BundleError(f"{release_dir} already holds a frozen bundle; pass --replace to supersede it")
    bundle, metadata = load_bundle(run_dir)
    data, provenance = load_splits(dataset_root, ["validation"], features_dir=features_dir,
                                   expected_fingerprint=metadata["features"]["schema_fingerprint"])
    _check_same_dataset(metadata, provenance)
    hashes = _prediction_hashes(bundle, data["validation"])
    reproduced = all(hashes[k] == metadata["validation"][k] for k in hashes)
    if not reproduced:
        raise BundleError("reloaded bundle does not reproduce the recorded validation predictions")
    release_dir.mkdir(parents=True, exist_ok=True)
    for name in (MODEL_FILE, METADATA_FILE, FREEZE_FILE):
        (release_dir / name).unlink(missing_ok=True)
    shutil.copy2(run_dir / MODEL_FILE, release_dir / MODEL_FILE)
    shutil.copy2(run_dir / METADATA_FILE, release_dir / METADATA_FILE)
    record = freeze_record(release_dir, metadata["run_id"], {
        "validation_predictions_reproduced": True, "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **hashes,
    })
    reports_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / SELECTION_REPORT, reports_dir / SELECTION_REPORT)
    shutil.copy2(run_dir / RESULTS_FILE, reports_dir / "model_selection.json")
    return record


def test_evaluation_ledger(reports_dir: Path) -> list[dict[str, Any]]:
    """Every earlier test evaluation, oldest first.

    The ledger file is append-only. If it does not exist yet but a first-generation report
    (``test_evaluation.json``, written before the ledger existed) does, that report and its recorded history
    seed the ledger, so earlier uses of the test split are never forgotten.
    """
    path = reports_dir / LEDGER_FILE
    if path.is_file():
        return read_jsonl(path)
    legacy = reports_dir / f"{TEST_REPORT}.json"
    if not legacy.is_file():
        return []
    previous = read_json(legacy)
    entries = [{"evaluation_number": i + 1, "evaluated_at": h.get("evaluated_at"),
                "model_sha256": h.get("model_sha256"), "kind": "recorded in legacy history", "report": None,
                "tasks": LEGACY_TASKS}
               for i, h in enumerate(previous.get("history", []))]
    entries.append({"evaluation_number": len(entries) + 1, "evaluated_at": previous.get("evaluated_at"),
                    "model_sha256": previous.get("model_sha256"), "model_version": previous.get("model_version"),
                    "kind": "first", "report": f"{TEST_REPORT}.json", "tasks": LEGACY_TASKS,
                    "seeded_from_legacy_report": True})
    return entries


def evaluate_test_once(release_dir: Path, reports_dir: Path, dataset_root: Path, *, features_dir: Path | None = None,
                       allow_repeat: bool = False, extension_reason: str | None = None) -> dict[str, Any]:
    """The locked test evaluation of the frozen release.

    * No earlier evaluation: the first evaluation, written to ``test_evaluation.{json,md}``.
    * The same frozen model was already evaluated: refused unless ``allow_repeat``.
    * A different model was evaluated before: refused unless ``extension_reason`` declares why. The report
      is labelled as an extension and lists every earlier use of the test split.

    Reports are never overwritten: evaluation n > 1 is written to ``test_evaluation_<n>.{json,md}``, and every
    evaluation is appended to ``test_evaluations.jsonl``.
    """
    bundle, metadata, record, access = authorize_test_evaluation(release_dir)
    ledger = test_evaluation_ledger(reports_dir)
    same_model = [e for e in ledger if e.get("model_sha256") == record["model_sha256"]]
    if same_model and not allow_repeat:
        raise BundleError(f"this frozen model ({record['model_sha256'][:12]}) was already evaluated on the test split "
                          f"(evaluation {same_model[-1]['evaluation_number']}). Repeating is refused by default.")
    if ledger and not same_model and not (extension_reason and extension_reason.strip()):
        raise BundleError(f"the test split was already used {len(ledger)} time(s) for other models; a new model may "
                          "be evaluated only as a declared extension (--extension REASON), and its report will "
                          "disclose the earlier use")
    number = len(ledger) + 1
    name = TEST_REPORT if number == 1 else f"{TEST_REPORT}_{number}"
    if (reports_dir / f"{name}.json").exists():
        raise BundleError(f"{reports_dir / name}.json already exists; reports are never overwritten")
    kind = "first" if not ledger else ("repeat" if same_model else "extension")
    data, provenance = load_splits(dataset_root, ["test"], features_dir=features_dir, test_access=access,
                                   expected_fingerprint=metadata["features"]["schema_fingerprint"])
    _check_same_dataset(metadata, provenance)
    evaluation = evaluate_bundle(bundle, data["test"], ece_bins=metadata["training_config"]["calibration"]["ece_bins"])
    evaluated_at = datetime.now(UTC).isoformat(timespec="seconds")
    result = {
        "evaluated_at": evaluated_at,
        "model_version": metadata["model_version"],
        "run_id": metadata["run_id"],
        "model_sha256": record["model_sha256"],
        "metadata_sha256": record["metadata_sha256"],
        "model_file_sha256_at_evaluation": sha256_file(release_dir / MODEL_FILE),
        "feature_schema_fingerprint": metadata["features"]["schema_fingerprint"],
        "evaluation_number": number,
        "kind": kind,
        "extension_reason": extension_reason if kind == "extension" else None,
        "tasks": CURRENT_TASKS,
        "prior_test_evaluations": ledger,
        "label_distribution": label_distribution(data["test"]),
        "thresholds": metadata["defect_model"]["thresholds"],
        "evaluation": evaluation,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(reports_dir / f"{name}.json", result)
    (reports_dir / f"{name}.md").write_bytes(render_test_report(result, metadata).encode("utf-8"))
    entry = {"evaluation_number": number, "evaluated_at": evaluated_at, "model_sha256": record["model_sha256"],
             "model_version": metadata["model_version"], "kind": kind, "report": f"{name}.json",
             "tasks": CURRENT_TASKS, "extension_reason": result["extension_reason"]}
    write_jsonl(reports_dir / LEDGER_FILE, [*ledger, entry])
    return result

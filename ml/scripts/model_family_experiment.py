"""Model-family experiment: ExtraTrees and Isolation Forest against the production model family.

A comparison only. It fits nothing that is saved, never loads the test split and never touches the frozen
release in ml/artifacts/release. It follows the training methodology in ml/training/selection.py:

* hyperparameters within a family: train split, grouped 5-fold CV (StratifiedGroupKFold by group_id);
* per-defect thresholds: F1-optimal on train out-of-fold probabilities;
* calibration (none / sigmoid / isotonic): fitted on train out-of-fold probabilities, chosen by validation
  Brier score with the configured minimum improvement;
* reported metrics: validation split, which took part in selection (optimistic, labelled as such).

Families:

* ``hist_gradient_boosting``: the production family, refitted here with the production grid and seed as the
  reference. Its validation macro F1 must reproduce ml/reports/model_selection.json.
* ``extra_trees``: ``ExtraTreesClassifier`` with the random-forest grid and class weighting.
* ``isolation_forest``: unsupervised. Fitted on images with no defect label only, it gives one "anything
  wrong?" score. It cannot name a defect, so it is compared with the supervised models' any-defect score
  (largest presence probability), using the same grouped CV for its threshold.

Writes ml/reports/model_family_experiment.{json,md}.

    python -m ml.scripts.model_family_experiment
"""

from __future__ import annotations

import argparse
import pickle
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest

from ml.data_engineering.fileio import write_json
from ml.scripts._common import add_dataset_root
from ml.training.calibration import fit_binary_calibrator, fit_multiclass_calibrator
from ml.training.config import DEFAULT_TRAINING_CONFIG, load_training_config
from ml.training.cv import Fold, grouped_folds
from ml.training.data import SplitData, load_splits
from ml.training.metrics import best_f1_threshold, binary_metrics, multiclass_metrics, multilabel_metrics
from ml.training.targets import DEFECTS, QUALITY_CLASSES

F64 = NDArray[np.float64]
REPORT_JSON = Path("ml/reports/model_family_experiment.json")
REPORT_MD = Path("ml/reports/model_family_experiment.md")
PRODUCTION_SELECTION = Path("ml/reports/model_selection.json")

GRIDS: dict[str, list[dict[str, Any]]] = {
    # The random-forest grid of ml/configs/training.toml, so the two tree ensembles are compared like for like.
    "extra_trees": [{"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1},
                    {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 4}],
    # 256 rows per tree (the scikit-learn default) or every clean training row.
    "isolation_forest": [{"n_estimators": 300, "max_samples": 256, "max_features": 1.0},
                         {"n_estimators": 300, "max_samples": 1.0, "max_features": 1.0}],
}
LATENCY_ROWS = 200


def make_classifier(family: str, params: dict[str, Any], seed: int) -> Any:
    if family == "extra_trees":
        return ExtraTreesClassifier(**params, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=seed)
    raise ValueError(family)


def fit_classifier(family: str, params: dict[str, Any], x: F64, y: NDArray[Any], seed: int) -> Any:
    model = make_classifier(family, params, seed)
    model.fit(x, y)
    if isinstance(model, ExtraTreesClassifier):
        model.set_params(n_jobs=1)  # deterministic summation order at prediction time (as in models.py)
    return model


def positive(model: Any, x: F64) -> F64:
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(x.shape[0])
    return np.asarray(model.predict_proba(x)[:, classes.index(1)], dtype=np.float64)


def class_probabilities(model: Any, x: F64) -> F64:
    out = np.zeros((x.shape[0], len(QUALITY_CLASSES)))
    raw = model.predict_proba(x)
    for column, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, column]
    return out


def any_label(split: SplitData) -> NDArray[np.int8]:
    """1 for an image with at least one defect label, else 0."""
    labels: NDArray[np.int8] = np.asarray(split.defects.any(axis=1), dtype=np.int8)
    return labels


def thresholds_for(truth: NDArray[np.int8], probabilities: F64) -> list[float]:
    return [best_f1_threshold(truth[:, j], probabilities[:, j])[0] for j in range(truth.shape[1])]


def model_bytes(model: Any) -> int:
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def single_image_ms(predict: Callable[[F64], Any], features: F64) -> dict[str, float]:
    """Median and 95th-percentile wall time of predicting one image at a time (the API's case)."""
    rows = features[:LATENCY_ROWS]
    predict(rows[:1])  # warm-up
    times = []
    for i in range(rows.shape[0]):
        started = time.perf_counter()
        predict(rows[i:i + 1])
        times.append((time.perf_counter() - started) * 1000.0)
    times.sort()
    return {"median_ms": round(statistics.median(times), 2), "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2)}


# ------------------------------------------------------------------------------------------- presence heads


def presence_family(family: str, grid: Sequence[dict[str, Any]], train: SplitData, validation: SplitData,
                    folds: Sequence[Fold], config: dict[str, Any], log: Callable[[str], None]) -> dict[str, Any]:
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    candidates, best = [], None
    for index, params in enumerate(grid):
        started = time.perf_counter()
        oof = np.full(train.defects.shape, np.nan)
        for fit_idx, held_idx in folds:
            heads = [fit_classifier(family, params, train.features[fit_idx], train.defects[fit_idx, j], seed)
                     for j in range(len(DEFECTS))]
            oof[held_idx] = np.column_stack([positive(h, train.features[held_idx]) for h in heads])
        cv = multilabel_metrics(train.defects, oof, thresholds_for(train.defects, oof), DEFECTS, ece_bins=bins)
        row = {"candidate": f"{family}#{index}", "params": params,
               "cv_mean_average_precision": cv["mean_average_precision"], "cv_macro_f1": cv["macro_f1"],
               "cv_seconds": round(time.perf_counter() - started, 1)}
        candidates.append(row)
        log(f"[presence] {row['candidate']} CV mean AP {row['cv_mean_average_precision']:.4f}")
        if best is None or cv["mean_average_precision"] > best[0]:
            best = (cv["mean_average_precision"], index, oof)
    assert best is not None
    _, index, oof = best
    params = dict(grid[index])
    started = time.perf_counter()
    heads = [fit_classifier(family, params, train.features, train.defects[:, j], seed) for j in range(len(DEFECTS))]
    fit_seconds = time.perf_counter() - started
    val_p = np.column_stack([positive(h, validation.features) for h in heads])

    calibration, calibrated = [], {}
    for method in config["calibration"]["methods"]:
        calibrators = [fit_binary_calibrator(method, train.defects[:, j], oof[:, j], seed) for j in range(len(DEFECTS))]
        cal_oof = np.column_stack([c.transform(oof[:, j]) for j, c in enumerate(calibrators)])
        cal_val = np.column_stack([c.transform(val_p[:, j]) for j, c in enumerate(calibrators)])
        thresholds = thresholds_for(train.defects, cal_oof)
        metrics = multilabel_metrics(validation.defects, cal_val, thresholds, DEFECTS, ece_bins=bins)
        calibrated[method] = (calibrators, cal_oof, cal_val, thresholds, metrics)
        calibration.append({"method": method, "validation_mean_brier": metrics["mean_brier"],
                            "validation_mean_ece": metrics["mean_ece"], "validation_macro_f1": metrics["macro_f1"]})
    none_brier = calibrated["none"][4]["mean_brier"]
    best_method = min(calibration, key=lambda r: r["validation_mean_brier"])["method"]
    method = (best_method if best_method != "none"
              and none_brier - calibrated[best_method][4]["mean_brier"] > config["calibration"]["min_brier_improvement"]
              else "none")
    calibrators, cal_oof, cal_val, thresholds, metrics = calibrated[method]

    def predict(x: F64) -> F64:
        return np.column_stack([c.transform(positive(h, x)) for h, c in zip(heads, calibrators, strict=True)])

    return {
        "family": family, "candidates": candidates, "selected_candidate": f"{family}#{index}", "params": params,
        "calibration": calibration, "calibration_method": method,
        "thresholds": dict(zip(DEFECTS, thresholds, strict=True)),
        "validation": {k: metrics[k] for k in ("macro_f1", "micro_f1", "mean_average_precision", "mean_roc_auc",
                                               "mean_brier", "mean_ece")},
        "validation_per_defect": {d: {k: metrics["per_label"][d][k] for k in ("precision", "recall", "f1",
                                                                              "average_precision", "brier", "ece")}
                                  for d in DEFECTS},
        "fit_seconds_six_heads": round(fit_seconds, 1),
        "size_bytes_six_heads": sum(model_bytes(h) for h in heads),
        "latency_six_heads": single_image_ms(predict, validation.features),
        "_oof_any": cal_oof.max(axis=1), "_val_any": cal_val.max(axis=1),
    }


# ----------------------------------------------------------------------------------------------- quality


def quality_family(family: str, grid: Sequence[dict[str, Any]], train: SplitData, validation: SplitData,
                   folds: Sequence[Fold], config: dict[str, Any], log: Callable[[str], None]) -> dict[str, Any]:
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    candidates, best = [], None
    for index, params in enumerate(grid):
        oof = np.full((len(train), len(QUALITY_CLASSES)), np.nan)
        for fit_idx, held_idx in folds:
            model = fit_classifier(family, params, train.features[fit_idx], train.quality[fit_idx], seed)
            oof[held_idx] = class_probabilities(model, train.features[held_idx])
        cv = multiclass_metrics(train.quality, oof, QUALITY_CLASSES, ece_bins=bins)
        candidates.append({"candidate": f"{family}#{index}", "params": params, "cv_macro_f1": cv["macro_f1"]})
        log(f"[quality] {family}#{index} CV macro F1 {cv['macro_f1']:.4f}")
        if best is None or cv["macro_f1"] > best[0]:
            best = (cv["macro_f1"], index, oof)
    assert best is not None
    _, index, oof = best
    params = dict(grid[index])
    model = fit_classifier(family, params, train.features, train.quality, seed)
    val_p = class_probabilities(model, validation.features)
    rows, results = [], {}
    for method in config["calibration"]["methods"]:
        calibrator = fit_multiclass_calibrator(method, train.quality, oof, seed)
        metrics = multiclass_metrics(validation.quality, calibrator.transform(val_p), QUALITY_CLASSES, ece_bins=bins)
        results[method] = (calibrator, metrics)
        rows.append({"method": method, "validation_brier": metrics["brier"],
                     "validation_top_label_ece": metrics["top_label_ece"], "validation_macro_f1": metrics["macro_f1"]})
    best_method = min(rows, key=lambda r: r["validation_brier"])["method"]
    method = (best_method if best_method != "none"
              and results["none"][1]["brier"] - results[best_method][1]["brier"]
              > config["calibration"]["min_brier_improvement"] else "none")
    calibrator, metrics = results[method]
    return {
        "family": family, "candidates": candidates, "selected_candidate": f"{family}#{index}", "params": params,
        "calibration": rows, "calibration_method": method,
        "validation": {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "brier", "top_label_ece",
                                               "log_loss")},
        "validation_per_class_f1": {c: metrics["per_class"][c]["f1"] for c in QUALITY_CLASSES},
        "size_bytes": model_bytes(model),
        "latency": single_image_ms(lambda x: calibrator.transform(class_probabilities(model, x)), validation.features),
    }


# -------------------------------------------------------------------------------------- isolation forest


def isolation_forest(train: SplitData, validation: SplitData, folds: Sequence[Fold], config: dict[str, Any],
                     log: Callable[[str], None]) -> dict[str, Any]:
    """Fitted on defect-free rows only; anomaly score = -score_samples (higher = more unusual)."""
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    train_any = any_label(train)
    val_any = any_label(validation)
    candidates, best = [], None
    for index, params in enumerate(GRIDS["isolation_forest"]):
        oof = np.full(len(train), np.nan)
        for fit_idx, held_idx in folds:
            clean = fit_idx[train_any[fit_idx] == 0]
            forest = IsolationForest(**params, random_state=seed, n_jobs=-1).fit(train.features[clean])
            oof[held_idx] = -forest.score_samples(train.features[held_idx])
        cv = binary_metrics(train_any, oof, best_f1_threshold(train_any, oof)[0], ece_bins=bins)
        candidates.append({"candidate": f"isolation_forest#{index}", "params": params,
                           "cv_average_precision": cv["average_precision"], "cv_roc_auc": cv["roc_auc"]})
        log(f"[isolation] #{index} CV AP {cv['average_precision']:.4f} ROC-AUC {cv['roc_auc']:.4f}")
        if best is None or cv["average_precision"] > best[0]:
            best = (cv["average_precision"], index, oof)
    assert best is not None
    _, index, oof = best
    params = dict(GRIDS["isolation_forest"][index])
    forest = IsolationForest(**params, random_state=seed, n_jobs=-1).fit(train.features[train_any == 0])
    forest.set_params(n_jobs=1)
    val_score = -forest.score_samples(validation.features)
    threshold = best_f1_threshold(train_any, oof)[0]
    metrics = binary_metrics(val_any, val_score, threshold, ece_bins=bins)
    per_defect_recall = {d: float(np.mean(val_score[validation.defects[:, j] == 1] >= threshold))
                         for j, d in enumerate(DEFECTS)}
    return {
        "candidates": candidates, "selected_candidate": f"isolation_forest#{index}", "params": params,
        "fitted_on": f"{int(np.sum(train_any == 0))} train images with no defect label",
        "threshold_from_train_oof": threshold,
        "validation": {k: metrics[k] for k in ("precision", "recall", "f1", "specificity", "roc_auc",
                                               "average_precision")},
        "validation_recall_by_defect": per_defect_recall,
        "calibration": "not applicable: the score is not a probability",
        "size_bytes": model_bytes(forest),
        "latency": single_image_ms(forest.score_samples, validation.features),
    }


def any_defect(name: str, oof_any: F64, val_any_p: F64, train: SplitData, validation: SplitData,
               bins: int) -> dict[str, Any]:
    train_any = any_label(train)
    val_any = any_label(validation)
    threshold = best_f1_threshold(train_any, oof_any)[0]
    metrics = binary_metrics(val_any, val_any_p, threshold, ece_bins=bins)
    return {"model": name, "score": "largest calibrated presence probability", "threshold_from_train_oof": threshold,
            **{k: metrics[k] for k in ("precision", "recall", "f1", "specificity", "roc_auc", "average_precision")}}


# ----------------------------------------------------------------------------------------------- report


def f(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render(results: dict[str, Any]) -> str:
    p = {r["family"]: r for r in results["presence"]}
    q = {r["family"]: r for r in results["quality"]}
    names = {"hist_gradient_boosting": "HistGradientBoosting (production family)", "extra_trees": "ExtraTrees"}
    lines = [
        "# Model-family experiment: ExtraTrees and Isolation Forest",
        "",
        "A comparison only. Nothing here replaces or retrains the frozen production model "
        "(`ml/artifacts/release/`); the test split is not loaded. Generated by "
        "`python -m ml.scripts.model_family_experiment`.",
        "",
        "Method: the same as `ml/training/selection.py`. Hyperparameters by grouped 5-fold CV on train "
        f"({results['cv']['n_folds']} folds over {results['cv']['n_groups']} photographer groups); per-defect "
        "thresholds F1-optimal on train out-of-fold probabilities; calibration (none / sigmoid / isotonic) fitted "
        "on train out-of-fold probabilities and chosen by validation Brier score. **All figures are on the "
        "synthetic validation split, which took part in selection: they are optimistic and are comparable with "
        "each other, not with real-world use.**",
        "",
        f"Reference check: the refitted HistGradientBoosting presence heads reach validation macro F1 "
        f"{results['reference_check']['refit_macro_f1']:.4f}; the production selection report records "
        f"{results['reference_check']['recorded_macro_f1']:.4f} "
        f"({'reproduced' if results['reference_check']['reproduced'] else 'NOT reproduced'}).",
        "",
        "## Defect presence (six binary heads)",
        "",
        "| Family | Candidate | Calibration | Macro F1 | Mean AP | Mean ROC-AUC | Mean Brier | Mean ECE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for family in ("hist_gradient_boosting", "extra_trees"):
        r = p[family]
        v = r["validation"]
        lines.append(f"| {names[family]} | `{r['selected_candidate']}` | {r['calibration_method']} | "
                     f"{f(v['macro_f1'])} | {f(v['mean_average_precision'])} | {f(v['mean_roc_auc'])} | "
                     f"{f(v['mean_brier'], 4)} | {f(v['mean_ece'], 4)} |")
    lines += ["", "Per-defect validation F1:", "", "| Defect | " + " | ".join(names[k] for k in p) + " |",
              "|---|" + "---|" * len(p)]
    for d in DEFECTS:
        lines.append(f"| {d} | " + " | ".join(f(p[k]["validation_per_defect"][d]["f1"]) for k in p) + " |")
    lines += ["", "## Overall quality (three classes)", "",
              "| Family | Calibration | Accuracy | Macro F1 | Brier | Top-label ECE |", "|---|---|---|---|---|---|"]
    for family in ("hist_gradient_boosting", "extra_trees"):
        r = q[family]
        v = r["validation"]
        lines.append(f"| {names[family]} | {r['calibration_method']} | {f(v['accuracy'])} | {f(v['macro_f1'])} | "
                     f"{f(v['brier'], 4)} | {f(v['top_label_ece'], 4)} |")
    iso = results["isolation_forest"]
    lines += ["", "## Any-defect detection: Isolation Forest against the supervised heads", "",
              f"Isolation Forest is fitted on {iso['fitted_on']}; its anomaly score is thresholded at the F1-optimal "
              "value on train out-of-fold scores. The supervised rows use the largest calibrated presence "
              "probability as the any-defect score, thresholded the same way. Isolation Forest gives no defect "
              "name, severity or calibrated probability.", "",
              "| Detector | Precision | Recall | F1 | Specificity | ROC-AUC | AP |", "|---|---|---|---|---|---|---|"]
    rows = [*results["any_defect"], {"model": "Isolation Forest (unsupervised)", **iso["validation"]}]
    for r in rows:
        lines.append(f"| {r['model']} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | "
                     f"{f(r['specificity'])} | {f(r['roc_auc'])} | {f(r['average_precision'])} |")
    lines += ["", "Isolation Forest recall by defect (validation images carrying that defect): "
              + ", ".join(f"{d} {iso['validation_recall_by_defect'][d]:.0%}" for d in DEFECTS) + ".", "",
              "## Cost", "",
              f"Single-image prediction on this machine ({results['runtime']['machine']}), median and 95th "
              f"percentile over {LATENCY_ROWS} validation rows, model and calibrators held in memory, one "
              "prediction thread. ExtraTrees fits with all cores, HistGradientBoosting with its own threading, so "
              "fit times are indicative only.", "",
              "| Model | Median ms | p95 ms | Pickled size | Fit time (train) |", "|---|---|---|---|---|"]
    for family in ("hist_gradient_boosting", "extra_trees"):
        r = p[family]
        lines.append(f"| {names[family]}, six presence heads | {r['latency_six_heads']['median_ms']} | "
                     f"{r['latency_six_heads']['p95_ms']} | {r['size_bytes_six_heads'] / 1e6:.1f} MB | "
                     f"{r['fit_seconds_six_heads']} s |")
    for family in ("hist_gradient_boosting", "extra_trees"):
        r = q[family]
        lines.append(f"| {names[family]}, quality | {r['latency']['median_ms']} | {r['latency']['p95_ms']} | "
                     f"{r['size_bytes'] / 1e6:.1f} MB | — |")
    lines.append(f"| Isolation Forest | {iso['latency']['median_ms']} | {iso['latency']['p95_ms']} | "
                 f"{iso['size_bytes'] / 1e6:.1f} MB | — |")
    lines += ["", "## Conclusion", "", results["conclusion"], ""]
    return "\n".join(lines)


def conclude(results: dict[str, Any]) -> str:
    p = {r["family"]: r["validation"] for r in results["presence"]}
    q = {r["family"]: r["validation"] for r in results["quality"]}
    hgb, et = p["hist_gradient_boosting"], p["extra_trees"]
    margin = 0.01
    parts = []
    diff = et["macro_f1"] - hgb["macro_f1"]
    if diff > margin:
        parts.append(f"ExtraTrees presence heads beat the production family by {diff:+.3f} macro F1 on validation. "
                     "That would justify a separate, approved retraining proposal evaluated on a fresh test split; "
                     "the locked test split has already been used.")
    else:
        parts.append(f"ExtraTrees does not beat the production family on presence (macro F1 {diff:+.3f}, "
                     f"mean AP {et['mean_average_precision'] - hgb['mean_average_precision']:+.3f}). "
                     "No change to the production model is indicated.")
    qd = q["extra_trees"]["macro_f1"] - q["hist_gradient_boosting"]["macro_f1"]
    parts.append(f"On overall quality ExtraTrees differs by {qd:+.3f} macro F1.")
    iso = results["isolation_forest"]["validation"]
    sup = results["any_defect"][0]
    parts.append(f"Isolation Forest, trained without labels, reaches any-defect ROC-AUC {iso['roc_auc']:.3f} "
                 f"against {sup['roc_auc']:.3f} for the supervised heads. It is not a replacement; at best it "
                 "is a candidate out-of-distribution signal, and that use would need its own evaluation on "
                 "real out-of-distribution images (screenshots, documents), which this dataset does not contain.")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--output-json", type=Path, default=REPORT_JSON)
    parser.add_argument("--output-md", type=Path, default=REPORT_MD)
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    seed = config["training"]["seed"]
    data, _ = load_splits(args.dataset_root, ("train", "validation"), features_dir=args.features_dir,
                          expected_fingerprint=config["training"]["feature_schema_fingerprint"])
    train, validation = data["train"], data["validation"]
    folds = grouped_folds(train.groups, train.sources, train.quality, config["cv"]["n_splits"], seed)

    def log(message: str) -> None:
        print(message, flush=True)

    hgb_grid = config["candidates"]["hist_gradient_boosting"]
    presence = [presence_family("hist_gradient_boosting", hgb_grid, train, validation, folds, config, log),
                presence_family("extra_trees", GRIDS["extra_trees"], train, validation, folds, config, log)]
    bins = config["calibration"]["ece_bins"]
    any_rows = [any_defect(f"{'HistGradientBoosting' if r['family'] == 'hist_gradient_boosting' else 'ExtraTrees'}"
                           " presence heads", r.pop("_oof_any"), r.pop("_val_any"), train, validation, bins)
                for r in presence]
    quality = [quality_family("hist_gradient_boosting", hgb_grid, train, validation, folds, config, log),
               quality_family("extra_trees", GRIDS["extra_trees"], train, validation, folds, config, log)]
    recorded = load_recorded_macro_f1()
    # The recorded figure is the uncalibrated family comparison, so compare the uncalibrated refit with it.
    refit_uncalibrated = next(c["validation_macro_f1"] for c in presence[0]["calibration"] if c["method"] == "none")
    results: dict[str, Any] = {
        "note": "Comparison only; the production model is not modified. Validation figures are optimistic.",
        "splits_loaded": ["train", "validation"],
        "cv": {"n_folds": len(folds), "n_groups": len(set(train.groups)), "seed": seed},
        "reference_check": {"refit_macro_f1": refit_uncalibrated, "recorded_macro_f1": recorded,
                            "reproduced": abs(refit_uncalibrated - recorded) < 1e-9},
        "presence": presence, "quality": quality, "any_defect": any_rows,
        "isolation_forest": isolation_forest(train, validation, folds, config, log),
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                    "numpy": np.__version__, "machine": platform.processor() or platform.machine()},
    }
    results["conclusion"] = conclude(results)
    write_json(args.output_json, results)
    args.output_md.write_bytes(render(results).encode("utf-8"))
    log(f"[done] {args.output_md}")
    return 0


def load_recorded_macro_f1() -> float:
    import json

    selection = json.loads(PRODUCTION_SELECTION.read_text(encoding="utf-8"))
    families = selection["defects"]["families"]
    return float(next(r["validation_macro_f1"] for r in families if r["family"] == "hist_gradient_boosting"))


if __name__ == "__main__":
    sys.exit(main())

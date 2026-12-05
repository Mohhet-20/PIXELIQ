"""The training workflow: grouped CV on train, hyperparameter and family selection, thresholds, calibration.

Which data decides what (the test split is never loaded here):

| Decision | Decided on |
|---|---|
| Hyperparameters within a family (presence, severity, quality) | train, grouped 5-fold CV (out-of-fold) |
| Per-defect decision thresholds | train out-of-fold probabilities (F1-optimal) |
| Calibrator parameters | train out-of-fold probabilities |
| Model family (presence heads; quality classifier); severity family + approach | validation split |
| Whether to calibrate, and which method | validation split (Brier score) |

All final models are fitted on the train split only. Validation metrics of the selected model are therefore
measured on data that took part in selection: they are slightly optimistic and are labelled as such. The
locked test evaluation is the unbiased estimate.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from ml.features import FEATURE_NAMES
from ml.training.bundle import QualityModelBundle
from ml.training.calibration import (
    MulticlassCalibrator,
    ProbabilityCalibrator,
    fit_binary_calibrator,
    fit_multiclass_calibrator,
)
from ml.training.config import MODEL_FAMILIES
from ml.training.cv import Fold, fold_summary, grouped_folds
from ml.training.data import SplitData
from ml.training.metrics import (
    best_f1_threshold,
    multiclass_metrics,
    multilabel_metrics,
    ordinal_metrics,
    severity_summary,
)
from ml.training.models import candidate_id, class_probabilities, fit_estimator, positive_probability
from ml.training.severity import N_LEVELS, SeverityModel, fit_severity_model
from ml.training.targets import DEFECTS, QUALITY_CLASSES

F64 = NDArray[np.float64]
Progress = Callable[[str], None]


@dataclass
class TrainingOutcome:
    bundle: QualityModelBundle
    results: dict[str, Any]
    folds: list[Fold]


def _families(config: dict[str, Any]) -> list[str]:
    return [f for f in MODEL_FAMILIES if f in config["candidates"]]


# ---------------------------------------------------------------------------------------------- defects


def _fit_defect_heads(family: str, params: dict[str, Any], features: F64, targets: NDArray[np.int8],
                      seed: int) -> list[Pipeline]:
    models = []
    for j in range(targets.shape[1]):
        models.append(fit_estimator(family, params, features, targets[:, j], seed))
    return models


def _predict_heads(models: Sequence[Pipeline], features: F64) -> F64:
    return np.column_stack([positive_probability(m, features) for m in models])


def _oof_defects(family: str, params: dict[str, Any], train: SplitData, folds: Sequence[Fold], seed: int) -> F64:
    oof = np.full(train.defects.shape, np.nan)
    for fit_idx, held_idx in folds:
        models = _fit_defect_heads(family, params, train.features[fit_idx], train.defects[fit_idx], seed)
        oof[held_idx] = _predict_heads(models, train.features[held_idx])
    if not np.isfinite(oof).all():
        raise RuntimeError("out-of-fold defect probabilities are incomplete")
    return oof


def _thresholds(targets: NDArray[np.int8], probabilities: F64) -> list[float]:
    return [best_f1_threshold(targets[:, j], probabilities[:, j])[0] for j in range(targets.shape[1])]


def _defect_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("macro_f1", "micro_f1", "weighted_f1", "mean_average_precision", "mean_roc_auc", "mean_brier",
            "mean_ece")
    summary = {k: metrics[k] for k in keys}
    summary["per_defect"] = {d: {k: metrics["per_label"][d][k] for k in ("precision", "recall", "f1",
                                                                         "average_precision", "roc_auc")}
                             for d in DEFECTS}
    return summary


def _choose(rows: list[dict[str, Any]], primary: str, secondary: str, secondary_higher_is_better: bool,
            margin: float, simplicity: Sequence[str], name_key: str = "family") -> tuple[dict[str, Any], str]:
    """Best (highest) primary; within ``margin`` the best secondary; within ``margin`` of that the simplest."""
    best = max(r[primary] for r in rows)
    contenders = [r for r in rows if r[primary] >= best - margin]
    if len(contenders) == 1:
        return contenders[0], f"highest {primary}"
    sign = 1.0 if secondary_higher_is_better else -1.0
    best_secondary = max(sign * r[secondary] for r in contenders)
    finalists = [r for r in contenders if sign * r[secondary] >= best_secondary - margin]
    chosen = min(finalists, key=lambda r: simplicity.index(r[name_key]))
    names = ", ".join(str(r[name_key]) for r in finalists)
    reason = (f"{len(contenders)} candidates within {margin} of the best {primary}; "
              + (f"{secondary} decided" if len(finalists) == 1
                 else f"{len(finalists)} of them within {margin} of the best {secondary} ({names}); "
                      "simplest of those"))
    return chosen, reason


def _select_defect_model(train: SplitData, validation: SplitData, folds: Sequence[Fold], config: dict[str, Any],
                         progress: Progress) -> dict[str, Any]:
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    candidate_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    state: dict[str, dict[str, Any]] = {}
    for family in _families(config):
        best: tuple[float, int, F64] | None = None
        for index, params in enumerate(config["candidates"][family]):
            started = time.perf_counter()
            oof = _oof_defects(family, params, train, folds, seed)
            cv = multilabel_metrics(train.defects, oof, _thresholds(train.defects, oof), DEFECTS, ece_bins=bins)
            row = {"candidate": candidate_id(family, index), "family": family, "params": params,
                   "cv_mean_average_precision": cv["mean_average_precision"], "cv_mean_roc_auc": cv["mean_roc_auc"],
                   "cv_macro_f1_at_oof_thresholds": cv["macro_f1"], "cv_mean_brier": cv["mean_brier"],
                   "cv_average_precision": {d: cv["per_label"][d]["average_precision"] for d in DEFECTS},
                   "cv_seconds": round(time.perf_counter() - started, 1)}
            candidate_rows.append(row)
            progress(f"[defects] {row['candidate']} CV mean AP {row['cv_mean_average_precision']:.4f}")
            score = float(cv["mean_average_precision"])
            if best is None or score > best[0]:
                best = (score, index, oof)
        assert best is not None
        _, index, oof = best
        params = config["candidates"][family][index]
        models = _fit_defect_heads(family, params, train.features, train.defects, seed)
        val_p = _predict_heads(models, validation.features)
        thresholds = _thresholds(train.defects, oof)
        val = multilabel_metrics(validation.defects, val_p, thresholds, DEFECTS, ece_bins=bins)
        val_half = multilabel_metrics(validation.defects, val_p, [0.5] * len(DEFECTS), DEFECTS, ece_bins=bins)
        state[family] = {"index": index, "params": params, "oof": oof, "models": models, "val_p": val_p}
        family_rows.append({"family": family, "candidate": candidate_id(family, index), "params": params,
                            "validation_macro_f1": val["macro_f1"],
                            "validation_mean_average_precision": val["mean_average_precision"],
                            "validation": _defect_summary(val),
                            "validation_macro_f1_at_0_5": val_half["macro_f1"],
                            "thresholds_from_train_oof": dict(zip(DEFECTS, thresholds, strict=True))})
        progress(f"[defects] {family}: validation macro F1 {val['macro_f1']:.4f}")

    chosen, reason = _choose(family_rows, "validation_macro_f1", "validation_mean_average_precision", True,
                             config["selection"]["tie_margin"], config["selection"]["simplicity_order"])
    family = chosen["family"]
    selected = state[family]
    calibration_rows, calibrated = [], {}
    for method in config["calibration"]["methods"]:
        calibrators = [fit_binary_calibrator(method, train.defects[:, j], selected["oof"][:, j], seed)
                       for j in range(len(DEFECTS))]
        cal_oof = np.column_stack([c.transform(selected["oof"][:, j]) for j, c in enumerate(calibrators)])
        cal_val = np.column_stack([c.transform(selected["val_p"][:, j]) for j, c in enumerate(calibrators)])
        thresholds = _thresholds(train.defects, cal_oof)
        val = multilabel_metrics(validation.defects, cal_val, thresholds, DEFECTS, ece_bins=bins)
        calibrated[method] = (calibrators, thresholds)
        calibration_rows.append({"method": method, "validation_mean_brier": val["mean_brier"],
                                 "validation_mean_ece": val["mean_ece"], "validation_macro_f1": val["macro_f1"],
                                 "validation_brier": {d: val["per_label"][d]["brier"] for d in DEFECTS},
                                 "validation_ece": {d: val["per_label"][d]["ece"] for d in DEFECTS}})
    method = _choose_calibration(calibration_rows, "validation_mean_brier", config)
    calibrators, thresholds = calibrated[method]
    progress(f"[defects] selected {chosen['candidate']} ({reason}); calibration {method}")
    return {
        "candidates": candidate_rows, "families": family_rows, "selected_family": family,
        "selected_candidate": chosen["candidate"], "selected_params": selected["params"], "selection_reason": reason,
        "calibration": calibration_rows, "calibration_method": method,
        "thresholds": dict(zip(DEFECTS, thresholds, strict=True)),
        "_models": selected["models"], "_calibrators": calibrators,
    }


def _choose_calibration(rows: list[dict[str, Any]], key: str, config: dict[str, Any]) -> str:
    none_score = next(r[key] for r in rows if r["method"] == "none")
    best = min(rows, key=lambda r: r[key])
    if best["method"] != "none" and none_score - best[key] > config["calibration"]["min_brier_improvement"]:
        return str(best["method"])
    return "none"


# ---------------------------------------------------------------------------------------------- severity


def _fit_severity_heads(approach: str, family: str, params: dict[str, Any], features: F64,
                        severity: NDArray[np.int64], seed: int) -> list[SeverityModel]:
    return [fit_severity_model(approach, family, params, features, severity[:, j], seed)
            for j in range(severity.shape[1])]


def _predict_severity(models: Sequence[SeverityModel], features: F64) -> F64:
    """(n, heads, 4) level probabilities."""
    return np.stack([m.probabilities(features) for m in models], axis=1)


def _severity_metrics(truth: NDArray[np.int64], probabilities: F64, bins: int) -> dict[str, Any]:
    per_defect = {d: ordinal_metrics(truth[:, j], probabilities[:, j, :], ece_bins=bins)
                  for j, d in enumerate(DEFECTS)}
    return {"per_defect": per_defect, **severity_summary(per_defect)}


def _severity_row_summary(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    keys = ("mean_macro_mae", "mean_mae", "mean_mae_when_present", "mean_quadratic_weighted_kappa", "mean_macro_f1")
    row = {f"{prefix}_{k}": metrics[k] for k in keys}
    row[f"{prefix}_macro_mae"] = {d: metrics["per_defect"][d]["macro_mae"] for d in DEFECTS}
    return row


def _select_severity_model(train: SplitData, validation: SplitData, folds: Sequence[Fold], config: dict[str, Any],
                           progress: Progress) -> dict[str, Any]:
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    severity_config = config["severity"]
    candidate_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    fitted: dict[str, list[SeverityModel]] = {}
    for family in [f for f in MODEL_FAMILIES if f in severity_config["families"]]:
        for approach in severity_config["approaches"]:
            if family == "dummy" and approach == "ordinal":
                continue  # a prior-only model has no order to exploit
            pair = f"{family}/{approach}"
            best: tuple[float, int] | None = None
            for index, params in enumerate(config["candidates"][family]):
                started = time.perf_counter()
                oof = np.full((len(train), len(DEFECTS), N_LEVELS), np.nan)
                for fit_idx, held_idx in folds:
                    models = _fit_severity_heads(approach, family, params, train.features[fit_idx],
                                                 train.severity[fit_idx], seed)
                    oof[held_idx] = _predict_severity(models, train.features[held_idx])
                if not np.isfinite(oof).all():
                    raise RuntimeError("out-of-fold severity probabilities are incomplete")
                cv = _severity_metrics(train.severity, oof, bins)
                row = {"candidate": f"{candidate_id(family, index)}/{approach}", "pair": pair, "params": params,
                       **_severity_row_summary(cv, "cv"), "cv_seconds": round(time.perf_counter() - started, 1)}
                candidate_rows.append(row)
                progress(f"[severity] {row['candidate']} CV mean macro-MAE {row['cv_mean_macro_mae']:.4f}")
                score = float(cv["mean_macro_mae"])
                if best is None or score < best[0]:
                    best = (score, index)
            assert best is not None
            index = best[1]
            params = config["candidates"][family][index]
            models = _fit_severity_heads(approach, family, params, train.features, train.severity, seed)
            val = _severity_metrics(validation.severity, _predict_severity(models, validation.features), bins)
            fitted[pair] = models
            pair_rows.append({"pair": pair, "family": family, "approach": approach,
                              "candidate": f"{candidate_id(family, index)}/{approach}", "params": params,
                              "neg_validation_mean_macro_mae": -float(val["mean_macro_mae"]),
                              **_severity_row_summary(val, "validation")})
            progress(f"[severity] {pair}: validation mean macro-MAE {val['mean_macro_mae']:.4f}")
    chosen, reason = _choose(pair_rows, "neg_validation_mean_macro_mae", "validation_mean_quadratic_weighted_kappa",
                             True, config["selection"]["tie_margin"], severity_config["simplicity_order"],
                             name_key="pair")
    progress(f"[severity] selected {chosen['candidate']} ({reason})")
    return {"candidates": candidate_rows, "pairs": pair_rows, "selected_pair": chosen["pair"],
            "selected_family": chosen["family"], "selected_approach": chosen["approach"],
            "selected_candidate": chosen["candidate"], "selected_params": chosen["params"],
            "selection_reason": reason.replace("neg_validation_mean_macro_mae", "validation mean macro-MAE (lower)"),
            "decision": "arg-max of the level distribution", "_models": fitted[chosen["pair"]]}


# ---------------------------------------------------------------------------------------------- quality


def _oof_quality(family: str, params: dict[str, Any], train: SplitData, folds: Sequence[Fold], seed: int) -> F64:
    oof = np.full((len(train), len(QUALITY_CLASSES)), np.nan)
    for fit_idx, held_idx in folds:
        model = fit_estimator(family, params, train.features[fit_idx], train.quality[fit_idx], seed)
        oof[held_idx] = class_probabilities(model, train.features[held_idx], len(QUALITY_CLASSES))
    if not np.isfinite(oof).all():
        raise RuntimeError("out-of-fold quality probabilities are incomplete")
    return oof


def _quality_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "macro_roc_auc_ovr",
            "log_loss", "brier", "top_label_ece")
    return {k: metrics[k] for k in keys}


def _select_quality_model(train: SplitData, validation: SplitData, folds: Sequence[Fold], config: dict[str, Any],
                          progress: Progress) -> dict[str, Any]:
    seed, bins = config["training"]["seed"], config["calibration"]["ece_bins"]
    candidate_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    state: dict[str, dict[str, Any]] = {}
    for family in _families(config):
        best: tuple[float, int, F64] | None = None
        for index, params in enumerate(config["candidates"][family]):
            started = time.perf_counter()
            oof = _oof_quality(family, params, train, folds, seed)
            cv = multiclass_metrics(train.quality, oof, QUALITY_CLASSES, ece_bins=bins)
            row = {"candidate": candidate_id(family, index), "family": family, "params": params,
                   **{f"cv_{k}": v for k, v in _quality_summary(cv).items()},
                   "cv_seconds": round(time.perf_counter() - started, 1)}
            candidate_rows.append(row)
            progress(f"[quality] {row['candidate']} CV macro F1 {row['cv_macro_f1']:.4f}")
            score = float(cv["macro_f1"])
            if best is None or score > best[0]:
                best = (score, index, oof)
        assert best is not None
        _, index, oof = best
        params = config["candidates"][family][index]
        model = fit_estimator(family, params, train.features, train.quality, seed)
        val_p = class_probabilities(model, validation.features, len(QUALITY_CLASSES))
        val = multiclass_metrics(validation.quality, val_p, QUALITY_CLASSES, ece_bins=bins)
        state[family] = {"index": index, "params": params, "oof": oof, "model": model, "val_p": val_p}
        family_rows.append({"family": family, "candidate": candidate_id(family, index), "params": params,
                            "validation_macro_f1": val["macro_f1"], "validation_brier": val["brier"],
                            "validation": _quality_summary(val),
                            "validation_per_class_f1": {c: val["per_class"][c]["f1"] for c in QUALITY_CLASSES}})
        progress(f"[quality] {family}: validation macro F1 {val['macro_f1']:.4f}")

    chosen, reason = _choose(family_rows, "validation_macro_f1", "validation_brier", False,
                             config["selection"]["tie_margin"], config["selection"]["simplicity_order"])
    family = chosen["family"]
    selected = state[family]
    calibration_rows, calibrators = [], {}
    for method in config["calibration"]["methods"]:
        calibrator = fit_multiclass_calibrator(method, train.quality, selected["oof"], seed)
        val = multiclass_metrics(validation.quality, calibrator.transform(selected["val_p"]), QUALITY_CLASSES,
                                 ece_bins=bins)
        calibrators[method] = calibrator
        calibration_rows.append({"method": method, "validation_brier": val["brier"],
                                 "validation_top_label_ece": val["top_label_ece"],
                                 "validation_log_loss": val["log_loss"],
                                 "validation_macro_f1": val["macro_f1"]})
    method = _choose_calibration(calibration_rows, "validation_brier", config)
    progress(f"[quality] selected {chosen['candidate']} ({reason}); calibration {method}")
    return {
        "candidates": candidate_rows, "families": family_rows, "selected_family": family,
        "selected_candidate": chosen["candidate"], "selected_params": selected["params"], "selection_reason": reason,
        "calibration": calibration_rows, "calibration_method": method,
        "_model": selected["model"], "_calibrator": calibrators[method],
    }


# ---------------------------------------------------------------------------------------------- workflow


def train_and_select(train: SplitData, validation: SplitData, config: dict[str, Any],
                     progress: Progress = lambda _message: None) -> TrainingOutcome:
    if train.split != "train" or validation.split != "validation":
        raise ValueError("train_and_select needs the train and validation splits")
    if set(train.groups) & set(validation.groups) or set(train.sources) & set(validation.sources):
        raise ValueError("train and validation share a group or source")
    seed, cv_config = config["training"]["seed"], config["cv"]
    groups = train.groups if cv_config["group_key"] == "group_id" else train.sources
    folds = grouped_folds(groups, train.sources, train.quality, cv_config["n_splits"], seed)
    progress(f"[cv] {len(folds)} folds over {len(set(groups))} {cv_config['group_key']} groups")

    defects = _select_defect_model(train, validation, folds, config, progress)
    severity = _select_severity_model(train, validation, folds, config, progress)
    quality = _select_quality_model(train, validation, folds, config, progress)
    defect_calibrators: list[ProbabilityCalibrator] = defects.pop("_calibrators")
    quality_calibrator: MulticlassCalibrator = quality.pop("_calibrator")
    bundle = QualityModelBundle(
        feature_names=tuple(FEATURE_NAMES),
        feature_schema_fingerprint=config["training"]["feature_schema_fingerprint"],
        defects=DEFECTS,
        defect_models=defects.pop("_models"),
        defect_calibrators=defect_calibrators,
        thresholds=tuple(defects["thresholds"][d] for d in DEFECTS),
        severity_models=severity.pop("_models"),
        quality_classes=QUALITY_CLASSES,
        quality_model=quality.pop("_model"),
        quality_calibrator=quality_calibrator,
        description={"defect_family": defects["selected_family"], "severity": severity["selected_pair"],
                     "quality_family": quality["selected_family"]},
    )
    results = {
        "cv": {
            "strategy": "StratifiedGroupKFold(shuffle=True)",
            "n_splits": cv_config["n_splits"],
            "group_key": cv_config["group_key"],
            "stratify_on": cv_config["stratify_on"],
            "seed": seed,
            "folds": fold_summary(folds, train.groups, train.sources, train.defects, train.quality),
        },
        "defects": defects,
        "severity": severity,
        "quality": quality,
    }
    return TrainingOutcome(bundle=bundle, results=results, folds=folds)

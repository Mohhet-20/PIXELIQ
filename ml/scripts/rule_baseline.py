"""Hand-rule baseline (B0): what the learned model adds over one feature and a threshold per defect.

For every defect, the rule uses the single measurement (and direction) whose F1-optimal threshold gives the
highest F1 on the **train** split, with the threshold chosen by the same criterion as the model's thresholds
(``best_f1_threshold``). Severity cut-points on that feature are also fitted on train. The overall quality class
is then the dataset's own labelling rule applied to the rule's severities. Nothing is fitted on validation.

Both the rules and the frozen release are scored on the **validation** split. The locked test split is not
loaded. Validation took part in the model's family and calibration selection, so the model's validation figures
are slightly optimistic; the rules never saw validation. Run from the repository root (needs the local dataset):

    .venv/Scripts/python -m ml.scripts.rule_baseline

Writes ``ml/reports/rule_baseline.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

from ml.data_engineering.labeling import DEFECTS, OVERALL_CLASSES, overall_quality
from ml.features.schema import schema_fingerprint
from ml.training.bundle import load_bundle
from ml.training.data import SplitData, load_splits
from ml.training.metrics import best_f1_threshold

ROOT = Path(__file__).resolve().parents[2]
F64 = NDArray[np.float64]
CUT_QUANTILES = np.linspace(0.02, 0.98, 49)
# Variants with at most one degradation, and variants that combine two or more (manifest ``variant_kind``).
ISOLATED_KINDS = ("clean", "benign", "single", "corruption")
COMBINED_KINDS = ("pair", "compound")


def choose_rule(features: F64, truth: NDArray[np.integer[Any]], names: Sequence[str]) -> dict[str, Any]:
    """The (feature, direction, threshold) with the highest train F1 for ``direction * value >= threshold``."""
    best: dict[str, Any] | None = None
    for j, name in enumerate(names):
        for direction in (1.0, -1.0):
            score = direction * features[:, j]
            threshold, f1 = best_f1_threshold(truth, score)
            if best is None or f1 > best["train_f1"] + 1e-12:
                best = {"feature": name, "column": j, "direction": direction, "threshold": threshold,
                        "train_f1": f1}
    assert best is not None
    return best


def fit_severity_cuts(score: F64, level: NDArray[np.int64], presence_threshold: float) -> list[float]:
    """Cut-points c1 < c2 < c3 on the rule's score: c1 is the presence threshold; c2 and c3 maximise train
    accuracy on the samples the rule calls present, searched over quantiles of their scores."""
    present = score >= presence_threshold
    candidates = np.unique(np.quantile(score[present], CUT_QUANTILES)) if present.any() else np.array([])
    best_cuts, best_acc = [presence_threshold, presence_threshold, presence_threshold], -1.0
    for a, c2 in enumerate(candidates):
        for c3 in candidates[a + 1:]:
            predicted = predict_severity(score, [presence_threshold, float(c2), float(c3)])
            accuracy = float((predicted[present] == level[present]).mean())
            if accuracy > best_acc + 1e-12:
                best_cuts, best_acc = [presence_threshold, float(c2), float(c3)], accuracy
    return best_cuts


def predict_severity(score: F64, cuts: Sequence[float]) -> NDArray[np.int64]:
    levels: NDArray[np.int64] = np.sum(score[:, None] >= np.asarray(cuts)[None, :], axis=1).astype(np.int64)
    return levels


def _presence_metrics(truth: NDArray[np.integer[Any]], decision: NDArray[np.bool_], score: F64) -> dict[str, Any]:
    tp = int((decision & (truth == 1)).sum())
    fp = int((decision & (truth == 0)).sum())
    fn = int((~decision & (truth == 1)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(truth) - tp - fp - fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4),
            "roc_auc": round(float(roc_auc_score(truth, score)), 4),
            "average_precision": round(float(average_precision_score(truth, score)), 4)}


def _f1(truth: NDArray[np.integer[Any]], decision: NDArray[np.bool_]) -> float | None:
    """F1 of a group, or None when the group has no positives (F1 is then undefined, not 0)."""
    tp = int((decision & (truth == 1)).sum())
    wrong = int((decision != (truth == 1)).sum())
    return round(2 * tp / (2 * tp + wrong), 4) if (truth == 1).any() else None  # undefined without positives


def _severity_metrics(truth: NDArray[np.int64], predicted: NDArray[np.int64]) -> dict[str, Any]:
    return {"qw_kappa": round(float(cohen_kappa_score(truth, predicted, weights="quadratic")), 4),
            "accuracy": round(float((truth == predicted).mean()), 4),
            "macro_f1": round(float(f1_score(truth, predicted, average="macro", labels=[0, 1, 2, 3],
                                             zero_division=0)), 4)}


def _quality_metrics(truth: NDArray[np.int64], predicted: NDArray[np.int64]) -> dict[str, Any]:
    confusion = [[int(((truth == t) & (predicted == p)).sum()) for p in range(3)] for t in range(3)]
    return {"accuracy": round(float((truth == predicted).mean()), 4),
            "macro_f1": round(float(f1_score(truth, predicted, average="macro", labels=[0, 1, 2])), 4),
            "confusion": confusion}


def run(train: SplitData, validation: SplitData, bundle: Any, names: Sequence[str]) -> dict[str, Any]:
    prediction = bundle.predict(validation.features)
    kinds = np.array([s["variant_kind"] for s in validation.samples])
    groups = {"isolated": np.isin(kinds, ISOLATED_KINDS), "combined": np.isin(kinds, COMBINED_KINDS)}
    assert (groups["isolated"] ^ groups["combined"]).all(), "every variant kind must belong to one group"
    rules: dict[str, Any] = {}
    rule_severity = np.zeros_like(validation.severity)
    for j, defect in enumerate(DEFECTS):
        rule = choose_rule(train.features, train.defects[:, j], names)
        train_score = rule["direction"] * train.features[:, rule["column"]]
        cuts = fit_severity_cuts(train_score, train.severity[:, j], rule["threshold"])
        val_score = rule["direction"] * validation.features[:, rule["column"]]
        rule_severity[:, j] = predict_severity(val_score, cuts)
        truth = validation.defects[:, j]
        rules[defect] = {
            "feature": rule["feature"], "direction": "high" if rule["direction"] > 0 else "low",
            "threshold": round(float(rule["direction"] * rule["threshold"]), 6), "train_f1": round(rule["train_f1"], 4),
            "severity_cuts": [round(float(rule["direction"] * c), 6) for c in cuts],
            "rule": _presence_metrics(truth, val_score >= rule["threshold"], val_score),
            "model": _presence_metrics(truth, prediction.defect_decisions[:, j] == 1,
                                       prediction.defect_probabilities[:, j]),
            "by_variant_group": {
                name: {"n": int(mask.sum()), "positives": int(truth[mask].sum()),
                       "rule_f1": _f1(truth[mask], (val_score >= rule["threshold"])[mask]),
                       "model_f1": _f1(truth[mask], (prediction.defect_decisions[:, j] == 1)[mask])}
                for name, mask in groups.items()},
            "severity_rule": _severity_metrics(validation.severity[:, j], rule_severity[:, j]),
            "severity_model": _severity_metrics(validation.severity[:, j], prediction.severity[:, j]),
        }
    rule_quality = np.array([OVERALL_CLASSES.index(overall_quality(dict(zip(DEFECTS, map(int, row), strict=True))))
                             for row in rule_severity], dtype=np.int64)
    model_quality = np.array([OVERALL_CLASSES.index(c) for c in prediction.quality_class], dtype=np.int64)

    def macro(kind: str, key: str) -> float:
        return round(float(np.mean([rules[d][kind][key] for d in DEFECTS])), 4)

    return {
        "builder": "python -m ml.scripts.rule_baseline", "model_version": bundle.model_version,
        "fitted_on": "train", "evaluated_on": "validation", "test_split_used": False,
        "n_train": len(train), "n_validation": len(validation),
        "defects": rules,
        "macro": {"rule_f1": macro("rule", "f1"), "model_f1": macro("model", "f1"),
                  "rule_roc_auc": macro("rule", "roc_auc"), "model_roc_auc": macro("model", "roc_auc"),
                  "rule_severity_qw_kappa": macro("severity_rule", "qw_kappa"),
                  "model_severity_qw_kappa": macro("severity_model", "qw_kappa")},
        "quality": {"rule": _quality_metrics(validation.quality, rule_quality),
                    "model": _quality_metrics(validation.quality, model_quality)},
    }


def report(result: dict[str, Any]) -> str:
    def f(v: Any) -> str:
        return "—" if v is None else f"{v:.3f}"

    m = result["macro"]
    lines = [
        "# Hand-rule baseline (B0) versus the frozen model",
        "",
        f"Generated by `{result['builder']}` for `{result['model_version']}`. Rules fitted on the train split "
        f"({result['n_train']} images), everything scored on the validation split ({result['n_validation']} "
        "images). The locked test split was not loaded.",
        "",
        "- **Rule**: for each defect, the one measurement and direction whose F1-optimal threshold scores the "
        "highest F1 on train (the model's thresholds use the same criterion). Severity: three cut-points on the "
        "same measurement, fitted on train. Quality: the dataset's labelling rule applied to the rule's "
        "severities.",
        "- **Model**: the frozen release (calibrated gradient-boosting heads over all 60 measurements).",
        "- Validation took part in the model's family and calibration selection, so its model figures are "
        "slightly optimistic; the rules never saw validation.",
        "",
        "## Defect presence (validation)",
        "",
        "| Defect | Rule feature (direction) | Rule F1 | Model F1 | Rule ROC-AUC | Model ROC-AUC | "
        "Rule FP / FN | Model FP / FN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for defect, d in result["defects"].items():
        r, mo = d["rule"], d["model"]
        lines.append(f"| {defect} | `{d['feature']}` ({d['direction']}) | {f(r['f1'])} | {f(mo['f1'])} | "
                     f"{f(r['roc_auc'])} | {f(mo['roc_auc'])} | {r['fp']} / {r['fn']} | {mo['fp']} / {mo['fn']} |")
    lines += [f"| **macro** | | **{f(m['rule_f1'])}** | **{f(m['model_f1'])}** | {f(m['rule_roc_auc'])} | "
              f"{f(m['model_roc_auc'])} | | |", "",
              "## Isolated versus combined degradations (validation, presence F1)", "",
              "*Isolated*: clean, benign, single-degradation and corruption-only variants. *Combined*: two or more "
              "degradations in one image.", "",
              "| Defect | Isolated: positives | Rule F1 | Model F1 | Combined: positives | Rule F1 | Model F1 |",
              "|---|---|---|---|---|---|---|"]
    for defect, d in result["defects"].items():
        i, c = d["by_variant_group"]["isolated"], d["by_variant_group"]["combined"]
        lines.append(f"| {defect} | {i['positives']} | {f(i['rule_f1'])} | {f(i['model_f1'])} | {c['positives']} | "
                     f"{f(c['rule_f1'])} | {f(c['model_f1'])} |")
    lines += ["", "## Severity (validation, levels 0–3)", "",
              "| Defect | Rule QW κ | Model QW κ | Rule macro F1 | Model macro F1 |", "|---|---|---|---|---|"]
    for defect, d in result["defects"].items():
        lines.append(f"| {defect} | {f(d['severity_rule']['qw_kappa'])} | {f(d['severity_model']['qw_kappa'])} | "
                     f"{f(d['severity_rule']['macro_f1'])} | {f(d['severity_model']['macro_f1'])} |")
    lines += [f"| **mean** | **{f(m['rule_severity_qw_kappa'])}** | **{f(m['model_severity_qw_kappa'])}** | | |", ""]
    q = result["quality"]
    lines += ["## Overall quality (validation)", "",
              "| | Accuracy | Macro F1 |", "|---|---|---|",
              f"| Rule (labelling rule on rule severities) | {f(q['rule']['accuracy'])} | {f(q['rule']['macro_f1'])} |",
              f"| Model (quality classifier) | {f(q['model']['accuracy'])} | {f(q['model']['macro_f1'])} |", "",
              "Confusion matrices (rows: true ACCEPTABLE / DEGRADED / DEFECTIVE, columns: predicted):", "",
              f"- rule: {q['rule']['confusion']}", f"- model: {q['model']['confusion']}", ""]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--release", type=Path, default=ROOT / "ml/artifacts/release")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/rule_baseline")
    args = parser.parse_args(argv)
    bundle, _ = load_bundle(args.release)
    data, _ = load_splits(args.dataset_root, ("train", "validation"), expected_fingerprint=schema_fingerprint())
    result = run(data["train"], data["validation"], bundle, bundle.feature_names)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[rule-baseline] macro F1 rule {result['macro']['rule_f1']} vs model {result['macro']['model_f1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

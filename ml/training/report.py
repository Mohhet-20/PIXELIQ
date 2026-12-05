"""Markdown rendering of training and test results. Every number comes from the machine-readable results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ml.training.targets import DEFECTS, QUALITY_CLASSES

LIMITATIONS = """\
- **Synthetic labels.** Every label comes from a synthetic degradation of a curated, mostly well-exposed
  Wikimedia Commons photograph. Performance here does not establish accuracy on naturally occurring defects
  or production images.
- **Source bias.** Sources were screened to be sharp, clean and well exposed. Naturally dark, soft, noisy or
  heavily compressed photographs are under-represented and may be flagged as defective.
- **Content confounders.** Several measurements respond to ordinary content: smooth skies, water and studio
  backgrounds (uniform rows, constant blocks), horizons and facades (jump ratios), blue skies (dead channel),
  fine texture (global noise estimators). `docs/feature-extraction.md` §4.6.
- **Blockiness is not a JPEG detector.** It is an 8-px grid-boundary measurement that also responds to
  block shuffle, re-encoded truncated files and grid-aligned content. The per-operation table shows how the
  compression and corruption heads behave on each operation.
- **No semantic understanding.** The models see 60 pixel statistics. They do not recognise objects, scenes,
  intent (bokeh, low-key photography, film grain) or aesthetic quality.
- **Presence, severity and quality are separate models.** Severity heads are independent of the presence
  heads and can disagree with them (agreement is reported). The quality class is learned directly, not
  derived from the heads. Severity levels are generator bands (parameter ranges or measured damaged area),
  not perceptual judgements; band edges are sharp, so neighbouring-level errors are expected, and severity
  probabilities are not calibrated.
- **Selection optimism.** Validation took part in family, calibration and (indirectly) threshold decisions.
  Validation metrics are therefore optimistic; only the locked test evaluation is unbiased, and only for this
  synthetic distribution.
"""


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "undef."
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return [*lines, ""]


def _distribution(name: str, dist: dict[str, Any]) -> list[str]:
    lines = [f"**{name}**: {dist['samples']} samples, {dist['sources']} sources, {dist['groups']} photographers.", ""]
    lines += _table(["", *DEFECTS], [["positives", *[dist["defect_positives"][d] for d in DEFECTS]],
                                     ["prevalence", *[dist["defect_prevalence"][d] for d in DEFECTS]]])
    if "severity_counts" in dist:
        lines += ["Severity counts (levels 0 / 1 / 2 / 3):", ""]
        lines += _table(["", *DEFECTS], [["0 / 1 / 2 / 3", *[" / ".join(str(dist["severity_counts"][d][k])
                                                                         for k in ("0", "1", "2", "3"))
                                                              for d in DEFECTS]]])
    lines += [f"Quality classes: {', '.join(f'{c} {n}' for c, n in dist['quality_counts'].items())}. "
              f"Defects per sample: {', '.join(f'{k}: {v}' for k, v in dist['defects_per_sample'].items())}.", ""]
    return lines


def defect_metric_lines(defects: dict[str, Any]) -> list[str]:
    rows = []
    for d in DEFECTS:
        m = defects["per_label"][d]
        c = m["confusion"]
        rows.append([d, m["support_positive"], m["prevalence"], m["threshold"], m["precision"], m["recall"], m["f1"],
                     m["roc_auc"], m["average_precision"], m["brier"], m["ece"],
                     f"{c['tn']} / {c['fp']} / {c['fn']} / {c['tp']}"])
    lines = _table(["defect", "positives", "prevalence", "threshold", "precision", "recall", "F1", "ROC-AUC",
                    "avg. precision", "Brier", "ECE", "TN / FP / FN / TP"], rows)
    lines += _table(["macro F1", "micro F1", "weighted F1", "macro precision", "macro recall", "mean ROC-AUC",
                     "mean avg. precision", "exact-match ratio", "Hamming loss"],
                    [[defects["macro_f1"], defects["micro_f1"], defects["weighted_f1"], defects["macro_precision"],
                      defects["macro_recall"], defects["mean_roc_auc"], defects["mean_average_precision"],
                      defects["exact_match_ratio"], defects["hamming_loss"]]])
    undefined = {d: defects["per_label"][d]["undefined"] for d in DEFECTS if defects["per_label"][d]["undefined"]}
    if undefined:
        lines += [f"Undefined metrics (shown as 'undef.', not 0): {undefined}", ""]
    return lines


def quality_metric_lines(quality: dict[str, Any]) -> list[str]:
    lines = _table(["accuracy", "macro precision", "macro recall", "macro F1", "weighted F1", "macro OvR ROC-AUC",
                    "log loss", "Brier", "top-label ECE"],
                   [[quality["accuracy"], quality["macro_precision"], quality["macro_recall"], quality["macro_f1"],
                     quality["weighted_f1"], quality["macro_roc_auc_ovr"], quality["log_loss"], quality["brier"],
                     quality["top_label_ece"]]])
    lines += _table(["class", "support", "precision", "recall", "F1", "OvR ROC-AUC"],
                    [[c, quality["per_class"][c]["support"], quality["per_class"][c]["precision"],
                      quality["per_class"][c]["recall"], quality["per_class"][c]["f1"],
                      quality["per_class"][c]["roc_auc_ovr"]] for c in QUALITY_CLASSES])
    matrix = quality["confusion"]["matrix"]
    lines += ["Confusion matrix (rows: true class, columns: predicted class):", ""]
    lines += _table(["true \\ predicted", *QUALITY_CLASSES], [[c, *matrix[k]] for k, c in enumerate(QUALITY_CLASSES)])
    if quality["undefined"]:
        lines += [f"Undefined metrics: {quality['undefined']}", ""]
    return lines


def severity_metric_lines(evaluation: dict[str, Any]) -> list[str]:
    severity = evaluation["severity"]
    per = severity["per_defect"]
    lines = ["Arg-max level vs true level (0 none, 1 mild, 2 moderate, 3 severe). Macro-MAE averages the MAE of "
             "each true level, so level 0 (75-90 % of samples) cannot hide errors on the others.", ""]
    lines += _table(["defect", "MAE", "macro-MAE", "MAE when present", "QW kappa", "accuracy", "macro F1",
                     "|error| = 0 / 1 / 2 / 3"],
                    [[d, per[d]["mae"], per[d]["macro_mae"], per[d]["mae_when_present"],
                      per[d]["quadratic_weighted_kappa"], per[d]["accuracy"], per[d]["macro_f1"],
                      " / ".join(str(per[d]["error_distance"]["counts"][k]) for k in ("0", "1", "2", "3"))]
                     for d in DEFECTS])
    lines += _table(["mean MAE", "mean macro-MAE", "mean MAE when present", "mean QW kappa", "mean macro F1"],
                    [[severity["mean_mae"], severity["mean_macro_mae"], severity["mean_mae_when_present"],
                      severity["mean_quadratic_weighted_kappa"], severity["mean_macro_f1"]]])
    lines += ["Per-level precision / recall / F1 (support):", ""]
    lines += _table(["defect", *[f"level {k}" for k in range(4)]],
                    [[d, *[f"{fmt(per[d]['per_level'][str(k)]['precision'], 2)} / "
                           f"{fmt(per[d]['per_level'][str(k)]['recall'], 2)} / "
                           f"{fmt(per[d]['per_level'][str(k)]['f1'], 2)} ({per[d]['per_level'][str(k)]['support']})"
                           for k in range(4)]] for d in DEFECTS])
    lines += ["Confusion matrices (rows: true level 0-3, columns: predicted level 0-3):", ""]
    for d in DEFECTS:
        matrix = per[d]["confusion"]["matrix"]
        lines += [f"*{d}*: " + "; ".join(f"true {k}: {' '.join(str(v) for v in row)}" for k, row in enumerate(matrix)),
                  ""]
    agreement = evaluation["presence_severity_agreement"]
    lines += ["Presence head vs severity head (independent models): agreement on presence, and the two kinds of "
              "disagreement:", ""]
    lines += _table(["defect", "agreement", "decision but severity 0", "severity >= 1 but no decision"],
                    [[d, agreement[d]["agreement"], agreement[d]["decision_without_severity"],
                      agreement[d]["severity_without_decision"]] for d in DEFECTS])
    undefined = {d: per[d]["undefined"] for d in DEFECTS if per[d]["undefined"]}
    if undefined:
        lines += [f"Undefined severity metrics (shown as 'undef.'): {undefined}", ""]
    return lines


def operation_lines(evaluation: dict[str, Any]) -> list[str]:
    lines = ["Rate at which each head predicts its defect, per degradation group. In brackets: the share of the "
             "group that truly has the defect. A high rate where the truth is 0 is a false-alarm pattern.", ""]
    rows = [[r["group"], r["samples"], *[f"{r['predicted_rate'][d]:.2f} ({r['true_rate'][d]:.0f})"
                                         if r["true_rate"][d] in (0.0, 1.0)
                                         else f"{r['predicted_rate'][d]:.2f} ({r['true_rate'][d]:.2f})"
                                         for d in DEFECTS]]
            for r in evaluation["defects_by_operation"]]
    lines += _table(["group", "n", *DEFECTS], rows)
    lines += ["By number of true defects:", ""]
    lines += _table(["true defects", "n", "exact match", "micro recall", "false-positive rate"],
                    [[r["true_defects"], r["samples"], r["exact_match_ratio"], r["micro_recall"],
                      r["false_positive_rate"]] for r in evaluation["defects_by_defect_count"]])
    lines += ["Quality accuracy by group:", ""]
    lines += _table(["group", "n", "accuracy"], [[r["group"], r["samples"], r["accuracy"]]
                                                 for r in evaluation["quality_by_group"]])
    return lines


def _explain_lines(explanation: dict[str, Any]) -> list[str]:
    descriptions = explanation["feature_descriptions"]
    association = explanation["train_rank_auc_of_top_features"]
    lines = [
        "Predictive importance is what the fitted model relies on (permutation on validation, "
        f"{explanation['permutation_repeats']} repeats). Association is the univariate train rank AUC "
        "(0.5 = none; 0 and 1 are equally strong). Neither is causal: these are measurements that co-vary "
        "with synthetic degradations on this dataset.", ""]
    for d in DEFECTS:
        rows = [[r["name"], r["mean_ap_drop"], r["std"], association[d].get(r["name"]),
                 descriptions[r["name"]]["family"]]
                for r in explanation["feature_permutation"]["defects"][d][:5]]
        families = ", ".join(f"{r['name']} {r['mean_ap_drop']:.3f}"
                             for r in explanation["family_permutation"]["defects"][d][:3])
        lines += [f"**{d}**: top features by validation AP drop. Family-level AP drop (all features of a family "
                  f"shuffled together): {families}.", ""]
        lines += _table(["feature", "AP drop", "std", "train rank AUC", "family"], rows)
    rows = [[r["name"], r["mean_log_loss_rise"], r["mean_macro_f1_drop"], r["std"], descriptions[r["name"]]["family"]]
            for r in explanation["feature_permutation"]["quality"][:8]]
    lines += ["**Overall quality**: top features by validation log-loss rise.", ""]
    lines += _table(["feature", "log-loss rise", "macro-F1 drop", "std", "family"], rows)
    families = ", ".join(f"{r['name']} {r['mean_log_loss_rise']:.3f}"
                         for r in explanation["family_permutation"]["quality"])
    lines += [f"Family-level log-loss rise: {families}.", ""]
    native = explanation["native"]
    lines += [f"Model-native view (defects): {native.get('defects_kind')}; (quality): {native.get('quality_kind')}. "
              "Full lists are in the JSON results.", ""]
    pairs = explanation["correlated_feature_pairs_train"]
    lines += [f"{len(pairs)} feature pairs have |Spearman| >= 0.9 on train; single-feature permutation importance "
              "understates each member of such a pair. Strongest: "
              + ", ".join(f"{p['a']}~{p['b']} ({p['spearman']})" for p in pairs[:6]) + ".", ""]
    return lines


def render_model_selection(results: dict[str, Any], metadata: dict[str, Any]) -> str:
    dataset, cv = results["dataset"], results["cv"]
    defects, quality = results["defects"], results["quality"]
    evaluation = results["validation_evaluation"]
    lines = [
        f"# Model selection report — {results['model_version']}",
        "",
        f"Run `{results['run_id']}`, created {metadata['created_at']}. "
        "Generated by `python -m ml.scripts.train_models`.",
        "",
        "**Where each number comes from.** *CV* = out-of-fold predictions of photographer-grouped 5-fold "
        "cross-validation on the train split. *Validation* = the validation split, which was used to choose model "
        "families and calibration, so its numbers are optimistic. The test split was not loaded for this report.",
        "",
        "## 1. Dataset and splits",
        "",
    ]
    lines += _table(["split", "samples", "sources", "photographers", "use"],
                    [["train", dataset["train"]["samples"], dataset["train"]["sources"], dataset["train"]["groups"],
                      "fitting, CV, thresholds, calibrator fitting"],
                     ["validation", dataset["validation"]["samples"], dataset["validation"]["sources"],
                      dataset["validation"]["groups"], "family and calibration selection"],
                     ["test", dataset["test"]["samples"], dataset["test"]["sources"], dataset["test"]["groups"],
                      "locked; final evaluation only"]])
    lines += [f"Feature schema {dataset['feature_schema_version']}, "
              f"fingerprint `{dataset['feature_schema_fingerprint']}`. "
              f"samples.jsonl `{dataset['samples_manifest_sha256'][:16]}…`, features.csv "
              f"`{dataset['features_csv_sha256'][:16]}…`.", "", "## 2. Label distributions", ""]
    lines += _distribution("Train", dataset["train"]) + _distribution("Validation", dataset["validation"])
    lines += ["## 3. Cross-validation", "",
              f"{cv['strategy']} with {cv['n_splits']} folds, groups = `{cv['group_key']}` (photographer), "
              f"stratified on `{cv['stratify_on']}`, seed {cv['seed']}. All candidates use the same folds. "
              "No photographer or source is on both sides of any fold (checked).", ""]
    lines += _table(["fold", "held-out samples", "photographers", "sources", "shared groups", "shared sources",
                     *[f"{d} prev." for d in DEFECTS]],
                    [[f["fold"], f["held_out_samples"], f["held_out_groups"], f["held_out_sources"], f["shared_groups"],
                      f["shared_sources"], *[f["held_out_defect_prevalence"][d] for d in DEFECTS]]
                     for f in cv["folds"]])
    lines += ["## 4. Defect presence models", "", "Candidates (hyperparameters chosen by CV mean average precision; "
              "CV macro F1 uses thresholds tuned on the same out-of-fold predictions and is optimistic):", ""]
    lines += _table(["candidate", "params", "CV mean AP", "CV mean ROC-AUC", "CV macro F1", "CV mean Brier", "seconds"],
                    [[r["candidate"], r["params"], r["cv_mean_average_precision"], r["cv_mean_roc_auc"],
                      r["cv_macro_f1_at_oof_thresholds"], r["cv_mean_brier"], r["cv_seconds"]]
                     for r in defects["candidates"]])
    lines += ["Best configuration per family, refitted on train, on validation (thresholds from train OOF):", ""]
    lines += _table(["family", "candidate", "validation macro F1", "validation mean AP", "validation macro F1 at 0.5"],
                    [[r["family"], r["candidate"], r["validation_macro_f1"], r["validation_mean_average_precision"],
                      r["validation_macro_f1_at_0_5"]] for r in defects["families"]])
    lines += [f"**Selected: {defects['selected_candidate']}** ({defects['selection_reason']}).", "",
              "Calibration (fitted on train OOF probabilities, compared on validation):", ""]
    lines += _table(["method", "validation mean Brier", "validation mean ECE", "validation macro F1"],
                    [[r["method"], r["validation_mean_brier"], r["validation_mean_ece"], r["validation_macro_f1"]]
                     for r in defects["calibration"]])
    lines += [f"**Calibration used: {defects['calibration_method']}.** Thresholds (max F1 on train OOF probabilities"
              f"{', after calibration' if defects['calibration_method'] != 'none' else ''}): "
              + ", ".join(f"{d} {t:.3f}" for d, t in defects["thresholds"].items()) + ".", ""]
    lines += ["## 5. Overall quality classifier", "", "Candidates (hyperparameters chosen by CV macro F1):", ""]
    lines += _table(["candidate", "params", "CV macro F1", "CV accuracy", "CV log loss", "CV Brier", "seconds"],
                    [[r["candidate"], r["params"], r["cv_macro_f1"], r["cv_accuracy"], r["cv_log_loss"], r["cv_brier"],
                      r["cv_seconds"]] for r in quality["candidates"]])
    lines += _table(["family", "candidate", "validation macro F1", "validation Brier",
                     *[f"F1 {c}" for c in QUALITY_CLASSES]],
                    [[r["family"], r["candidate"], r["validation_macro_f1"], r["validation_brier"],
                      *[r["validation_per_class_f1"][c] for c in QUALITY_CLASSES]] for r in quality["families"]])
    lines += [f"**Selected: {quality['selected_candidate']}** ({quality['selection_reason']}).", ""]
    lines += _table(["calibration", "validation Brier", "validation top-label ECE", "validation log loss",
                     "validation macro F1"],
                    [[r["method"], r["validation_brier"], r["validation_top_label_ece"], r["validation_log_loss"],
                      r["validation_macro_f1"]] for r in quality["calibration"]])
    lines += [f"**Calibration used: {quality['calibration_method']}.**", ""]
    severity = results["severity"]
    lines += ["## 5b. Severity heads (ordinal, 0-3)", "",
              "Candidates (hyperparameters chosen by CV mean macro-MAE, lower is better; dummy predicts the "
              "training level distribution):", ""]
    lines += _table(["candidate", "params", "CV mean macro-MAE", "CV mean MAE", "CV mean MAE when present",
                     "CV mean QW kappa", "CV mean macro F1", "seconds"],
                    [[r["candidate"], r["params"], r["cv_mean_macro_mae"], r["cv_mean_mae"],
                      r["cv_mean_mae_when_present"], r["cv_mean_quadratic_weighted_kappa"], r["cv_mean_macro_f1"],
                      r["cv_seconds"]] for r in severity["candidates"]])
    lines += ["Best configuration per family/approach, refitted on train, on validation:", ""]
    lines += _table(["family/approach", "candidate", "validation mean macro-MAE", "validation mean MAE",
                     "validation mean QW kappa", "validation mean macro F1"],
                    [[r["pair"], r["candidate"], r["validation_mean_macro_mae"], r["validation_mean_mae"],
                      r["validation_mean_quadratic_weighted_kappa"], r["validation_mean_macro_f1"]]
                     for r in severity["pairs"]])
    lines += [f"**Selected: {severity['selected_candidate']}** ({severity['selection_reason']}). "
              f"Decision: {severity['decision']}.", "",
              "## 6. Selected bundle on validation (optimistic: validation was used for selection)", ""]
    lines += defect_metric_lines(evaluation["defects"])
    lines += ["Severity:", "", *severity_metric_lines(evaluation)]
    lines += ["Overall quality:", "", *quality_metric_lines(evaluation["quality"])]
    lines += ["## 7. Per-operation behaviour on validation", "", *operation_lines(evaluation)]
    lines += ["## 8. Explainability", "", *_explain_lines(results["explainability"])]
    lines += ["## 9. Limitations", "", LIMITATIONS]
    lines += ["## 10. Artifacts", "", f"`model.joblib` SHA-256 `{results['artifacts']['model.joblib']['sha256']}` "
              f"({results['artifacts']['model.joblib']['bytes']} bytes). Runtime: {metadata['runtime']}.", ""]
    return "\n".join(lines)


def render_test_report(result: dict[str, Any], metadata: dict[str, Any]) -> str:
    evaluation = result["evaluation"]
    kind = result.get("kind", "first")
    title = "Final test evaluation" if kind == "first" else f"Test evaluation {result['evaluation_number']} ({kind})"
    lines = [
        f"# {title} — {result['model_version']}",
        "",
        f"Evaluated {result['evaluated_at']} with `python -m ml.scripts.evaluate_test` on the **frozen** release "
        f"bundle (model.joblib SHA-256 `{result['model_sha256']}`, feature schema "
        f"`{result.get('feature_schema_fingerprint', metadata['features']['schema_fingerprint'])}`). "
        "The models, thresholds and calibrators were frozen before the test split was loaded, and nothing was "
        "changed in response to these results.",
        "",
    ]
    prior = result.get("prior_test_evaluations", [])
    if kind == "first":
        lines += ["These are unbiased estimates for the synthetic test distribution only (see Limitations).", ""]
    else:
        lines += [f"**Disclosure: this test split had already been evaluated {len(prior)} time(s) before this "
                  "evaluation.** This is not a first look at the test split.", ""]
        lines += _table(["evaluation", "date", "model SHA-256", "kind", "tasks", "report"],
                        [[e.get("evaluation_number"), e.get("evaluated_at"), str(e.get("model_sha256"))[:16] + "…",
                          e.get("kind"), ", ".join(e.get("tasks", [])), e.get("report")] for e in prior])
        if kind == "extension":
            lines += [f"Declared reason: {result.get('extension_reason')}", "",
                      "Earlier results were not used for any decision in this model: severity heads were selected "
                      "on train cross-validation and validation only. The presence and quality results below were "
                      "seen before for the earlier model and are therefore not fresh estimates; they are reported "
                      "for completeness and consistency.", ""]
    lines += ["## 1. Test split", ""]
    lines += _distribution("Test", result["label_distribution"])
    lines += ["## 2. Defect presence (frozen thresholds)", "", *defect_metric_lines(evaluation["defects"])]
    if "severity" in evaluation:
        lines += ["## 3. Severity (ordinal, 0-3)", "", *severity_metric_lines(evaluation)]
    lines += ["## 4. Overall quality", "", *quality_metric_lines(evaluation["quality"])]
    lines += ["## 5. Per-operation behaviour", "", *operation_lines(evaluation)]
    lines += ["## 6. Limitations", "", LIMITATIONS]
    severity_model = metadata.get("severity_model")
    if severity_model:
        lines += [f"Severity heads: {severity_model['family']} / {severity_model['approach']}.", ""]
    lines += [f"Model version {metadata['model_version']}; defect model {metadata['defect_model']['family']} "
              f"(calibration {metadata['defect_model']['calibration']}); quality model "
              f"{metadata['quality_model']['family']} (calibration {metadata['quality_model']['calibration']}).", ""]
    return "\n".join(lines)

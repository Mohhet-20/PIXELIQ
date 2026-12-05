"""Audit the training design on the train split only: CV fold distributions, stratification alternatives,
class weighting for the boosting heads, and a learning curve for the final-fit decision.

Reads no validation or test data. Writes ml/reports/training_audit.{json,md}.

Example:
  python -m ml.scripts.audit_training
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.data_engineering.fileio import write_json
from ml.scripts._common import add_dataset_root
from ml.training.audit import (
    fold_distribution,
    fold_scheme_sensitivity,
    folds_for,
    imbalance_audit,
    learning_curve,
    stratification_alternatives,
    stratification_keys,
)
from ml.training.config import DEFAULT_TRAINING_CONFIG, load_training_config
from ml.training.cv import grouped_folds
from ml.training.data import load_splits
from ml.training.report import fmt
from ml.training.targets import DEFECTS, QUALITY_CLASSES

AUDIT_FAMILY = "hist_gradient_boosting"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(fmt(c) for c in row) + " |" for row in rows), ""]


def render(audit: dict[str, Any]) -> str:
    lines = ["# Training-design audit (train split only)", "",
             f"Generated {audit['generated_at']} by `python -m ml.scripts.audit_training`. No validation or test "
             "data were read. Model for the imbalance and learning-curve audits: "
             f"{audit['family']} {audit['params']}.", "", "## 1. Cross-validation folds", ""]
    rows = []
    for f in audit["folds"]:
        held = f["held_out_part"]
        rows.append([f["fold"], held["photographers"], held["sources"], held["samples"],
                     f["shared_photographers"], f["shared_sources"],
                     *[f"{held['defect_positives'][d]} ({held['defect_prevalence'][d]:.3f})" for d in DEFECTS],
                     " / ".join(str(held["quality_counts"][c]) for c in QUALITY_CLASSES)])
    lines += _table(["fold", "photographers", "sources", "samples", "shared phot.", "shared src.", *DEFECTS,
                     "ACC / DEG / DEF"], rows)
    lines += ["Held-out part shown; positives (prevalence). Training parts are the complement and are listed in "
              "the JSON.", "", "## 2. Stratification alternatives (all keep photographer grouping)", ""]
    lines += _table(["stratify on", "strata", "separation problems", "mean max relative prevalence deviation",
                     *[f"{d} max abs dev." for d in DEFECTS], "max quality-share dev.", "held-out sizes"],
                    [[r["stratify_on"], r["distinct_strata"], len(r["group_separation_problems"]),
                      r["mean_max_relative_deviation"], *[r["max_abs_prevalence_deviation"][d] for d in DEFECTS],
                      r["max_quality_share_deviation"], r["held_out_sizes"]] for r in audit["stratification"]])
    if audit["fold_scheme_sensitivity"]:
        schemes = list(audit["fold_scheme_sensitivity"])
        lines += ["Same model under both fold schemes (pooled out-of-fold AP / F1 threshold):", ""]
        lines += _table(["defect", *[f"{s} AP" for s in schemes], *[f"{s} threshold" for s in schemes]],
                        [[d, *[audit["fold_scheme_sensitivity"][s][d]["pooled_average_precision"] for s in schemes],
                          *[audit["fold_scheme_sensitivity"][s][d]["oof_threshold"] for s in schemes]]
                         for d in DEFECTS])
    lines += [audit["stratification_decision"], "", "## 3. Class weighting vs. threshold selection", ""]
    imbalance = audit["imbalance"]
    for name, variant in imbalance["variants"].items():
        lines += [f"**{name}** ({variant['seconds']} s for 30 fits):", ""]
        lines += _table(["defect", "train prevalence", "pooled AP", "mean fold AP", "min fold AP", "OOF threshold",
                         "mean fold recall @ threshold", "mean fold recall @ 0.5"],
                        [[d, round(sum(r["positives"] for r in v["folds"]) / sum(r["positives"] / r["prevalence"]
                                                                                   for r in v["folds"]), 4),
                          v["pooled_average_precision"], v["mean_fold_average_precision"],
                          v["min_fold_average_precision"], v["oof_threshold"],
                          v["mean_fold_recall_at_oof_threshold"], v["mean_fold_recall_at_0_5"]]
                         for d, v in variant["per_defect"].items()])
    lines += [f"Mean pooled AP change from weighting: {imbalance['mean_ap_gain_of_weighting']:+.4f}; worst head: "
              f"{imbalance['worst_head_ap_change_of_weighting']:+.4f}. Rule: {imbalance['decision_rule']}. "
              f"**Decision: {imbalance['decision']}.**", "", "## 4. Learning curve (final-fit evidence)", ""]
    lines += _table(["fraction of training photographers", "mean training samples per fold", "mean pooled AP",
                     *DEFECTS],
                    [[r["fraction_of_training_photographers"], r["mean_training_samples_per_fold"],
                      r["mean_average_precision"], *[r["pooled_average_precision"][d] for d in DEFECTS]]
                     for r in audit["learning_curve"]])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--candidate-index", type=int, default=1,
                        help="hist_gradient_boosting grid entry to audit (default: the released presence config)")
    parser.add_argument("--reports-dir", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    seed, n_splits = config["training"]["seed"], config["cv"]["n_splits"]
    data, _ = load_splits(args.dataset_root, ["train"],
                          expected_fingerprint=config["training"]["feature_schema_fingerprint"])
    train = data["train"]
    params = config["candidates"][AUDIT_FAMILY][args.candidate_index]
    folds = grouped_folds(train.groups, train.sources, train.quality, n_splits, seed)
    print("[audit] folds and stratification", flush=True)
    stratification = stratification_alternatives(train, n_splits, seed)
    current = stratification[0]["mean_max_relative_deviation"]
    best = min(stratification, key=lambda r: r["mean_max_relative_deviation"])
    decision = (f"Current mean max relative prevalence deviation {current:.4f}; best alternative "
                f"'{best['stratify_on']}' {best['mean_max_relative_deviation']:.4f}. Rule: change the stratification "
                "target only if an alternative halves the current deviation. ")
    sensitivity: dict[str, Any] = {}
    if best["mean_max_relative_deviation"] > current / 2:
        decision += "No alternative qualifies. **Decision: keep stratifying on overall quality.**"
    else:
        print("[audit] fold-scheme sensitivity", flush=True)
        alternative = folds_for(train, stratification_keys(train)[best["stratify_on"]], n_splits, seed)
        sensitivity = fold_scheme_sensitivity(train, {"overall_quality (current)": folds,
                                                      best["stratify_on"]: alternative}, AUDIT_FAMILY, params, seed)
        a, b = sensitivity.values()
        ap_change = max(abs(a[d]["pooled_average_precision"] - b[d]["pooled_average_precision"]) for d in DEFECTS)
        t_change = max(abs(a[d]["oof_threshold"] - b[d]["oof_threshold"]) for d in DEFECTS)
        decision += (f"'{best['stratify_on']}' halves the deviation, so its effect on the out-of-fold estimates was "
                     f"measured: largest pooled-AP change {ap_change:.4f}, largest F1-threshold change {t_change:.4f}. "
                     "Second-stage rule: adopt only if some head's pooled out-of-fold AP changes by more than "
                     f"{config['selection']['tie_margin']} (the estimates the folds feed would otherwise be the same "
                     "within selection noise). ")
        decision += ("**Decision: keep stratifying on overall quality** (better quality-class balance; the frozen "
                     "presence and quality components were built on these folds)."
                     if ap_change <= config["selection"]["tie_margin"] else
                     f"**Decision: adopt '{best['stratify_on']}'.**")
    print("[audit] class weighting", flush=True)
    imbalance = imbalance_audit(train, folds, AUDIT_FAMILY, params, seed, config["selection"]["tie_margin"])
    print("[audit] learning curve", flush=True)
    curve = learning_curve(train, folds, AUDIT_FAMILY, params, seed, (0.5, 0.75, 1.0))
    audit = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "split": "train",
             "family": AUDIT_FAMILY, "params": params, "folds": fold_distribution(train, folds),
             "stratification": stratification, "stratification_decision": decision,
             "fold_scheme_sensitivity": sensitivity,
             "imbalance": imbalance, "learning_curve": curve}
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.reports_dir / "training_audit.json", audit)
    (args.reports_dir / "training_audit.md").write_bytes(render(audit).encode("utf-8"))
    print(f"[audit] {imbalance['decision']}; {decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

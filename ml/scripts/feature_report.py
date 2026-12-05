"""Validate extracted features against the dataset (train or validation split only, never test).

Reads <features-dir> (written by extract_features) and the dataset manifest, then writes
<features-dir>/report/feature_report_<split>.json and .md (git-ignored) in two clearly separated parts:

* operational_health - extraction counts, error codes, timings and a non-finite check over the whole
  table (all splits). It says whether extraction worked; it is never used to choose or interpret features.
* analysis - computed only from samples of the requested split (train or validation, never test):
  per-feature distributions, paired clean-vs-degraded direction checks, per-defect univariate
  separability and texture dependence of the noise estimators. Nothing is fitted or tuned.

Example:
  python -m ml.scripts.feature_report --split train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ml.data_engineering.fileio import read_json, read_jsonl, write_json
from ml.features import FEATURE_NAMES
from ml.features.analysis import distributions, paired_directions, separability, texture_dependence
from ml.features.table import read_feature_table
from ml.scripts._common import add_dataset_root

ANALYSIS_SPLITS = ("train", "validation")  # the test split is never analysed


def build_report(dataset_root: Path, features_dir: Path, split: str) -> dict[str, Any]:
    summary = read_json(features_dir / "extraction_summary.json")
    log = read_jsonl(features_dir / "extraction_log.jsonl")
    ids, matrix = read_feature_table(features_dir / "features.csv")
    if split not in ANALYSIS_SPLITS:
        raise ValueError(f"analysis is restricted to {ANALYSIS_SPLITS}; got {split!r}")
    samples = [s for s in read_jsonl(dataset_root / "manifests" / "samples.jsonl") if s["split"] == split]
    row_of = {sample_id: index for index, sample_id in enumerate(ids)}
    in_split = [s for s in samples if s["sample_id"] in row_of]
    assert all(s["split"] == split for s in in_split)  # analytical statistics never see other splits
    split_matrix = matrix[[row_of[s["sample_id"]] for s in in_split]] if in_split else np.empty((0, len(FEATURE_NAMES)))
    features = {s["sample_id"]: dict(zip(FEATURE_NAMES, split_matrix[index].tolist(), strict=True))
                for index, s in enumerate(in_split)}
    failures = [r for r in log if not r["ok"]]
    return {
        "operational_health": {
            "scope": "all splits; extraction health only, not used for feature selection or interpretation",
            "extraction": {key: summary[key] for key in ("schema_version", "schema_fingerprint", "feature_count",
                                                         "attempted", "succeeded", "failed", "errors", "wall_time_s",
                                                         "workers", "timings_ms", "libraries")},
            "failures": [{"sample_id": r["sample_id"], **r["error"]} for r in failures],
            "table_rows": len(ids),
            "table_non_finite_values": int((~np.isfinite(matrix)).sum()),
        },
        "analysis": {
            "split": split,
            "split_samples": len(samples),
            "split_samples_with_features": len(in_split),
            "non_finite_values": int((~np.isfinite(split_matrix)).sum()),
            "distributions": distributions(split_matrix, FEATURE_NAMES) if in_split else [],
            "paired_directions": paired_directions(in_split, features),
            "separability": separability(in_split, features, FEATURE_NAMES),
            "texture_dependence_of_noise_features": texture_dependence(in_split, features),
        },
    }


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def render_markdown(report: dict[str, Any]) -> str:
    health, analysis = report["operational_health"], report["analysis"]
    ext = health["extraction"]
    lines = [
        f"# Feature validation report ({analysis['split']} split)", "",
        "## Part 1 — Operational health (all splits; not used for feature decisions)", "",
        f"Schema {ext['schema_version']} (`{ext['schema_fingerprint'][:16]}`), {ext['feature_count']} features.",
        f"Extraction: {ext['succeeded']}/{ext['attempted']} succeeded, {ext['failed']} failed {ext['errors']}; "
        f"{ext['wall_time_s']} s with {ext['workers']} workers. "
        f"Non-finite values in the table: {health['table_non_finite_values']}.", "",
        "Timing per image inside a worker (ms):", "", "| stage | p50 | p95 | max |", "|---|---|---|---|",
    ]
    lines += [f"| {stage} | {t['p50']} | {t['p95']} | {t['max']} |" for stage, t in ext["timings_ms"].items()]
    if health["failures"]:
        lines += ["", "Failures:", ""] + [f"- {f['sample_id']}: {f['code']}" for f in health["failures"]]
    lines += ["", f"## Part 2 — Analysis ({analysis['split']} split only)", "",
              f"Samples in split: {analysis['split_samples']} ({analysis['split_samples_with_features']} with "
              f"features); non-finite values: {analysis['non_finite_values']}.", "",
              "### Paired clean-vs-degraded directions", "",
              "Same source, one degradation at severity >= 1, compared with the clean variant.", "",
              "| operation | feature | expected | pairs | agree | tie | disagree | agreement | median delta |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['operation']} | {r['feature']} | {r['expected']} | {r['pairs']} | {r['agree']} | {r['tie']} | "
              f"{r['disagree']} | {r['agreement']:.3f} | {_fmt(r['median_delta'])} |"
              for r in analysis["paired_directions"]]
    lines += ["", "### Univariate separability (rank AUC, clean vs single defect)", "",
              "AUC 0.5 = no separation; values near 0 or 1 separate well (direction differs per feature).", "",
              "| defect | positives | top features (AUC) | best-feature medians: clean / severity 1, 2, 3 |",
              "|---|---|---|---|"]
    for defect, entry in analysis["separability"].items():
        top = ", ".join(f"{t['feature']} ({t['auc']:.3f})" for t in entry["top"])
        medians = entry["best_feature_medians"]
        series = " / ".join(_fmt(v) for k, v in medians.items() if k != "feature")
        lines.append(f"| {defect} | {entry['positives']} | {top} | {medians['feature']}: {series} |")
    lines += ["", "### Texture dependence of noise features (clean images)", "",
              "Spearman correlation with sharp_laplacian_var; lower means less confounded by texture.", "",
              "| feature | Spearman |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in analysis["texture_dependence_of_noise_features"].items()]
    lines += ["", "### Distributions", "", "| feature | min | p01 | median | p99 | max | zero fraction |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {d['feature']} | {_fmt(d['min'])} | {_fmt(d['p01'])} | {_fmt(d['median'])} | {_fmt(d['p99'])} | "
              f"{_fmt(d['max'])} | {d['zero_fraction']:.3f} |" for d in analysis["distributions"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--features-dir", type=Path, help="default: <dataset-root>/features")
    parser.add_argument("--split", choices=ANALYSIS_SPLITS, default="train",
                        help="the test split is excluded so it cannot influence feature decisions")
    args = parser.parse_args(argv)
    features_dir: Path = args.features_dir or args.dataset_root / "features"
    report = build_report(args.dataset_root, features_dir, args.split)
    out = features_dir / "report"
    write_json(out / f"feature_report_{args.split}.json", report)
    (out / f"feature_report_{args.split}.md").write_text(render_markdown(report), encoding="utf-8", newline="\n")
    health, analysis = report["operational_health"], report["analysis"]
    print(f"[feature-report] split={args.split} samples={analysis['split_samples_with_features']} "
          f"failed={health['extraction']['failed']} non_finite={health['table_non_finite_values']} -> {out}")
    return 0 if health["table_non_finite_values"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

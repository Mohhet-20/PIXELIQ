"""Failure gallery of the frozen model on the validation split (never the test split).

    .venv/Scripts/python backend/scripts/failure_gallery.py

For each defect's presence head: false positives (detected, not applied), false negatives (applied, not
detected) and uncertain cases (probability within ±0.10 of the frozen threshold), with the strongest examples,
how the errors split by severity and by the other degradations present, and the per-image sensitivity of each
example (``pixeliq/services/sensitivity.py``). Writes ``ml/reports/failure_gallery.md`` and ``.json``.

The validation split took part in model selection, so these error rates are optimistic. The images are not
copied: the gallery links to ``ml/datasets/`` (regenerable, not committed). Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend" / "src")]

import numpy as np  # noqa: E402

from ml.features.schema import schema_fingerprint  # noqa: E402
from ml.training.data import load_splits  # noqa: E402
from pixeliq.ml.registry import SEVERITY_LEVEL_NAMES, load_release  # noqa: E402
from pixeliq.ml.reliability import load_reference  # noqa: E402
from pixeliq.services.sensitivity import presence_sensitivity  # noqa: E402

UNCERTAIN_MARGIN = 0.10
PER_CATEGORY = 5


def _operations(sample: Mapping[str, Any]) -> str:
    parts = []
    for op in sample.get("operations", []):
        params = ", ".join(f"{k} {v}" for k, v in op.get("params", {}).items() if k != "seed")
        if op.get("defect") and op.get("severity") is not None:
            label = f"{op['defect']} {SEVERITY_LEVEL_NAMES[int(op['severity'])]}"
        else:
            label = "benign, not a defect"
        parts.append(f"{op['op']} ({params}; {label})")
    return "; ".join(parts) or "none (clean variant)"


def _entry(index: int, j: int, defect: str, samples: Sequence[Mapping[str, Any]], features: np.ndarray[Any, Any],
           prediction: Any, evidence: Mapping[str, Any], bundle: Any) -> dict[str, Any]:
    sample = samples[index]
    sensitivity = presence_sensitivity(bundle, features[index], evidence)[defect]
    singles = sorted(sensitivity.single, key=lambda p: abs(p.probability - sensitivity.baseline_probability),
                     reverse=True)
    strongest = singles[0] if singles else None
    return {
        "sample_id": sample["sample_id"],
        "image": f"../datasets/{sample['relative_path']}",
        "variant_kind": sample["variant_kind"],
        "applied": _operations(sample),
        "labels": {k: int(v) for k, v in sample["labels"].items() if v},
        "probability": round(float(prediction.defect_probabilities[index, j]), 4),
        "threshold": round(float(bundle.thresholds[j]), 4),
        "predicted_severity": SEVERITY_LEVEL_NAMES[int(prediction.severity[index, j])],
        "predicted_quality": prediction.quality_class[index],
        "sensitivity_all_evidence": (round(sensitivity.combined.probability - sensitivity.baseline_probability, 4)
                                     if sensitivity.combined else None),
        "most_sensitive_feature": None if strongest is None else {
            "feature": strongest.features[0], "value": round(strongest.values[0], 4),
            "reference": round(strongest.reference_values[0], 4),
            "change": round(strongest.probability - sensitivity.baseline_probability, 4)},
    }


def build(dataset_root: Path, release_dir: Path, reference_path: Path) -> dict[str, Any]:
    release = load_release(release_dir)
    reference = load_reference(reference_path, release)
    bundle = release.bundle
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    validation = data["validation"]
    samples = validation.samples
    prediction = bundle.predict(validation.features)
    by_id = {s["sample_id"]: s for s in samples}
    assert list(by_id) == list(validation.sample_ids)
    defects: dict[str, Any] = {}
    for j, defect in enumerate(bundle.defects):
        truth = np.array([int(s["labels"][defect]) for s in samples])
        present = truth > 0
        probability = prediction.defect_probabilities[:, j]
        detected = prediction.defect_decisions[:, j].astype(bool)
        threshold = float(bundle.thresholds[j])
        fp = np.where(detected & ~present)[0]
        fn = np.where(~detected & present)[0]
        uncertain = np.where(np.abs(probability - threshold) <= UNCERTAIN_MARGIN)[0]
        tp = int((detected & present).sum())

        def others(index: int, current: str = defect) -> str:
            names = sorted(k for k, v in samples[index]["labels"].items() if v and k != current)
            return " + ".join(names) or "no other degradation"

        def examples(indices: np.ndarray[Any, Any], order: np.ndarray[Any, Any], current: str = defect,
                     column: int = j) -> list[dict[str, Any]]:
            chosen = sorted(indices.tolist(), key=lambda i: float(order[i]))[:PER_CATEGORY]
            return [_entry(i, column, current, samples, validation.features, prediction, reference.evidence,
                           bundle) for i in chosen]

        defects[defect] = {
            "threshold": round(threshold, 4),
            "n": len(samples), "positives": int(present.sum()), "true_positives": tp,
            "false_positives": len(fp), "false_negatives": len(fn), "uncertain": len(uncertain),
            "uncertain_wrong": int((detected[uncertain] != present[uncertain]).sum()),
            "precision": round(tp / max(tp + len(fp), 1), 4), "recall": round(tp / max(int(present.sum()), 1), 4),
            "missed_by_true_severity": {
                SEVERITY_LEVEL_NAMES[level]: {"positives": int((truth == level).sum()),
                                              "missed": int(((truth == level) & ~detected).sum())}
                for level in (1, 2, 3)},
            "false_positives_by_other_degradation": dict(Counter(others(i) for i in fp).most_common()),
            "false_negatives_by_other_degradation": dict(Counter(others(i) for i in fn).most_common()),
            "errors_by_source_image": {source: count for source, count in Counter(
                samples[i]["source_id"] for i in (*fp.tolist(), *fn.tolist())).most_common(3)},
            "examples": {
                "false_positives": examples(fp, -probability),
                "false_negatives": examples(fn, probability),
                "uncertain": examples(uncertain, np.abs(probability - threshold)),
            },
        }
    f1 = [2 * d["true_positives"] / (2 * d["true_positives"] + d["false_positives"] + d["false_negatives"])
          for d in defects.values()]
    recorded = float(release.metadata["validation"]["defects"]["macro_f1"])
    if abs(float(np.mean(f1)) - recorded) > 1e-9:
        raise RuntimeError(f"macro F1 {np.mean(f1)} differs from the release's recorded validation {recorded}")
    return {
        "builder": "python backend/scripts/failure_gallery.py",
        "macro_f1": round(float(np.mean(f1)), 6),
        "macro_f1_matches_release_metadata": True,
        "model_version": release.model_version,
        "model_sha256": release.model_sha256,
        "split": "validation", "test_split_used": False, "n": len(samples),
        "uncertain_margin": UNCERTAIN_MARGIN, "examples_per_category": PER_CATEGORY,
        "defects": defects,
    }


def _example_rows(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    if not entries:
        return ["", "None.", ""]
    rows = ["", "| Sample | Applied degradations | P (threshold) | Severity / quality predicted | "
                "Most sensitive evidence | All evidence |", "|---|---|---|---|---|---|"]
    for e in entries:
        top = e["most_sensitive_feature"]
        top_text = "—" if top is None else (f"`{top['feature']}` {top['value']} → {top['reference']}: "
                                             f"{top['change'] * 100:+.1f} pp")
        combined = "—" if e["sensitivity_all_evidence"] is None else f"{e['sensitivity_all_evidence'] * 100:+.1f} pp"
        rows.append(f"| `{e['sample_id']}` ({e['variant_kind']}) | {e['applied']} | "
                    f"{e['probability']:.1%} ({e['threshold']:.1%}) | {e['predicted_severity']} / "
                    f"{e['predicted_quality']} | {top_text} | {combined} |")
    return [*rows, ""]


def report(gallery: Mapping[str, Any]) -> str:
    lines = [
        "# Failure gallery: presence heads on the validation split",
        "",
        f"Generated by `{gallery['builder']}` for `{gallery['model_version']}` "
        f"(SHA-256 `{gallery['model_sha256'][:12]}…`). {gallery['n']} validation images; the test split was "
        "not loaded.",
        "",
        "- **False positive**: detected, but the defect was not applied. **False negative**: applied, not "
        f"detected. **Uncertain**: probability within ±{gallery['uncertain_margin']:.2f} of the frozen threshold "
        "(right or wrong).",
        "- The validation split took part in model selection, so these rates are optimistic. They describe "
        "synthetic degradations of curated photographs, not real-world images.",
        "- *Most sensitive evidence*: the evidence feature whose replacement by its median in training images "
        "without the defect changes this image's probability most; *All evidence*: all replaced together. This "
        "is the model's response, not a cause in the image (`docs/explanations.md`).",
        "- Sample ids name files in `ml/datasets/generated/validation/`, which is regenerated locally (README, "
        "*Rebuilding the model*) and not committed. Thumbnails of the examples from public-domain and CC0 "
        "sources are in `docs/failure-examples.md`.",
        "",
        "## Summary",
        "",
        f"Macro F1 {gallery['macro_f1']:.4f}, equal to the validation macro F1 recorded in the release metadata "
        "(the script checks this), so these are the frozen model's own validation predictions.",
        "",
        "| Defect | Positives | TP | FP | FN | Precision | Recall | Uncertain (wrong) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for defect, d in gallery["defects"].items():
        lines.append(f"| {defect} | {d['positives']} | {d['true_positives']} | {d['false_positives']} | "
                     f"{d['false_negatives']} | {d['precision']:.3f} | {d['recall']:.3f} | "
                     f"{d['uncertain']} ({d['uncertain_wrong']}) |")
    for defect, d in gallery["defects"].items():
        missed = d["missed_by_true_severity"]
        lines += ["", f"## {defect}", "",
                  "Missed by applied severity: " + ", ".join(
                      f"{level} {m['missed']}/{m['positives']}" for level, m in missed.items()) + ".", "",
                  "False positives by the degradations actually present: " + (", ".join(
                      f"{k} {v}" for k, v in d["false_positives_by_other_degradation"].items()) or "none") + ".",
                  "",
                  "False negatives by the other degradations present: " + (", ".join(
                      f"{k} {v}" for k, v in d["false_negatives_by_other_degradation"].items()) or "none") + ".",
                  "",
                  "Source images with the most errors (false positives + false negatives; each source has 10 or 11 "
                  "validation variants): " + (", ".join(
                      f"`{k}` {v}" for k, v in d["errors_by_source_image"].items()) or "none") + "."]
        for title, key in (("False positives (highest probability first)", "false_positives"),
                           ("False negatives (lowest probability first)", "false_negatives"),
                           ("Uncertain (closest to the threshold first)", "uncertain")):
            lines += ["", f"### {title}", *_example_rows(d["examples"][key])]
    return "\n".join(line.rstrip() for line in lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--release", type=Path, default=ROOT / "ml/artifacts/release")
    parser.add_argument("--reference", type=Path, default=ROOT / "ml/artifacts/reference/feature_reference.json")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/failure_gallery")
    args = parser.parse_args(argv)
    gallery = build(args.dataset_root, args.release, args.reference)
    args.output.with_suffix(".json").write_text(json.dumps(gallery, indent=2) + "\n", encoding="utf-8",
                                                newline="\n")
    args.output.with_suffix(".md").write_text(report(gallery), encoding="utf-8", newline="\n")
    print(f"[gallery] wrote {args.output.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

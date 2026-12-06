"""Evaluate the frozen model on real photographs labelled by people (protocol: docs/real-world-evaluation.md).

    # 1. blank sheets, one per annotator, listing every image (labels empty, for people to fill in)
    .venv/Scripts/python backend/scripts/evaluate_real_world.py --images evaluation/real-world/images --init A,B
    # 2. check the filled-in sheets without running the model (labels stay blind to predictions)
    .venv/Scripts/python backend/scripts/evaluate_real_world.py --images evaluation/real-world/images \\
        --annotations evaluation/real-world/annotations_A.csv \\
        --annotations evaluation/real-world/annotations_B.csv --check
    # 3. evaluate: the same command without --check ([--output evaluation/real-world/results])

Each annotation file follows ``evaluation/real-world/annotations_template.csv`` (one annotator per file).
With two annotators, an image counts as having a defect when both agree; images they disagree on are reported
separately and left out of the defect metrics. Agreement between annotators (Cohen's kappa) is reported.

Nothing is tuned: the frozen thresholds and calibrators are used as they are. The script refuses to run when an
annotation is missing or invalid, so a partial labelling cannot silently produce a result. It writes
``real_world_evaluation.md`` and ``.json`` to the output folder, with the SHA-256 of every image and annotation
file so that the evaluated set is fixed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend" / "src")]

import numpy as np  # noqa: E402

DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
SEVERITIES = ("none", "mild", "moderate", "severe")
QUALITIES = ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
COLUMNS = ("image_file", "annotator", "source", "licence", *DEFECTS, "overall_quality", "exclude", "notes")
ECE_BINS = 10
# Files an operating system puts into folders by itself; they are not images to evaluate.
SYSTEM_FILES = {"thumbs.db", "desktop.ini", ".ds_store"}


class AnnotationError(ValueError):
    pass


@dataclass(frozen=True)
class Annotation:
    image_file: str
    annotator: str
    severity: dict[str, int]  # 0..3 per defect
    quality: str
    exclude: bool


def read_annotations(path: Path) -> dict[str, Annotation]:
    problems: list[str] = []
    result: dict[str, Annotation] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise AnnotationError(f"{path.name}: columns must be exactly {', '.join(COLUMNS)}")
        for line, row in enumerate(reader, start=2):
            name = (row["image_file"] or "").strip()
            where = f"{path.name}:{line}"
            if not name:
                problems.append(f"{where}: image_file is empty")
                continue
            if name in result:
                problems.append(f"{where}: {name} is annotated twice")
            severity = {}
            for defect in DEFECTS:
                value = (row[defect] or "").strip().lower()
                if value not in SEVERITIES:
                    problems.append(f"{where}: {defect} must be one of {', '.join(SEVERITIES)}, got {value!r}")
                else:
                    severity[defect] = SEVERITIES.index(value)
            quality = (row["overall_quality"] or "").strip().upper()
            if quality not in QUALITIES:
                problems.append(f"{where}: overall_quality must be one of {', '.join(QUALITIES)}")
            exclude = (row["exclude"] or "").strip().lower()
            if exclude not in ("yes", "no"):
                problems.append(f"{where}: exclude must be yes or no")
            if not (row["annotator"] or "").strip():
                problems.append(f"{where}: annotator is empty")
            result[name] = Annotation(name, (row["annotator"] or "").strip(), severity, quality, exclude == "yes")
    if problems:
        raise AnnotationError("\n".join(problems))
    return result


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return None if expected == 1.0 else round((observed - expected) / (1.0 - expected), 4)


def _binary_metrics(truth: np.ndarray[Any, Any], probability: np.ndarray[Any, Any],
                    threshold: float) -> dict[str, Any]:
    detected = probability >= threshold
    tp = int((detected & truth).sum())
    fp = int((detected & ~truth).sum())
    fn = int((~detected & truth).sum())
    tn = int((~detected & ~truth).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    bins = np.clip(np.digitize(probability, edges[1:-1]), 0, ECE_BINS - 1)
    ece = sum(float((bins == b).mean()) * abs(float(probability[bins == b].mean()) - float(truth[bins == b].mean()))
              for b in range(ECE_BINS) if (bins == b).any())
    return {"n": int(truth.size), "positives": int(truth.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "brier": round(float(np.mean((probability - truth) ** 2)), 4), "ece": round(ece, 4)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_files(images: Path) -> list[str]:
    """The files to evaluate: every file in the folder except hidden and operating-system files."""
    if not images.is_dir():
        raise AnnotationError(f"no images folder at {images}")
    return sorted(p.name for p in images.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.name.lower() not in SYSTEM_FILES)


def init_sheets(images: Path, annotators: Sequence[str], folder: Path) -> list[Path]:
    """Write one blank annotation sheet per annotator, listing every image. Never overwrites a sheet."""
    files = image_files(images)
    if not files:
        raise AnnotationError(f"{images} contains no image files")
    codes = [code.strip() for code in annotators if code.strip()]
    if not 1 <= len(codes) <= 2 or len(set(codes)) != len(codes):
        raise AnnotationError("give one or two different annotator codes, e.g. --init A,B")
    paths = [folder / f"annotations_{code}.csv" for code in codes]
    existing = [p.name for p in paths if p.exists()]
    if existing:
        raise AnnotationError(f"refusing to overwrite {', '.join(existing)}")
    for code, path in zip(codes, paths, strict=True):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for name in files:
                writer.writerow({column: "" for column in COLUMNS} | {"image_file": name, "annotator": code})
    return paths


def check_annotations(images: Path, annotation_paths: Sequence[Path]
                      ) -> tuple[list[dict[str, Annotation]], list[str], list[str]]:
    """Validate the sheets against the images folder: (annotations per sheet, all files, included files)."""
    if not 1 <= len(annotation_paths) <= 2:
        raise AnnotationError("give one or two annotation files")
    sets = [read_annotations(path) for path in annotation_paths]
    files = image_files(images)
    for path, labelled in zip(annotation_paths, sets, strict=True):
        missing = sorted(set(files) - set(labelled))
        unknown = sorted(set(labelled) - set(files))
        if missing or unknown:
            raise AnnotationError(f"{path.name}: not annotated: {missing or 'none'}; no such image: "
                                  f"{unknown or 'none'}")
    included = [name for name in files if not any(s[name].exclude for s in sets)]
    if not included:
        raise AnnotationError("no image left after exclusions")
    return sets, files, included


def evaluate(images: Path, annotation_paths: Sequence[Path], analyzer: Any) -> dict[str, Any]:
    sets, files, included = check_annotations(images, annotation_paths)

    agreement: dict[str, Any] = {}
    if len(sets) == 2:
        a, b = sets
        for defect in DEFECTS:
            agreement[defect] = {
                "presence_kappa": cohen_kappa([int(a[n].severity[defect] > 0) for n in included],
                                              [int(b[n].severity[defect] > 0) for n in included]),
                "severity_kappa": cohen_kappa([a[n].severity[defect] for n in included],
                                              [b[n].severity[defect] for n in included])}
        agreement["overall_quality_kappa"] = cohen_kappa([QUALITIES.index(a[n].quality) for n in included],
                                                         [QUALITIES.index(b[n].quality) for n in included])

    results, failures = {}, {}
    for name in included:
        try:
            results[name] = analyzer.analyze((images / name).read_bytes(), name)
        except Exception as exc:  # a rejected image is reported, not dropped silently
            failures[name] = getattr(exc, "code", type(exc).__name__)
    analysed = [n for n in included if n in results]

    defects: dict[str, Any] = {}
    for j, defect in enumerate(DEFECTS):
        votes = [[s[n].severity[defect] > 0 for s in sets] for n in analysed]
        agreed = [n for n, v in zip(analysed, votes, strict=True) if len(set(v)) == 1]
        truth = np.array([sets[0][n].severity[defect] > 0 for n in agreed], dtype=bool)
        probability = np.array([results[n].defects[j].presence.probability for n in agreed])
        threshold = results[analysed[0]].defects[j].presence.threshold if analysed else 0.5
        metrics = _binary_metrics(truth, probability, threshold) if agreed else {"n": 0}
        severity_errors = [abs(results[n].defects[j].severity.level - sets[0][n].severity[defect]) for n in agreed
                           if all(s[n].severity[defect] == sets[0][n].severity[defect] for s in sets)]
        defects[defect] = {**metrics, "annotators_disagree": len(analysed) - len(agreed),
                           "severity_mae": round(float(np.mean(severity_errors)), 4) if severity_errors else None}

    quality_agreed = [n for n in analysed if len({s[n].quality for s in sets}) == 1]
    quality_correct = sum(results[n].quality.predicted_class == sets[0][n].quality for n in quality_agreed)
    reliability = {status: sum(results[n].reliability.status == status for n in analysed)
                   for status in ("supported", "limited", "out_of_distribution")}
    first = results[analysed[0]] if analysed else None
    return {
        "builder": "python backend/scripts/evaluate_real_world.py",
        "model_version": first.model.version if first else None,
        "model_sha256": first.model.model_sha256 if first else None,
        "images": {n: _sha256(images / n) for n in files},
        "annotation_files": {p.name: _sha256(p) for p in annotation_paths},
        "annotators": len(sets), "n_images": len(files), "excluded": len(files) - len(included),
        "rejected_by_service": failures, "analysed": len(analysed),
        "annotator_agreement": agreement,
        "defects": defects,
        "quality": {"n": len(quality_agreed), "accuracy": round(quality_correct / len(quality_agreed), 4)
                    if quality_agreed else None, "annotators_disagree": len(analysed) - len(quality_agreed)},
        "reliability_status": reliability,
    }


def report(result: Mapping[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "—" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))

    lines = [
        "# Real-world evaluation",
        "",
        f"Generated by `{result['builder']}` for `{result['model_version']}`. {result['n_images']} images, "
        f"{result['excluded']} excluded by the annotators, {len(result['rejected_by_service'])} rejected by the "
        f"service, {result['analysed']} analysed; {result['annotators']} annotator(s). Frozen thresholds and "
        "calibrators; nothing was tuned on these images.",
        "",
        "| Defect | n | Positives | Precision | Recall | F1 | Brier | ECE | Severity MAE | Annotators disagree |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for defect, d in result["defects"].items():
        lines.append(f"| {defect} | {d['n']} | {fmt(d.get('positives'))} | {fmt(d.get('precision'))} | "
                     f"{fmt(d.get('recall'))} | {fmt(d.get('f1'))} | {fmt(d.get('brier'))} | {fmt(d.get('ece'))} | "
                     f"{fmt(d.get('severity_mae'))} | {d['annotators_disagree']} |")
    q = result["quality"]
    lines += ["", f"Overall quality accuracy: {fmt(q['accuracy'])} on {q['n']} images "
              f"({q['annotators_disagree']} with annotator disagreement left out).",
              "", "Reliability status: " + ", ".join(f"{k} {v}" for k, v in result["reliability_status"].items())
              + ".", ""]
    if result["annotator_agreement"]:
        lines += ["Annotator agreement (Cohen's kappa, presence / severity): " + ", ".join(
            f"{d} {fmt(v['presence_kappa'])} / {fmt(v['severity_kappa'])}"
            for d, v in result["annotator_agreement"].items() if isinstance(v, dict))
            + f"; overall quality {fmt(result['annotator_agreement']['overall_quality_kappa'])}.", ""]
    if result["rejected_by_service"]:
        lines += ["Rejected by the service: " + ", ".join(f"{k} ({v})" for k, v in
                                                         result["rejected_by_service"].items()) + ".", ""]
    lines += ["With few positives per defect, these figures have wide uncertainty; report the counts with them."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/real-world/results")
    parser.add_argument("--init", metavar="CODES",
                        help="write blank sheets for these annotators (e.g. A,B) next to the images folder, then stop")
    parser.add_argument("--check", action="store_true", help="validate the sheets without running the model")
    args = parser.parse_args(argv)

    try:
        if args.init:
            for path in init_sheets(args.images, args.init.split(","), args.images.parent):
                print(f"[real-world] wrote {path}")
            return 0
        if not args.annotations:
            parser.error("--annotations is required unless --init is given")
        if args.check:
            sets, files, included = check_annotations(args.images, args.annotations)
            print(f"[real-world] annotations complete: {len(files)} images, {len(files) - len(included)} "
                  f"excluded, {len(sets)} annotator(s). Nothing was analysed.")
            return 0
    except AnnotationError as exc:
        print(f"[real-world] refused:\n{exc}", file=sys.stderr)
        return 2

    from ml.features.preprocessing import PreprocessingConfig
    from pixeliq.ml.regional import load_regional_reference
    from pixeliq.ml.registry import load_release
    from pixeliq.ml.reliability import load_reference
    from pixeliq.services.analysis import Analyzer

    release = load_release(ROOT / "ml/artifacts/release")
    analyzer = Analyzer(release=release,
                        reference=load_reference(ROOT / "ml/artifacts/reference/feature_reference.json", release),
                        preprocessing=PreprocessingConfig(),
                        regional=load_regional_reference(ROOT / "ml/artifacts/reference/regional_reference.json",
                                                         release.feature_fingerprint))
    try:
        result = evaluate(args.images, args.annotations, analyzer)
    except AnnotationError as exc:
        print(f"[real-world] refused:\n{exc}", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "real_world_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output / "real_world_evaluation.md").write_text(report(result), encoding="utf-8")
    print(f"[real-world] wrote {args.output / 'real_world_evaluation.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

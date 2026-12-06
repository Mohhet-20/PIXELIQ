"""Build the regional-flag reference from the train and validation splits (never the test split).

    python -m ml.scripts.build_regional_reference [--workers 8]

Computes the per-tile measurement maps (``ml/regional/maps.py``) of every clean training image to set the
thresholds (``ml/reference/regional.py``). It then measures how often each rule flags clean and degraded
validation images. Writes ``ml/artifacts/reference/regional_reference.json`` and
``ml/reports/regional_reference.md``. The model is not used.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ml.data_engineering.fileio import sha256_file
from ml.features.context import AnalysisContext
from ml.features.preprocessing import PreprocessingConfig, prepare_bytes
from ml.features.schema import FEATURE_SCHEMA_VERSION, schema_fingerprint
from ml.reference.regional import (
    CLEAN_TRAIN_QUANTILE,
    REGIONAL_REFERENCE_FORMAT_VERSION,
    RULES,
    flag_rates,
    image_extreme,
    thresholds_from_clean,
)
from ml.regional.maps import GRID, MAP_NAMES, MAP_SPECS, regional_maps

DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")


def _maps_of(path: str) -> dict[str, list[float]]:
    prepared = prepare_bytes(Path(path).read_bytes(), PreprocessingConfig())
    maps = regional_maps(AnalysisContext(prepared.analysis_rgb, native_rgb=prepared.rgb))
    return {name: list(values) for name, values in maps.values.items()}


def _extremes(all_maps: Sequence[dict[str, list[float]]]) -> dict[str, list[float]]:
    return {rule.name: [image_extreme(maps[rule.map], rule.direction) for maps in all_maps] for rule in RULES}


def _round(value: float) -> float:
    return float(f"{value:.6g}")


def build(dataset_root: Path, workers: int) -> tuple[dict[str, Any], str]:
    manifest_path = dataset_root / "manifests" / "samples.jsonl"
    rows = sorted((json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()),
                  key=lambda r: r["sample_id"])
    train_clean = [r for r in rows if r["split"] == "train" and not any(r["labels"].values())]
    validation = [r for r in rows if r["split"] == "validation"]
    paths = [str(dataset_root / r["relative_path"]) for r in (*train_clean, *validation)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        maps = list(pool.map(_maps_of, paths, chunksize=8))
    train_maps, validation_maps = maps[: len(train_clean)], maps[len(train_clean):]

    thresholds = thresholds_from_clean(_extremes(train_maps))
    train_rates = flag_rates(_extremes(train_maps), thresholds)
    clean_validation = [m for m, r in zip(validation_maps, validation, strict=True) if not any(r["labels"].values())]
    validation_rates: dict[str, Any] = {
        "clean": {"n": len(clean_validation), **flag_rates(_extremes(clean_validation), thresholds)}}
    for defect in DEFECTS:
        with_defect = [m for m, r in zip(validation_maps, validation, strict=True) if r["labels"][defect] > 0]
        by_level = {}
        for level in (1, 2, 3):
            subset = [m for m, r in zip(validation_maps, validation, strict=True) if r["labels"][defect] == level]
            if subset:
                by_level[str(level)] = {"n": len(subset), **flag_rates(_extremes(subset), thresholds)}
        validation_rates[defect] = {"n": len(with_defect), **flag_rates(_extremes(with_defect), thresholds),
                                    "by_severity": by_level}

    tile_values = {name: np.concatenate([np.asarray(m[name]) for m in train_maps]) for name in MAP_NAMES}
    reference = {
        "reference_format_version": REGIONAL_REFERENCE_FORMAT_VERSION,
        "builder": "python -m ml.scripts.build_regional_reference",
        "grid": GRID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_fingerprint": schema_fingerprint(),
        "dataset": {"samples_manifest_sha256": sha256_file(manifest_path), "train_clean_images": len(train_clean),
                    "validation_images": len(validation), "test_split_used": False},
        "method": ("Per rule, the tile minimum (low rules) or maximum (high rules) of each clean training image; "
                   f"threshold = its {CLEAN_TRAIN_QUANTILE:g} / {1 - CLEAN_TRAIN_QUANTILE:g} quantile. A tile is "
                   "flagged when its value is strictly beyond the threshold."),
        "maps": {spec.name: {"unit": spec.unit, "description": spec.description, "feature_link": spec.feature_link,
                             "clean_train_tiles": {f"p{q:02d}": _round(float(np.percentile(tile_values[spec.name], q)))
                                                   for q in (1, 5, 50, 95, 99)}}
                 for spec in MAP_SPECS},
        "rules": {rule.name: {"map": rule.map, "direction": rule.direction, "label": rule.label,
                              "related_defects": list(rule.related_defects),
                              "threshold": _round(thresholds[rule.name]),
                              "train_clean_flag_rate": train_rates[rule.name]} for rule in RULES},
        "train_clean_any_flag_rate": train_rates["any"],
        "validation_flag_rates": validation_rates,
    }
    return reference, report(reference)


def report(reference: dict[str, Any]) -> str:
    v = reference["validation_flag_rates"]
    lines = [
        "# Regional measurement flags: reference and validation",
        "",
        f"Generated by `{reference['builder']}`. Train and validation splits only; the test split was not used.",
        "The model is not involved: these are thresholds on per-tile measurements (`ml/regional/maps.py`).",
        "",
        "## Method",
        "",
        f"- Maps: a {reference['grid']}x{reference['grid']} grid of tiles at analysis resolution, computed with "
        "the Phase 2 feature code. Their aggregates equal the model's tile features exactly.",
        f"- Thresholds: from {reference['dataset']['train_clean_images']} clean training images (no applied "
        "degradation). " + reference["method"],
        "- Each rule therefore flags at most 1 % of clean training images. The numbers below measure the rules on "
        f"the {reference['dataset']['validation_images']} validation images.",
        "",
        "## Rules",
        "",
        "| Rule | Map | Direction | Threshold | Clean train flag rate | Clean validation flag rate |",
        "|---|---|---|---|---|---|",
    ]
    for name, rule in reference["rules"].items():
        unit = reference["maps"][rule["map"]]["unit"]
        lines.append(f"| `{name}` | {rule['map']} ({unit}) | {rule['direction']} | {rule['threshold']} | "
                     f"{rule['train_clean_flag_rate']:.1%} | {v['clean'][name]:.1%} |")
    lines += ["", f"Any rule: {reference['train_clean_any_flag_rate']:.1%} of clean training images, "
              f"{v['clean']['any']:.1%} of the {v['clean']['n']} clean validation images.", "",
              "## How often the rules fire on degraded validation images", "",
              "Share of validation images with the defect (any severity; compound variants included) that have at "
              "least one flagged tile.", "",
              "| Defect (n) | " + " | ".join(f"`{r.name}`" for r in RULES) + " | any |",
              "|---|" + "---|" * (len(RULES) + 1)]
    for defect in DEFECTS:
        row = v[defect]
        lines.append(f"| {defect} ({row['n']}) | " + " | ".join(f"{row[r.name]:.0%}" for r in RULES)
                     + f" | {row['any']:.0%} |")
    lines += ["", "By severity, for each rule's related defect:", "",
              "| Rule | Defect | mild | moderate | severe |", "|---|---|---|---|---|"]
    for rule in RULES:
        for defect in rule.related_defects:
            levels = v[defect]["by_severity"]
            cells = [f"{levels[str(level)][rule.name]:.0%} (n={levels[str(level)]['n']})" if str(level) in levels
                     else "—" for level in (1, 2, 3)]
            lines.append(f"| `{rule.name}` | {defect} | " + " | ".join(cells) + " |")
    lines += ["", "## Reading these numbers", "",
              "- The training degradations are applied to the whole image. These rates show how the regional "
              "rules respond to global defects; no labelled data with *localised* defects exists, so how well "
              "the rules localise a defect has not been measured.",
              "- A flag marks a measurement beyond what clean training images showed. Clean scenes with large "
              "dark, bright or flat areas can be flagged, and many degraded images are not.",
              "- The rules are shown in the UI as \"unusual regions\" next to the maps, never as detections, and "
              "they do not change any model output."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=Path("ml/datasets"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("ml/artifacts/reference/regional_reference.json"))
    parser.add_argument("--report", type=Path, default=Path("ml/reports/regional_reference.md"))
    args = parser.parse_args(argv)
    reference, text = build(args.dataset_root, args.workers)
    args.output.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    args.report.write_text(text, encoding="utf-8", newline="\n")
    print(f"[regional] wrote {args.output} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

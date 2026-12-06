"""Experiment: flag a tile when it is unusual *relative to the rest of the same image*.

The deployed "unusual region" flags compare each tile with fixed limits from the reference dataset (absolute).
They have no false flags on clean validation images but find few local defects (hit rate 0-42 %,
``ml/reports/localization.md``). This experiment tests a within-image alternative:

    z(t) = (m(t) - median of the other 15 tiles) / max(1.4826 * MAD of the other 15 tiles, floor)

on a per-map scale (log for sharpness and noise, raw luma for brightness), with a direction per defect:
blur -> low sharpness, underexposure -> low brightness, overexposure -> high brightness, noise -> high noise.
A tile is flagged when the directed z exceeds ``k``.

Selection uses the **train split only**. For each rule, ``k`` is the smallest value in a fixed grid whose flag rate
on clean train images is at most the false-flag budget (5 %, chosen before looking at any result; 1 % is reported
as a stricter variant). Train patches are produced with the same generator as the validation ones. The chosen
``k`` is then evaluated once on the validation patches of ``localization_eval.py`` (same seed and order, so the
patches are identical) and compared with the deployed flags and with map pointing on those same images.

Adoption rule, also fixed in advance: the relative flags would replace or join the deployed ones only if, at the
5 % budget, the validation hit rate is at least 15 points higher for every defect and the clean validation
false-flag rate stays at or below 5 %. Otherwise the deployed flags stay as they are.

Nothing in the application changes. The locked test split is not used. Run from the repository root:

    .venv/Scripts/python backend/scripts/localization_relative_experiment.py

Writes ``ml/reports/localization_relative.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import localization_eval as le

from ml.features.schema import schema_fingerprint
from ml.regional.maps import GRID
from ml.training.data import load_splits

ROOT = le.ROOT
TRAIN_SEED = le.SEED + 1
# (map, direction, log scale, MAD floor on that scale). The floors stop a flat image (a clear sky, a white wall)
# from dividing by zero: 0.25 in log units is a factor of about 1.3; 4 luma levels is about 1.5 % of the range.
RULES: dict[str, tuple[str, str, bool, float]] = {
    "blur": ("sharpness", "low", True, 0.25),
    "underexposure": ("brightness", "low", False, 4.0),
    "overexposure": ("brightness", "high", False, 4.0),
    "noise": ("noise", "high", True, 0.25),
}
K_GRID = tuple(round(float(k), 2) for k in np.arange(1.0, 12.01, 0.25))
BUDGETS = (0.05, 0.01)
PRIMARY_BUDGET = 0.05
ADOPTION_MARGIN = 0.15


def directed_z(values: Sequence[float], direction: str, log: bool, floor: float) -> np.ndarray:
    """Robust leave-one-out z of every tile, signed so that larger means "more like the defect"."""
    v = np.log1p(np.maximum(np.asarray(values, dtype=np.float64), 0.0)) if log else np.asarray(values, float)
    z = np.empty(v.size)
    for t in range(v.size):
        others = np.delete(v, t)
        median = float(np.median(others))
        mad = 1.4826 * float(np.median(np.abs(others - median)))
        z[t] = (v[t] - median) / max(mad, floor)
    return -z if direction == "low" else z


def flagged(z: np.ndarray, k: float) -> list[int]:
    return [int(t) for t in np.flatnonzero(z > k)]


def tasks_for_train(dataset_root: Path) -> list[dict[str, Any]]:
    """One patch per clean train image and defect, with a random strength and size, plus the clean images."""
    data, _ = load_splits(dataset_root, ("train",), expected_fingerprint=schema_fingerprint())
    clean = [s for s in data["train"].samples if s["variant_kind"] == "clean"]
    rng = np.random.default_rng(TRAIN_SEED)
    tasks: list[dict[str, Any]] = [{"kind": "baseline", "clean": str(dataset_root / s["relative_path"])}
                                   for s in clean]
    for defect, (_, _, _, strengths) in le.DEFECTS.items():
        for s in clean:
            strength = list(strengths)[int(rng.integers(0, len(strengths)))]
            size = list(le.SIZES)[int(rng.integers(0, len(le.SIZES)))]
            tasks.append({"kind": "patch", "defect": defect, "strength": strength, "size": size,
                          "clean": str(dataset_root / s["relative_path"]),
                          "tiles": le.patch_tiles(le.SIZES[size], rng), "seed": int(rng.integers(0, 2**31))})
    return tasks


def tasks_for_validation(dataset_root: Path) -> list[dict[str, Any]]:
    """Exactly the clean and patch tasks of localization_eval.build (same seed, same order)."""
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    clean = {s["source_id"]: s for s in data["validation"].samples if s["variant_kind"] == "clean"}
    rng = np.random.default_rng(le.SEED)
    tasks: list[dict[str, Any]] = [{"kind": "baseline", "clean": str(dataset_root / s["relative_path"])}
                                   for s in clean.values()]
    for defect, (_, _, _, strengths) in le.DEFECTS.items():
        for strength in strengths:
            for size, block in le.SIZES.items():
                for s in clean.values():
                    tasks.append({"kind": "patch", "defect": defect, "strength": strength, "size": size,
                                  "clean": str(dataset_root / s["relative_path"]),
                                  "tiles": le.patch_tiles(block, rng), "seed": int(rng.integers(0, 2**31))})
    return tasks


def analyse(tasks: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(max_workers=workers, initializer=le._init) as pool:
        return list(pool.map(le._run, tasks, chunksize=4))


def rates(rows: Sequence[dict[str, Any]], defect: str, k: float) -> dict[str, float]:
    """Hit rate, tile recall and outside-patch flag rate of the relative rule on one defect's patches."""
    map_name, direction, log, floor = RULES[defect]
    group = [r for r in rows if r["kind"] == "patch" and r["defect"] == defect]
    hits, outside, recalled, total = 0, 0, 0, 0
    for r in group:
        tiles = flagged(directed_z(r["maps"][map_name], direction, log, floor), k)
        inside = [t for t in tiles if t in r["tiles"]]
        hits += bool(inside)
        outside += any(t not in r["tiles"] for t in tiles)
        recalled += len(inside)
        total += len(r["tiles"])
    n = len(group)
    return {"n": n, "hit_rate": round(hits / n, 4), "tile_recall": round(recalled / total, 4),
            "outside_flag_rate": round(outside / n, 4)}


def clean_flag_rate(rows: Sequence[dict[str, Any]], defect: str, k: float) -> float:
    map_name, direction, log, floor = RULES[defect]
    base = [r for r in rows if r["kind"] == "baseline"]
    return round(sum(bool(flagged(directed_z(r["maps"][map_name], direction, log, floor), k)) for r in base)
                 / len(base), 4)


def choose_k(train_rows: Sequence[dict[str, Any]], defect: str, budget: float) -> float:
    for k in K_GRID:
        if clean_flag_rate(train_rows, defect, k) <= budget:
            return k
    return K_GRID[-1]


def existing(rows: Sequence[dict[str, Any]], defect: str, strength: str | None = None,
             size: str | None = None) -> dict[str, float]:
    rules = le.DEFECTS[defect][0]
    map_name, direction = le.DEFECTS[defect][1], le.DEFECTS[defect][2]
    group = [r for r in rows if r["kind"] == "patch" and r["defect"] == defect
             and (strength is None or r["strength"] == strength) and (size is None or r["size"] == size)]
    related = [[t for rule, t in r["flags"] if rule in rules] for r in group]
    n = len(group)
    return {"n": n,
            "hit_rate": round(sum(any(t in r["tiles"] for t in f) for r, f in zip(group, related, strict=True)) / n, 4),
            "outside_flag_rate": round(sum(any(t not in r["tiles"] for t in f)
                                           for r, f in zip(group, related, strict=True)) / n, 4),
            "map_pointing": round(sum(le._extreme_tile(r["maps"][map_name], direction) in r["tiles"]
                                      for r in group) / n, 4)}


def existing_clean_flag_rate(rows: Sequence[dict[str, Any]], defect: str) -> float:
    rules = le.DEFECTS[defect][0]
    base = [r for r in rows if r["kind"] == "baseline"]
    return round(sum(any(rule in rules for rule, _ in r["flags"]) for r in base) / len(base), 4)


def build(dataset_root: Path, workers: int) -> dict[str, Any]:
    train_rows = analyse(tasks_for_train(dataset_root), workers)
    val_rows = analyse(tasks_for_validation(dataset_root), workers)
    out: dict[str, Any] = {
        "builder": "python backend/scripts/localization_relative_experiment.py",
        "selection_split": "train", "evaluation_split": "validation", "test_split_used": False,
        "train_clean_images": sum(r["kind"] == "baseline" for r in train_rows),
        "train_patches": sum(r["kind"] == "patch" for r in train_rows),
        "validation_clean_images": sum(r["kind"] == "baseline" for r in val_rows),
        "validation_patches": sum(r["kind"] == "patch" for r in val_rows),
        "k_grid": [K_GRID[0], K_GRID[-1], 0.25], "budgets": list(BUDGETS), "primary_budget": PRIMARY_BUDGET,
        "adoption_margin": ADOPTION_MARGIN,
        "rules": {d: {"map": m, "direction": di, "log_scale": lg, "mad_floor": fl}
                  for d, (m, di, lg, fl) in RULES.items()},
        "defects": {},
    }
    for defect in RULES:
        entry: dict[str, Any] = {"existing": {**existing(val_rows, defect),
                                              "clean_flag_rate": existing_clean_flag_rate(val_rows, defect)},
                                 "relative": {}}
        for budget in BUDGETS:
            k = choose_k(train_rows, defect, budget)
            by_condition = {}
            for strength in le.DEFECTS[defect][3]:
                for size in le.SIZES:
                    subset = [r for r in val_rows if r["kind"] == "baseline"
                              or (r.get("strength") == strength and r.get("size") == size)]
                    by_condition[f"{strength} | {size}"] = {
                        "relative": rates(subset, defect, k),
                        "existing": existing(val_rows, defect, strength, size),
                        "chance_pointing": round(le.SIZES[size] ** 2 / GRID ** 2, 4)}
            entry["relative"][str(budget)] = {
                "k": k, "train_clean_flag_rate": clean_flag_rate(train_rows, defect, k),
                "train": rates(train_rows, defect, k),
                "validation": {**rates(val_rows, defect, k),
                               "clean_flag_rate": clean_flag_rate(val_rows, defect, k)},
                "validation_by_condition": by_condition}
        out["defects"][defect] = entry
    primary = {d: e["relative"][str(PRIMARY_BUDGET)]["validation"] for d, e in out["defects"].items()}
    gains = {d: primary[d]["hit_rate"] - out["defects"][d]["existing"]["hit_rate"] for d in primary}
    meets = all(g >= ADOPTION_MARGIN for g in gains.values()) and all(
        p["clean_flag_rate"] <= PRIMARY_BUDGET for p in primary.values())
    out["hit_rate_gain_at_primary_budget"] = {d: round(g, 4) for d, g in gains.items()}
    out["adoption_rule_met"] = meets
    return out


def report(result: dict[str, Any]) -> str:
    def p(v: float | None) -> str:
        return "—" if v is None else f"{100 * v:.0f} %"

    lines = [
        "# Experiment: relative (within-image) tile flags",
        "",
        f"Generated by `{result['builder']}`. Experiment only: the application's flags are unchanged.",
        "",
        "A tile is flagged when its value is more than *k* robust standard deviations (median and MAD of the "
        "image's other 15 tiles) from the rest of the same image, in the defect's direction: low sharpness (blur), "
        "low or high brightness (under- or overexposure), high noise. Sharpness and noise are compared on a log "
        "scale. *k* is chosen on the **train split only** as the smallest value whose flag rate on clean train "
        "images stays within a false-flag budget (5 %, and 1 % as a stricter variant), then evaluated once on the "
        f"validation patches of `localization_eval.py` (the same {result['validation_patches']} patched images and "
        f"{result['validation_clean_images']} clean images). Train: {result['train_clean_images']} clean images and "
        f"{result['train_patches']} patches. The locked test split was not used.",
        "",
        "*Hit rate*: patched images with a flag in a patch tile. *Clean false flags*: clean images with any flag "
        "of that rule. *Outside*: patched images with a flag outside the patch.",
        "",
        "## Validation, all strengths and patch sizes pooled",
        "",
        "| Defect | Deployed flags: hit / clean false flags | Relative, 5 % budget: k, hit / clean false flags / "
        "outside | Relative, 1 % budget: k, hit / clean false flags | Map pointing |",
        "|---|---|---|---|---|",
    ]
    for defect, e in result["defects"].items():
        ex = e["existing"]
        r5, r1 = e["relative"]["0.05"], e["relative"]["0.01"]
        lines.append(
            f"| {defect} | {p(ex['hit_rate'])} / {p(ex['clean_flag_rate'])} | k = {r5['k']}: "
            f"{p(r5['validation']['hit_rate'])} / {p(r5['validation']['clean_flag_rate'])} / "
            f"{p(r5['validation']['outside_flag_rate'])} | k = {r1['k']}: {p(r1['validation']['hit_rate'])} / "
            f"{p(r1['validation']['clean_flag_rate'])} | {p(ex['map_pointing'])} |")
    lines += ["", "## Validation by strength and patch size (5 % budget)", "",
              "| Defect | Strength | Patch | Deployed hit | Relative hit | Relative outside | Map pointing (chance) |",
              "|---|---|---|---|---|---|---|"]
    for defect, e in result["defects"].items():
        for condition, c in e["relative"]["0.05"]["validation_by_condition"].items():
            strength, size = condition.split(" | ")
            lines.append(f"| {defect} | {strength} | {size} | {p(c['existing']['hit_rate'])} | "
                         f"{p(c['relative']['hit_rate'])} | {p(c['relative']['outside_flag_rate'])} | "
                         f"{p(c['existing']['map_pointing'])} ({p(c['chance_pointing'])}) |")
    gains = ", ".join(f"{d} {100 * g:+.0f} points" for d, g in result["hit_rate_gain_at_primary_budget"].items())
    lines += ["", "## Decision", "",
              f"Hit-rate change against the deployed flags at the 5 % budget: {gains}. The adoption rule (at least "
              f"{100 * result['adoption_margin']:.0f} points better for every defect, clean false flags at most 5 %) "
              f"is **{'met' if result['adoption_rule_met'] else 'not met'}**.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/localization_relative")
    args = parser.parse_args(argv)
    result = build(args.dataset_root, args.workers)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[relative] wrote {args.output.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

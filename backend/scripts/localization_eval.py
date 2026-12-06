"""Do the regional maps and "unusual region" flags point at the damaged part of an image? (bonus: localisation)

Ground truth is known by construction; the model, features and flag thresholds are unchanged:

1. **Local patches.** Each clean validation image (90 sources) gets one degradation inside a tile-aligned patch
   (1 tile = 1/16 of the image, or a 2 x 2 block = 1/4), at the midpoint of the generator's *moderate* and *severe*
   bands. The degradation is applied to the whole image with the dataset pipeline's own function and pasted into
   the patch, so the rest of the image is untouched. Patch positions come from a fixed seed.
2. **Corruption.** The 89 corruption-only validation variants (band loss, block shuffle, channel dropout, JPEG
   truncation). Their damage map is the pixel difference to the same source's clean variant; a tile counts as
   damaged when at least ``DAMAGED_TILE_SHARE`` of its pixels differ by more than ``DAMAGE_LEVEL``.

Every image goes through the deployed ``Analyzer`` (decode, features, model, regional maps, flags), exactly as an
upload. Measures, per condition:

* **hit rate**: images with a flag of the related rules in a patch tile (and, for comparison, in any tile);
* **tile recall**: patch tiles flagged by a related rule;
* **flags outside the patch**: images with a related-rule flag in an untouched tile, against the same images
  without a patch;
* **map pointing**: the related map's most extreme tile (for example the least sharp tile for blur) lies in the
  patch. This needs no threshold. Chance is the patch share of tiles (1/16 or 4/16).

The locked test split is not used. Run from the repository root (needs the local dataset):

    .venv/Scripts/python backend/scripts/localization_eval.py

Writes ``ml/reports/localization.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend" / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

from ml.data_engineering import degradations as deg  # noqa: E402
from ml.features.context import tile_bounds  # noqa: E402
from ml.features.preprocessing import PreprocessingConfig  # noqa: E402
from ml.features.schema import schema_fingerprint  # noqa: E402
from ml.regional.maps import GRID  # noqa: E402
from ml.training.data import load_splits  # noqa: E402

U8 = NDArray[np.uint8]
SEED = 20261206
DAMAGE_LEVEL = 20  # per-channel absolute difference that counts as damaged (as the generator's damage measure)
DAMAGED_TILE_SHARE = 0.25
# defect -> (related rules, map and direction for pointing, {strength: transform})
DEFECTS: dict[str, tuple[tuple[str, ...], str, str, dict[str, Callable[[U8, int], U8]]]] = {
    "blur": (("low_detail",), "sharpness", "low",
             {"moderate": lambda i, _s: deg.gaussian_blur(i, 2.5), "severe": lambda i, _s: deg.gaussian_blur(i, 5.0)}),
    "underexposure": (("dark_region", "crushed_shadows"), "brightness", "low",
                      {"moderate": lambda i, _s: deg.underexpose(i, 1.8),
                       "severe": lambda i, _s: deg.underexpose(i, 3.0)}),
    "overexposure": (("bright_region", "clipped_highlights"), "brightness", "high",
                     {"moderate": lambda i, _s: deg.overexpose(i, 1.6),
                      "severe": lambda i, _s: deg.overexpose(i, 2.7)}),
    "noise": (("noisy_region",), "noise", "high",
              {"moderate": lambda i, s: deg.gaussian_noise(i, 12.0, s),
               "severe": lambda i, s: deg.gaussian_noise(i, 25.0, s)}),
}
SIZES = {"1 tile": 1, "2x2 tiles": 2}

_ANALYZER: Any = None


def _init() -> None:
    global _ANALYZER
    cv2.setNumThreads(1)
    from pixeliq.ml.regional import load_regional_reference
    from pixeliq.ml.registry import load_release
    from pixeliq.ml.reliability import load_reference
    from pixeliq.services.analysis import Analyzer

    release = load_release(ROOT / "ml/artifacts/release")
    _ANALYZER = Analyzer(
        release=release, reference=load_reference(ROOT / "ml/artifacts/reference/feature_reference.json", release),
        preprocessing=PreprocessingConfig(),
        regional=load_regional_reference(ROOT / "ml/artifacts/reference/regional_reference.json",
                                         release.feature_fingerprint))


def _png(image: U8) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def patch_tiles(block: int, rng: np.random.Generator) -> list[int]:
    """Row-major tile indices of a block x block patch at a random position on the GRID x GRID grid."""
    row, col = (int(v) for v in rng.integers(0, GRID - block + 1, size=2))
    return [r * GRID + c for r in range(row, row + block) for c in range(col, col + block)]


def paste(clean: U8, degraded: U8, tiles: Sequence[int]) -> U8:
    out = clean.copy()
    bounds = tile_bounds(clean.shape[0], clean.shape[1], GRID)
    for t in tiles:
        rows, cols = bounds[t]
        out[rows, cols] = degraded[rows, cols]
    return out


def damaged_tiles(clean: U8, corrupted: U8) -> list[int]:
    """Tiles where at least DAMAGED_TILE_SHARE of the pixels differ by more than DAMAGE_LEVEL in any channel."""
    damage = np.abs(clean.astype(np.int16) - corrupted.astype(np.int16)).max(axis=2) > DAMAGE_LEVEL
    bounds = tile_bounds(clean.shape[0], clean.shape[1], GRID)
    return [t for t, (rows, cols) in enumerate(bounds) if float(damage[rows, cols].mean()) >= DAMAGED_TILE_SHARE]


def _regions(data: bytes, name: str) -> dict[str, Any]:
    result = _ANALYZER.analyze(data, name)
    regions = result.regions
    assert regions is not None, f"no regional maps for {name}"
    return {"flags": [(f.rule, f.tile) for f in regions.flags],
            "maps": {m.name: list(m.values) for m in regions.maps}}


def _run(task: dict[str, Any]) -> dict[str, Any]:
    clean = np.asarray(Image.open(task["clean"]).convert("RGB"), dtype=np.uint8)
    if task["kind"] == "baseline":
        return {**task, **_regions(_png(clean), Path(task["clean"]).name)}
    if task["kind"] == "corruption":
        corrupted = np.asarray(Image.open(task["corrupted"]).convert("RGB"), dtype=np.uint8)
        if corrupted.shape != clean.shape:
            return {**task, "skipped": "shape differs from the clean variant"}
        return {**task, "tiles": damaged_tiles(clean, corrupted),
                **_regions(_png(corrupted), Path(task["corrupted"]).name)}
    transform = DEFECTS[task["defect"]][3][task["strength"]]
    patched = paste(clean, transform(clean, task["seed"]), task["tiles"])
    return {**task, **_regions(_png(patched), Path(task["clean"]).name)}


def _share(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _extreme_tile(values: Sequence[float], direction: str) -> int:
    return int(np.argmin(values) if direction == "low" else np.argmax(values))


def summarise(rows: Sequence[dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for defect, (rules, map_name, direction, strengths) in DEFECTS.items():
        for strength in strengths:
            for size, block in SIZES.items():
                group = [r for r in rows if r["kind"] == "patch" and r["defect"] == defect
                         and r["strength"] == strength and r["size"] == size]
                related = [[t for rule, t in r["flags"] if rule in rules] for r in group]
                pairs = list(zip(group, related, strict=True))
                inside = [[t for t in flagged if t in r["tiles"]] for r, flagged in pairs]
                outside = [[t for t in flagged if t not in r["tiles"]] for r, flagged in pairs]
                base_outside = [[t for rule, t in baseline[r["clean"]]["flags"]
                                 if rule in rules and t not in r["tiles"]] for r in group]
                out[f"{defect} | {strength} | {size}"] = {
                    "defect": defect, "strength": strength, "size": size, "n": len(group),
                    "rules": list(rules), "chance_pointing": round(block * block / GRID**2, 4),
                    "hit_rate": _share([bool(x) for x in inside]),
                    "any_related_flag_rate": _share([bool(x) for x in related]),
                    "tile_recall": round(sum(len(x) for x in inside) / sum(len(r["tiles"]) for r in group), 4),
                    "outside_flag_rate": _share([bool(x) for x in outside]),
                    "outside_flag_rate_without_patch": _share([bool(x) for x in base_outside]),
                    "map_pointing": _share([_extreme_tile(r["maps"][map_name], direction) in r["tiles"]
                                            for r in group]),
                }
    corruption = [r for r in rows if r["kind"] == "corruption" and "skipped" not in r and r["tiles"]]
    by_op: dict[str, Any] = {}
    for op in sorted({r["op"] for r in corruption}):
        group = [r for r in corruption if r["op"] == op]
        by_op[op] = {
            "n": len(group), "mean_damaged_tiles": round(float(np.mean([len(r["tiles"]) for r in group])), 2),
            "hit_rate": _share([any(t in r["tiles"] for _, t in r["flags"]) for r in group]),
            "outside_flag_rate": _share([any(t not in r["tiles"] for _, t in r["flags"]) for r in group]),
        }
    skipped = [r for r in rows if r["kind"] == "corruption" and ("skipped" in r or not r.get("tiles"))]
    return {"patches": out, "corruption": by_op, "corruption_without_damaged_tile": len(skipped)}


def build(dataset_root: Path, workers: int) -> dict[str, Any]:
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    samples = data["validation"].samples
    clean = {s["source_id"]: s for s in samples if s["variant_kind"] == "clean"}
    rng = np.random.default_rng(SEED)
    tasks: list[dict[str, Any]] = [{"kind": "baseline", "clean": str(dataset_root / s["relative_path"])}
                                   for s in clean.values()]
    for defect, (_, _, _, strengths) in DEFECTS.items():
        for strength in strengths:
            for size, block in SIZES.items():
                for s in clean.values():
                    tasks.append({"kind": "patch", "defect": defect, "strength": strength, "size": size,
                                  "clean": str(dataset_root / s["relative_path"]),
                                  "tiles": patch_tiles(block, rng), "seed": int(rng.integers(0, 2**31))})
    for s in samples:
        if s["variant_kind"] == "corruption":
            tasks.append({"kind": "corruption", "op": s["operations"][0]["op"],
                          "clean": str(dataset_root / clean[s["source_id"]]["relative_path"]),
                          "corrupted": str(dataset_root / s["relative_path"])})
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        rows = list(pool.map(_run, tasks, chunksize=4))
    baseline = {r["clean"]: r for r in rows if r["kind"] == "baseline"}
    return {"builder": "python backend/scripts/localization_eval.py", "split": "validation",
            "test_split_used": False, "sources": len(clean), "grid": GRID, "seed": SEED,
            "damage_level": DAMAGE_LEVEL, "damaged_tile_share": DAMAGED_TILE_SHARE,
            "clean_images_with_any_flag": _share([bool(r["flags"]) for r in baseline.values()]),
            **summarise(rows, baseline)}


def report(result: dict[str, Any]) -> str:
    def f(v: Any) -> str:
        return "—" if v is None else f"{100 * v:.0f} %"

    lines = [
        "# Localisation of the regional maps and flags",
        "",
        f"Generated by `{result['builder']}`. {result['sources']} clean validation images and the corruption-only "
        "validation variants, analysed by the deployed `Analyzer`. The locked test split was not used. The model, "
        "features and flag thresholds are unchanged.",
        "",
        "- *Hit rate*: images with a related-rule flag in a patch tile. *Tile recall*: patch tiles flagged. "
        "*Outside*: images with a related-rule flag in an untouched tile, with the patch and on the same image "
        "without it. *Map pointing*: the related map's most extreme tile lies in the patch (no threshold; chance is "
        "the patch's share of tiles).",
        f"- {f(result['clean_images_with_any_flag'])} of the clean images have at least one flag of any rule "
        "before any patch is added.",
        "",
        "## Local patches",
        "",
        "| Defect (rules) | Strength | Patch | Hit rate | Tile recall | Outside: with / without patch | "
        "Map pointing (chance) |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in result["patches"].values():
        lines.append(f"| {p['defect']} ({', '.join(p['rules'])}) | {p['strength']} | {p['size']} | "
                     f"{f(p['hit_rate'])} | {f(p['tile_recall'])} | {f(p['outside_flag_rate'])} / "
                     f"{f(p['outside_flag_rate_without_patch'])} | {f(p['map_pointing'])} "
                     f"({f(p['chance_pointing'])}) |")
    lines += ["", "## Corruption (validation variants, any rule)", "",
              f"A tile is damaged when at least {100 * result['damaged_tile_share']:.0f} % of its pixels differ from "
              f"the clean variant by more than {result['damage_level']} in a channel. None of the six rules is "
              "designed for corruption; this shows whether any of them happens to point at the damage.", "",
              "| Operation | Images | Damaged tiles (mean of 16) | Flag in a damaged tile | "
              "Flag in an undamaged tile |",
              "|---|---|---|---|---|"]
    for op, c in result["corruption"].items():
        lines.append(f"| {op} | {c['n']} | {c['mean_damaged_tiles']:.1f} | {f(c['hit_rate'])} | "
                     f"{f(c['outside_flag_rate'])} |")
    lines += ["", f"{result['corruption_without_damaged_tile']} corruption variants had no tile above the damage "
              "share and are not counted.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/localization")
    args = parser.parse_args(argv)
    result = build(args.dataset_root, args.workers)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[localization] wrote {args.output.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

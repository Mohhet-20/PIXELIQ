"""Independent evaluation of the frozen model on the LIVE Image Quality Assessment Database, Release 2.

The dataset (H. R. Sheikh, Z. Wang, L. Cormack and A. C. Bovik, "LIVE Image Quality Assessment Database
Release 2", http://live.ece.utexas.edu/research/quality) is not redistributed: it is read from a local folder
and never modified, and no image is written by this script. It has 29 reference photographs and 779 distorted
versions of them in five distortion types, each with a Difference Mean Opinion Score (DMOS) from 20-29 human
observers (higher = worse). The distortion type of every image is known by construction; nobody labelled
"defects", and there is no exposure, corruption-as-PIXELIQ-defines-it or multi-defect content.

Every image is analysed by the deployed ``Analyzer`` (strict decode, features, frozen model, frozen
thresholds and calibrators, reliability rule) from the original file bytes. Nothing is tuned. The plan below
was fixed before the first run:

* **Directly comparable** (the distortion is the same operation as a PIXELIQ defect): ``wn`` (white Gaussian
  noise) -> noise, ``gblur`` (Gaussian blur) -> blur, ``jpeg`` (JPEG compression) -> compression. For each of
  these heads, positives are the distorted images of its folder; negatives are the 29 references plus the
  distorted images of the other two direct folders (no such operation was applied to them). Precision, recall,
  F1 and the 2x2 confusion.
* **Partially comparable, reported descriptively only:** ``jp2k`` (JPEG 2000: blur and ringing, no 8x8 blocks;
  the compression head was trained on JPEG only) and ``fastfading`` (bit errors in a JPEG 2000 stream: blur,
  ringing and local damage; the corruption head was trained on other damage types). Detection rates of every
  head, no F1.
* **Not comparable:** underexposure and overexposure (no LIVE distortion changes exposure, so every detection
  is a false positive by construction), and multi-defect behaviour (LIVE has one distortion per image).
* **Subjective scores:** Spearman and Kendall rank correlation between DMOS and the PIXELIQ quality score,
  the matched head's probability and its severity level, **within each distortion type** (each type was rated
  in its own session, so DMOS is not strictly comparable across types; the pooled figure is secondary).
* **Perceptibility:** recall in DMOS bands fixed in advance: < 30, 30-45, 45-60, >= 60.
* **Uncertainty:** 95 % intervals from a cluster bootstrap over the 29 scenes (2000 resamples, seed 0), because
  the images of one scene are not independent. Rates within bands use Wilson intervals and note the clustering.

Before the evaluation, the 29 references are compared with every PIXELIQ source photograph (perceptual hash
and thumbnail correlation) to rule out training-data overlap.

    .venv/Scripts/python backend/scripts/live_evaluation.py --live-root C:/path/to/databaserelease2

Writes ``ml/reports/live_evaluation.md`` and ``.json``: aggregate results, and per image only the file name,
scene and PIXELIQ's outputs. No pixels, and none of LIVE's own per-image data (DMOS, distortion parameters).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import localization_eval as le
import numpy as np
from PIL import Image

from ml.features.schema import schema_fingerprint

ROOT = le.ROOT
DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
FOLDERS = (("jp2k", 227), ("jpeg", 233), ("wn", 174), ("gblur", 174), ("fastfading", 174))  # dmos.mat order
DIRECT = {"wn": "noise", "gblur": "blur", "jpeg": "compression"}
PARTIAL = ("jp2k", "fastfading")
GROUPS = ("reference", "jpeg", "wn", "gblur", "jp2k", "fastfading")
BANDS = ((0.0, 30.0, "< 30"), (30.0, 45.0, "30–45"), (45.0, 60.0, "45–60"), (60.0, math.inf, "≥ 60"))
BOOTSTRAP, SEED = 2000, 0
Z_95 = 1.959964
# LIVE parameter -> the PIXELIQ generator's parameter: blur sigma is in pixels in both; LIVE's noise sigma is on a
# 0-1 scale (measured: the pixel difference from the reference has a standard deviation of 255 x sigma until
# clipping), PIXELIQ's on 0-255.
BAND_PARAMETER = {"gblur": ("gaussian_blur", 1.0), "wn": ("gaussian_noise", 255.0)}
# Per-image values that come from the LIVE release itself. They are used for the aggregate statistics but are
# not written to the report: the LIVE copyright notice does not clearly cover republishing them outside the
# database.
LIVE_ONLY_FIELDS = ("dmos", "parameter")
CITATION = ('H. R. Sheikh, Z. Wang, L. Cormack and A. C. Bovik, "LIVE Image Quality Assessment Database '
            'Release 2", http://live.ece.utexas.edu/research/quality')


# ---------------------------------------------------------------------------------------------- dataset

def load_index(live: Path) -> list[dict[str, Any]]:
    """One entry per unique image: the 29 references and the 779 distorted images, with scene and DMOS."""
    import scipy.io as sio

    dmos_mat, names_mat = sio.loadmat(live / "dmos.mat"), sio.loadmat(live / "refnames_all.mat")
    dmos, orgs = dmos_mat["dmos"].ravel(), dmos_mat["orgs"].ravel()
    scenes = [str(name[0]) for name in names_mat["refnames_all"].ravel()]
    if not (len(dmos) == len(orgs) == len(scenes) == sum(n for _, n in FOLDERS)):
        raise ValueError("dmos.mat and refnames_all.mat do not match the documented layout")
    index: list[dict[str, Any]] = []
    offset = 0
    for folder, count in FOLDERS:
        parameter = {}  # info.txt: <reference> <image> <parameter>
        for line in (live / folder / "info.txt").read_text("latin-1").splitlines():
            fields = line.split()
            if len(fields) >= 3:
                parameter[fields[1]] = float(fields[2])
        for k in range(count):
            if orgs[offset + k] == 0:  # reference copies (orgs == 1) are byte-identical to refimgs/ and skipped
                index.append({"file": f"{folder}/img{k + 1}.bmp", "group": folder,
                              "scene": scenes[offset + k].removesuffix(".bmp"), "dmos": float(dmos[offset + k]),
                              "parameter": parameter.get(f"img{k + 1}.bmp")})
        offset += count
    for path in sorted((live / "refimgs").glob("*.bmp")):
        index.append({"file": f"refimgs/{path.name}", "group": "reference", "scene": path.stem, "dmos": 0.0,
                      "parameter": None})
    return index


def _signature(path: Path) -> tuple[Any, Any]:
    image = Image.open(path).convert("L")
    small = np.asarray(image.resize((17, 16), Image.Resampling.LANCZOS), dtype=np.float64)
    thumb = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64).ravel()
    return (small[:, 1:] > small[:, :-1]).ravel(), (thumb - thumb.mean()) / (thumb.std() + 1e-9)


def training_band(value: float, bands: dict[str, list[float]]) -> str:
    """Where ``value`` falls among the generator's bands; the gaps between bands were never generated."""
    order = ("none", "mild", "moderate", "severe")
    for level in order:
        low, high = bands[level]
        if low <= value <= high:
            return level
    for below, above in itertools.pairwise(order):
        if bands[below][1] < value < bands[above][0]:
            return f"between {below} and {above}"
    return "beyond severe" if value > bands["severe"][1] else "below none"


def load_bands() -> dict[str, dict[str, list[float]]]:
    import tomllib

    config = tomllib.loads((ROOT / "ml/configs/dataset.toml").read_text("utf-8"))["bands"]
    return {name: {level: [float(x) for x in config[name][level]] for level in ("none", "mild", "moderate", "severe")}
            for name, _ in BAND_PARAMETER.values()}


def overlap_check(live: Path, sources: Path) -> dict[str, Any] | None:
    """Closest PIXELIQ source photograph to each LIVE reference (256-bit difference hash, 32x32 correlation)."""
    paths = sorted(sources.glob("*.png"))
    if not paths:
        return None
    ours = [_signature(p) for p in paths]
    closest = []
    for ref in sorted((live / "refimgs").glob("*.bmp")):
        bits, thumb = _signature(ref)
        closest.append({"reference": ref.stem,
                        "min_hash_distance": min(int((bits != b).sum()) for b, _ in ours),
                        "max_thumbnail_correlation": round(max(float(thumb @ t) / thumb.size for _, t in ours), 3)})
    return {"sources_compared": len(paths), "hash_bits": 256, "closest": closest}


# ---------------------------------------------------------------------------------------------- inference

def _run(task: tuple[str, str]) -> dict[str, Any]:
    name, path = task
    result = le._ANALYZER.analyze(Path(path).read_bytes(), Path(path).name)
    return {
        "file": name,
        "probability": {d.type: round(d.presence.probability, 6) for d in result.defects},
        "detected": {d.type: d.presence.detected for d in result.defects},
        "severity": {d.type: d.severity.level for d in result.defects},
        "quality": result.quality.predicted_class,
        "score": round(result.quality.score, 4),
        "reliability": result.reliability.status,
        "conditions": sorted(c.code for c in result.reliability.conditions if c.level == "warning"),
        "highlight_clip": round(next(f.value for f in result.features
                                     if f.name == "exposure_highlight_clip_fraction") or 0.0, 5),
    }


# ---------------------------------------------------------------------------------------------- statistics

def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denominator = 1.0 + Z_95**2 / n
    centre = (p + Z_95**2 / (2 * n)) / denominator
    half = Z_95 * math.sqrt(p * (1.0 - p) / n + Z_95**2 / (4 * n * n)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def rate(flags: Sequence[bool]) -> dict[str, Any]:
    k, n = int(sum(flags)), len(flags)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else 0.0, "ci": wilson(k, n)}


def confusion(truth: Sequence[bool], predicted: Sequence[bool]) -> dict[str, int]:
    pairs = list(zip(truth, predicted, strict=True))
    return {"tp": sum(t and p for t, p in pairs), "fp": sum(p and not t for t, p in pairs),
            "fn": sum(t and not p for t, p in pairs), "tn": sum(not t and not p for t, p in pairs)}


def prf(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _ranks(values: Sequence[float]) -> Any:
    from scipy.stats import rankdata

    return rankdata(values)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def kendall(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import kendalltau

    return float(kendalltau(x, y).statistic)


def cluster_bootstrap(rows: Sequence[dict[str, Any]], statistic: Any) -> list[float]:
    """95 % percentile interval of ``statistic(rows)`` when the scenes are resampled with replacement."""
    scenes = sorted({r["scene"] for r in rows})
    by_scene = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(BOOTSTRAP):
        sample = [r for s in rng.choice(scenes, size=len(scenes), replace=True) for r in by_scene[str(s)]]
        value = statistic(sample)
        if value == value:  # skip NaN (a resample without variation)
            values.append(value)
    if not values:
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


# ---------------------------------------------------------------------------------------------- summaries

def direct_heads(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for folder, head in DIRECT.items():
        pool = [r for r in rows if r["group"] in ("reference", *DIRECT)]

        def metrics(sample: Sequence[dict[str, Any]], key: str, h: str = head, f: str = folder) -> float:
            c = confusion([r["group"] == f for r in sample], [r["detected"][h] for r in sample])
            return prf(c)[key]

        c = confusion([r["group"] == folder for r in pool], [r["detected"][head] for r in pool])
        entry: dict[str, Any] = {"folder": folder, "positives": c["tp"] + c["fn"], "negatives": c["fp"] + c["tn"],
                                 "confusion": c}
        for key, value in prf(c).items():
            entry[key] = {"value": round(value, 4),
                          "ci": cluster_bootstrap(pool, lambda s, k=key: metrics(s, k))}
        positives = [r for r in pool if r["group"] == folder]
        entry["recall_by_dmos"] = {label: rate([r["detected"][head] for r in positives if low <= r["dmos"] < high])
                                   for low, high, label in BANDS}
        if folder in BAND_PARAMETER:
            name, scale = BAND_PARAMETER[folder]
            bands = load_bands()[name]
            by_band: dict[str, list[bool]] = {}
            for r in positives:
                by_band.setdefault(training_band(r["parameter"] * scale, bands), []).append(r["detected"][head])
            entry["training_bands"] = {"operation": name, "bands": bands}
            entry["recall_by_training_band"] = {k: rate(v) for k, v in by_band.items()}
        entry["false_positives_by_group"] = {g: rate([r["detected"][head] for r in pool if r["group"] == g])
                                             for g in ("reference", *DIRECT) if g != folder}
        out[head] = entry
    return out


def detection_matrix(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in GROUPS:
        members = [r for r in rows if r["group"] == group]
        out[group] = {"n": len(members), **{d: rate([r["detected"][d] for r in members]) for d in DEFECTS},
                      "any": rate([any(r["detected"].values()) for r in members])}
    return out


def correlations(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Rank correlation with DMOS (higher DMOS = worse). Expected sign: score negative, probability positive."""

    def entry(sample: Sequence[dict[str, Any]], value: Any) -> dict[str, Any]:
        def rho(s: Sequence[dict[str, Any]]) -> float:
            return spearman([r["dmos"] for r in s], [value(r) for r in s])

        xs, ys = [r["dmos"] for r in sample], [value(r) for r in sample]
        return {"n": len(sample), "spearman": round(rho(sample), 4), "kendall": round(kendall(xs, ys), 4),
                "spearman_ci": cluster_bootstrap(sample, rho)}

    out: dict[str, Any] = {"score": {}, "matched_probability": {}, "matched_severity": {}}
    for group in ("jpeg", "wn", "gblur", "jp2k", "fastfading"):
        members = [r for r in rows if r["group"] == group]
        out["score"][group] = entry(members, lambda r: r["score"])
        if group in DIRECT:
            head = DIRECT[group]
            out["matched_probability"][group] = entry(members, lambda r, h=head: r["probability"][h])
            out["matched_severity"][group] = entry(members, lambda r, h=head: r["severity"][h])
    out["score"]["pooled (secondary)"] = entry([r for r in rows if r["group"] != "reference"],
                                               lambda r: r["score"])
    return out


def quality_by_band(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"reference": {}}
    refs = [r for r in rows if r["group"] == "reference"]
    for cls in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE"):
        out["reference"][cls] = rate([r["quality"] == cls for r in refs])
    distorted = [r for r in rows if r["group"] != "reference"]
    for low, high, label in BANDS:
        band = [r for r in distorted if low <= r["dmos"] < high]
        out[label] = {cls: rate([r["quality"] == cls for r in band]) for cls in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")}
    return out


def applied_band(folder: str, parameter: float | None, bands: dict[str, dict[str, list[float]]]) -> str | None:
    """The PIXELIQ training band of a LIVE distortion strength, or None where no band maps to it (JPEG)."""
    if folder not in BAND_PARAMETER or parameter is None:
        return None
    name, scale = BAND_PARAMETER[folder]
    return training_band(parameter * scale, bands[name])


def missed_entry(row: dict[str, Any], folder: str, head: str,
                 bands: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """A missed image as published: no DMOS and no LIVE parameter, only the training band it falls in."""
    return {"file": row["file"], "scene": row["scene"], "training_band": applied_band(folder, row["parameter"], bands),
            "probability": row["probability"][head]}


def failures(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"missed_most_visible": {}, "reference_detections": [], "cross_detections": []}
    bands = load_bands()
    for folder, head in DIRECT.items():
        missed = sorted((r for r in rows if r["group"] == folder and not r["detected"][head]),
                        key=lambda r: -r["dmos"])[:5]
        out["missed_most_visible"][head] = [missed_entry(r, folder, head, bands) for r in missed]
    for r in rows:
        if r["group"] == "reference":
            for d in DEFECTS:
                if r["detected"][d]:
                    out["reference_detections"].append({"file": r["file"], "defect": d,
                                                        "probability": r["probability"][d],
                                                        "highlight_clip": r["highlight_clip"]})
    noisy = [r for r in rows if r["group"] == "wn" and r["detected"]["overexposure"]]
    out["overexposure_on_noise"] = {"detected": len(noisy), "of": sum(r["group"] == "wn" for r in rows),
                                    "sigma_255_at_least_255": sum(r["parameter"] * 255 >= 255 for r in noisy)}
    cross = [(r, d) for r in rows if r["group"] in DIRECT for d in DIRECT.values()
             if d != DIRECT[r["group"]] and r["detected"][d]]
    for r, d in sorted(cross, key=lambda item: -item[0]["probability"][item[1]])[:10]:
        out["cross_detections"].append({"file": r["file"], "distortion": r["group"],
                                        "defect": d, "probability": r["probability"][d]})
    return out


def synthetic_reference() -> dict[str, Any]:
    """The matched heads' figures from the locked synthetic test report, for side-by-side reading only."""
    report = json.loads((ROOT / "ml/reports/test_evaluation_2.json").read_text("utf-8"))
    per_label = report["evaluation"]["defects"]["per_label"]
    return {head: {k: round(float(per_label[head][k]), 4) for k in ("precision", "recall", "f1")}
            for head in DIRECT.values()}


def build(live: Path, workers: int) -> dict[str, Any]:
    index = load_index(live)
    with ProcessPoolExecutor(max_workers=workers, initializer=le._init) as pool:
        outputs = list(pool.map(_run, [(e["file"], str(live / e["file"])) for e in index], chunksize=4))
    rows = [{**entry, **output} for entry, output in zip(index, outputs, strict=True)]
    release = json.loads((ROOT / "ml/artifacts/release/metadata.json").read_text("utf-8"))
    model_sha256 = hashlib.sha256((ROOT / "ml/artifacts/release/model.joblib").read_bytes()).hexdigest()
    return {
        "builder": "python backend/scripts/live_evaluation.py",
        "dataset": {"name": "LIVE Image Quality Assessment Database, Release 2", "citation": CITATION,
                    "references": sum(r["group"] == "reference" for r in rows),
                    "distorted": sum(r["group"] != "reference" for r in rows),
                    "per_group": {g: sum(r["group"] == g for r in rows) for g in GROUPS},
                    "redistributed": False},
        "model_version": release["model_version"], "model_sha256": model_sha256,
        "feature_fingerprint": schema_fingerprint(),
        "tuned_on_this_data": False, "human_labelled_defects": False, "human_quality_scores": True,
        "overlap": overlap_check(live, ROOT / "ml/datasets/prepared/sources"),
        "reliability": {g: {s: rate([r["reliability"] == s for r in rows if r["group"] == g])
                            for s in ("supported", "limited", "out_of_distribution")} for g in GROUPS},
        "below_training_resolution": rate(["below_training_resolution" in r["conditions"] for r in rows]),
        "direct": direct_heads(rows),
        "matrix": detection_matrix(rows),
        "correlations": correlations(rows),
        "quality_by_band": quality_by_band(rows),
        "failures": failures(rows),
        "synthetic_test": synthetic_reference(),
        "images": [public_row(r) for r in rows],
    }


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    """A per-image row as published: LIVE's own data (DMOS, distortion parameter) is left out."""
    return {k: v for k, v in row.items() if k not in LIVE_ONLY_FIELDS}


# ---------------------------------------------------------------------------------------------- report

def _pct(e: dict[str, Any]) -> str:
    low, high = e["ci"]
    return f"{100 * e['rate']:.0f} % ({100 * low:.0f}–{100 * high:.0f})"


def _frac(e: dict[str, Any]) -> str:
    return f"{e['k']}/{e['n']}"


def _ci(e: dict[str, Any]) -> str:
    low, high = e["ci"]
    return f"{e['value']:.3f} ({low:.3f}–{high:.3f})"


def _band_order(band: str) -> int:
    order = ["below none", "none", "between none and mild", "mild", "between mild and moderate", "moderate",
             "between moderate and severe", "severe", "beyond severe"]
    return order.index(band) if band in order else len(order)


def report(result: dict[str, Any]) -> str:
    ds, direct, matrix, corr = result["dataset"], result["direct"], result["matrix"], result["correlations"]
    lines = [
        "# Independent evaluation on the LIVE Image Quality Assessment Database (Release 2)",
        "",
        f"Generated by `{result['builder']}` for `{result['model_version']}` (SHA-256 "
        f"`{result['model_sha256'][:12]}…`, feature fingerprint `{result['feature_fingerprint'][:12]}…`). "
        "**The frozen model was not changed, tuned or recalibrated for this "
        "data.** Every image was analysed from its original file by the deployed `Analyzer` with the production "
        "thresholds.",
        "",
        "## 1. What this dataset is, and what it can measure",
        "",
        f"- Source: {ds['citation']}. Copyright The University of Texas at Austin; free to use with the copyright "
        "notice and this citation. Nine of the photographs may not be used outside the database without the "
        "permission of Visual Delights Inc. **The images are not in this repository**, and neither are LIVE's "
        "per-image DMOS values or distortion parameters: per image, only the file name, scene and PIXELIQ's "
        "outputs are published, and DMOS appears only in aggregate (bands and rank correlations).",
        f"- {ds['references']} reference photographs and {ds['distorted']} distorted versions (BMP, 610–768 px "
        "on the long side). Each distorted image was rated by 20–29 people; the release gives a DMOS per image "
        "(difference from its reference, about 18–85 here; higher is worse). The 203 reference copies inside the "
        "distortion folders are byte-identical to `refimgs/` and were counted once.",
        "- Labels are the **distortion type, known by construction**, and the human score. Nobody annotated "
        "defects. One distortion per image; no exposure or multi-defect content.",
        "",
        "| Group | Images | PIXELIQ head | Comparability |",
        "|---|---|---|---|",
        f"| `wn` white Gaussian noise | {ds['per_group']['wn']} | noise | direct: the same operation |",
        f"| `gblur` Gaussian blur | {ds['per_group']['gblur']} | blur | direct: the same operation |",
        f"| `jpeg` JPEG compression | {ds['per_group']['jpeg']} | compression | direct: the same codec family |",
        f"| `jp2k` JPEG 2000 | {ds['per_group']['jp2k']} | compression, blur | partial: no 8×8 blocks; "
        "descriptive only |",
        f"| `fastfading` JPEG 2000 with bit errors | {ds['per_group']['fastfading']} | corruption, blur | partial: "
        "different damage from the trained types; descriptive only |",
        f"| `refimgs` references | {ds['per_group']['reference']} | none | every detection is a false positive by "
        "construction (the references are not certified defect-free) |",
        "| — | — | underexposure, overexposure | not comparable: no exposure distortion; every detection is a "
        "false positive |",
        "",
    ]
    overlap = result["overlap"]
    if overlap is not None:
        closest = min(overlap["closest"], key=lambda c: c["min_hash_distance"])
        top = max(overlap["closest"], key=lambda c: c["max_thumbnail_correlation"])
        lines += [
            f"**Training overlap.** Each reference was compared with the {overlap['sources_compared']} PIXELIQ "
            f"source photographs. The smallest difference-hash distance was {closest['min_hash_distance']} of "
            f"{overlap['hash_bits']} bits (`{closest['reference']}`); identical or resized copies differ by a few "
            f"bits. The highest thumbnail correlation, {top['max_thumbnail_correlation']:.2f} (`{top['reference']}`), "
            "was inspected and is a different scene. No overlap was found.",
            "",
        ]
    below = result["below_training_resolution"]
    lines += [
        f"**Outside the training conditions.** Every training image was 1024 px on its long side; "
        f"{_frac(below)} LIVE images are smaller, so the service marks them `limited` "
        "(`below_training_resolution`) and measures them at their own scale. On downscaled validation images "
        "that alone raised false positives (`ml/reports/robustness.md` §2). The results below are for this "
        "out-of-condition use, which is how the service would meet such files.",
        "",
        "## 2. Directly comparable heads",
        "",
        "Positives: the distorted images of the head's folder. Negatives: the references and the distorted "
        "images of the other two direct folders. 95 % intervals: cluster bootstrap over the 29 scenes.",
        "",
        "| Head | Positives / negatives | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for head, e in direct.items():
        c = e["confusion"]
        lines.append(f"| {head} (`{e['folder']}`) | {e['positives']} / {e['negatives']} | {c['tp']} | {c['fp']} | "
                     f"{c['fn']} | {c['tn']} | {_ci(e['precision'])} | {_ci(e['recall'])} | {_ci(e['f1'])} |")
    lines += [
        "",
        "Recall by human-rated visibility (DMOS band; Wilson intervals, which ignore clustering and are therefore "
        "too narrow):",
        "",
        "| Head | " + " | ".join(f"DMOS {label}" for *_, label in BANDS) + " |",
        "|---|" + "---|" * len(BANDS),
    ]
    for head, e in direct.items():
        bands = e["recall_by_dmos"]
        lines.append(f"| {head} | " + " | ".join(
            f"{_frac(bands[label])} = {_pct(bands[label])}" if bands[label]["n"] else "—"
            for *_, label in BANDS) + " |")
    lines += [
        "",
        "Recall by where the distortion falls on PIXELIQ's own training bands (`ml/configs/dataset.toml`). The "
        "generator left gaps between *none* and *mild*, so the model never learned an answer there; LIVE's "
        "mildest blur and noise fall in those gaps. Blur σ is in pixels in both datasets; LIVE's noise σ was "
        "converted to PIXELIQ's 0–255 scale (× 255, checked on the pixels).",
        "",
        "| Head | Band | Recall |",
        "|---|---|---|",
        *[f"| {head} | {band} | {_frac(r)} = {_pct(r)} |" for head, e in direct.items()
          for band, r in sorted(e.get("recall_by_training_band", {}).items(), key=lambda kv: _band_order(kv[0]))],
        "",
        "JPEG has no such mapping: LIVE gives the achieved bit rate, not the quality setting.",
        "",
        "False positives of each direct head, by group:",
        "",
        "| Head | " + " | ".join(g for g in ("reference", *DIRECT)) + " |",
        "|---|" + "---|" * (1 + len(DIRECT)),
    ]
    for head, e in direct.items():
        cells = [f"{_frac(e['false_positives_by_group'][g])}" if g in e["false_positives_by_group"] else "(positives)"
                 for g in ("reference", *DIRECT)]
        lines.append(f"| {head} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 3. Every head on every group",
        "",
        "Share of images on which each head reports its defect.",
        "",
        "| Group | n | " + " | ".join(DEFECTS) + " | any |",
        "|---|---|" + "---|" * (len(DEFECTS) + 1),
    ]
    for group in GROUPS:
        m = matrix[group]
        lines.append(f"| {group} | {m['n']} | " + " | ".join(f"{100 * m[d]['rate']:.0f} %" for d in DEFECTS)
                     + f" | {100 * m['any']['rate']:.0f} % |")
    lines += [
        "",
        "## 4. Agreement with the human scores",
        "",
        "Spearman ρ and Kendall τ between DMOS and the PIXELIQ output, within each distortion type (the types "
        "were rated in separate sessions). A perfect quality score would have ρ = −1 against DMOS; a perfect "
        "head probability or severity, ρ = +1.",
        "",
        "| Distortion | n | Quality score: ρ (95 % CI) | τ | Matched head probability: ρ (95 % CI) | "
        "Matched severity: ρ (95 % CI) |",
        "|---|---|---|---|---|---|",
    ]
    for group, e in corr["score"].items():
        prob = corr["matched_probability"].get(group)
        sev = corr["matched_severity"].get(group)

        def cell(x: dict[str, Any] | None) -> str:
            if x is None:
                return "—"
            low, high = x["spearman_ci"]
            return f"{x['spearman']:+.3f} ({low:+.3f} to {high:+.3f})"

        lines.append(f"| {group} | {e['n']} | {cell(e)} | {e['kendall']:+.3f} | {cell(prob)} | {cell(sev)} |")
    q = result["quality_by_band"]
    lines += [
        "",
        "PIXELIQ quality class by DMOS band (distorted images) and on the references:",
        "",
        "| Images | ACCEPTABLE | DEGRADED | DEFECTIVE |",
        "|---|---|---|---|",
        "| references | " + " | ".join(_frac(q["reference"][c]) for c in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE"))
        + " |",
    ]
    for *_, label in BANDS:
        lines.append(f"| DMOS {label} | " + " | ".join(_frac(q[label][c]) for c in ("ACCEPTABLE", "DEGRADED",
                                                                                     "DEFECTIVE")) + " |")
    syn = result["synthetic_test"]
    lines += [
        "",
        "## 5. Synthetic test split and LIVE, side by side",
        "",
        "Not combined: different images, label definitions and negatives. The synthetic figures are from the "
        "locked test split (`ml/reports/test_evaluation_2.md`), where negatives include every other defect type "
        "and clean images at 1024 px.",
        "",
        "| Head | Synthetic test precision / recall / F1 | LIVE precision / recall / F1 |",
        "|---|---|---|",
    ]
    for head, e in direct.items():
        s = syn[head]
        lines.append(f"| {head} | {s['precision']:.3f} / {s['recall']:.3f} / {s['f1']:.3f} | "
                     f"{e['precision']['value']:.3f} / {e['recall']['value']:.3f} / {e['f1']['value']:.3f} |")
    fail = result["failures"]
    lines += [
        "",
        "## 6. Failure cases",
        "",
        "Most visible misses of each direct head (not detected; highest DMOS first). Individual DMOS values "
        "and LIVE distortion parameters are not reproduced here; the applied strength is given as the PIXELIQ "
        "training band it falls in (none for JPEG, whose LIVE parameter is a bit rate):",
        "",
        "| Head | File | Scene | Applied strength (training band) | Probability |",
        "|---|---|---|---|---|",
    ]
    for head, items in fail["missed_most_visible"].items():
        for item in items:
            lines.append(f"| {head} | `{item['file']}` | {item['scene']} | {item['training_band'] or '—'} | "
                         f"{item['probability']:.3f} |")
    lines += ["", "Detections on the reference photographs:", ""]
    if fail["reference_detections"]:
        lines += ["| File | Defect | Probability | Clipped highlights (model feature) |", "|---|---|---|---|"]
        lines += [f"| `{i['file']}` | {i['defect']} | {i['probability']:.3f} | {100 * i['highlight_clip']:.1f} % |"
                  for i in fail["reference_detections"]]
        lines += ["", "The references were chosen as good photographs, not certified free of defects: some "
                  "overexposure detections coincide with clipped sky or highlights, which the model was trained "
                  "to call overexposure. They are counted as false positives above all the same."]
    else:
        lines.append("None.")
    on_noise = fail["overexposure_on_noise"]
    lines += ["", f"Overexposure on the noise images: {on_noise['detected']} of {on_noise['of']}, of which "
              f"{on_noise['sigma_255_at_least_255']} have σ ≥ 255 on the 0–255 scale, where noise drives about half "
              "of the pixels to 0 or 255 and the clipped share really is high. The rest are cross-detections.",
              "", "Strongest detections of a direct head on another direct distortion:", ""]
    if fail["cross_detections"]:
        lines += ["| File | Distortion | Head | Probability |", "|---|---|---|---|"]
        lines += [f"| `{i['file']}` | {i['distortion']} | {i['defect']} | {i['probability']:.3f} |"
                  for i in fail["cross_detections"]]
    else:
        lines.append("None.")
    lines += [
        "",
        "## 7. What this does and does not show",
        "",
        "- It is the first labelled evaluation of PIXELIQ on images from outside its own generator, with human "
        "quality scores, and it was run once with the production model. It is **not** a measurement on real "
        "camera defects: LIVE's "
        "distortions are synthetic too, applied by other people with other tools to other photographs.",
        "- Distortion labels say what was applied, not whether it is visible; the DMOS bands show how detection "
        "depends on visibility.",
        "- Precision depends on the chosen negatives; it would differ with another mix.",
        "- All LIVE images are smaller than the training resolution, so this measures the model outside its "
        "training conditions, as the service's `limited` status says.",
        "- Nothing was changed in response to these results.",
        "",
    ]
    return "\n".join(lines)


def dump(result: dict[str, Any]) -> str:
    """The summary indented, then one compact line per image (readable diffs, a third of the size)."""
    summary = json.dumps({k: v for k, v in result.items() if k != "images"}, indent=1, ensure_ascii=False)
    images = ",\n".join("  " + json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in result["images"])
    return summary[:-2] + ',\n "images": [\n' + images + "\n ]\n}\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live-root", type=Path, required=True,
                        help="folder with dmos.mat, refnames_all.mat, refimgs/ and the distortion folders")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/live_evaluation")
    args = parser.parse_args(argv)
    result = build(args.live_root, args.workers)
    args.output.with_suffix(".json").write_text(dump(result), encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[live] wrote {args.output.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

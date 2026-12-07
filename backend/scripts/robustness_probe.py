"""Robustness probe: orientation, image size, aspect ratio, blur direction and repeatability.

Validation evidence, not real-world accuracy. Every image goes through the deployed ``Analyzer`` (decode,
features, frozen model, reliability rule) exactly as an upload; the model, thresholds and calibration are
unchanged and the locked test split is not used. Five parts, each chosen so that the dataset's labels stay
correct after the change:

1. **Orientation.** Every validation sample (989) rotated by 90 and 180 degrees and mirrored left-right. These
   rearrange pixels without creating or removing any, so every label (presence, severity, quality) is still
   right, and a model that only measures image quality should give the same answers.
2. **Image size.** Clean and benign validation images (labels: no defect) downscaled with area averaging to a
   long side of 768, 512, 384 and 256 px. Downscaling does not create any of the six defects, so every
   detection is a false positive. Exposure labels do not depend on size either, so the underexposed and
   overexposed validation samples are downscaled too and their recall is measured. Blur, noise and compression
   labels are not size-invariant (downscaling hides them), so those samples are not used here.
3. **Aspect ratio.** Clean and benign images centre-cropped to 1:1, 2:1 and 1:2 (width:height). Cropping keeps
   the pixels' quality; every detection is a false positive.
4. **Blur direction at the feature level.** Clean validation images blurred with the generator's own motion
   kernel (9 px) at 0, 45 and 90 degrees. For each, the ratio of every sharpness measurement to its value on
   the clean image, and two diagnostic directional energies (mean squared horizontal and vertical Sobel
   gradient) computed here only. The diagnostics are not model features and are not added to the model; they
   show why the isotropic sharpness measurements respond less to axis-aligned blur
   (``ml/reports/readiness_audit.md``).
5. **Repeatability.** 60 identity analyses repeated in fresh worker processes in reverse order; every
   probability must be bit-identical.

    .venv/Scripts/python backend/scripts/robustness_probe.py

Writes ``ml/reports/robustness.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import localization_eval as le
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ml.data_engineering import degradations as deg
from ml.features.schema import schema_fingerprint
from ml.training.data import load_splits

ROOT = le.ROOT
U8 = NDArray[np.uint8]
DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
ORIENTATIONS: dict[str, Callable[[U8], U8]] = {
    "identity": lambda image: image,
    "rotate 90": lambda image: np.ascontiguousarray(np.rot90(image, 1)),
    "rotate 180": lambda image: np.ascontiguousarray(np.rot90(image, 2)),
    "mirror": lambda image: np.ascontiguousarray(image[:, ::-1]),
}
LONG_SIDES = (1024, 768, 512, 384, 256)
ASPECTS = {"1:1": (1, 1), "2:1": (2, 1), "1:2": (1, 2)}
BLUR_LENGTH = 9
BLUR_ANGLES = (0, 45, 90)
SHARPNESS = ("sharp_laplacian_var", "sharp_laplacian_var_norm", "sharp_tenengrad_mean", "sharp_gradient_p50",
             "sharp_gradient_p90", "sharp_hf_energy_ratio", "sharp_multiscale_ratio", "sharp_tile_median")
REPEATS = 60
Z_95 = 1.959964
NEGATIVE_COLUMNS = ("Any defect detected | blur | corruption | ACCEPTABLE | Reliability not `supported` | "
                    "Long side below 1024 px |")


def downscale(image: U8, long_side: int) -> U8:
    """Area-averaged downscale so the longer side is ``long_side`` (unchanged if it is already that small)."""
    height, width = image.shape[:2]
    if max(height, width) <= long_side:
        return image
    factor = long_side / max(height, width)
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def centre_crop(image: U8, ratio: tuple[int, int]) -> U8:
    """The largest centred crop with width:height = ``ratio``."""
    height, width = image.shape[:2]
    rw, rh = ratio
    crop_w = min(width, height * rw // rh)
    crop_h = min(height, crop_w * rh // rw)
    crop_w = crop_h * rw // rh
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    return np.ascontiguousarray(image[top:top + crop_h, left:left + crop_w])


def directional_energy(image: U8) -> tuple[float, float]:
    """Mean squared horizontal and vertical Sobel gradient of the luma (a diagnostic, not a model feature)."""
    luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx)), float(np.mean(gy * gy))


def _transform(kind: str, name: str, image: U8) -> U8:
    if kind == "orientation":
        return ORIENTATIONS[name](image)
    if kind == "size":
        return downscale(image, int(name))
    if kind == "aspect":
        return centre_crop(image, ASPECTS[name])
    if kind == "direction":
        return image if name == "clean" else deg.motion_blur(image, BLUR_LENGTH, float(name))
    raise ValueError(kind)


def _run(task: tuple[str, str, str, str]) -> dict[str, Any]:
    kind, name, sample_id, path = task
    image = _transform(kind, name, np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    result = le._ANALYZER.analyze(buffer.getvalue(), "probe.png")
    row: dict[str, Any] = {
        "kind": kind, "name": name, "sample_id": sample_id,
        "probability": {d.type: d.presence.probability for d in result.defects},
        "detected": {d.type: d.presence.detected for d in result.defects},
        "quality": result.quality.predicted_class,
        "quality_probability": dict(result.quality.probabilities),
        "reliability": result.reliability.status,
        "conditions": sorted(c.code for c in result.reliability.conditions if c.level == "warning"),
    }
    if kind == "direction":
        values = {f.name: f.value for f in result.features}
        row["features"] = {name: values[name] for name in SHARPNESS}
        row["energy_x"], row["energy_y"] = directional_energy(image)
    return row


def wilson(successes: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    denominator = 1.0 + Z_95**2 / n
    centre = (p + Z_95**2 / (2 * n)) / denominator
    half = Z_95 * math.sqrt(p * (1.0 - p) / n + Z_95**2 / (4 * n * n)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def f1(truth: Sequence[bool], predicted: Sequence[bool]) -> float:
    tp = sum(t and p for t, p in zip(truth, predicted, strict=True))
    fp = sum(p and not t for t, p in zip(truth, predicted, strict=True))
    fn = sum(t and not p for t, p in zip(truth, predicted, strict=True))
    return round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else 1.0


def rate(flags: Sequence[bool]) -> dict[str, Any]:
    k, n = sum(flags), len(flags)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else 0.0, "ci": wilson(k, n)}


def summarise_orientation(rows: Sequence[dict[str, Any]], labels: dict[str, dict[str, int]]) -> dict[str, Any]:
    by = {(r["name"], r["sample_id"]): r for r in rows}
    ids = sorted({r["sample_id"] for r in rows})
    out: dict[str, Any] = {}
    for name in ORIENTATIONS:
        entry: dict[str, Any] = {"n": len(ids), "f1": {}, "decision_agreement": {}, "max_abs_change": {}}
        for defect in DEFECTS:
            truth = [bool(labels[i][defect]) for i in ids]
            entry["f1"][defect] = f1(truth, [by[(name, i)]["detected"][defect] for i in ids])
            entry["decision_agreement"][defect] = round(
                sum(by[(name, i)]["detected"][defect] == by[("identity", i)]["detected"][defect] for i in ids)
                / len(ids), 4)
            entry["max_abs_change"][defect] = round(max(
                abs(by[(name, i)]["probability"][defect] - by[("identity", i)]["probability"][defect]) for i in ids), 4)
        entry["macro_f1"] = round(sum(entry["f1"].values()) / len(DEFECTS), 4)
        entry["quality_agreement"] = round(
            sum(by[(name, i)]["quality"] == by[("identity", i)]["quality"] for i in ids) / len(ids), 4)
        entry["reliability_agreement"] = round(
            sum(by[(name, i)]["reliability"] == by[("identity", i)]["reliability"] for i in ids) / len(ids), 4)
        out[name] = entry
    return out


def summarise_negatives(rows: Sequence[dict[str, Any]], kind: str, names: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        group = [r for r in rows if r["kind"] == kind and r["name"] == name]
        entry: dict[str, Any] = {"n": len(group)}
        for defect in DEFECTS:
            entry[defect] = rate([r["detected"][defect] for r in group])
        entry["any"] = rate([any(r["detected"].values()) for r in group])
        entry["acceptable"] = rate([r["quality"] == "ACCEPTABLE" for r in group])
        entry["not_supported"] = rate([r["reliability"] != "supported" for r in group])
        entry["below_training_resolution"] = rate(["below_training_resolution" in r["conditions"] for r in group])
        out[name] = entry
    return out


def summarise_corruption(rows: Sequence[dict[str, Any]], operation: dict[str, str]) -> dict[str, Any]:
    """Corruption detected per corruption operation, for each orientation."""
    out: dict[str, Any] = {}
    for name in ORIENTATIONS:
        group = [r for r in rows if r["name"] == name and r["sample_id"] in operation]
        out[name] = {op: rate([r["detected"]["corruption"] for r in group if operation[r["sample_id"]] == op])
                     for op in sorted(set(operation.values()))}
    return out


def summarise_exposure(rows: Sequence[dict[str, Any]], labels: dict[str, dict[str, int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for defect in ("underexposure", "overexposure"):
        out[defect] = {}
        for side in LONG_SIDES:
            group = [r for r in rows if r["kind"] == "size-exposure" and r["name"] == str(side)
                     and labels[r["sample_id"]][defect]]
            out[defect][str(side)] = rate([r["detected"][defect] for r in group])
    return out


def summarise_direction(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    clean = {r["sample_id"]: r for r in rows if r["name"] == "clean"}
    out: dict[str, Any] = {}
    for angle in BLUR_ANGLES:
        group = [r for r in rows if r["name"] == str(angle)]
        entry: dict[str, Any] = {"n": len(group), "blur_detected": rate([r["detected"]["blur"] for r in group]),
                                 "median_ratio": {}}
        for feature in SHARPNESS:
            ratios = [r["features"][feature] / clean[r["sample_id"]]["features"][feature]
                      for r in group if clean[r["sample_id"]]["features"][feature] > 0]
            entry["median_ratio"][feature] = round(float(np.median(ratios)), 4)
        for axis in ("energy_x", "energy_y"):
            ratios = [r[axis] / clean[r["sample_id"]][axis] for r in group if clean[r["sample_id"]][axis] > 0]
            entry["median_ratio"][axis] = round(float(np.median(ratios)), 4)
        entry["median_blur_probability"] = round(float(np.median([r["probability"]["blur"] for r in group])), 4)
        out[str(angle)] = entry
    return out


def build(dataset_root: Path, workers: int) -> dict[str, Any]:
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    samples = data["validation"].samples
    labels = {s["sample_id"]: s["labels"] for s in samples}
    path = {s["sample_id"]: str(dataset_root / s["relative_path"]) for s in samples}
    negatives = [s["sample_id"] for s in samples if s["variant_kind"] in ("clean", "benign")]
    clean = [s["sample_id"] for s in samples if s["variant_kind"] == "clean"]
    exposed = [s["sample_id"] for s in samples if s["variant_kind"] == "single"
               and (s["labels"]["underexposure"] or s["labels"]["overexposure"])]
    corruption_op = {s["sample_id"]: str(s["operations"][-1]["op"]) for s in samples
                     if s["variant_kind"] == "corruption"}

    tasks = [("orientation", name, i, path[i]) for name in ORIENTATIONS for i in labels]
    tasks += [("size", str(side), i, path[i]) for side in LONG_SIDES for i in negatives]
    tasks += [("size", str(side), i, path[i]) for side in LONG_SIDES for i in exposed]
    tasks += [("aspect", name, i, path[i]) for name in ASPECTS for i in negatives]
    tasks += [("direction", name, i, path[i]) for name in ("clean", *map(str, BLUR_ANGLES)) for i in clean]
    with ProcessPoolExecutor(max_workers=workers, initializer=le._init) as pool:
        rows = list(pool.map(_run, tasks, chunksize=8))
    exposure_ids = set(exposed)
    for row in rows:  # the exposure samples share the "size" transform; label them apart for the summary
        if row["kind"] == "size" and row["sample_id"] in exposure_ids:
            row["kind"] = "size-exposure"

    # Repeatability: identity analyses again, in new processes and in reverse order.
    repeat_tasks = [t for t in tasks if t[0] == "orientation" and t[1] == "identity"][:REPEATS][::-1]
    with ProcessPoolExecutor(max_workers=workers, initializer=le._init) as pool:
        again = {r["sample_id"]: r for r in pool.map(_run, repeat_tasks, chunksize=4)}
    first = {r["sample_id"]: r for r in rows if r["kind"] == "orientation" and r["name"] == "identity"}
    identical = sum(first[i]["probability"] == again[i]["probability"]
                    and first[i]["quality_probability"] == again[i]["quality_probability"] for i in again)

    orientation_rows = [r for r in rows if r["kind"] == "orientation"]
    return {
        "builder": "python backend/scripts/robustness_probe.py", "split": "validation", "test_split_used": False,
        "human_labelled": False, "samples": len(labels), "negatives": len(negatives), "clean": len(clean),
        "exposure_samples": len(exposed), "analyses": len(rows) + len(repeat_tasks),
        "orientation": summarise_orientation(orientation_rows, labels),
        "corruption_by_operation": summarise_corruption(orientation_rows, corruption_op),
        "size": summarise_negatives(rows, "size", [str(s) for s in LONG_SIDES]),
        "size_exposure": summarise_exposure(rows, labels),
        "aspect": summarise_negatives(rows, "aspect", list(ASPECTS)),
        "direction": summarise_direction([r for r in rows if r["kind"] == "direction"]),
        "repeatability": {"analyses": len(again), "bit_identical": identical},
    }


def _pct(entry: dict[str, Any]) -> str:
    low, high = entry["ci"]
    return f"{100 * entry['rate']:.0f} % ({100 * low:.0f}–{100 * high:.0f})"


def report(result: dict[str, Any]) -> str:
    o, d = result["orientation"], result["direction"]
    lines = [
        "# Robustness probe: orientation, image size, aspect ratio, blur direction, repeatability",
        "",
        f"Generated by `{result['builder']}`. **Validation evidence, not human-labelled real-world accuracy.** "
        f"Every image was analysed by the deployed `Analyzer` with the frozen model ({result['analyses']} "
        "analyses); the locked test split was not used and nothing was tuned. Each change below keeps the "
        "dataset's labels correct, so the numbers measure the model's response to the change itself. "
        "Percentages are shares of images with 95 % Wilson intervals.",
        "",
        "## 1. Orientation (all validation samples)",
        "",
        f"The {result['samples']} validation samples rotated or mirrored. These rearrange pixels only, so "
        "every label still holds. *Agreement* is the share of images whose decision is the same as for the "
        "unchanged image; *max change* is the largest change of a presence probability.",
        "",
        "| Defect | F1 unchanged | F1 rotate 90 | F1 rotate 180 | F1 mirror | Agreement rotate 90 | "
        "Agreement rotate 180 | Agreement mirror | Max change rotate 90 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for defect in DEFECTS:
        lines.append(
            f"| {defect} | {o['identity']['f1'][defect]:.3f} | {o['rotate 90']['f1'][defect]:.3f} | "
            f"{o['rotate 180']['f1'][defect]:.3f} | {o['mirror']['f1'][defect]:.3f} | "
            f"{100 * o['rotate 90']['decision_agreement'][defect]:.1f} % | "
            f"{100 * o['rotate 180']['decision_agreement'][defect]:.1f} % | "
            f"{100 * o['mirror']['decision_agreement'][defect]:.1f} % | "
            f"{o['rotate 90']['max_abs_change'][defect]:.3f} |")
    lines += [
        f"| **macro F1** | **{o['identity']['macro_f1']:.3f}** | **{o['rotate 90']['macro_f1']:.3f}** | "
        f"**{o['rotate 180']['macro_f1']:.3f}** | **{o['mirror']['macro_f1']:.3f}** | | | | |",
        "",
        f"Quality class unchanged: rotate 90 {100 * o['rotate 90']['quality_agreement']:.1f} %, rotate 180 "
        f"{100 * o['rotate 180']['quality_agreement']:.1f} %, mirror {100 * o['mirror']['quality_agreement']:.1f} %. "
        f"Reliability status unchanged: {100 * o['rotate 90']['reliability_agreement']:.1f} %, "
        f"{100 * o['rotate 180']['reliability_agreement']:.1f} %, {100 * o['mirror']['reliability_agreement']:.1f} %. "
        "The unchanged column reproduces the validation figures of `ml/reports/model_selection.md` §6 for the "
        "same images (the probe re-encodes each PNG losslessly, so the pixels are identical).",
        "",
        "Corruption detected, by corruption type:",
        "",
        "| Corruption type | " + " | ".join(ORIENTATIONS) + " |",
        "|---|" + "---|" * len(ORIENTATIONS),
    ]
    by_op = result["corruption_by_operation"]
    for op in by_op["identity"]:
        lines.append(f"| {op} | " + " | ".join(f"{by_op[name][op]['k']}/{by_op[name][op]['n']}"
                                                for name in ORIENTATIONS) + " |")
    lines += [
        "",
        "Every head except corruption is close to orientation-invariant. The corruption head loses band loss and "
        "JPEG truncation after a quarter turn: both damage whole rows, and the corruption measurements are "
        "row-based by design, because decoders fill missing data top to bottom (`ml/features/corruption.py`); "
        "after a quarter turn the damage lies in columns, which only the column jump ratio sees. Upside down "
        "and mirrored, rows stay rows and nothing changes. **Practical consequence, not measured on real "
        "files:** a JPEG that is itself truncated is rejected by the strict decoder (422) and never reaches "
        "the model, so this does not affect it. It affects images whose damage was already decoded into the "
        "pixels and saved again, and then turned: for example a damaged photograph rotated to portrait in an "
        "editor, or stored sideways with an EXIF orientation, which the service applies. Making the "
        "measurements orientation-aware changes the feature schema and needs retraining and a fresh "
        "evaluation, so it is not done here.",
        "",
        "## 2. Image size (no-defect images, and exposure recall)",
        "",
        f"The {result['negatives']} clean and benign validation images (no defect) downscaled with area "
        "averaging. Every detection is a false positive. The model measures every upload at its own size up to "
        "1024 px and never upscales. Every training image was 1024 px on its long side, so the reliability rule "
        "marks smaller images `limited` (`below_training_resolution`); the last two columns show that it does.",
        "",
        f"| Long side | {NEGATIVE_COLUMNS}",
        "|---|---|---|---|---|---|---|",
    ]
    for side, e in result["size"].items():
        lines.append(f"| {side} px | {_pct(e['any'])} | {_pct(e['blur'])} | {_pct(e['corruption'])} | "
                     f"{_pct(e['acceptable'])} | {_pct(e['not_supported'])} | "
                     f"{_pct(e['below_training_resolution'])} |")
    lines += [
        "",
        f"Exposure labels do not depend on size, so the {result['exposure_samples']} underexposed and "
        "overexposed single-defect validation samples were downscaled the same way. Recall of their own head:",
        "",
        "| Long side | Underexposure recall | Overexposure recall |",
        "|---|---|---|",
    ]
    for side in result["size_exposure"]["underexposure"]:
        lines.append(f"| {side} px | {_pct(result['size_exposure']['underexposure'][side])} | "
                     f"{_pct(result['size_exposure']['overexposure'][side])} |")
    lines += [
        "",
        "Blur, noise and compression samples are not used here: downscaling hides those defects, so their labels "
        "no longer hold after the change.",
        "",
        "## 3. Aspect ratio (no-defect images)",
        "",
        "The same no-defect images, centre-cropped. Every detection is a false positive. A crop that shortens "
        "the long side below 1024 px is marked `limited` for that reason (last column); a 2:1 crop of a "
        "landscape source keeps its 1024 px width.",
        "",
        f"| Crop (width:height) | {NEGATIVE_COLUMNS}",
        "|---|---|---|---|---|---|---|",
    ]
    for name, e in result["aspect"].items():
        lines.append(f"| {name} | {_pct(e['any'])} | {_pct(e['blur'])} | {_pct(e['corruption'])} | "
                     f"{_pct(e['acceptable'])} | {_pct(e['not_supported'])} | "
                     f"{_pct(e['below_training_resolution'])} |")
    lines += [
        "",
        "## 4. Blur direction at the feature level",
        "",
        f"The {result['clean']} clean validation images blurred with the generator's motion kernel "
        f"({BLUR_LENGTH} px, a *mild*-to-*moderate* length) at three angles. Each cell is the median ratio of a "
        "measurement on the blurred image to its value on the clean image (1.00 = unchanged). The last two rows "
        "are diagnostics computed by this script only, **not model features**: the mean squared horizontal (x) "
        "and vertical (y) Sobel gradient.",
        "",
        "| Measurement | 0° (horizontal) | 45° (diagonal) | 90° (vertical) |",
        "|---|---|---|---|",
    ]
    for feature in (*SHARPNESS, "energy_x", "energy_y"):
        label = {"energy_x": "diagnostic: x-gradient energy", "energy_y": "diagnostic: y-gradient energy"}.get(
            feature, f"`{feature}`")
        lines.append(f"| {label} | " + " | ".join(f"{d[str(a)]['median_ratio'][feature]:.2f}" for a in BLUR_ANGLES)
                     + " |")
    lines += [
        "| blur detected | " + " | ".join(_pct(d[str(a)]["blur_detected"]) for a in BLUR_ANGLES) + " |",
        "| median blur probability | " + " | ".join(f"{d[str(a)]['median_blur_probability']:.2f}"
                                                   for a in BLUR_ANGLES) + " |",
        "",
        "Reading: a horizontal blur removes most horizontal gradient energy and keeps more than half of the "
        "vertical (and the reverse at 90°); a diagonal blur of the same length reduces both by about four "
        "fifths. Every sharpness measurement in the model is isotropic (gradient magnitude, Laplacian, "
        "frequency energy), so the detail left along one axis "
        "keeps them higher for axis-aligned blur than for diagonal blur of the same length. That is consistent "
        "with the lower detection of short horizontal and vertical blur in `ml/reports/readiness_audit.md`. A "
        "directional measurement (for example the ratio of the two energies) is a candidate for a future "
        "feature schema; adding it would change the fingerprint and needs retraining and a fresh evaluation, "
        "so it is not done here.",
        "",
        "## 5. Repeatability",
        "",
        f"{result['repeatability']['analyses']} analyses repeated in new worker processes, in reverse order: "
        f"{result['repeatability']['bit_identical']} of {result['repeatability']['analyses']} gave bit-identical "
        "presence and quality probabilities.",
        "",
        "## What this does and does not show",
        "",
        "- It shows how the frozen model responds to controlled, label-preserving changes of held-out "
        "validation images. It is not an accuracy estimate for real photographs, which no human-labelled set "
        "has measured.",
        "- Validation images were used for model selection, so absolute F1 values here are optimistic; the "
        "comparison between columns is the point.",
        "- No threshold, calibration, feature or model was changed in response.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/robustness")
    args = parser.parse_args(argv)
    result = build(args.dataset_root, args.workers)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[robustness] wrote {args.output.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

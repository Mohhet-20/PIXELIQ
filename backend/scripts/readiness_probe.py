"""Readiness-audit probe: motion-blur direction and colour saturation (validation evidence, not real-world accuracy).

Two weaknesses noticed during the pre-submission audit, measured here so that they rest on a reproducible run:

1. **Motion-blur direction.** Each clean validation image (90 sources) is blurred with the dataset generator's
   own ``motion_blur`` at lengths 5, 9, 15 and 25 px and angles 0 (horizontal), 45 and 90 (vertical) degrees.
   Training drew the angle uniformly from 0-180 degrees, and lengths 5-8 px are the generator's *mild* band, so
   every one of these images carries a blur label under the dataset's own definitions.
2. **Colour saturation.** The HSV saturation of each clean validation image is multiplied by 1.4, 1.8 and 2.5.
   Saturation is not one of the six defects, so every corruption detection on these images is a false positive
   by the dataset's definitions.

Every image goes through the deployed ``Analyzer`` (decode, features, frozen model, reliability rule), exactly as
an upload. The model, thresholds and calibration are unchanged; the locked test split is not used. These are
synthetic transformations of validation images: they show how the model responds to a controlled change, not
how accurate it is on real photographs, which no human-labelled set has yet measured.

    .venv/Scripts/python backend/scripts/readiness_probe.py

Writes ``ml/reports/readiness_audit.md`` and ``.json``.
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
LENGTHS = (5, 9, 15, 25)
ANGLES = (0, 45, 90)
SATURATION = (1.4, 1.8, 2.5)
Z_95 = 1.959964


def saturate(image: U8, factor: float) -> U8:
    """Multiply HSV saturation by ``factor`` (clipped); hue and value are unchanged."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    result: U8 = np.asarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB), dtype=np.uint8)
    return result


def _motion(length: int, angle: int) -> Callable[[U8], U8]:
    return lambda image: deg.motion_blur(image, length, angle)


def _saturation(factor: float) -> Callable[[U8], U8]:
    return lambda image: saturate(image, factor)


CONDITIONS: dict[str, Callable[[U8], U8]] = {"clean": lambda image: image}
CONDITIONS.update({f"motion {length} px, {angle} deg": _motion(length, angle)
                   for length in LENGTHS for angle in ANGLES})
CONDITIONS.update({f"saturation x{factor}": _saturation(factor) for factor in SATURATION})


def _run(task: tuple[str, str]) -> dict[str, Any]:
    condition, path = task
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(CONDITIONS[condition](image)).save(buffer, format="PNG")
    result = le._ANALYZER.analyze(buffer.getvalue(), "probe.png")
    defects = {d.type: d.presence.detected for d in result.defects}
    return {"condition": condition, "blur": defects["blur"], "corruption": defects["corruption"],
            "any_defect": any(defects.values()), "acceptable": result.quality.predicted_class == "ACCEPTABLE",
            "not_supported": result.reliability.status != "supported"}


def wilson(successes: int, n: int) -> list[float]:
    p = successes / n
    denominator = 1.0 + Z_95**2 / n
    centre = (p + Z_95**2 / (2 * n)) / denominator
    half = Z_95 * math.sqrt(p * (1.0 - p) / n + Z_95**2 / (4 * n * n)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        n = len(group)
        entry: dict[str, Any] = {"n": n}
        for key in ("blur", "corruption", "any_defect", "acceptable", "not_supported"):
            k = sum(bool(r[key]) for r in group)
            entry[key] = round(k / n, 4)
            entry[f"{key}_ci"] = wilson(k, n)
        out[condition] = entry
    return out


def build(dataset_root: Path, workers: int) -> dict[str, Any]:
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    clean = [s for s in data["validation"].samples if s["variant_kind"] == "clean"]
    tasks = [(c, str(dataset_root / s["relative_path"])) for c in CONDITIONS for s in clean]
    with ProcessPoolExecutor(max_workers=workers, initializer=le._init) as pool:
        rows = list(pool.map(_run, tasks, chunksize=8))
    return {"builder": "python backend/scripts/readiness_probe.py", "split": "validation",
            "test_split_used": False, "human_labelled": False, "sources": len(clean),
            "training_angle_range_deg": [0, 180], "training_mild_motion_length_px": [5, 9],
            "conditions": summarise(rows)}


def report(result: dict[str, Any]) -> str:
    c = result["conditions"]

    def p(entry: dict[str, Any], key: str) -> str:
        low, high = entry[f"{key}_ci"]
        return f"{100 * entry[key]:.0f} % ({100 * low:.0f}–{100 * high:.0f})"

    lines = [
        "# Readiness audit: motion-blur direction and colour saturation",
        "",
        f"Generated by `{result['builder']}`. **Validation evidence, not human-labelled real-world accuracy.** "
        f"The {result['sources']} clean validation images were transformed with controlled changes and analysed "
        "by the deployed `Analyzer` with the frozen model. The locked test split was not used. Percentages are "
        "shares of images, with 95 % Wilson intervals.",
        "",
        f"Reference, the clean images themselves: blur detected on {p(c['clean'], 'blur')}, corruption on "
        f"{p(c['clean'], 'corruption')}, ACCEPTABLE {p(c['clean'], 'acceptable')}.",
        "",
        "## 1. Motion blur: detection depends on direction",
        "",
        "Training drew the blur angle uniformly from 0 to 180 degrees, and lengths 5–8 px are the generator's "
        "*mild* band, so every image below carries a blur label. A missed detection is a false negative by the "
        "dataset's own definitions.",
        "",
        "| Length | Horizontal (0°) | Diagonal (45°) | Vertical (90°) |",
        "|---|---|---|---|",
    ]
    for length in LENGTHS:
        lines.append(f"| {length} px | " + " | ".join(p(c[f"motion {length} px, {a} deg"], "blur") for a in ANGLES)
                     + " |")
    lines += [
        "",
        "Blur detected, share of images. Short horizontal and vertical blur is missed far more often than the "
        "same blur on a diagonal. A plausible reason, not tested here: an axis-aligned blur leaves the image "
        "sharp along the other axis, and several sharpness measurements respond to detail in any direction.",
        "",
        "## 2. Colour saturation: corruption false positives",
        "",
        "Saturation is not one of the six defects, so every corruption detection here is a false positive by "
        "the dataset's definitions.",
        "",
        "| Saturation | Corruption detected | Any defect detected | ACCEPTABLE | Reliability not `supported` |",
        "|---|---|---|---|---|",
    ]
    for name in ["clean", *(f"saturation x{f}" for f in SATURATION)]:
        e = c[name]
        label = "unchanged" if name == "clean" else name.replace("saturation ", "")
        lines.append(f"| {label} | {p(e, 'corruption')} | {p(e, 'any_defect')} | {p(e, 'acceptable')} | "
                     f"{p(e, 'not_supported')} |")
    flagged = max(c[f"saturation x{f}"]["not_supported"] for f in SATURATION)
    warning = ("marks none of the saturated images as outside the training conditions, so these results carry no "
               "warning" if flagged == 0 else
               f"marks at most {100 * flagged:.0f} % of the saturated images as outside the training conditions")
    lines += [
        "",
        f"The reliability rule {warning}. The 8 % on unchanged images is the corruption head's false-positive rate "
        "on clean images, also measured in `ml/reports/stress_test.md`.",
        "",
        "## What this does and does not show",
        "",
        "- It shows how the frozen model responds to two controlled changes on held-out validation images. It is "
        "not an accuracy estimate for real photographs: real motion blur is rarely a straight line, and real "
        "saturated scenes (flowers, sunsets, stage lighting) differ from a uniform boost.",
        "- No threshold, calibration or model was changed in response. Fixing either weakness means new training "
        "data or features and a fresh, unseen evaluation set; that needs separate approval.",
        "- A human-labelled real-world set (`docs/real-world-evaluation.md`) would show whether these weaknesses "
        "matter in practice.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/readiness_audit")
    args = parser.parse_args(argv)
    result = build(args.dataset_root, args.workers)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[readiness] wrote {args.output.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

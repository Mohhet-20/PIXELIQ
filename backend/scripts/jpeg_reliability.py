"""How the frozen model behaves on real JPEG uploads between the training's compression bands.

    .venv/Scripts/python backend/scripts/jpeg_reliability.py [--workers 4]      # from the repository root

The stress test (``ml/reports/stress_test.md``) decodes its JPEG conditions and uploads PNG pixels. Here every
clean validation image (the locked test split is not used) is uploaded as an actual JPEG file, encoded with
OpenCV (the training encoder) at a quality inside the "none" band, inside the never-labelled 46-87 gap, or
inside the compressed bands, and at several upload sizes: the image is first enlarged by a factor, so that the
service shrinks it back to the 1024-px analysis resolution. A factor of 1.25 gives a 1280-px upload, the size
WhatsApp sends. Enlarged images are smoother than real high-resolution photographs; the factor shows how much
the shrinking weakens the 8-pixel block structure, not how a real camera file behaves.

It also checks that ``pixeliq.ml.jpeg`` recovers the quality of OpenCV and Pillow JPEGs, and, if the local
git-ignored phone photographs are present, how their quantisation tables compare (aggregate only).
Writes ``ml/reports/jpeg_reliability.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend" / "src"), str(ROOT / "backend" / "scripts")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import stress_test  # noqa: E402
from PIL import Image  # noqa: E402

from ml.features.schema import schema_fingerprint  # noqa: E402
from ml.training.data import load_splits  # noqa: E402
from pixeliq.ml.jpeg import (  # noqa: E402
    GAP_HIGH_MEAN,
    GAP_LOW_MEAN,
    IJG_LUMA,
    TRAINING_COMPRESSED_MAX_QUALITY,
    TRAINING_NONE_MIN_QUALITY,
    read_quantisation,
)

DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
CLASSES = ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
# None = lossless PNG of the same (enlarged) pixels: the per-size baseline.
QUALITIES: tuple[int | None, ...] = (None, 95, 88, 80, 75, 70, 60, 45, 30)
FACTORS = (1.0, 1.25, 2.0, 4.0)


def band(quality: int | None) -> str:
    if quality is None:
        return "lossless"
    if quality >= TRAINING_NONE_MIN_QUALITY:
        return "none"
    return "gap" if quality > TRAINING_COMPRESSED_MAX_QUALITY else "compressed"


def encode(image: np.ndarray, quality: int | None, factor: float) -> bytes:
    if factor != 1.0:
        height, width = image.shape[:2]
        image = cv2.resize(image, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if quality is None:
        ok, data = cv2.imencode(".png", bgr)
    else:
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return bytes(data.tobytes())


def _run(task: tuple[str, int | None, float]) -> dict[str, Any]:
    path, quality, factor = task
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    result = stress_test._ANALYZER.analyze(encode(image, quality, factor), Path(path).name)
    return {
        "quality": quality, "factor": factor,
        "presence": {d.type: d.presence.probability for d in result.defects},
        "detected": [d.type for d in result.defects if d.presence.detected],
        "quality_class": result.quality.predicted_class,
        "score": result.quality.score,
        "status": result.reliability.status,
        "conditions": [c.code for c in result.reliability.conditions],
        "outside": len(result.reliability.features_outside_training_range),
    }


def estimator_check() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    image = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    exact = {"opencv": 0, "pillow": 0}
    gap_correct = {"opencv": 0, "pillow": 0}
    for quality in range(1, 101):
        for encoder in exact:
            if encoder == "opencv":
                data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
            else:
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, "JPEG", quality=quality)
                data = buffer.getvalue()
            found = read_quantisation(data)
            assert found is not None
            exact[encoder] += found.estimated_quality == quality
            gap_correct[encoder] += found.between_training_bands == (band(quality) == "gap")
    return {"qualities": 100, "exact_estimate": exact, "gap_decision_correct": gap_correct}


def ijg_table(quality: int) -> list[int]:
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return sorted(int(v) for v in np.clip((IJG_LUMA.astype(np.int64) * scale + 50) // 100, 1, 255))


def real_world(images: Path) -> dict[str, Any] | None:
    paths = sorted(p for p in images.glob("*") if p.suffix.lower() in {".jpg", ".jpeg"}) if images.is_dir() else []
    if not paths:
        return None
    estimates: Counter[int] = Counter()
    in_gap = equal_ijg = 0
    for path in paths:
        data = path.read_bytes()
        found = read_quantisation(data)
        assert found is not None
        estimates[found.estimated_quality] += 1
        in_gap += found.between_training_bands
        with Image.open(io.BytesIO(data)) as image:
            luma = sorted(int(v) for v in image.quantization[0])  # type: ignore[attr-defined]
        equal_ijg += luma == ijg_table(found.estimated_quality)
    return {"images": len(paths), "estimated_quality": dict(estimates), "between_training_bands": in_gap,
            "luma_table_equals_ijg_table": equal_ijg}


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for factor in FACTORS:
        for quality in QUALITIES:
            group = [r for r in rows if r["factor"] == factor and r["quality"] == quality]
            n = len(group)
            out.append({
                "factor": factor, "quality": quality, "band": band(quality), "n": n,
                "detected": {k: sum(k in r["detected"] for r in group) / n for k in DEFECTS},
                "compression_probability_median": float(np.median([r["presence"]["compression"] for r in group])),
                "classes": {c: sum(r["quality_class"] == c for r in group) / n for c in CLASSES},
                "score_median": float(np.median([r["score"] for r in group])),
                "status": dict(Counter(r["status"] for r in group)),
                "jpeg_condition": sum("jpeg_quality_between_training_bands" in r["conditions"] for r in group) / n,
            })
    return out


def pct(value: float) -> str:
    return f"{100 * value:.0f} %"


def report(result: dict[str, Any]) -> str:
    est = result["estimator"]
    lines = [
        "# JPEG uploads between the training's compression bands",
        "",
        f"Generated by `{result['builder']}`. {result['sources']} clean validation images (the locked test split was "
        "not used), each uploaded as a real file to the deployed `Analyzer` for every quality and size below. The "
        "model, features and thresholds are unchanged.",
        "",
        "## Reading the quantisation from the file",
        "",
        f"- `pixeliq.ml.jpeg` reads the luminance quantisation table stored in the upload. For JPEGs written by "
        f"OpenCV and Pillow (libjpeg tables) at every quality 1-100, the estimated quality was exact "
        f"{est['exact_estimate']['opencv']}/100 and {est['exact_estimate']['pillow']}/100 times, and the "
        f"\"between the training bands\" decision correct {est['gap_decision_correct']['opencv']}/100 and "
        f"{est['gap_decision_correct']['pillow']}/100 times.",
        f"- The decision compares the table's mean quantiser with the libjpeg tables at the band edges: coarser "
        f"than quality {TRAINING_NONE_MIN_QUALITY} (mean {GAP_LOW_MEAN:.2f}) and finer than quality "
        f"{TRAINING_COMPRESSED_MAX_QUALITY} (mean {GAP_HIGH_MEAN:.2f}). Encoders with their own tables have no exact "
        "quality; for them the mean is an approximation of how coarse the compression is.",
        "- A JPEG that was decoded and saved again as PNG carries no tables, so it cannot be recognised this way.",
    ]
    rw = result["real_world"]
    if rw:
        lines.append(f"- The {rw['images']} local phone photographs (WhatsApp): estimated quality "
                     + ", ".join(f"q{k} × {v}" for k, v in sorted(rw["estimated_quality"].items()))
                     + f"; luminance table identical to the libjpeg table of that quality: "
                     f"{rw['luma_table_equals_ijg_table']} of {rw['images']}; between the training bands: "
                     f"{rw['between_training_bands']} of {rw['images']}.")
    lines += [
        "",
        "## What the model does with them",
        "",
        "Share of images with compression detected, median compression probability, share classified ACCEPTABLE "
        "and share with the JPEG reliability condition. *Factor* is the upload enlargement (1.25 ≈ a 1280-px "
        "WhatsApp photo, 4 = 4096 px).",
        "",
        "| Upload | Training band | " + " | ".join(f"×{f}" for f in FACTORS) + " |",
        "|---|---|" + "---|" * len(FACTORS),
    ]
    table = {(r["factor"], r["quality"]): r for r in result["summary"]}
    for quality in QUALITIES:
        cells = []
        for factor in FACTORS:
            r = table[(factor, quality)]
            cells.append(f"{pct(r['detected']['compression'])} · p {r['compression_probability_median']:.2f} · "
                         f"A {pct(r['classes']['ACCEPTABLE'])} · cond {pct(r['jpeg_condition'])}")
        name = "PNG (lossless)" if quality is None else f"JPEG q{quality}"
        lines.append(f"| {name} | {band(quality)} | " + " | ".join(cells) + " |")
    lines += ["", "Other heads, upload factor 1.25 (share detected):", "",
              "| Upload | " + " | ".join(DEFECTS) + " | reliability status |", "|---|" + "---|" * (len(DEFECTS) + 1)]
    for quality in QUALITIES:
        r = table[(1.25, quality)]
        name = "PNG (lossless)" if quality is None else f"JPEG q{quality}"
        lines.append(f"| {name} | " + " | ".join(pct(r["detected"][k]) for k in DEFECTS) + " | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(r["status"].items())) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--real-world", type=Path, default=ROOT / "evaluation/real-world/images")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N clean images (a quick pilot)")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/jpeg_reliability")
    args = parser.parse_args(argv)
    data, _ = load_splits(args.dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    clean = [s for s in data["validation"].samples if s["variant_kind"] == "clean"]
    if args.limit:
        clean = clean[:args.limit]
    tasks = [(str(args.dataset_root / s["relative_path"]), quality, factor)
             for factor in FACTORS for quality in QUALITIES for s in clean]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=stress_test._init) as pool:
        rows = list(pool.map(_run, tasks, chunksize=4))
    result = {"builder": "python backend/scripts/jpeg_reliability.py", "sources": len(clean),
              "split": "validation (clean variants)", "test_split_used": False,
              "estimator": estimator_check(), "real_world": real_world(args.real_world),
              "summary": summarise(rows)}
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(result), encoding="utf-8", newline="\n")
    print(f"[jpeg] {len(rows)} analyses; wrote {args.output}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

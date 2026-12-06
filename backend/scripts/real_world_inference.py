"""Run the production service on the local phone photographs, with controlled variants of each photograph.

    .venv/Scripts/python backend/scripts/real_world_inference.py            # from the repository root

Every photograph in ``evaluation/real-world/images`` is posted to a real uvicorn server (temporary database), read
back from the history, and compared with variants whose effect is known in advance:

* ``png``: the decoded pixels saved losslessly as PNG. Same pixels, so the prediction must not change.
* ``rotated``: those pixels stored rotated by 90 degrees in a PNG whose EXIF orientation (6) undoes the rotation.
  Same displayed pixels, so the prediction must not change: this checks the orientation handling.
* ``webp``: the same pixels as lossless WebP (format handling).
* ``q95`` / ``q40`` / ``q20``: re-encoded with OpenCV's JPEG encoder, the encoder of the training data, at a
  quality inside the "none", "mild" and "moderate" compression bands. The photographs were already JPEG
  compressed, so these are a lower bound on the compression actually present.

No label is needed for these checks. AI-made labels (``annotations_AI.csv``) are not used here; their
exploratory comparison is ``results_ai_exploratory``. The photographs are personal: the per-image output goes to
the git-ignored ``evaluation/real-world/results_inference``; only aggregate figures go to ``--summary``.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend" / "scripts")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from benchmark import Server, post  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
CLASSES = ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
# Re-encode qualities and the training band each falls in (ml/configs/dataset.toml, bands.jpeg_quality).
REENCODE = {"q95": (95, "none"), "q40": (40, "mild"), "q20": (20, "moderate")}
TRAINING_BANDS = "none 88-100, gap 46-87 (never labelled), mild 30-45, moderate 15-29, severe 3-14"
# IJG standard luminance quantisation table (ITU-T T.81 Annex K), used to estimate the JPEG quality.
IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                     92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def estimate_jpeg_quality(image: Image.Image) -> int | None:
    """IJG quality whose scaled luminance table has the closest total (order-free) to the file's table."""
    tables = getattr(image, "quantization", None)
    if not tables:
        return None
    total = float(np.sum(tables[0]))

    def table_total(quality: int) -> float:
        scale = 5000 / quality if quality < 50 else 200 - 2 * quality
        return float(np.clip(np.floor((IJG_LUMA * scale + 50) / 100), 1, 255).sum())

    return min(range(1, 101), key=lambda q: abs(table_total(q) - total))


def jpeg_bands(qualities: Counter[int]) -> dict[str, int]:
    bands = {"none": 0, "gap": 0, "mild": 0, "moderate": 0, "severe": 0}
    for quality, count in qualities.items():
        band = ("none" if quality >= 88 else "gap" if quality >= 46 else "mild" if quality >= 30
                else "moderate" if quality >= 15 else "severe")
        bands[band] += count
    return bands


def file_facts(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        exif = image.getexif()
        return {"format": image.format, "mode": image.mode, "width": image.width, "height": image.height,
                "bytes": path.stat().st_size, "exif_tags": len(exif), "exif_orientation": exif.get(0x0112),
                "progressive": bool(image.info.get("progressive") or image.info.get("progression")),
                "estimated_jpeg_quality": estimate_jpeg_quality(image)}


def variants(path: Path) -> dict[str, bytes]:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    out: dict[str, bytes] = {}
    buffer = io.BytesIO()
    rgb.save(buffer, "PNG")
    out["png"] = buffer.getvalue()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated; the viewer rotates 90 degrees clockwise to display
    buffer = io.BytesIO()
    rgb.transpose(Image.Transpose.ROTATE_90).save(buffer, "PNG", exif=exif.tobytes())
    out["rotated"] = buffer.getvalue()
    buffer = io.BytesIO()
    rgb.save(buffer, "WEBP", lossless=True)
    out["webp"] = buffer.getvalue()
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    for name, (quality, _) in REENCODE.items():
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        out[name] = encoded.tobytes()
    return out


def summarise_response(payload: dict[str, Any]) -> dict[str, Any]:
    defects = {d["type"]: d for d in payload["defects"]}
    return {
        "id": payload["id"],
        "class": payload["quality"]["predicted_class"],
        "score": payload["quality"]["score"],
        "probabilities": payload["quality"]["probabilities"],
        "presence": {k: defects[k]["presence"]["probability"] for k in DEFECTS},
        "detected": [k for k in DEFECTS if defects[k]["presence"]["detected"]],
        "severity": {k: defects[k]["severity"]["level"] for k in DEFECTS},
        "disagreements": payload["summary"]["disagreements"],
        "reliability": payload["reliability"]["status"],
        "outside_features": len(payload["reliability"]["features_outside_training_range"]),
        "regional_flags": sorted({f["rule"] for f in (payload["regions"] or {"flags": []})["flags"]}),
        "image": {k: payload["image"][k] for k in ("format", "width", "height", "stored_width", "stored_height",
                                                   "exif_orientation", "analysis_width", "analysis_height")},
        "processing_time_ms": payload["processing_time_ms"],
    }


def history(port: int, analysis_id: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/analyses/{analysis_id}", timeout=30) as response:
        return json.load(response)  # type: ignore[no-any-return]


def max_change(a: dict[str, Any], b: dict[str, Any]) -> float:
    changes = [abs(a["presence"][k] - b["presence"][k]) for k in DEFECTS]
    changes += [abs(a["probabilities"][c] - b["probabilities"][c]) for c in CLASSES]
    return float(max(changes))


def pct(part: int, whole: int) -> str:
    return f"{part} ({100 * part / whole:.0f} %)" if whole else "0"


def quantiles(values: list[float]) -> str:
    q = statistics.quantiles(values, n=20)
    return f"median {statistics.median(values):.0f}, p95 {q[18]:.0f}, max {max(values):.0f}"


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["status"] == 201]
    n = len(ok)
    qualities = [r["file"]["estimated_jpeg_quality"] for r in ok if r["file"]["estimated_jpeg_quality"]]
    out: dict[str, Any] = {
        "images": len(rows), "analysed": n, "rejected": len(rows) - n,
        "formats": Counter(r["file"]["format"] for r in rows),
        "exif_present": sum(1 for r in rows if r["file"]["exif_tags"]),
        "exif_orientation_not_1": sum(1 for r in rows if r["file"]["exif_orientation"] not in (None, 1)),
        "estimated_jpeg_quality": Counter(qualities),
        "dimensions_match": sum(1 for r in ok if (r["result"]["image"]["width"], r["result"]["image"]["height"])
                                == (r["file"]["width"], r["file"]["height"])),
        "history_identical": sum(1 for r in ok if r["history_identical"]),
        "classes": Counter(r["result"]["class"] for r in ok),
        "score_median": statistics.median(r["result"]["score"] for r in ok),
        "detected": Counter(k for r in ok for k in r["result"]["detected"]),
        "no_defect_detected": sum(1 for r in ok if not r["result"]["detected"]),
        "reliability": Counter(r["result"]["reliability"] for r in ok),
        "regional_flags": Counter(k for r in ok for k in r["result"]["regional_flags"]),
        "any_regional_flag": sum(1 for r in ok if r["result"]["regional_flags"]),
        "client_ms": [r["client_ms"] for r in ok], "server_ms": [r["result"]["processing_time_ms"] for r in ok],
        "variants": {},
    }
    for name in ("png", "rotated", "webp", *REENCODE):
        results = [r["variants"][name] for r in ok]
        accepted = [v for v in results if v["status"] == 201]
        entry: dict[str, Any] = {"accepted": len(accepted), "of": len(results)}
        if name in ("png", "rotated", "webp"):
            entry["max_probability_change"] = max(v["max_change_vs_original"] for v in accepted)
            entry["same_class_and_defects"] = sum(1 for v in accepted if v["same_class_and_defects"])
            entry["displayed_size_matches"] = sum(1 for v in accepted if v["displayed_size_matches"])
        else:
            entry["compression_detected"] = sum(1 for v in accepted if "compression" in v["result"]["detected"])
            entry["compression_probability_median"] = statistics.median(
                v["result"]["presence"]["compression"] for v in accepted)
            entry["classes"] = Counter(v["result"]["class"] for v in accepted)
            entry["same_compression_decision_as_original"] = sum(
                1 for r in ok if r["variants"][name]["status"] == 201
                and ("compression" in r["variants"][name]["result"]["detected"])
                == ("compression" in r["result"]["detected"]))
        out["variants"][name] = entry
    return out


def summary_markdown(agg: dict[str, Any], model_version: str) -> str:
    n = agg["analysed"]
    q = agg["estimated_jpeg_quality"]
    lines = [
        "# Production inference on the real phone photographs",
        "",
        f"Generated by `python backend/scripts/real_world_inference.py` for `{model_version}`: each of the "
        f"{agg['images']} photographs in the local, git-ignored `evaluation/real-world/images` was posted to a real "
        "uvicorn server, read back from the history, and compared with controlled variants of itself. The "
        "photographs are not committed and no per-image result is given here. **These photographs have no human "
        "labels**, so this report measures behaviour (formats, orientation, latency, distribution of outputs, "
        "response to known changes), not real-world accuracy.",
        "",
        "## Service behaviour",
        "",
        f"- Analysed: {agg['analysed']} of {agg['images']}; rejected: {agg['rejected']}. Formats: "
        + ", ".join(f"{k} {v}" for k, v in sorted(agg["formats"].items())) + ".",
        f"- EXIF: {agg['exif_present']} files carry any EXIF tag; {agg['exif_orientation_not_1']} have an orientation "
        "other than 1 (the files arrived through WhatsApp, which strips EXIF). Orientation handling was therefore "
        "checked with the `rotated` variant below.",
        f"- Reported dimensions equal the file's: {agg['dimensions_match']} of {n}. History returns the same result "
        f"as the upload response: {agg['history_identical']} of {n}.",
        f"- Latency on this machine, ms: client round trip {quantiles(agg['client_ms'])}; server processing "
        f"{quantiles(agg['server_ms'])}.",
        "",
        "## What the model says",
        "",
        "| Output | Count |",
        "|---|---|",
    ]
    lines += [f"| class {c} | {pct(agg['classes'].get(c, 0), n)} |" for c in CLASSES]
    lines.append(f"| median overall score | {agg['score_median']:.1f} |")
    lines.append(f"| no defect detected | {pct(agg['no_defect_detected'], n)} |")
    lines += [f"| {k} detected | {pct(agg['detected'].get(k, 0), n)} |" for k in DEFECTS]
    lines += [f"| reliability {k} | {pct(agg['reliability'].get(k, 0), n)} |"
              for k in ("supported", "limited", "out_of_distribution")]
    lines.append(f"| any regional \"unusual\" flag | {pct(agg['any_regional_flag'], n)} |")
    lines += [
        "",
        "## Controlled variants (known effect, no labels needed)",
        "",
        "| Variant | Accepted | Expected | Observed |",
        "|---|---|---|---|",
    ]
    for name, label in (("png", "lossless PNG of the decoded pixels"),
                        ("rotated", "PNG stored rotated, EXIF orientation 6"),
                        ("webp", "lossless WebP of the decoded pixels")):
        v = agg["variants"][name]
        lines.append(f"| {label} | {v['accepted']} / {v['of']} | identical prediction | same class and detected "
                     f"defects {v['same_class_and_defects']} / {v['accepted']}; largest probability change "
                     f"{v['max_probability_change']:.2g}; displayed size correct {v['displayed_size_matches']} / "
                     f"{v['accepted']} |")
    for name, (quality, band) in REENCODE.items():
        v = agg["variants"][name]
        expected = ("same compression decision as the original: re-encoding at a higher quality does not remove "
                    "the original's artefacts" if band == "none" else "compression detected")
        lines.append(f"| OpenCV JPEG quality {quality} (training band: {band}) | {v['accepted']} / {v['of']} | "
                     f"{expected} | detected in {pct(v['compression_detected'], v['accepted'])}; same decision as "
                     f"the original {v['same_compression_decision_as_original']} / {v['accepted']}; median "
                     f"probability {v['compression_probability_median']:.2f} |")
    lines += [
        "",
        "## Compression on the originals",
        "",
        "Estimated JPEG quality of the originals (IJG table fit): "
        + ", ".join(f"q{k}: {v}" for k, v in sorted(q.items())) + f". Training bands ({TRAINING_BANDS}, "
        "`ml/configs/dataset.toml`): " + ", ".join(f"{band} {count}" for band, count in jpeg_bands(q).items())
        + ". Images in the gap are a quality the generator never labelled, so the compression head extrapolates "
        "on them.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=ROOT / "evaluation/real-world/images")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/real-world/results_inference")
    parser.add_argument("--summary", type=Path, default=ROOT / "ml/reports/real_world_inference.md")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise SystemExit(f"no images in {args.images}")
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        server = Server(args.port, Path(tmp) / "pixeliq.db")
        try:
            post(args.port, paths[0].read_bytes(), paths[0].name)  # warm-up, not counted
            model_version = ""
            for path in paths:
                status, client_ms, payload = post(args.port, path.read_bytes(), path.name)
                row: dict[str, Any] = {"image": path.name, "file": file_facts(path), "status": status,
                                       "client_ms": client_ms}
                if status != 201:
                    row["error"] = payload
                    rows.append(row)
                    continue
                model_version = payload["model"]["version"]
                result = summarise_response(payload)
                stored = history(args.port, payload["id"])
                row["result"] = result
                row["history_identical"] = stored["quality"] == payload["quality"] and \
                    stored["defects"] == payload["defects"]
                row["variants"] = {}
                for name, data in variants(path).items():
                    v_status, _, v_payload = post(args.port, data, f"{path.stem}_{name}")
                    entry: dict[str, Any] = {"status": v_status}
                    if v_status == 201:
                        v = summarise_response(v_payload)
                        entry["result"] = v
                        entry["max_change_vs_original"] = max_change(result, v)
                        entry["same_class_and_defects"] = (v["class"], v["detected"]) == (result["class"],
                                                                                          result["detected"])
                        entry["displayed_size_matches"] = (v["image"]["width"], v["image"]["height"]) == \
                            (result["image"]["width"], result["image"]["height"])
                    else:
                        entry["error"] = v_payload
                    row["variants"][name] = entry
                rows.append(row)
                print(f"[real-world] {path.name} {result['class']} {result['score']:.1f} {result['detected']}",
                      flush=True)
        finally:
            server.stop()
    agg = aggregate(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "real_world_inference.json").write_text(
        json.dumps({"model_version": model_version, "aggregate": agg, "images": rows}, indent=2, default=dict) + "\n",
        encoding="utf-8", newline="\n")
    args.summary.write_text(summary_markdown(agg, model_version), encoding="utf-8", newline="\n")
    print(f"[real-world] {agg['analysed']} analysed; summary {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

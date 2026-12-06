"""Distribution-shift stress test of the deployed analysis path (validation sources only; never the test split).

    .venv/Scripts/python backend/scripts/stress_test.py [--workers 6]

Starts from the 90 clean validation variants (every label "none") and applies conditions the model never saw
in training:

* **Dead-zone strengths** of trained operators: values between the "none" and "mild" label bands, which the
  generator deliberately never produced (JPEG quality 46-87, small blur, weak noise, small exposure shifts).
  No label is correct there; the test records how the model behaves.
* **Unseen degradation types**: WebP compression, down/up-sampling, vignetting, colour cast, haze, gamma,
  over-sharpening. The model has no head for them.

Every image goes through the real ``Analyzer`` (decode, features, frozen bundle, reliability rule, regional
maps), as an upload would. It also computes reliability (calibration) tables of the presence heads on the
validation split. Writes ``ml/reports/stress_test.md`` and ``.json``. Run from the repository root.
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
from ml.features.preprocessing import PreprocessingConfig  # noqa: E402
from ml.features.schema import schema_fingerprint  # noqa: E402
from ml.training.data import load_splits  # noqa: E402

U8 = NDArray[np.uint8]
DEFECTS = ("blur", "underexposure", "overexposure", "noise", "compression", "corruption")
ECE_BINS = 10


def _png(image: U8) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def _webp(image: U8, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "WEBP", quality=quality, method=4)
    return buffer.getvalue()


def _resample(image: U8, factor: float) -> U8:
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8)


def _vignette(image: U8, corner_gain: float) -> U8:
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / np.sqrt(2)
    gain = 1.0 - (1.0 - corner_gain) * r**2
    linear = deg.srgb_to_linear(image.astype(np.float64) / 255.0) * gain[..., None]
    return np.clip(np.rint(deg.linear_to_srgb(linear) * 255.0), 0, 255).astype(np.uint8)


def _colour_cast(image: U8) -> U8:
    return np.clip(image.astype(np.int16) + np.array([25, 0, -20], dtype=np.int16), 0, 255).astype(np.uint8)


def _haze(image: U8, amount: float) -> U8:
    blended = image.astype(np.float64) * (1.0 - amount) + 200.0 * amount
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _gamma(image: U8, gamma: float) -> U8:
    return np.clip(np.rint(255.0 * (image / 255.0) ** gamma), 0, 255).astype(np.uint8)


def _sharpen(image: U8, amount: float) -> U8:
    blurred = cv2.GaussianBlur(image.astype(np.float64), (0, 0), 2.0)
    return np.clip(np.rint(image + amount * (image - blurred)), 0, 255).astype(np.uint8)


def _pixels(transform: Callable[[U8], U8]) -> Callable[[U8, int], bytes]:
    return lambda image, _seed: _png(transform(image))


def _jpeg(quality: int) -> Callable[[U8, int], bytes]:
    return _pixels(lambda image: deg.jpeg_compression(image, quality))


def _noise(sigma: float) -> Callable[[U8, int], bytes]:
    return lambda image, seed: _png(deg.gaussian_noise(image, sigma, seed))


# name -> (group, description, encoder(image, seed) -> uploaded bytes)
CONDITIONS: dict[str, tuple[str, str, Callable[[U8, int], bytes]]] = {
    "clean": ("reference", "Clean validation variant, unchanged (labels: none)", lambda image, _s: _png(image)),
    "jpeg_q88": ("anchor", "JPEG q88: lowest quality inside the training 'none' band", _jpeg(88)),
    "jpeg_q80": ("dead_zone", "JPEG q80 (dead zone 46-87)", _jpeg(80)),
    "jpeg_q70": ("dead_zone", "JPEG q70 (dead zone)", _jpeg(70)),
    "jpeg_q60": ("dead_zone", "JPEG q60 (dead zone)", _jpeg(60)),
    "jpeg_q50": ("dead_zone", "JPEG q50 (dead zone)", _jpeg(50)),
    "jpeg_q46": ("dead_zone", "JPEG q46 (dead zone, next to mild)", _jpeg(46)),
    "jpeg_q45": ("anchor", "JPEG q45: highest quality inside the training 'mild' band", _jpeg(45)),
    "blur_s0.5": ("dead_zone", "Gaussian blur sigma 0.5 px (dead zone 0.4-1.0)",
                  _pixels(lambda i: deg.gaussian_blur(i, 0.5))),
    "blur_s0.8": ("dead_zone", "Gaussian blur sigma 0.8 px (dead zone)", _pixels(lambda i: deg.gaussian_blur(i, 0.8))),
    "noise_s2": ("dead_zone", "Gaussian noise sigma 2 (dead zone 1-4)", _noise(2.0)),
    "noise_s3.5": ("dead_zone", "Gaussian noise sigma 3.5 (dead zone)", _noise(3.5)),
    "under_0.5ev": ("dead_zone", "Underexposure 0.5 EV (dead zone 0.31-0.7)",
                    _pixels(lambda i: deg.underexpose(i, 0.5))),
    "over_0.5ev": ("dead_zone", "Overexposure 0.5 EV (dead zone 0.31-0.7)", _pixels(lambda i: deg.overexpose(i, 0.5))),
    "webp_q40": ("unseen", "WebP q40 upload (a codec never used in training)", lambda i, _s: _webp(i, 40)),
    "resample_0.5": ("unseen", "Downscale x0.5 then upscale (resampling softness)",
                     _pixels(lambda i: _resample(i, 0.5))),
    "vignette": ("unseen", "Vignetting: corners at 35 % of the light (linear)", _pixels(lambda i: _vignette(i, 0.35))),
    "colour_cast": ("unseen", "Colour cast: R +25, B -20", _pixels(_colour_cast)),
    "haze": ("unseen", "Haze: 40 % blend with light grey (low contrast)", _pixels(lambda i: _haze(i, 0.4))),
    "gamma_1.8": ("unseen", "Gamma 1.8 (darker mid-tones, no clipping)", _pixels(lambda i: _gamma(i, 1.8))),
    "oversharpen": ("unseen", "Unsharp mask, amount 2.5 (halos)", _pixels(lambda i: _sharpen(i, 2.5))),
}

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


def _run(task: tuple[str, str, int]) -> dict[str, Any]:
    condition, path, seed = task
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    data = CONDITIONS[condition][2](image, seed)
    result = _ANALYZER.analyze(data, Path(path).name)
    return {
        "condition": condition,
        "presence": {d.type: d.presence.probability for d in result.defects},
        "detected": {d.type: d.presence.detected for d in result.defects},
        "quality_class": result.quality.predicted_class,
        "quality_score": result.quality.score,
        "reliability": result.reliability.status,
        "outside": len(result.reliability.features_outside_training_range),
        "regional_flags": 0 if result.regions is None else len(result.regions.flags),
    }


def _summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {
        "n": n,
        "detected_rate": {d: round(sum(r["detected"][d] for r in rows) / n, 4) for d in DEFECTS},
        "mean_presence": {d: round(float(np.mean([r["presence"][d] for r in rows])), 4) for d in DEFECTS},
        "any_detected_rate": round(sum(any(r["detected"].values()) for r in rows) / n, 4),
        "quality_class_rate": {q: round(sum(r["quality_class"] == q for r in rows) / n, 4)
                               for q in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")},
        "mean_quality_score": round(float(np.mean([r["quality_score"] for r in rows])), 2),
        "reliability_rate": {s: round(sum(r["reliability"] == s for r in rows) / n, 4)
                             for s in ("supported", "limited", "out_of_distribution")},
        "mean_features_outside": round(float(np.mean([r["outside"] for r in rows])), 2),
        "regional_any_flag_rate": round(sum(r["regional_flags"] > 0 for r in rows) / n, 4),
    }


def reliability_tables(dataset_root: Path) -> dict[str, Any]:
    """Binned predicted vs observed frequency of each presence head on the validation split."""
    from pixeliq.ml.registry import load_release

    bundle = load_release(ROOT / "ml/artifacts/release").bundle
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    validation = data["validation"]
    probabilities = bundle.defect_probabilities(validation.features)
    tables: dict[str, Any] = {}
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    for j, defect in enumerate(bundle.defects):
        truth = np.array([int(s["labels"][defect]) > 0 for s in validation.samples])
        p = probabilities[:, j]
        bins = np.clip(np.digitize(p, edges[1:-1]), 0, ECE_BINS - 1)
        rows, ece = [], 0.0
        for b in range(ECE_BINS):
            mask = bins == b
            if not mask.any():
                continue
            mean_p, observed = float(p[mask].mean()), float(truth[mask].mean())
            ece += mask.mean() * abs(mean_p - observed)
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(mask.sum()),
                         "mean_predicted": round(mean_p, 4), "observed": round(observed, 4)})
        tables[defect] = {"ece": round(float(ece), 4), "bins": rows}
    return tables


def build(dataset_root: Path, workers: int) -> dict[str, Any]:
    data, _ = load_splits(dataset_root, ("validation",), expected_fingerprint=schema_fingerprint())
    clean = [s for s in data["validation"].samples if s["variant_kind"] == "clean"]
    assert clean and all(not any(s["labels"].values()) for s in clean)
    tasks = [(condition, str(dataset_root / s["relative_path"]), int(s["sample_seed"]) % (2**32))
             for condition in CONDITIONS for s in clean]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        results = list(pool.map(_run, tasks, chunksize=4))
    conditions = {}
    for name, (group, description, _) in CONDITIONS.items():
        conditions[name] = {"group": group, "description": description,
                            **_summary([r for r in results if r["condition"] == name])}
    return {
        "builder": "python backend/scripts/stress_test.py",
        "sources": len(clean), "split": "validation (clean variants)", "test_split_used": False,
        "conditions": conditions,
        "validation_reliability": reliability_tables(dataset_root),
    }


def report(stress: dict[str, Any]) -> str:
    c = stress["conditions"]
    lines = [
        "# Stress test: distribution shift and calibration",
        "",
        f"Generated by `{stress['builder']}`. {stress['sources']} clean validation images (every label none), "
        "each put through every condition below and analysed by the deployed `Analyzer` (decode, features, "
        "frozen model, reliability rule, regional maps). The test split was not used.",
        "",
        "- *dead_zone*: strengths of trained operators between the training 'none' and 'mild' bands, never "
        "generated, so no label is right or wrong there. *anchor*: the nearest strengths that training did "
        "contain. *unseen*: degradation types with no head in the model.",
        "- Rates are shares of the images. Presence decisions use the frozen thresholds.",
        "",
        "## Presence heads: share of images detected",
        "",
        "| Condition | Group | " + " | ".join(DEFECTS) + " | any |",
        "|---|---|" + "---|" * (len(DEFECTS) + 1),
    ]
    for name, row in c.items():
        lines.append(f"| {name} | {row['group']} | " + " | ".join(f"{row['detected_rate'][d]:.0%}" for d in DEFECTS)
                     + f" | {row['any_detected_rate']:.0%} |")
    lines += ["", "## Quality, reliability status and regional flags", "",
              "| Condition | Description | Mean score | ACCEPTABLE / DEGRADED / DEFECTIVE | supported / limited / "
              "out of distribution | Mean features outside range | Regional flag |", "|---|---|---|---|---|---|---|"]
    for name, row in c.items():
        q, r = row["quality_class_rate"], row["reliability_rate"]
        lines.append(f"| {name} | {row['description']} | {row['mean_quality_score']:.1f} | "
                     f"{q['ACCEPTABLE']:.0%} / {q['DEGRADED']:.0%} / {q['DEFECTIVE']:.0%} | "
                     f"{r['supported']:.0%} / {r['limited']:.0%} / {r['out_of_distribution']:.0%} | "
                     f"{row['mean_features_outside']:.1f} | {row['regional_any_flag_rate']:.0%} |")
    lines += ["", "## Compression head across JPEG quality (mean calibrated probability)", "",
              "| Quality | " + " | ".join(n for n in c if n.startswith("jpeg_")) + " |",
              "|---|" + "---|" * sum(n.startswith("jpeg_") for n in c),
              "| P(compression) | " + " | ".join(f"{c[n]['mean_presence']['compression']:.3f}"
                                              for n in c if n.startswith("jpeg_")) + " |",
              "", "## Presence calibration on the validation split", "",
              f"{ECE_BINS} equal-width bins of the calibrated probability; *observed* = share of images in the bin "
              "with the defect. Validation took part in choosing the calibrator, so this is optimistic; the test "
              "split figures for the frozen model are in `ml/reports/test_evaluation_2.md`.", ""]
    for defect, table in stress["validation_reliability"].items():
        cells = ", ".join(f"{b['bin']}: {b['mean_predicted']:.2f} vs {b['observed']:.2f} (n={b['n']})"
                          for b in table["bins"])
        lines.append(f"- **{defect}** (ECE {table['ece']:.3f}): {cells}")
    return "\n".join(line.rstrip() for line in lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "ml/datasets")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/stress_test")
    args = parser.parse_args(argv)
    stress = build(args.dataset_root, args.workers)
    args.output.with_suffix(".json").write_text(json.dumps(stress, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text(report(stress), encoding="utf-8", newline="\n")
    print(f"[stress] wrote {args.output.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

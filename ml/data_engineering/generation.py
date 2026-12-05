"""Deterministic generation of degraded variants from prepared, already-split source images.

Per source, variants are laid out in a fixed order (``variant_layout``). Each variant draws all of its
random choices from ``default_rng(sample_seed)`` where ``sample_seed`` is derived from
``(master_seed, source_id, variant_index)``; adding or removing other sources never changes it.

Operations are applied in a physical order (optics -> exposure -> sensor noise -> encoding), and each
one is verified to have had a measurable effect. Samples that fail verification are skipped and
recorded, never relabelled.
"""

from __future__ import annotations

import hashlib
import math
import os
import platform
import shutil
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import PIL

from .config import OPERATIONS, config_fingerprint
from .degradations import apply_operation
from .fileio import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl
from .labeling import (
    PHOTOMETRIC_DEFECTS,
    SEVERITY_NAMES,
    LabelError,
    defects_present,
    labels_from_operations,
    overall_quality,
    severity_from_value,
)
from .measurements import damaged_fraction, gray, laplacian_variance, psnr
from .metadata import sample_id_for
from .source_loader import write_image

COMPOUND_GROUPS: tuple[str, ...] = ("blur", "exposure", "noise", "compression")
TRUNCATION_JPEG_QUALITY = 92
BLOCK_SIZE = 32
BAND_FILLS: tuple[str, ...] = ("black", "gray", "garbage")


class GenerationError(RuntimeError):
    """Raised when generation cannot proceed safely (e.g. fingerprint mismatch)."""


class VerificationError(Exception):
    def __init__(self, reason: str, details: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details


# --------------------------------------------------------------------------- planning

def derive_seed(master_seed: int, source_id: str, variant_index: int) -> int:
    digest = hashlib.sha256(f"{master_seed}:{source_id}:{variant_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def variant_layout(cfg: dict[str, Any]) -> list[tuple[str, str | None]]:
    v = cfg["variants"]
    layout: list[tuple[str, str | None]] = []
    layout += [("clean", None)] * v["clean"]
    layout += [("benign", None)] * v["benign"]
    for _ in range(v["single_per_defect"]):
        layout += [("single", defect) for defect in PHOTOMETRIC_DEFECTS]
    layout += [("corruption", None)] * v["corruption"]
    layout += [("pair", None)] * v["pairs"]
    layout += [("compound", None)] * v["compound"]
    return layout


def sample_band_value(band: dict[str, Any], severity: int, rng: np.random.Generator) -> float | int:
    low, high = band[SEVERITY_NAMES[severity]]
    if "sample_max" in band:
        high = min(float(high), float(band["sample_max"]))
    if band["dtype"] == "int":
        return int(rng.integers(int(low), int(high)))
    value = math.floor(float(rng.uniform(float(low), float(high))) * 1e4) / 1e4
    return max(float(low), value)


def _choose_operation(defect: str, rng: np.random.Generator, cfg: dict[str, Any]) -> str:
    weights = cfg["operations"][defect]
    names: list[str] = sorted(weights)
    probabilities = np.array([float(weights[n]) for n in names])
    return names[int(rng.choice(len(names), p=probabilities / probabilities.sum()))]


def _sub_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def build_operation(op: str, severity: int, rng: np.random.Generator, cfg: dict[str, Any]) -> dict[str, Any]:
    """Sample the parameters of ``op`` inside the band of ``severity``."""
    defect, band_key = OPERATIONS[op]
    band = cfg["bands"][band_key]
    value = sample_band_value(band, severity, rng)
    params: dict[str, Any]
    if op == "motion_blur":
        params = {"length": value, "angle_deg": round(float(rng.uniform(0.0, 180.0)), 2)}
    elif op in ("gaussian_noise", "salt_pepper_noise"):
        params = {band["param"]: value, "seed": _sub_seed(rng)}
    elif op == "jpeg_truncation":
        params = {"target_fraction": value, "quality": TRUNCATION_JPEG_QUALITY,
                  "keep_fraction": round(1.0 - float(value), 4)}
    elif op == "block_shuffle":
        params = {"target_fraction": value, "block": BLOCK_SIZE, "seed": _sub_seed(rng)}
    elif op == "band_loss":
        params = {"target_fraction": value, "bands": int(rng.integers(1, 4)),
                  "fill": BAND_FILLS[int(rng.integers(0, len(BAND_FILLS)))], "seed": _sub_seed(rng)}
    elif op == "channel_dropout":
        params = {"target_fraction": value, "channel": int(rng.integers(0, 3)), "seed": _sub_seed(rng)}
    else:
        params = {band["param"]: value}
    if defect == "corruption":
        # Severity is decided after application, from the measured damaged area.
        return {"op": op, "defect": defect, "params": params, "severity": None,
                "label_basis": "measured_damaged_fraction", "measured": {}}
    level = severity_from_value(float(value), band)
    return {"op": op, "defect": defect, "params": params, "severity": level,
            "label_basis": "parameter_band", "measured": {}}


def _ordered(defect_severities: list[tuple[str, int]]) -> list[tuple[str, int]]:
    return sorted(defect_severities, key=lambda item: PHOTOMETRIC_DEFECTS.index(item[0]))


def plan_variant(kind: str, defect: str | None, rng: np.random.Generator, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    levels = [int(level) for level in cfg["variants"].get("severity_levels", [1, 2, 3])]
    if kind == "clean":
        return []
    if kind == "benign":
        benign = cfg["benign"]
        ops: list[dict[str, Any]] = []
        if float(rng.random()) < float(benign["hflip_probability"]):
            ops.append({"op": "hflip", "defect": None, "params": {}, "severity": None,
                        "label_basis": None, "measured": {}})
        stops = math.floor(float(rng.uniform(0.0, float(benign["exposure_stops_max"]))) * 1e4) / 1e4
        exposure_op = "underexpose" if float(rng.random()) < 0.5 else "overexpose"
        band = cfg["bands"][OPERATIONS[exposure_op][1]]
        ops.append({"op": exposure_op, "defect": OPERATIONS[exposure_op][0], "params": {"stops": stops},
                    "severity": severity_from_value(stops, band), "label_basis": "parameter_band",
                    "measured": {}})
        low, high = benign["jpeg_quality"]
        quality = int(rng.integers(int(low), int(high)))
        ops.append({"op": "jpeg_compression", "defect": "compression", "params": {"quality": quality},
                    "severity": severity_from_value(quality, cfg["bands"]["jpeg_quality"]),
                    "label_basis": "parameter_band", "measured": {}})
        return ops
    if kind == "single":
        assert defect is not None
        severity = levels[int(rng.integers(0, len(levels)))]
        return [build_operation(_choose_operation(defect, rng, cfg), severity, rng, cfg)]
    if kind == "corruption":
        severity = levels[int(rng.integers(0, len(levels)))]
        return [build_operation(_choose_operation("corruption", rng, cfg), severity, rng, cfg)]
    if kind == "pair":
        candidates = cfg["variants"]["pair_candidates"]
        pair = candidates[int(rng.integers(0, len(candidates)))]
        chosen = _ordered([(d, levels[int(rng.integers(0, len(levels)))]) for d in pair])
        return [build_operation(_choose_operation(d, rng, cfg), s, rng, cfg) for d, s in chosen]
    if kind == "compound":
        count = int(cfg["variants"]["compound_defect_count"])
        severities = [int(s) for s in cfg["variants"]["compound_severities"]]
        groups = [COMPOUND_GROUPS[int(i)] for i in sorted(rng.choice(len(COMPOUND_GROUPS), count, replace=False))]
        selection: list[tuple[str, int]] = []
        for group in groups:
            d = group
            if group == "exposure":
                d = "underexposure" if float(rng.random()) < 0.5 else "overexposure"
            selection.append((d, severities[int(rng.integers(0, len(severities)))]))
        return [build_operation(_choose_operation(d, rng, cfg), s, rng, cfg) for d, s in _ordered(selection)]
    raise ValueError(f"unknown variant kind {kind!r}")


# --------------------------------------------------------------------------- verification

def _round(value: float) -> float | None:
    return None if not math.isfinite(value) else round(float(value), 4)


def measure_and_verify(op: dict[str, Any], before: np.ndarray, after: np.ndarray,
                       reference: np.ndarray | None, cfg: dict[str, Any]) -> dict[str, Any]:
    """Measure the effect of one operation; raise VerificationError if it is not as intended."""
    v = cfg["verification"]
    defect = op["defect"]
    name = op["op"]
    severity = op["severity"]
    measured: dict[str, Any] = {}
    if defect is None:
        return measured
    if defect == "corruption":
        assert reference is not None
        fraction = damaged_fraction(reference, after, cell=int(v["corruption_cell_size"]),
                                    threshold=float(v["corruption_cell_threshold"]))
        measured["damaged_fraction"] = round(fraction, 4)
        try:
            level = severity_from_value(measured["damaged_fraction"], cfg["bands"]["corruption_area"])
        except LabelError as exc:
            raise VerificationError("corruption_damage_between_bands", measured) from exc
        if level == 0:
            raise VerificationError("corruption_damage_insufficient", measured)
        op["severity"] = level
        return measured
    luma_before, luma_after = gray(before), gray(after)
    if defect == "blur":
        ratio = laplacian_variance(luma_after) / max(laplacian_variance(luma_before), 1e-9)
        measured["sharpness_ratio"] = _round(ratio)
        if severity and ratio > float(v["blur_max_sharpness_ratio"]):
            raise VerificationError("blur_ineffective", measured)
    elif defect == "underexposure":
        ratio = float(luma_after.mean()) / max(float(luma_before.mean()), 1e-9)
        measured["luminance_ratio"] = _round(ratio)
        if severity and ratio > float(v["underexposure_max_luminance_ratio"]):
            raise VerificationError("underexposure_ineffective", measured)
    elif defect == "overexposure":
        gain = float(luma_after.mean()) - float(luma_before.mean())
        measured["luminance_gain"] = _round(gain)
        measured["highlight_clip_fraction"] = _round(float((luma_after >= 253).mean()))
        if severity and gain < float(v["overexposure_min_luminance_gain"]):
            raise VerificationError("overexposure_ineffective", measured)
    elif defect == "noise":
        if name == "gaussian_noise":
            residual = float((after.astype(np.float64) - before.astype(np.float64)).std())
            ratio = residual / float(op["params"]["sigma"])
            measured["residual_std"] = _round(residual)
        else:
            changed = float(np.any(after != before, axis=2).mean())
            ratio = changed / float(op["params"]["density"])
            measured["changed_pixel_fraction"] = _round(changed)
        measured["residual_ratio"] = _round(ratio)
        if severity and ratio < float(v["noise_min_residual_ratio"]):
            raise VerificationError("noise_ineffective", measured)
    elif defect == "compression":
        value = psnr(before, after)
        measured["psnr_db"] = _round(value)
        if severity and value > float(v["compression_max_psnr_db"]):
            raise VerificationError("compression_ineffective", measured)
    return measured


def execute_operations(source: np.ndarray, ops: list[dict[str, Any]], cfg: dict[str, Any]) -> np.ndarray:
    image = source
    for op in ops:
        output, reference = apply_operation(image, op["op"], op["params"])
        if output.shape != image.shape or output.dtype != np.uint8:
            raise VerificationError("shape_or_dtype_changed", {"op": op["op"]})
        op["measured"] = measure_and_verify(op, image, output, reference, cfg)
        image = output
    return image


# --------------------------------------------------------------------------- per-source worker

def _load_prepared(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise GenerationError(f"cannot read prepared source {path}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def generate_for_source(task: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate (or reuse) every variant of one source. Runs in a worker process."""
    cv2.setNumThreads(1)
    cfg: dict[str, Any] = task["config"]
    source: dict[str, Any] = task["source"]
    root = Path(task["dataset_root"])
    previous: dict[str, dict[str, Any]] = task["previous"]
    output_format = str(cfg["dataset"]["output_format"])
    master_seed = int(cfg["dataset"]["master_seed"])
    source_image: np.ndarray | None = None
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for variant_index, (kind, defect) in enumerate(variant_layout(cfg)):
        sample_id = sample_id_for(source["source_id"], variant_index)
        relative = f"generated/{source['split']}/{sample_id}.{output_format}"
        path = root / relative
        prior = previous.get(sample_id)
        if prior is not None and path.is_file() and sha256_file(path) == prior["file_sha256"]:
            records.append(prior)
            continue
        if source_image is None:
            source_image = _load_prepared(root / source["prepared_path"])
        seed = derive_seed(master_seed, source["source_id"], variant_index)
        rng = np.random.default_rng(seed)
        ops = plan_variant(kind, defect, rng, cfg)
        try:
            image = execute_operations(source_image, ops, cfg)
        except VerificationError as failure:
            skipped.append({"sample_id": sample_id, "source_id": source["source_id"], "split": source["split"],
                            "variant_index": variant_index, "variant_kind": kind, "reason": failure.reason,
                            "details": failure.details, "operations": ops, "sample_seed": seed})
            path.unlink(missing_ok=True)
            continue
        labels = labels_from_operations(ops)
        digest, size = write_image(path, image, output_format)
        records.append({
            "sample_id": sample_id,
            "source_id": source["source_id"],
            "group_id": source["group_id"],
            "source_dataset": source["source_dataset"],
            "source_original_id": source["original_id"],
            "source_filename": source["original_filename"],
            "source_license": source["license"],
            "source_license_url": source["license_url"],
            "source_attribution": source["attribution"],
            "split": source["split"],
            "variant_index": variant_index,
            "variant_kind": kind,
            "operations": ops,
            "labels": labels,
            "defects_present": defects_present(labels),
            "overall_quality": overall_quality(labels),
            "master_seed": master_seed,
            "sample_seed": seed,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "image_format": output_format.upper(),
            "file_size_bytes": size,
            "file_sha256": digest,
            "relative_path": relative,
            "verification": {"status": "passed", "psnr_vs_source_db": _round(psnr(source_image, image))},
            "generator_version": str(cfg["dataset"]["generator_version"]),
            "config_sha256": task["config_sha256"],
        })
    return records, skipped


# --------------------------------------------------------------------------- orchestration

def library_versions() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "pillow": PIL.__version__}


def run_generation(dataset_root: Path, cfg: dict[str, Any], *, workers: int = 1, force: bool = False,
                   limit_sources: int | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    manifests = dataset_root / "manifests"
    sources_path = manifests / "sources.jsonl"
    if not sources_path.is_file():
        raise GenerationError(f"{sources_path} not found: run prepare_dataset first")
    sources = sorted(read_jsonl(sources_path), key=lambda s: s["source_id"])
    if any(not s.get("split") for s in sources):
        raise GenerationError("sources manifest has sources without a split")
    if limit_sources is not None:
        sources = sources[:limit_sources]
    cfg_sha = config_fingerprint(cfg)
    fingerprint = sha256_json({"config_sha256": cfg_sha, "sources_sha256": sha256_file(sources_path)})
    state_path = manifests / "generation_state.json"
    samples_path = manifests / "samples.jsonl"
    previous: dict[str, dict[str, Any]] = {}
    if state_path.is_file():
        state = read_json(state_path)
        if state.get("fingerprint") != fingerprint:
            if not force:
                raise GenerationError(
                    "existing generated data was produced from a different configuration or source manifest; "
                    "re-run with --force to discard it")
            log("[generate] fingerprint changed and --force given: removing previous generated data")
            shutil.rmtree(dataset_root / "generated", ignore_errors=True)
            samples_path.unlink(missing_ok=True)
        elif samples_path.is_file():
            previous = {r["sample_id"]: r for r in read_jsonl(samples_path)}
    elif force:
        shutil.rmtree(dataset_root / "generated", ignore_errors=True)

    started = datetime.now(tz=UTC).isoformat()
    tasks = [{"config": cfg, "config_sha256": cfg_sha, "source": s, "dataset_root": str(dataset_root),
              "previous": {k: r for k, r in previous.items() if r["source_id"] == s["source_id"]}}
             for s in sources]
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if workers <= 1:
        results = map(generate_for_source, tasks)
        for index, (recs, skips) in enumerate(results, start=1):
            records += recs
            skipped += skips
            if index % 50 == 0:
                log(f"[generate] {index}/{len(tasks)} sources")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, (recs, skips) in enumerate(pool.map(generate_for_source, tasks, chunksize=4), start=1):
                records += recs
                skipped += skips
                if index % 50 == 0:
                    log(f"[generate] {index}/{len(tasks)} sources")

    records.sort(key=lambda r: r["sample_id"])
    skipped.sort(key=lambda r: r["sample_id"])
    keep = {(dataset_root / r["relative_path"]).resolve() for r in records}
    generated_dir = dataset_root / "generated"
    removed = 0
    if generated_dir.is_dir() and limit_sources is None:
        for file in generated_dir.rglob("*"):
            if file.is_file() and file.resolve() not in keep:
                file.unlink()
                removed += 1
    write_jsonl(samples_path, records)
    write_jsonl(manifests / "skipped_samples.jsonl", skipped)
    reused = sum(1 for r in records if r["sample_id"] in previous)
    state = {
        "fingerprint": fingerprint,
        "config_sha256": cfg_sha,
        "sources_manifest_sha256": sha256_file(sources_path),
        "samples_manifest_sha256": sha256_file(samples_path),
        "generator_version": cfg["dataset"]["generator_version"],
        "started_at": started,
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "sources_processed": len(sources),
        "limit_sources": limit_sources,
        "samples_written": len(records),
        "samples_reused": reused,
        "samples_skipped": len(skipped),
        "stale_files_removed": removed,
        "workers": workers,
        "cpu_count": os.cpu_count(),
        "libraries": library_versions(),
    }
    write_json(state_path, state)
    return state

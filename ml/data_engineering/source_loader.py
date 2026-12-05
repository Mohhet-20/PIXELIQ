"""Source-image ingestion: discovery, validation, screening, de-duplication and canonical preparation.

A *source directory* is any local folder of images. An optional ``metadata.jsonl`` sidecar in that
folder supplies provenance per file (keys: ``file`` (path relative to the folder, POSIX separators),
``original_id``, ``license``, ``license_url``, ``attribution``, ``group``). Without a sidecar the
licence is recorded as ``"unspecified"`` and each image is its own group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .fileio import iter_jsonl, sha256_bytes, sha256_file
from .image_validator import ImageDecodeError, check_image_bytes, decode_rgb
from .measurements import (
    clip_fractions,
    difference_hash,
    gray,
    hamming64,
    is_grayscale,
    laplacian_variance,
    noise_sigma,
    noise_sigma_flat,
    resize_long_side,
    tile_laplacian_variance,
)

CANDIDATE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
SIDECAR_NAME = "metadata.jsonl"
UNSPECIFIED_LICENSE = "unspecified"


@dataclass(frozen=True)
class SourceCandidate:
    path: Path
    relative_path: str
    source_dataset: str
    original_id: str
    license: str
    license_url: str | None
    attribution: str | None
    group: str | None


@dataclass
class PrepareResult:
    accepted: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


def discover_sources(source_dir: Path, dataset_name: str) -> list[SourceCandidate]:
    """List candidate image files (sorted, deterministic) with sidecar provenance when present."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source directory not found: {source_dir}")
    sidecar: dict[str, dict[str, Any]] = {}
    sidecar_path = source_dir / SIDECAR_NAME
    if sidecar_path.is_file():
        for entry in iter_jsonl(sidecar_path):
            sidecar[str(entry["file"])] = entry
    candidates: list[SourceCandidate] = []
    for path in sorted(p for p in source_dir.rglob("*") if p.is_file()):
        if path.suffix.lower() not in CANDIDATE_EXTENSIONS:
            continue
        relative = path.relative_to(source_dir).as_posix()
        info = sidecar.get(relative, {})
        candidates.append(
            SourceCandidate(
                path=path,
                relative_path=relative,
                source_dataset=dataset_name,
                original_id=str(info.get("original_id", relative)),
                license=str(info.get("license") or UNSPECIFIED_LICENSE),
                license_url=info.get("license_url"),
                attribution=info.get("attribution"),
                group=info.get("group"),
            )
        )
    return candidates


def screening_stats(image: np.ndarray) -> dict[str, float | bool]:
    luma = gray(image)
    shadow, highlight = clip_fractions(luma)
    return {
        "mean_luminance": round(float(luma.mean()), 4),
        "shadow_clip_fraction": round(shadow, 6),
        "highlight_clip_fraction": round(highlight, 6),
        "laplacian_variance": round(laplacian_variance(luma), 4),
        "max_tile_sharpness": round(float(tile_laplacian_variance(luma).max()), 4),
        "noise_sigma_global": round(noise_sigma(luma), 4),
        "noise_sigma_flat": round(noise_sigma_flat(luma), 4),
        "is_grayscale": is_grayscale(image),
    }


def screening_failures(stats: dict[str, float | bool], width: int, height: int, cfg: dict[str, Any]) -> list[str]:
    s = cfg["screening"]
    reasons: list[str] = []
    if min(width, height) < s["min_short_side"]:
        reasons.append("short_side_too_small")
    if max(width, height) / min(width, height) > s["max_aspect_ratio"]:
        reasons.append("aspect_ratio_too_extreme")
    if not s["min_mean_luminance"] <= float(stats["mean_luminance"]) <= s["max_mean_luminance"]:
        reasons.append("mean_luminance_out_of_range")
    if float(stats["shadow_clip_fraction"]) > s["max_shadow_clip_fraction"]:
        reasons.append("shadow_clipping")
    if float(stats["highlight_clip_fraction"]) > s["max_highlight_clip_fraction"]:
        reasons.append("highlight_clipping")
    if float(stats["max_tile_sharpness"]) < s["min_max_tile_sharpness"]:
        reasons.append("insufficient_sharpness")
    if float(stats["noise_sigma_flat"]) > s["max_noise_sigma"]:
        reasons.append("excessive_noise")
    if s.get("reject_grayscale", False) and bool(stats["is_grayscale"]):
        reasons.append("grayscale")
    return reasons


def _encode_lossless(image: np.ndarray, output_format: str) -> bytes:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if output_format == "png":
        ok, buffer = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    elif output_format == "webp":
        ok, buffer = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])
    else:
        raise ValueError(f"unsupported output format {output_format!r}")
    if not ok:
        raise RuntimeError("image encoding failed")
    return bytes(buffer.tobytes())


def write_image(path: Path, image: np.ndarray, output_format: str) -> tuple[str, int]:
    """Losslessly encode and write ``image``; skip rewriting identical bytes. Returns (sha256, size)."""
    data = _encode_lossless(image, output_format)
    digest = sha256_bytes(data)
    if not (path.is_file() and path.stat().st_size == len(data) and sha256_file(path) == digest):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return digest, len(data)


def prepare_sources(candidates: list[SourceCandidate], cfg: dict[str, Any], prepared_dir: Path,
                    relative_to: Path) -> PrepareResult:
    """Validate, screen, de-duplicate and canonicalise candidates. Splits are assigned separately."""
    result = PrepareResult()
    src_cfg = cfg["sources"]
    long_side = int(cfg["dataset"]["canonical_long_side"])
    output_format = str(cfg["dataset"]["output_format"])
    near_dup = int(cfg["screening"]["near_duplicate_hamming"])
    seen_sha: dict[str, str] = {}
    kept_hashes: list[tuple[int, str]] = []

    def reject(candidate: SourceCandidate, reason: str, **extra: Any) -> None:
        result.rejected.append({"file": candidate.relative_path, "source_dataset": candidate.source_dataset,
                                "original_id": candidate.original_id, "reason": reason, **extra})

    for candidate in candidates:
        try:
            data = candidate.path.read_bytes()
        except OSError as exc:
            reject(candidate, "unreadable_file", detail=str(exc))
            continue
        digest = sha256_bytes(data)
        if digest in seen_sha:
            reject(candidate, "duplicate_bytes", duplicate_of=seen_sha[digest])
            continue
        source_id = f"src_{digest[:16]}"
        seen_sha[digest] = source_id
        check = check_image_bytes(data, allowed_formats=tuple(src_cfg["allowed_formats"]),
                                  max_pixels=int(src_cfg["max_image_pixels"]), min_dimension=1,
                                  max_file_bytes=int(src_cfg["max_file_bytes"]))
        if not check.ok:
            reject(candidate, check.reason or "invalid_image", detail="; ".join(check.notes) or None)
            continue
        try:
            original = decode_rgb(data, max_pixels=int(src_cfg["max_image_pixels"]))
        except ImageDecodeError as exc:
            reject(candidate, "decode_failed", detail=str(exc))
            continue
        orig_h, orig_w = original.shape[:2]
        if max(orig_h, orig_w) < long_side:
            reject(candidate, "long_side_too_small", width=orig_w, height=orig_h)
            continue
        canonical = resize_long_side(original, long_side)
        height, width = canonical.shape[:2]
        stats = screening_stats(canonical)
        failures = screening_failures(stats, width, height, cfg)
        if failures:
            reject(candidate, failures[0], all_reasons=failures, screening=stats)
            continue
        dhash = difference_hash(canonical)
        duplicate = next((sid for h, sid in kept_hashes if hamming64(h, dhash) <= near_dup), None)
        if duplicate is not None:
            reject(candidate, "near_duplicate", duplicate_of=duplicate)
            continue
        kept_hashes.append((dhash, source_id))
        out_path = prepared_dir / f"{source_id}.{output_format}"
        prepared_sha, _ = write_image(out_path, canonical, output_format)
        result.accepted.append({
            "source_id": source_id,
            "group_id": str(candidate.group) if candidate.group else source_id,
            "source_dataset": candidate.source_dataset,
            "original_id": candidate.original_id,
            "original_filename": candidate.path.name,
            "license": candidate.license,
            "license_url": candidate.license_url,
            "attribution": candidate.attribution,
            "original_sha256": digest,
            "original_format": str(check.format),
            "original_width": orig_w,
            "original_height": orig_h,
            "prepared_path": out_path.relative_to(relative_to).as_posix(),
            "prepared_sha256": prepared_sha,
            "width": width,
            "height": height,
            "dhash": f"{dhash:016x}",
            "screening": stats,
            "split": "",
        })
    return result

"""Automated dataset validation.

Every check yields ``pass``, ``warn`` or ``fail`` with a count and up to 10 examples. Any ``fail`` makes
the dataset invalid (non-zero exit code in the CLI). Checks recompute labels and severities from the
recorded operations and the config, so a manifest that disagrees with the labelling rules fails.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import OPERATIONS, ConfigError, validate_config
from .fileio import read_jsonl, sha256_bytes
from .generation import derive_seed, variant_layout
from .image_validator import check_image_bytes, decode_rgb
from .labeling import (
    DEFECTS,
    OVERALL_CLASSES,
    SEVERITY_NAMES,
    LabelError,
    defects_present,
    labels_from_operations,
    overall_quality,
    severity_from_value,
)
from .measurements import hamming64
from .metadata import SPLITS, sample_record_errors, source_record_errors
from .splitting import find_leakage

REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "gaussian_blur": ("sigma",),
    "motion_blur": ("length", "angle_deg"),
    "defocus_blur": ("radius",),
    "underexpose": ("stops",),
    "overexpose": ("stops",),
    "gaussian_noise": ("sigma", "seed"),
    "salt_pepper_noise": ("density", "seed"),
    "jpeg_compression": ("quality",),
    "jpeg_truncation": ("target_fraction", "quality", "keep_fraction"),
    "block_shuffle": ("target_fraction", "block", "seed"),
    "band_loss": ("target_fraction", "bands", "fill", "seed"),
    "channel_dropout": ("target_fraction", "channel", "seed"),
    "hflip": (),
}
MAX_EXAMPLES = 10


@dataclass
class CheckResult:
    name: str
    status: str
    description: str
    count: int = 0
    examples: list[str] = field(default_factory=list)


def _result(name: str, description: str, problems: list[str], *, warn_only: bool = False) -> CheckResult:
    status = "pass" if not problems else ("warn" if warn_only else "fail")
    return CheckResult(name, status, description, len(problems), problems[:MAX_EXAMPLES])


# --------------------------------------------------------------------------- operation checks

def operation_problems(record: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    sid = record["sample_id"]
    problems: list[str] = []
    for index, op in enumerate(record["operations"]):
        name = op["op"]
        where = f"{sid} op[{index}] {name}"
        if name not in REQUIRED_PARAMS:
            problems.append(f"{where}: unknown operation")
            continue
        missing = [p for p in REQUIRED_PARAMS[name] if p not in op["params"]]
        if missing:
            problems.append(f"{where}: missing params {missing}")
            continue
        if name == "hflip":
            if op["defect"] is not None or op["severity"] is not None:
                problems.append(f"{where}: geometric operation must not carry a defect or severity")
            continue
        defect, band_key = OPERATIONS[name]
        if op["defect"] != defect:
            problems.append(f"{where}: defect {op['defect']!r} != registry {defect!r}")
            continue
        band = cfg["bands"][band_key]
        try:
            if defect == "corruption":
                measured = op["measured"].get("damaged_fraction")
                if measured is None:
                    problems.append(f"{where}: missing measured damaged_fraction")
                    continue
                expected = severity_from_value(float(measured), band)
                target = float(op["params"]["target_fraction"])
                severity_from_value(target, band)  # target must itself lie inside a band
                if not 0.0 < target < 1.0:
                    problems.append(f"{where}: target_fraction {target} outside (0, 1)")
            else:
                expected = severity_from_value(float(op["params"][band["param"]]), band)
        except LabelError as exc:
            problems.append(f"{where}: {exc}")
            continue
        if op["severity"] != expected:
            problems.append(f"{where}: severity {op['severity']} but rule gives {expected}")
        if name == "jpeg_compression" and not 1 <= int(op["params"]["quality"]) <= 100:
            problems.append(f"{where}: quality out of 1..100")
    return problems


def variant_structure_problems(record: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    sid, kind, ops = record["sample_id"], record["variant_kind"], record["operations"]
    labelled = [op for op in ops if op["defect"] is not None]
    layout = variant_layout(cfg)
    index = record["variant_index"]
    if not 0 <= index < len(layout):
        return [f"{sid}: variant_index {index} outside layout of {len(layout)}"]
    if layout[index][0] != kind:
        return [f"{sid}: variant_kind {kind!r} but layout expects {layout[index][0]!r}"]
    if kind == "clean" and ops:
        return [f"{sid}: clean variant has operations"]
    if kind == "benign" and any(op["severity"] != 0 for op in labelled):
        return [f"{sid}: benign variant has a non-zero severity"]
    if kind == "single" and (len(labelled) != 1 or labelled[0]["defect"] != layout[index][1]):
        return [f"{sid}: single variant must contain exactly one {layout[index][1]!r} operation"]
    if kind == "corruption" and (len(labelled) != 1 or labelled[0]["defect"] != "corruption"):
        return [f"{sid}: corruption variant must contain exactly one corruption operation"]
    if kind == "pair" and len({op["defect"] for op in labelled}) != 2:
        return [f"{sid}: pair variant must contain two distinct defects"]
    if kind == "compound" and len({op["defect"] for op in labelled}) != int(cfg["variants"]["compound_defect_count"]):
        return [f"{sid}: compound variant has the wrong number of defects"]
    if kind in ("pair", "compound") and any(op["defect"] == "corruption" for op in labelled):
        return [f"{sid}: {kind} variant must not contain corruption"]
    return []


# --------------------------------------------------------------------------- file checks (parallel)

def _check_sample_file(args: tuple[str, dict[str, Any], tuple[str, ...]]) -> list[str]:
    root, record, allowed = args
    sid = record["sample_id"]
    path = Path(root) / record["relative_path"]
    if not path.is_file():
        return [f"{sid}: missing file {record['relative_path']}"]
    data = path.read_bytes()
    problems: list[str] = []
    if len(data) != record["file_size_bytes"]:
        problems.append(f"{sid}: size {len(data)} != manifest {record['file_size_bytes']}")
    if sha256_bytes(data) != record["file_sha256"]:
        problems.append(f"{sid}: sha256 mismatch")
    check = check_image_bytes(data, allowed_formats=allowed, max_pixels=50_000_000, min_dimension=1)
    if not check.ok:
        return [*problems, f"{sid}: unreadable or unexpected format ({check.reason}; sniffed {check.format})"]
    if check.format != record["image_format"]:
        problems.append(f"{sid}: format {check.format} != manifest {record['image_format']}")
    if (check.width, check.height) != (record["width"], record["height"]):
        problems.append(f"{sid}: dimensions {check.width}x{check.height} != manifest")
    image = decode_rgb(data, max_pixels=50_000_000)
    if float(image.std()) == 0.0:
        problems.append(f"{sid}: image is constant (corrupt output)")
    return problems


def _check_files(root: Path, records: list[dict[str, Any]], allowed: tuple[str, ...], workers: int) -> list[str]:
    tasks = [(str(root), r, allowed) for r in records]
    problems: list[str] = []
    if workers <= 1:
        for result in map(_check_sample_file, tasks):
            problems += result
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_check_sample_file, tasks, chunksize=32):
                problems += result
    return problems


# --------------------------------------------------------------------------- balance

def _ratio_problems(counts: dict[str, int], limit: float, where: str) -> list[str]:
    values = list(counts.values())
    if not values:
        return []
    if min(values) == 0:
        return [f"{where}: zero samples for {[k for k, v in counts.items() if v == 0]}"]
    ratio = max(values) / min(values)
    return [f"{where}: imbalance ratio {ratio:.2f} > {limit} ({counts})"] if ratio > limit else []


def balance_problems(samples: Iterable[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    limits = cfg["validation"]
    per_split_severity: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    per_split_overall: dict[str, Counter[str]] = defaultdict(Counter)
    for record in samples:
        for defect, level in record["labels"].items():
            if level >= 1:
                per_split_severity[(record["split"], defect)][level] += 1
        per_split_overall[record["split"]][record["overall_quality"]] += 1
    problems: list[str] = []
    levels = [int(level) for level in cfg["variants"].get("severity_levels", [1, 2, 3])]
    for split in SPLITS:
        for defect in DEFECTS:
            counts = {SEVERITY_NAMES[level]: per_split_severity[(split, defect)][level] for level in levels}
            problems += _ratio_problems(counts, float(limits["max_severity_imbalance_ratio"]), f"{split}/{defect}")
        overall = {c: per_split_overall[split][c] for c in OVERALL_CLASSES}
        problems += _ratio_problems(overall, float(limits["max_overall_imbalance_ratio"]), f"{split}/overall")
    return problems


# --------------------------------------------------------------------------- main entry

def validate_dataset(root: Path, cfg: dict[str, Any], *, check_files: bool = True, workers: int = 1,
                     log: Callable[[str], None] = print) -> dict[str, Any]:
    manifests = root / "manifests"
    results: list[CheckResult] = []

    try:
        validate_config(cfg)
        results.append(_result("config_valid", "pipeline configuration is valid", []))
    except ConfigError as exc:
        results.append(_result("config_valid", "pipeline configuration is valid", [str(exc)]))

    sources = read_jsonl(manifests / "sources.jsonl")
    samples = read_jsonl(manifests / "samples.jsonl")
    skipped_path = manifests / "skipped_samples.jsonl"
    skipped = read_jsonl(skipped_path) if skipped_path.is_file() else []

    # --- sources
    problems = [e for s in sources for e in source_record_errors(s)]
    results.append(_result("source_metadata_complete", "every source record has all fields with valid types",
                           problems))
    ids = Counter(s["source_id"] for s in sources)
    results.append(_result("duplicate_source_ids", "source_id values are unique",
                           [f"{k} x{v}" for k, v in ids.items() if v > 1]))
    content = Counter(s["original_sha256"] for s in sources)
    near: list[str] = []
    threshold = int(cfg["screening"]["near_duplicate_hamming"])
    hashes = [(int(s["dhash"], 16), s["source_id"], s["split"]) for s in sources]
    cross_split_near: list[str] = []
    for i, (hash_a, id_a, split_a) in enumerate(hashes):
        for hash_b, id_b, split_b in hashes[i + 1:]:
            if hamming64(hash_a, hash_b) <= threshold:
                near.append(f"{id_a} ~ {id_b}")
                if split_a != split_b:
                    cross_split_near.append(f"{id_a} ({split_a}) ~ {id_b} ({split_b})")
    results.append(_result("duplicate_source_images", "no byte-identical or near-duplicate source images",
                           [f"sha {k} x{v}" for k, v in content.items() if v > 1] + near))
    missing_sources = [s["source_id"] for s in sources if not (root / s["prepared_path"]).is_file()]
    results.append(_result("source_files_present", "every prepared source file exists", missing_sources))

    # --- samples: metadata
    problems = [e for r in samples for e in sample_record_errors(r)]
    results.append(_result("sample_metadata_complete", "every sample record has all fields with valid types",
                           problems))
    if problems:
        log("[validate] sample schema errors: skipping dependent checks")
        return _report(results, sources, samples, skipped)
    sample_ids = Counter(r["sample_id"] for r in samples)
    results.append(_result("duplicate_sample_ids", "sample_id values are unique",
                           [f"{k} x{v}" for k, v in sample_ids.items() if v > 1]))
    file_hashes = Counter(r["file_sha256"] for r in samples)
    results.append(_result("duplicate_sample_content", "no two samples have identical file content",
                           [f"{k[:16]} x{v}" for k, v in file_hashes.items() if v > 1], warn_only=True))

    # --- identity + leakage
    by_source = {s["source_id"]: s for s in sources}
    problems = []
    for r in samples:
        source = by_source.get(r["source_id"])
        if source is None:
            problems.append(f"{r['sample_id']}: unknown source {r['source_id']}")
            continue
        for sample_key, source_key in (("split", "split"), ("group_id", "group_id"),
                                       ("source_dataset", "source_dataset"), ("source_license", "license"),
                                       ("source_original_id", "original_id")):
            if r[sample_key] != source[source_key]:
                problems.append(f"{r['sample_id']}: {sample_key} differs from its source")
    results.append(_result("sample_source_consistency", "samples inherit identity and split from their source",
                           problems))
    leakage = []
    for name, records, key in (("source", samples, "source_id"), ("group", sources, "group_id"),
                               ("group", samples, "group_id")):
        leakage += [f"{name} {value} in {splits}" for value, splits in find_leakage(records, key).items()]
    leakage += [f"near-duplicate across splits: {p}" for p in cross_split_near]
    results.append(_result("cross_partition_leakage",
                           "no source, group or near-duplicate source spans more than one split", leakage))

    # --- labels and parameters
    problems = []
    master_seed = int(cfg["dataset"]["master_seed"])
    for r in samples:
        try:
            labels = labels_from_operations(r["operations"])
        except LabelError as exc:
            problems.append(f"{r['sample_id']}: {exc}")
            continue
        if labels != r["labels"]:
            problems.append(f"{r['sample_id']}: labels differ from rule applied to operations")
        if r["overall_quality"] != overall_quality(labels):
            problems.append(f"{r['sample_id']}: overall_quality differs from rule")
        if r["defects_present"] != defects_present(labels):
            problems.append(f"{r['sample_id']}: defects_present inconsistent")
        if r["sample_seed"] != derive_seed(master_seed, r["source_id"], r["variant_index"]):
            problems.append(f"{r['sample_id']}: sample_seed is not the derived seed")
    results.append(_result("labels_consistent", "labels, overall class and seeds follow the documented rules",
                           problems))
    problems = [p for r in samples for p in operation_problems(r, cfg) + variant_structure_problems(r, cfg)]
    results.append(_result("degradation_parameters_valid",
                           "operations are known, parameters lie inside their severity bands", problems))

    # --- files
    if check_files:
        allowed = (str(cfg["dataset"]["output_format"]).upper(),)
        log(f"[validate] reading {len(samples)} generated files with {workers} worker(s)")
        results.append(_result("generated_files_valid",
                               "files exist, match size/sha256/format/dimensions, decode, and are not constant",
                               _check_files(root, samples, allowed, workers)))
        known = {(root / r["relative_path"]).resolve() for r in samples}
        generated = root / "generated"
        orphans = [str(p.relative_to(root)) for p in sorted(generated.rglob("*"))
                   if p.is_file() and p.resolve() not in known] if generated.is_dir() else []
        prepared_known = {(root / s["prepared_path"]).resolve() for s in sources}
        prepared_dir = root / "prepared"
        orphans += [str(p.relative_to(root)) for p in sorted(prepared_dir.rglob("*"))
                    if p.is_file() and p.resolve() not in prepared_known] if prepared_dir.is_dir() else []
        results.append(_result("orphan_files", "no files outside the manifests", orphans, warn_only=True))

    # --- distribution
    split_counts = Counter(s["split"] for s in sources)
    deviation = float(cfg["validation"]["max_split_deviation"])
    problems = []
    for split in SPLITS:
        actual = split_counts[split] / max(1, len(sources))
        if abs(actual - float(cfg["split"][split])) > deviation:
            problems.append(f"{split}: {actual:.3f} vs configured {cfg['split'][split]}")
        if split_counts[split] == 0:
            problems.append(f"{split}: no sources")
    results.append(_result("split_ratios", "per-split source fractions are close to the configuration",
                           problems, warn_only=True))
    results.append(_result("class_balance", "severity and overall-class counts are not strongly imbalanced",
                           balance_problems(samples, cfg), warn_only=True))
    planned = len(samples) + len(skipped)
    skip_rate = len(skipped) / planned if planned else 0.0
    results.append(_result("skipped_samples", "fewer than 5% of planned samples failed effect verification",
                           [f"{len(skipped)} of {planned} skipped ({skip_rate:.1%})"] if skip_rate > 0.05 else [],
                           warn_only=True))
    return _report(results, sources, samples, skipped)


def _report(results: list[CheckResult], sources: list[dict[str, Any]], samples: list[dict[str, Any]],
            skipped: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(r.status for r in results)
    return {
        "valid": statuses["fail"] == 0,
        "summary": {"pass": statuses["pass"], "warn": statuses["warn"], "fail": statuses["fail"]},
        "counts": {"sources": len(sources), "samples": len(samples), "skipped": len(skipped)},
        "checks": [asdict(r) for r in results],
    }

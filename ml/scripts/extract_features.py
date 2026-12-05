"""Extract the feature vector of every dataset sample (measurements only; labels are not read).

Writes to <out-dir> (default <dataset-root>/features, git-ignored):
  features.csv              sample_id + features in schema order (successful samples only)
  feature_schema.json       schema version, fingerprint, processing contract, feature definitions,
                            runtime library versions (not fingerprinted)
  extraction_log.jsonl      per sample: ok, error code, input metadata, timings
  extraction_summary.json   counts, error codes, timing statistics, library versions

Each file is verified against the manifest SHA-256 before it is measured. Output order follows
samples.jsonl, so results are identical for any --workers value (timings excepted).

Examples:
  python -m ml.scripts.extract_features
  python -m ml.scripts.extract_features --split train --limit 200 --workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ml.data_engineering.fileio import read_jsonl, sha256_bytes, sha256_file, write_json, write_jsonl
from ml.features import FEATURE_NAMES, PreprocessingConfig, extract_features_from_bytes, feature_schema
from ml.features.schema import runtime_versions, schema_fingerprint
from ml.features.table import SCHEMA_SIDECAR, write_feature_table
from ml.scripts._common import add_dataset_root

SPLITS = ("train", "validation", "test")


def _init_worker() -> None:
    cv2.setNumThreads(1)  # one image per process; avoid oversubscribing cores


def _extract_one(task: tuple[str, str, str]) -> dict[str, Any]:
    sample_id, path, expected_sha = task
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return {"sample_id": sample_id, "ok": False, "error": {"code": "unreadable_file", "message": str(exc)}}
    if sha256_bytes(data) != expected_sha:
        return {"sample_id": sample_id, "ok": False,
                "error": {"code": "manifest_hash_mismatch", "message": "file differs from samples.jsonl"}}
    result = extract_features_from_bytes(data, PreprocessingConfig())
    record: dict[str, Any] = {"sample_id": sample_id, "ok": result.ok, "timings_ms": result.timings_ms}
    if result.ok and result.features is not None:
        record["metadata"] = result.metadata
        record["values"] = list(result.features.values())
    elif result.error is not None:
        record["error"] = {"code": result.error.code, "message": result.error.message}
    return record


def _timing_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    stages = sorted({stage for r in records for stage in r.get("timings_ms", {})})
    stats = {}
    for stage in stages:
        values = np.array([r["timings_ms"][stage] for r in records if stage in r.get("timings_ms", {})])
        p50, p95 = np.percentile(values, [50, 95])
        stats[stage] = {"p50": round(float(p50), 2), "p95": round(float(p95), 2), "max": round(float(values.max()), 2)}
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--out-dir", type=Path, help="default: <dataset-root>/features")
    parser.add_argument("--split", action="append", choices=SPLITS, help="restrict to split(s); default all")
    parser.add_argument("--limit", type=int, help="only the first N selected samples (smoke runs)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = parser.parse_args(argv)

    manifest = args.dataset_root / "manifests" / "samples.jsonl"
    if not manifest.is_file():
        raise SystemExit(f"{manifest} not found: build the dataset first")
    samples = read_jsonl(manifest)
    if args.split:
        samples = [s for s in samples if s["split"] in args.split]
    if args.limit is not None:
        samples = samples[: args.limit]
    tasks = [(s["sample_id"], str(args.dataset_root / s["relative_path"]), s["file_sha256"]) for s in samples]
    out_dir: Path = args.out_dir or args.dataset_root / "features"
    print(f"[features] {len(tasks)} samples, {args.workers} worker(s), schema {feature_schema()['schema_version']}",
          flush=True)

    started = time.perf_counter()
    if args.workers <= 1:
        _init_worker()
        records = [_extract_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            records = list(pool.map(_extract_one, tasks, chunksize=8))
    elapsed = time.perf_counter() - started

    analysis_long_side = PreprocessingConfig().analysis_long_side
    # The runtime block sits beside the fingerprinted definition, not inside it (see ml/features/schema.py).
    schema = {**feature_schema(analysis_long_side), "schema_fingerprint": schema_fingerprint(analysis_long_side),
              "runtime": runtime_versions()}
    write_json(out_dir / SCHEMA_SIDECAR, schema)
    rows = [(r["sample_id"], r["values"]) for r in records if r["ok"]]
    written = write_feature_table(out_dir / "features.csv", rows)
    write_jsonl(out_dir / "extraction_log.jsonl", [{k: v for k, v in r.items() if k != "values"} for r in records])
    errors = Counter(r["error"]["code"] for r in records if not r["ok"])
    summary = {
        "schema_version": schema["schema_version"],
        "schema_fingerprint": schema["schema_fingerprint"],
        "feature_count": len(FEATURE_NAMES),
        "samples_manifest_sha256": sha256_file(manifest),
        "selection": {"splits": args.split or list(SPLITS), "limit": args.limit},
        "attempted": len(records),
        "succeeded": written,
        "failed": len(records) - written,
        "errors": dict(sorted(errors.items())),
        "wall_time_s": round(elapsed, 1),
        "workers": args.workers,
        "timings_ms": _timing_stats([r for r in records if r["ok"]]),
        "libraries": runtime_versions(),
    }
    write_json(out_dir / "extraction_summary.json", summary)
    print(f"[features] ok={written} failed={summary['failed']} errors={summary['errors']} "
          f"in {elapsed:.0f}s -> {out_dir}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""Ingest source images, screen and de-duplicate them, canonicalise, and assign group-aware splits.

Writes (under --dataset-root, default ml/datasets):
  prepared/sources/<source_id>.png    canonical-size lossless copies of accepted sources
  manifests/sources.jsonl             accepted sources with identity, licence, screening stats, split
  manifests/rejected_sources.jsonl    rejected candidates with the reason
  manifests/pipeline_config.json      the fully resolved configuration used by every later step
  manifests/prepare_state.json        counts, fingerprint, timestamps, library versions

Example:
  python -m ml.scripts.prepare_dataset --source wikimedia_commons_qi=ml/datasets/source/wikimedia_commons_qi
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.data_engineering.config import DEFAULT_CONFIG_PATH, config_fingerprint, deep_merge, load_config
from ml.data_engineering.fileio import sha256_file, write_json, write_jsonl
from ml.data_engineering.generation import library_versions
from ml.data_engineering.metadata import SPLITS
from ml.data_engineering.source_loader import SourceCandidate, discover_sources, prepare_sources
from ml.data_engineering.splitting import assign_source_splits
from ml.scripts._common import add_dataset_root, parse_set_overrides


def build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.seed is not None:
        overrides = deep_merge(overrides, {"dataset": {"master_seed": args.seed}})
    if args.split is not None:
        overrides = deep_merge(overrides, {"split": dict(zip(SPLITS, args.split, strict=True))})
    if args.canonical_long_side is not None:
        overrides = deep_merge(overrides, {"dataset": {"canonical_long_side": args.canonical_long_side}})
    if args.output_format is not None:
        overrides = deep_merge(overrides, {"dataset": {"output_format": args.output_format}})
    if args.severity_levels is not None:
        levels = [int(v) for v in args.severity_levels.split(",") if v.strip()]
        overrides = deep_merge(overrides, {"variants": {"severity_levels": levels}})
    return deep_merge(overrides, parse_set_overrides(args.set))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", required=True, metavar="NAME=DIR",
                        help="source dataset name and local directory (repeatable)")
    add_dataset_root(parser)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, help="override dataset.master_seed")
    parser.add_argument("--split", type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--canonical-long-side", type=int)
    parser.add_argument("--output-format", choices=("png", "webp"))
    parser.add_argument("--severity-levels", help="comma-separated subset of 1,2,3 (mild, moderate, severe)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config value, e.g. --set variants.pairs=3")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, build_overrides(args))
    root: Path = args.dataset_root
    started = datetime.now(tz=UTC).isoformat()

    candidates: list[SourceCandidate] = []
    source_dirs: dict[str, str] = {}
    for spec in args.source:
        if "=" not in spec:
            parser.error(f"--source expects NAME=DIR, got {spec!r}")
        name, directory = spec.split("=", 1)
        found = discover_sources(Path(directory), name)
        print(f"[prepare] {name}: {len(found)} candidate files in {directory}")
        candidates += found
        source_dirs[name] = Path(directory).as_posix()

    prepared_dir = root / "prepared" / "sources"
    result = prepare_sources(candidates, cfg, prepared_dir, relative_to=root)
    splits = assign_source_splits(result.accepted, cfg["split"], int(cfg["dataset"]["master_seed"]))
    for record in result.accepted:
        record["split"] = splits[record["source_id"]]
    accepted = sorted(result.accepted, key=lambda r: r["source_id"])
    rejected = sorted(result.rejected, key=lambda r: (r["source_dataset"], r["file"]))

    keep = {(root / r["prepared_path"]).resolve() for r in accepted}
    removed = 0
    if prepared_dir.is_dir():
        for file in prepared_dir.iterdir():
            if file.is_file() and file.name.startswith("src_") and file.resolve() not in keep:
                file.unlink()
                removed += 1

    manifests = root / "manifests"
    write_json(manifests / "pipeline_config.json", cfg)
    write_jsonl(manifests / "sources.jsonl", accepted)
    write_jsonl(manifests / "rejected_sources.jsonl", rejected)
    state = {
        "config_sha256": config_fingerprint(cfg),
        "config_file": args.config.as_posix() if not args.config.is_absolute() else args.config.name,
        "source_dirs": source_dirs,
        "candidates": len(candidates),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "by_split": {split: sum(1 for r in accepted if r["split"] == split) for split in SPLITS},
        "stale_prepared_files_removed": removed,
        "sources_manifest_sha256": sha256_file(manifests / "sources.jsonl"),
        "started_at": started,
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "libraries": library_versions(),
    }
    write_json(manifests / "prepare_state.json", state)
    print(f"[prepare] accepted={state['accepted']} rejected={state['rejected']} splits={state['by_split']}")
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())

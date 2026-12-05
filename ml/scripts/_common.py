"""Shared CLI helpers: dataset-root resolution, config loading with ``--set`` overrides."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import Any

from ml.data_engineering.config import validate_config
from ml.data_engineering.fileio import read_json

DEFAULT_DATASET_ROOT = Path("ml/datasets")


def add_dataset_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT,
                        help="dataset working directory (git-ignored). Default: ml/datasets")


def parse_set_overrides(items: list[str]) -> dict[str, Any]:
    """Turn ``["variants.pairs=3", "split.train=0.8"]`` into a nested dict (values parsed as TOML)."""
    overrides: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw  # bare strings
        node = overrides
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return overrides


def load_pipeline_config(root: Path) -> dict[str, Any]:
    """Load the resolved configuration recorded by prepare_dataset (single source of truth)."""
    path = root / "manifests" / "pipeline_config.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run `python -m ml.scripts.prepare_dataset` first")
    config: dict[str, Any] = read_json(path)
    validate_config(config)
    return config

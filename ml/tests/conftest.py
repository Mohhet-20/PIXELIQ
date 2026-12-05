"""Shared fixtures: deterministic synthetic images and a tiny end-to-end dataset built in tmp_path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from ml.data_engineering.config import load_config
from ml.data_engineering.fileio import write_jsonl

# Small canonical size and relaxed size screening keep the end-to-end tests fast.
TEST_OVERRIDES: dict[str, Any] = {
    "dataset": {"canonical_long_side": 256},
    "screening": {"min_short_side": 100},
}
TEST_CLI_ARGS = ["--canonical-long-side", "256", "--set", "screening.min_short_side=100"]


def synthetic_image(seed: int, height: int = 192, width: int = 288) -> np.ndarray:
    """A clean-looking, colourful RGB uint8 image: smooth colour field + sharp rectangles + fine detail."""
    rng = np.random.default_rng(seed)
    field = rng.uniform(70, 190, size=(4, 6, 3))
    image = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(10):
        y, x = int(rng.integers(0, height - 20)), int(rng.integers(0, width - 20))
        h, w = int(rng.integers(10, height // 3)), int(rng.integers(10, width // 3))
        image[y:y + h, x:x + w] = rng.uniform(40, 215, size=3)
    yy, xx = np.mgrid[0:height, 0:width]
    image += 12.0 * np.sin(xx / (2.0 + seed % 3))[:, :, None] * (yy < height // 2)[:, :, None]
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


@pytest.fixture
def rgb_image() -> np.ndarray:
    return synthetic_image(1)


@pytest.fixture
def config() -> dict[str, Any]:
    return load_config(overrides=TEST_OVERRIDES)


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    path.write_bytes(buffer.tobytes())


def make_source_dir(directory: Path, count: int, *, with_sidecar: bool = True, start_seed: int = 100) -> Path:
    """Write ``count`` distinct synthetic sources (512 px long side) plus a provenance sidecar."""
    entries = []
    for index in range(count):
        image = synthetic_image(start_seed + index, height=342, width=512)
        name = f"img_{index:03d}.png"
        write_png(directory / name, image)
        entries.append({"file": name, "original_id": f"test:{index}", "license": "CC0",
                        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                        "attribution": "synthetic test fixture",
                        "group": "group-pair" if index < 2 else f"group-{index}"})
    if with_sidecar:
        write_jsonl(directory / "metadata.jsonl", entries)
    return directory


@pytest.fixture
def built_dataset(tmp_path: Path) -> Path:
    """Run prepare + generate through the real CLIs on 8 synthetic sources. Returns the dataset root."""
    from ml.scripts import generate_degradations, prepare_dataset

    source_dir = make_source_dir(tmp_path / "sources", 8)
    root = tmp_path / "dataset"
    assert prepare_dataset.main(["--source", f"synthetic={source_dir}", "--dataset-root", str(root),
                                 *TEST_CLI_ARGS]) == 0
    assert generate_degradations.main(["--dataset-root", str(root), "--workers", "1"]) == 0
    return root

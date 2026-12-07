"""The LIVE evaluation: its label mapping and statistics, and that the committed report matches its JSON.

These tests do not need the LIVE images (they are not redistributed). The reader is tested on a small folder
with the documented layout; the report is re-rendered from the committed JSON.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "ml/reports/live_evaluation"
FROZEN_SHA256 = "275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb"


@pytest.fixture(scope="module")
def live() -> ModuleType:
    sys.path.insert(0, str(ROOT / "backend/scripts"))
    spec = importlib.util.spec_from_file_location("live_evaluation", ROOT / "backend/scripts/live_evaluation.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_bands_and_the_gaps_between_them(live: ModuleType) -> None:
    bands = live.load_bands()
    blur = bands["gaussian_blur"]
    assert blur["none"] == [0.0, 0.4] and blur["mild"] == [1.0, 1.8]  # from ml/configs/dataset.toml
    assert live.training_band(0.2, blur) == "none"
    assert live.training_band(0.6, blur) == "between none and mild"
    assert live.training_band(1.5, blur) == "mild"
    assert live.training_band(50.0, blur) == "beyond severe"
    noise_scale = live.BAND_PARAMETER["wn"][1]
    assert live.training_band(0.0117 * noise_scale, bands["gaussian_noise"]) == "between none and mild"
    assert live.training_band(0.05 * noise_scale, bands["gaussian_noise"]) == "moderate"


def test_statistics(live: ModuleType) -> None:
    c = live.confusion([True, True, False, False, True], [True, False, True, False, True])
    assert c == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert live.prf(c) == {"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3}
    assert live.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert live.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    rows = [{"scene": s, "x": float(i)} for s in "abcde" for i in range(3)]
    interval = live.cluster_bootstrap(rows, lambda sample: float(np.mean([r["x"] for r in sample])))
    assert interval == live.cluster_bootstrap(rows, lambda sample: float(np.mean([r["x"] for r in sample])))
    assert interval[0] <= 1.0 <= interval[1]  # seeded, and the true mean is inside


def test_reader_uses_the_documented_layout_and_counts_references_once(live: ModuleType, tmp_path: Path) -> None:
    import scipy.io as sio

    counts = dict(live.FOLDERS)
    total = sum(counts.values())
    orgs = np.zeros(total)
    orgs[0] = 1  # the first jp2k entry is a reference copy
    scenes = np.empty((1, total), dtype=object)
    scenes[0, :] = "parrots.bmp"
    sio.savemat(tmp_path / "dmos.mat", {"dmos": np.arange(total, dtype=float).reshape(1, -1), "orgs": orgs})
    sio.savemat(tmp_path / "refnames_all.mat", {"refnames_all": scenes})
    for folder, count in live.FOLDERS:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "info.txt").write_text(
            "".join(f"parrots.bmp img{k + 1}.bmp {0.1 * k:f}\n" for k in range(count)), "latin-1")
    (tmp_path / "refimgs").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "refimgs/parrots.bmp")
    index = live.load_index(tmp_path)
    assert len(index) == total - 1 + 1  # the copy is skipped, refimgs/ counted once
    first = index[0]
    assert first["file"] == "jp2k/img2.bmp" and first["scene"] == "parrots" and first["dmos"] == 1.0
    assert first["parameter"] == pytest.approx(0.1)
    assert index[-1] == {"file": "refimgs/parrots.bmp", "group": "reference", "scene": "parrots", "dmos": 0.0,
                         "parameter": None}


def test_report_is_current_frozen_untuned_and_not_a_defect_annotation(live: ModuleType) -> None:
    result = json.loads(REPORT.with_suffix(".json").read_text("utf-8"))
    assert result["model_sha256"] == FROZEN_SHA256
    assert hashlib.sha256((ROOT / "ml/artifacts/release/model.joblib").read_bytes()).hexdigest() == FROZEN_SHA256
    assert result["tuned_on_this_data"] is False and result["human_labelled_defects"] is False
    assert result["dataset"]["redistributed"] is False
    assert result["dataset"]["references"] == 29 and result["dataset"]["distorted"] == 779
    assert len(result["images"]) == 808 and not any("pixels" in r for r in result["images"])
    assert min(c["min_hash_distance"] for c in result["overlap"]["closest"]) > 32  # no training overlap
    for head, entry in result["direct"].items():  # the summary agrees with the per-image rows
        folder = entry["folder"]
        assert entry["confusion"]["tp"] == sum(r["group"] == folder and r["detected"][head] for r in result["images"])
    published = [*result["images"], *result["failures"]["cross_detections"],
                 *itertools.chain.from_iterable(result["failures"]["missed_most_visible"].values())]
    assert not any(field in item for item in published for field in live.LIVE_ONLY_FIELDS)  # LIVE's data stays out
    assert live.public_row({"file": "x", "dmos": 1.0, "parameter": 0.5}) == {"file": "x"}
    assert live.dump(result) == REPORT.with_suffix(".json").read_text("utf-8")
    assert live.report(result) == REPORT.with_suffix(".md").read_text("utf-8")

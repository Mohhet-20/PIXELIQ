"""A small synthetic training dataset (manifests + feature table) for Phase 3 tests. No images involved.

Every source gets the real variant structure in miniature: clean, benign (severity-0 operations), one single
degradation per photometric defect, one corruption, one pair and one compound. Labels are derived with the
Phase 1 labelling functions, so they satisfy every integrity check. Features are random normal values with a
shift on a few columns per present defect, so models can learn something in a fraction of a second.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.data_engineering.labeling import defects_present, labels_from_operations, overall_quality
from ml.features import FEATURE_NAMES
from ml.features.schema import feature_schema, schema_fingerprint
from ml.training.targets import DEFECTS

SPLIT_SOURCES = {"train": 24, "validation": 8, "test": 8}
OPS = {"blur": "gaussian_blur", "underexposure": "underexpose", "overexposure": "overexpose",
       "noise": "gaussian_noise", "compression": "jpeg_compression", "corruption": "band_loss"}

TRAINING_TEST_CONFIG: dict[str, Any] = {
    "cv": {"n_splits": 3},
    "explainability": {"permutation_repeats": 1},
    "candidates": {
        "dummy": [{"strategy": "prior"}],
        "logistic_regression": [{"C": 0.1}, {"C": 1.0}],
        "random_forest": [{"n_estimators": 20, "max_features": "sqrt", "min_samples_leaf": 2}],
        "hist_gradient_boosting": [{"learning_rate": 0.1, "max_iter": 20, "max_leaf_nodes": 7}],
    },
}


def _op(defect: str, severity: int) -> dict[str, Any]:
    return {"op": OPS[defect], "defect": defect, "severity": severity, "params": {}, "label_basis": "parameter_band",
            "measured": {}}


def _variants(index: int) -> list[tuple[str, list[dict[str, Any]]]]:
    severity = 1 + index % 3
    photometric = DEFECTS[:5]
    variants: list[tuple[str, list[dict[str, Any]]]] = [
        ("clean", []),
        ("benign", [_op("compression", 0), _op("underexposure", 0)]),
    ]
    variants += [("single", [_op(d, severity)]) for d in photometric]
    variants.append(("corruption", [_op("corruption", severity)]))
    variants.append(("pair", [_op(photometric[index % 5], 2), _op(photometric[(index + 2) % 5], 1)]))
    variants.append(("compound", [_op("blur", 1), _op("noise", 2), _op("compression", 1)]))
    return variants


def build_training_dataset(root: Path, seed: int = 7) -> Path:
    """Write manifests/{samples,sources}.jsonl and features/{features.csv,feature_schema.json} under root."""
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    rows: list[list[Any]] = []
    counter = 0
    for split, count in SPLIT_SOURCES.items():
        for k in range(count):
            source_id, group_id = f"src_{split[:2]}{k:03d}", f"grp:{split}-{k // 2}"  # two sources per group
            sources.append({"source_id": source_id, "group_id": group_id, "split": split})
            for v, (kind, operations) in enumerate(_variants(counter)):
                labels = labels_from_operations(operations)
                sample_id = f"{source_id}-v{v:02d}"
                samples.append({"sample_id": sample_id, "source_id": source_id, "group_id": group_id, "split": split,
                                "variant_index": v, "variant_kind": kind, "operations": operations,
                                "labels": labels, "defects_present": defects_present(labels),
                                "overall_quality": overall_quality(labels)})
                values = rng.normal(size=len(FEATURE_NAMES))
                for j, defect in enumerate(DEFECTS):
                    values[j * 6: j * 6 + 3] += 2.5 * labels[defect]
                rows.append([sample_id, *(repr(float(x)) for x in values)])
            counter += 1
    write_dataset(root, samples, sources, rows)
    return root


def write_dataset(root: Path, samples: list[dict[str, Any]], sources: list[dict[str, Any]], rows: list[list[Any]],
                  *, fingerprint: str | None = None, header: list[str] | None = None) -> None:
    manifests, features = root / "manifests", root / "features"
    manifests.mkdir(parents=True, exist_ok=True)
    features.mkdir(parents=True, exist_ok=True)
    for name, records in (("samples.jsonl", samples), ("sources.jsonl", sources)):
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
        (manifests / name).write_bytes(text.encode("utf-8"))
    with (features / "features.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header or ["sample_id", *FEATURE_NAMES])
        writer.writerows(rows)
    sidecar = {**feature_schema(1024), "schema_fingerprint": fingerprint or schema_fingerprint(1024),
               "runtime": {"python": "test"}}
    (features / "feature_schema.json").write_bytes(json.dumps(sidecar, sort_keys=True).encode("utf-8"))


def read_dataset(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[str]]]:
    samples = [json.loads(line) for line in (root / "manifests" / "samples.jsonl").read_text("utf-8").splitlines()]
    sources = [json.loads(line) for line in (root / "manifests" / "sources.jsonl").read_text("utf-8").splitlines()]
    with (root / "features" / "features.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    return samples, sources, rows

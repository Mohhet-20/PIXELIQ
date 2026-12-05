"""Load the Phase 2 feature table joined with the Phase 1 manifests, with integrity checks and split control.

Training code may load only the ``train`` and ``validation`` splits. The ``test`` split is returned only to a
caller holding a :class:`TestSplitAccess`, which :mod:`ml.training.bundle` issues after it has verified a frozen
release bundle (see :func:`ml.training.bundle.authorize_test_evaluation`).

Structural checks (sample ids, feature-record ids, split assignment, group leakage, the feature schema) run
over the whole manifest and table, because a duplicate or a leak is a property of the dataset as a whole.
They read identities and split assignments only. Label checks and targets are computed only for the splits
that are loaded.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.fileio import read_json, read_jsonl, sha256_file
from ml.data_engineering.metadata import SPLITS
from ml.features import FEATURE_NAMES
from ml.features.schema import schema_fingerprint
from ml.features.table import ID_COLUMN, SCHEMA_SIDECAR
from ml.training.targets import (
    DataIntegrityError,
    IssueLog,
    defect_targets,
    label_issues,
    quality_targets,
    severity_targets,
)

TRAINING_SPLITS: tuple[str, ...] = ("train", "validation")
TEST_SPLIT = "test"
F64 = NDArray[np.float64]


class TestSplitAccess:
    """Capability object required to load the test split. Created only by the frozen-bundle guard."""

    __slots__ = ("bundle_sha256",)
    __test__ = False  # not a pytest test class despite the name

    def __init__(self, bundle_sha256: str, *, _issued_by_guard: bool = False) -> None:
        if not _issued_by_guard:
            raise PermissionError("test-split access is issued only by ml.training.bundle.authorize_test_evaluation")
        self.bundle_sha256 = bundle_sha256


@dataclass(frozen=True)
class SplitData:
    """One split: feature matrix, targets and identities, all aligned row by row (manifest order)."""

    split: str
    sample_ids: tuple[str, ...]
    features: F64
    defects: NDArray[np.int8]
    severity: NDArray[np.int64]
    quality: NDArray[np.int64]
    groups: tuple[str, ...]
    sources: tuple[str, ...]
    samples: tuple[Mapping[str, Any], ...]

    def __len__(self) -> int:
        return len(self.sample_ids)


@dataclass(frozen=True)
class DatasetProvenance:
    samples_manifest_sha256: str
    sources_manifest_sha256: str
    features_csv_sha256: str
    feature_sidecar_sha256: str
    feature_schema_version: str
    feature_schema_fingerprint: str
    feature_names: tuple[str, ...]
    extraction_runtime: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples_manifest_sha256": self.samples_manifest_sha256,
            "sources_manifest_sha256": self.sources_manifest_sha256,
            "features_csv_sha256": self.features_csv_sha256,
            "feature_sidecar_sha256": self.feature_sidecar_sha256,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_fingerprint": self.feature_schema_fingerprint,
            "feature_count": len(self.feature_names),
            "extraction_runtime": self.extraction_runtime,
        }


def _read_feature_rows(csv_path: Path, sidecar_path: Path, expected_fingerprint: str
                       ) -> tuple[dict[str, list[float]], dict[str, Any], IssueLog]:
    """Feature rows by sample id. Fatal schema problems raise; per-row problems are logged."""
    log = IssueLog()
    if not sidecar_path.is_file() or not csv_path.is_file():
        log.add("missing_feature_table", f"{csv_path} or {sidecar_path} not found; run extract_features")
        raise DataIntegrityError(log)
    sidecar: dict[str, Any] = read_json(sidecar_path)
    recorded = sidecar.get("schema_fingerprint")
    running = schema_fingerprint(int(sidecar.get("analysis_long_side", 0)))
    if recorded != expected_fingerprint or recorded != running:
        log.add("fingerprint_mismatch",
                f"table {recorded}, training config {expected_fingerprint}, running feature code {running}")
        raise DataIntegrityError(log)
    rows: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != (ID_COLUMN, *FEATURE_NAMES):
            log.add("feature_order_mismatch", f"{csv_path}: header differs from the 60-feature schema order")
            raise DataIntegrityError(log)
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                log.add("malformed_feature_row", f"line {line}: {len(row)} columns")
                continue
            sample_id = row[0]
            if sample_id in rows:
                log.add("duplicate_feature_record", f"{sample_id} (line {line})")
                continue
            try:
                values = [float(v) for v in row[1:]]
            except ValueError:
                log.add("malformed_feature_row", f"line {line}: unparsable value")
                continue
            bad = [FEATURE_NAMES[i] for i, v in enumerate(values) if not math.isfinite(v)]
            if bad:
                log.add("non_finite_features", f"{sample_id}: {bad[:3]}")
            rows[sample_id] = values
    return rows, sidecar, log


def _structural_issues(samples: Sequence[Mapping[str, Any]], sources: Sequence[Mapping[str, Any]],
                       feature_ids: set[str]) -> IssueLog:
    log = IssueLog()
    seen: set[str] = set()
    for sample in samples:
        sid = str(sample.get("sample_id"))
        if sid in seen:
            log.add("duplicate_sample_id", sid)
        seen.add(sid)
    source_by_id: dict[str, Mapping[str, Any]] = {}
    for source in sources:
        if source["source_id"] in source_by_id:
            log.add("duplicate_source_id", str(source["source_id"]))
        source_by_id[source["source_id"]] = source
    for sid in sorted(seen - feature_ids):
        log.add("sample_without_features", sid)
    for fid in sorted(feature_ids - seen):
        log.add("feature_without_sample", fid)

    splits_of_group: dict[str, set[str]] = defaultdict(set)
    splits_of_source: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        sid, split = str(sample.get("sample_id")), sample.get("split")
        if split not in SPLITS:
            log.add("invalid_split", f"{sid}: {split!r}")
            continue
        owner = source_by_id.get(str(sample.get("source_id", "")))
        if owner is None:
            log.add("unknown_source", f"{sid}: {sample.get('source_id')!r}")
            continue
        if owner["split"] != split:
            log.add("split_mismatch", f"{sid}: sample {split}, source {owner['split']}")
        if owner["group_id"] != sample.get("group_id"):
            log.add("group_mismatch", f"{sid}: sample {sample.get('group_id')}, source {owner['group_id']}")
        splits_of_group[str(sample.get("group_id"))].add(split)
        splits_of_source[str(sample.get("source_id"))].add(split)
    for group, found in sorted(splits_of_group.items()):
        if len(found) > 1:
            log.add("group_leakage", f"group {group} in {sorted(found)}")
    for source_id, found in sorted(splits_of_source.items()):
        if len(found) > 1:
            log.add("source_leakage", f"source {source_id} in {sorted(found)}")
    return log


def load_splits(dataset_root: Path, splits: Sequence[str], *, expected_fingerprint: str,
                features_dir: Path | None = None, test_access: TestSplitAccess | None = None
                ) -> tuple[dict[str, SplitData], DatasetProvenance]:
    """Validate the dataset and return the requested splits. Raises DataIntegrityError listing every problem."""
    requested = tuple(splits)
    unknown = set(requested) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split(s) {sorted(unknown)}")
    if TEST_SPLIT in requested and not isinstance(test_access, TestSplitAccess):
        raise PermissionError("the test split is locked: it is loaded only by evaluate_test for a frozen bundle")

    manifests = dataset_root / "manifests"
    features_dir = features_dir or dataset_root / "features"
    samples_path, sources_path = manifests / "samples.jsonl", manifests / "sources.jsonl"
    csv_path, sidecar_path = features_dir / "features.csv", features_dir / SCHEMA_SIDECAR
    samples, sources = read_jsonl(samples_path), read_jsonl(sources_path)

    rows, sidecar, log = _read_feature_rows(csv_path, sidecar_path, expected_fingerprint)
    log.extend(_structural_issues(samples, sources, set(rows)))
    selected = {split: [s for s in samples if s.get("split") == split] for split in requested}
    for split in requested:
        log.extend(label_issues(selected[split]))
        if not selected[split]:
            log.add("empty_split", split)
    if log:
        raise DataIntegrityError(log)

    data: dict[str, SplitData] = {}
    for split in requested:
        records = selected[split]
        matrix = np.array([rows[s["sample_id"]] for s in records], dtype=np.float64).reshape(len(records), -1)
        data[split] = SplitData(
            split=split,
            sample_ids=tuple(s["sample_id"] for s in records),
            features=matrix,
            defects=defect_targets(records),
            severity=severity_targets(records),
            quality=quality_targets(records),
            groups=tuple(s["group_id"] for s in records),
            sources=tuple(s["source_id"] for s in records),
            samples=tuple(records),
        )
    provenance = DatasetProvenance(
        samples_manifest_sha256=sha256_file(samples_path),
        sources_manifest_sha256=sha256_file(sources_path),
        features_csv_sha256=sha256_file(csv_path),
        feature_sidecar_sha256=sha256_file(sidecar_path),
        feature_schema_version=str(sidecar.get("schema_version")),
        feature_schema_fingerprint=str(sidecar["schema_fingerprint"]),
        feature_names=tuple(FEATURE_NAMES),
        extraction_runtime=dict(sidecar.get("runtime", {})),
    )
    return data, provenance

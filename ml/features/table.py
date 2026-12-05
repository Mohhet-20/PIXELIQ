"""Feature table I/O: one CSV row per successfully measured sample, columns in schema order.

The header is ``sample_id`` followed by :data:`FEATURE_NAMES`; values are written with ``repr`` so they
round-trip exactly. Labels are deliberately not part of the table: consumers join on ``sample_id`` with
the dataset manifest, which keeps measurements and ground truth separate. A sidecar JSON
(``feature_schema.json``) records the schema version, fingerprint and runtime library versions;
:func:`read_feature_table` refuses a table whose header or fingerprint does not match the running code, and
logs a warning when only the library versions differ.
"""

from __future__ import annotations

import csv
import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.fileio import read_json
from ml.features.schema import FEATURE_NAMES, SchemaError, runtime_versions, schema_fingerprint

logger = logging.getLogger(__name__)

ID_COLUMN = "sample_id"
SCHEMA_SIDECAR = "feature_schema.json"


def write_feature_table(path: Path, rows: Iterable[tuple[str, Sequence[float]]]) -> int:
    """Write (sample_id, values-in-schema-order) rows; returns the row count. LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([ID_COLUMN, *FEATURE_NAMES])
        for sample_id, values in rows:
            if len(values) != len(FEATURE_NAMES) or not all(math.isfinite(v) for v in values):
                raise SchemaError(f"row {sample_id}: expected {len(FEATURE_NAMES)} finite values")
            writer.writerow([sample_id, *(repr(float(v)) for v in values)])
            count += 1
    tmp.replace(path)
    return count


def read_feature_table(path: Path, *, check_fingerprint: bool = True) -> tuple[list[str], NDArray[np.float64]]:
    """Read a feature table written by :func:`write_feature_table` as (sample_ids, matrix)."""
    if check_fingerprint:
        sidecar = path.parent / SCHEMA_SIDECAR
        if not sidecar.is_file():
            raise SchemaError(f"{sidecar} not found; cannot verify the feature schema")
        recorded = read_json(sidecar)
        expected = schema_fingerprint(int(recorded.get("analysis_long_side", 0)))
        if recorded.get("schema_fingerprint") != expected:
            raise SchemaError(f"{path} was written with a different feature schema; re-run extraction")
        if recorded.get("runtime") != runtime_versions():
            # Not an error: the definition matches; values may still differ slightly if a library changed.
            logger.warning("%s was written with libraries %s; running %s", path, recorded.get("runtime"),
                           runtime_versions())
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != (ID_COLUMN, *FEATURE_NAMES):
            raise SchemaError(f"{path}: header does not match the feature schema")
        ids: list[str] = []
        values: list[list[float]] = []
        for row in reader:
            ids.append(row[0])
            values.append([float(v) for v in row[1:]])
    matrix = np.array(values, dtype=np.float64).reshape(len(ids), len(FEATURE_NAMES))
    if not np.isfinite(matrix).all():
        raise SchemaError(f"{path}: non-finite values")
    return ids, matrix

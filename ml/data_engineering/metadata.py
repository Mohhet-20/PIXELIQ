"""Manifest schemas and record validation.

Two manifests describe a dataset (JSON Lines, one object per line, sorted by id):

* ``sources.jsonl`` — one record per accepted, prepared source image (identity, licence, split).
* ``samples.jsonl`` — one record per generated sample (source identity, operations, labels, file facts).

Identity never depends on file names: ``source_id`` is derived from the SHA-256 of the original
source bytes, and ``sample_id`` from ``source_id`` + ``variant_index``.
"""

from __future__ import annotations

from typing import Any

from .labeling import DEFECTS, OVERALL_CLASSES

SPLITS: tuple[str, ...] = ("train", "validation", "test")
VARIANT_KINDS: tuple[str, ...] = ("clean", "benign", "single", "corruption", "pair", "compound")

# Field name -> allowed Python types. ``type(None)`` marks optional values.
_NONE = type(None)
SOURCE_SCHEMA: dict[str, tuple[type, ...]] = {
    "source_id": (str,),
    "group_id": (str,),
    "source_dataset": (str,),
    "original_id": (str,),
    "original_filename": (str,),
    "license": (str,),
    "license_url": (str, _NONE),
    "attribution": (str, _NONE),
    "original_sha256": (str,),
    "original_format": (str,),
    "original_width": (int,),
    "original_height": (int,),
    "prepared_path": (str,),
    "prepared_sha256": (str,),
    "width": (int,),
    "height": (int,),
    "dhash": (str,),
    "screening": (dict,),
    "split": (str,),
}

SAMPLE_SCHEMA: dict[str, tuple[type, ...]] = {
    "sample_id": (str,),
    "source_id": (str,),
    "group_id": (str,),
    "source_dataset": (str,),
    "source_original_id": (str,),
    "source_filename": (str,),
    "source_license": (str,),
    "source_license_url": (str, _NONE),
    "source_attribution": (str, _NONE),
    "split": (str,),
    "variant_index": (int,),
    "variant_kind": (str,),
    "operations": (list,),
    "labels": (dict,),
    "defects_present": (list,),
    "overall_quality": (str,),
    "master_seed": (int,),
    "sample_seed": (int,),
    "width": (int,),
    "height": (int,),
    "image_format": (str,),
    "file_size_bytes": (int,),
    "file_sha256": (str,),
    "relative_path": (str,),
    "verification": (dict,),
    "generator_version": (str,),
    "config_sha256": (str,),
}

OPERATION_SCHEMA: dict[str, tuple[type, ...]] = {
    "op": (str,),
    "defect": (str, _NONE),
    "params": (dict,),
    "severity": (int, _NONE),
    "label_basis": (str, _NONE),
    "measured": (dict,),
}


def _type_ok(value: Any, allowed: tuple[type, ...]) -> bool:
    # bool is a subclass of int; a boolean is never a valid int field.
    if isinstance(value, bool):
        return bool in allowed
    return isinstance(value, allowed)


def schema_errors(record: dict[str, Any], schema: dict[str, tuple[type, ...]], *, where: str = "") -> list[str]:
    errors: list[str] = []
    prefix = f"{where}: " if where else ""
    for name, allowed in schema.items():
        if name not in record:
            errors.append(f"{prefix}missing field {name!r}")
        elif not _type_ok(record[name], allowed):
            names = "/".join(t.__name__ for t in allowed)
            errors.append(f"{prefix}field {name!r} has type {type(record[name]).__name__}, expected {names}")
    for name in record:
        if name not in schema:
            errors.append(f"{prefix}unexpected field {name!r}")
    return errors


def source_record_errors(record: dict[str, Any]) -> list[str]:
    where = str(record.get("source_id", "<unknown source>"))
    errors = schema_errors(record, SOURCE_SCHEMA, where=where)
    if record.get("split") not in SPLITS:
        errors.append(f"{where}: invalid split {record.get('split')!r}")
    return errors


def sample_record_errors(record: dict[str, Any]) -> list[str]:
    where = str(record.get("sample_id", "<unknown sample>"))
    errors = schema_errors(record, SAMPLE_SCHEMA, where=where)
    # Missing or mistyped fields make the value checks below meaningless; extra fields do not.
    if any("unexpected field" not in error for error in errors):
        return errors
    if record["split"] not in SPLITS:
        errors.append(f"{where}: invalid split {record['split']!r}")
    if record["variant_kind"] not in VARIANT_KINDS:
        errors.append(f"{where}: invalid variant_kind {record['variant_kind']!r}")
    if record["overall_quality"] not in OVERALL_CLASSES:
        errors.append(f"{where}: invalid overall_quality {record['overall_quality']!r}")
    labels = record["labels"]
    if set(labels) != set(DEFECTS):
        errors.append(f"{where}: labels must contain exactly {list(DEFECTS)}")
    for defect, value in labels.items():
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
            errors.append(f"{where}: label {defect!r} must be an int in 0..3, got {value!r}")
    for index, op in enumerate(record["operations"]):
        if not isinstance(op, dict):
            errors.append(f"{where}: operation {index} is not an object")
            continue
        errors.extend(schema_errors(op, OPERATION_SCHEMA, where=f"{where} op[{index}]"))
    if record["width"] <= 0 or record["height"] <= 0:
        errors.append(f"{where}: non-positive dimensions")
    if record["file_size_bytes"] <= 0:
        errors.append(f"{where}: non-positive file size")
    return errors


def sample_id_for(source_id: str, variant_index: int) -> str:
    return f"{source_id}-v{variant_index:02d}"

"""Dataset summary statistics and the generated dataset card. Every number is computed from manifests."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from .fileio import read_json, read_jsonl
from .labeling import DEFECTS, OVERALL_CLASSES, SEVERITY_NAMES
from .metadata import SPLITS


def _counter(values: Any) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _dimension_summary(records: list[dict[str, Any]], width_key: str, height_key: str) -> dict[str, Any]:
    widths = [int(r[width_key]) for r in records]
    heights = [int(r[height_key]) for r in records]
    if not records:
        return {}
    orientation = Counter("landscape" if w > h else "portrait" if h > w else "square"
                          for w, h in zip(widths, heights, strict=True))
    common = Counter(f"{w}x{h}" for w, h in zip(widths, heights, strict=True)).most_common(8)
    return {
        "width": {"min": min(widths), "median": median(widths), "max": max(widths)},
        "height": {"min": min(heights), "median": median(heights), "max": max(heights)},
        "orientation": dict(sorted(orientation.items())),
        "most_common": {size: count for size, count in common},
    }


def _read_optional_jsonl(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []


def _read_optional_json(path: Path) -> dict[str, Any]:
    value = read_json(path) if path.is_file() else {}
    return value if isinstance(value, dict) else {}


def summarize(root: Path) -> dict[str, Any]:
    manifests = root / "manifests"
    sources = read_jsonl(manifests / "sources.jsonl")
    rejected = _read_optional_jsonl(manifests / "rejected_sources.jsonl")
    samples = _read_optional_jsonl(manifests / "samples.jsonl")
    skipped = _read_optional_jsonl(manifests / "skipped_samples.jsonl")
    prepare_state = _read_optional_json(manifests / "prepare_state.json")
    generation_state = _read_optional_json(manifests / "generation_state.json")

    severity_table: dict[str, dict[str, dict[str, int]]] = {}
    presence: dict[str, dict[str, int]] = {}
    for split in (*SPLITS, "all"):
        rows = [r for r in samples if split == "all" or r["split"] == split]
        severity_table[split] = {
            defect: {SEVERITY_NAMES[level]: sum(1 for r in rows if r["labels"][defect] == level)
                     for level in range(4)}
            for defect in DEFECTS
        }
        presence[split] = {defect: sum(1 for r in rows if r["labels"][defect] >= 1) for defect in DEFECTS}

    groups_per_split: dict[str, set[str]] = defaultdict(set)
    for s in sources:
        groups_per_split[s["split"]].add(s["group_id"])

    return {
        "sources": {
            "candidates": len(sources) + len(rejected),
            "accepted": len(sources),
            "rejected": len(rejected),
            "rejected_by_reason": _counter(r["reason"] for r in rejected),
            "by_dataset": _counter(s["source_dataset"] for s in sources),
            "by_license": _counter(s["license"] for s in sources),
            "by_split": {split: sum(1 for s in sources if s["split"] == split) for split in SPLITS},
            "groups_total": len({s["group_id"] for s in sources}),
            "groups_by_split": {split: len(groups_per_split[split]) for split in SPLITS},
            "original_dimensions": _dimension_summary(sources, "original_width", "original_height"),
            "prepared_dimensions": _dimension_summary(sources, "width", "height"),
        },
        "samples": {
            "total": len(samples),
            "by_split": {split: sum(1 for r in samples if r["split"] == split) for split in SPLITS},
            "by_variant_kind": _counter(r["variant_kind"] for r in samples),
            "by_operation": _counter(op["op"] for r in samples for op in r["operations"]),
            "overall_by_split": {
                split: {c: sum(1 for r in samples if r["split"] == split and r["overall_quality"] == c)
                        for c in OVERALL_CLASSES}
                for split in SPLITS
            },
            "defect_presence_by_split": presence,
            "severity_by_split": severity_table,
            "defects_per_sample": _counter(len(r["defects_present"]) for r in samples),
            "dimensions": _dimension_summary(samples, "width", "height"),
            "image_formats": _counter(r["image_format"] for r in samples),
            "total_bytes": sum(int(r["file_size_bytes"]) for r in samples),
        },
        "skipped": {
            "total": len(skipped),
            "by_reason": _counter(r["reason"] for r in skipped),
            "by_variant_kind": _counter(r["variant_kind"] for r in skipped),
        },
        "provenance": {
            "config_sha256": generation_state.get("config_sha256") or prepare_state.get("config_sha256"),
            "generator_version": generation_state.get("generator_version"),
            "samples_manifest_sha256": generation_state.get("samples_manifest_sha256"),
            "sources_manifest_sha256": generation_state.get("sources_manifest_sha256"),
            "libraries": generation_state.get("libraries"),
            "generated_at": generation_state.get("finished_at"),
            "prepared_at": prepare_state.get("finished_at"),
        },
    }


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def render_markdown(summary: dict[str, Any], validation: dict[str, Any] | None) -> str:
    src, smp, skp, prov = summary["sources"], summary["samples"], summary["skipped"], summary["provenance"]
    parts = [
        "# PIXELIQ synthetic dataset card",
        "",
        "Generated by `python -m ml.scripts.dataset_report` from the dataset manifests. Do not edit by hand.",
        "",
        "## Provenance",
        "",
        _table(["Item", "Value"], [[k, f"`{v}`" if v is not None else "—"] for k, v in prov.items()
                                   if k != "libraries"]
               + [["libraries", ", ".join(f"{k} {v}" for k, v in (prov.get("libraries") or {}).items()) or "—"]]),
        "",
        "## Source images",
        "",
        _table(["Measure", "Value"], [
            ["candidates examined", src["candidates"]],
            ["accepted", src["accepted"]],
            ["rejected", src["rejected"]],
            ["independent groups (photographers / own groups)", src["groups_total"]],
        ]),
        "",
        "Rejected by reason:",
        "",
        (_table(["Reason", "Count"], [[k, v] for k, v in src["rejected_by_reason"].items()])
         if src["rejected_by_reason"] else "None."),
        "",
        "By dataset: " + ", ".join(f"{k}: {v}" for k, v in src["by_dataset"].items()),
        "",
        "By licence:",
        "",
        _table(["Licence", "Sources"], [[k, v] for k, v in src["by_license"].items()]),
        "",
        "Split (sources / groups):",
        "",
        _table(["Split", "Sources", "Groups"], [[s, src["by_split"][s], src["groups_by_split"][s]] for s in SPLITS]),
        "",
        f"Original dimensions: {src['original_dimensions']}",
        "",
        f"Prepared (canonical) dimensions: {src['prepared_dimensions']}",
        "",
        "## Generated samples",
        "",
        _table(["Split", "Samples"], [[s, smp["by_split"][s]] for s in SPLITS] + [["total", smp["total"]]]),
        "",
        "By variant kind: " + ", ".join(f"{k}: {v}" for k, v in smp["by_variant_kind"].items()),
        "",
        "By operation (an operation can appear in several samples; one sample can have several operations):",
        "",
        _table(["Operation", "Count"], [[k, v] for k, v in smp["by_operation"].items()]),
        "",
        "Defects per sample: " + ", ".join(f"{k}: {v}" for k, v in smp["defects_per_sample"].items()),
        "",
        "### Overall quality class",
        "",
        _table(["Split", *OVERALL_CLASSES],
               [[s, *(smp["overall_by_split"][s][c] for c in OVERALL_CLASSES)] for s in SPLITS]),
        "",
        "### Defect presence (samples with severity >= mild)",
        "",
        _table(["Split", *DEFECTS], [[s, *(smp["defect_presence_by_split"][s][d] for d in DEFECTS)]
                                     for s in (*SPLITS, "all")]),
        "",
        "### Severity distribution (all splits)",
        "",
        _table(["Defect", *SEVERITY_NAMES],
               [[d, *(smp["severity_by_split"]["all"][d][n] for n in SEVERITY_NAMES)] for d in DEFECTS]),
        "",
    ]
    for split in SPLITS:
        parts += [f"Severity distribution — {split}:", "",
                  _table(["Defect", *SEVERITY_NAMES],
                         [[d, *(smp["severity_by_split"][split][d][n] for n in SEVERITY_NAMES)] for d in DEFECTS]),
                  ""]
    parts += [
        f"Sample dimensions: {smp['dimensions']}",
        "",
        f"Formats: {smp['image_formats']}; total size: {smp['total_bytes'] / 1e9:.2f} GB",
        "",
        "## Skipped samples (failed effect verification)",
        "",
        f"Total: {skp['total']}",
        "",
        _table(["Reason", "Count"], [[k, v] for k, v in skp["by_reason"].items()]) if skp["by_reason"] else "None.",
        "",
    ]
    if validation is not None:
        parts += ["## Validation", "",
                  f"Valid: **{validation['valid']}** — {validation['summary']}", "",
                  _table(["Check", "Status", "Count", "Examples"],
                         [[c["name"], c["status"], c["count"], "<br>".join(c["examples"][:3]) or "—"]
                          for c in validation["checks"]]),
                  ""]
    parts += [
        "## Limitations",
        "",
        "* Degradations are synthetic and controlled; they approximate, but do not reproduce, real optics,",
        "  sensors and camera processing. Performance on this dataset is not evidence of real-world accuracy.",
        "* Sources are community-reviewed Wikimedia Commons \"Quality images\" photographs: skewed toward",
        "  well-exposed, sharp, deliberately composed photography (architecture, landscape, nature, objects).",
        "* Source screening removes dark, bright, clipped and grayscale photographs (see the rejection table),",
        "  so low-key, high-key and monochrome scenes are under-represented as *clean* references.",
        "* See docs/dataset-engineering.md for the full list.",
        "",
    ]
    return "\n".join(parts)

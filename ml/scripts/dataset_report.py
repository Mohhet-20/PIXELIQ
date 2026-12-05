"""Compute dataset summary statistics from the manifests and write the dataset card.

Writes <out-dir>/dataset_summary.json and <out-dir>/dataset_card.md (default ml/reports, committed).
Includes the latest validation report when manifests/validation_report.json exists.

Example:
  python -m ml.scripts.dataset_report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.data_engineering.fileio import read_json, write_json
from ml.data_engineering.statistics import render_markdown, summarize
from ml.scripts._common import add_dataset_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--out-dir", type=Path, default=Path("ml/reports"))
    args = parser.parse_args(argv)

    summary = summarize(args.dataset_root)
    validation_path = args.dataset_root / "manifests" / "validation_report.json"
    validation = read_json(validation_path) if validation_path.is_file() else None
    if validation is not None:
        summary["validation"] = {"valid": validation["valid"], "summary": validation["summary"]}
    write_json(args.out_dir / "dataset_summary.json", summary)
    card = args.out_dir / "dataset_card.md"
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text(render_markdown(summary, validation), encoding="utf-8", newline="\n")
    print(f"[report] sources={summary['sources']['accepted']} samples={summary['samples']['total']} -> {card}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

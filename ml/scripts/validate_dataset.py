"""Validate the dataset manifests and files. Exit code 0 = valid (warnings allowed), 1 = invalid.

Example:
  python -m ml.scripts.validate_dataset --workers 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ml.data_engineering.fileio import write_json
from ml.data_engineering.validation import validate_dataset
from ml.scripts._common import add_dataset_root, load_pipeline_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--skip-files", action="store_true", help="manifest checks only (no file reads)")
    parser.add_argument("--output", type=Path, help="report path (default: manifests/validation_report.json)")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.dataset_root)
    report = validate_dataset(args.dataset_root, cfg, check_files=not args.skip_files, workers=args.workers,
                              log=lambda m: print(m, flush=True))
    output = args.output or args.dataset_root / "manifests" / "validation_report.json"
    write_json(output, report)
    for check in report["checks"]:
        print(f"  [{check['status'].upper():4}] {check['name']:<30} {check['count']:>6}  {check['description']}")
        for example in check["examples"][:3]:
            print(f"           - {example}")
    print(f"valid={report['valid']} {report['summary']} -> {output}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())

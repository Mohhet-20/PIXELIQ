"""Freeze a training run as the release bundle (the only bundle the test evaluation accepts).

Reloads the run's bundle (checksum-verified), confirms the dataset and feature table are unchanged, reproduces
the recorded validation predictions bit for bit, then copies model.joblib and metadata.json to the release
directory with freeze.json, and publishes the model-selection report to ml/reports/.

Examples:
  python -m ml.scripts.freeze_model --run ml/artifacts/runs/<run_id>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.scripts._common import add_dataset_root
from ml.training.bundle import BundleError
from ml.training.pipeline import freeze_run

DEFAULT_RELEASE_DIR = Path("ml/artifacts/release")
DEFAULT_REPORTS_DIR = Path("ml/reports")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--run", type=Path, required=True, help="run directory written by train_models")
    parser.add_argument("--features-dir", type=Path, help="default: <dataset-root>/features")
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--replace", action="store_true", help="supersede an existing frozen release")
    args = parser.parse_args(argv)
    try:
        record = freeze_run(args.run, args.release_dir, args.reports_dir, args.dataset_root,
                            features_dir=args.features_dir, replace=args.replace)
    except BundleError as exc:
        print(f"[freeze] refused: {exc}", file=sys.stderr)
        return 1
    print(f"[freeze] {args.release_dir} frozen; model.joblib {record['model_sha256']}")
    print("[freeze] next (once): python -m ml.scripts.evaluate_test")
    return 0


if __name__ == "__main__":
    sys.exit(main())

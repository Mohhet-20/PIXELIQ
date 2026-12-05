"""Train, cross-validate and select the defect and quality models (train + validation splits only).

Writes a run directory under ml/artifacts/runs/ (git-ignored): model.joblib, metadata.json,
training_results.json and model_selection.md. The test split is never loaded. Next step: freeze_model.

Examples:
  python -m ml.scripts.train_models
  python -m ml.scripts.train_models --config ml/configs/training.toml --runs-dir ml/artifacts/runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.scripts._common import add_dataset_root
from ml.training.config import DEFAULT_TRAINING_CONFIG, load_training_config
from ml.training.pipeline import run_training
from ml.training.targets import DataIntegrityError

DEFAULT_RUNS_DIR = Path("ml/artifacts/runs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--features-dir", type=Path, help="default: <dataset-root>/features")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    try:
        run_dir = run_training(args.dataset_root, config, args.runs_dir, features_dir=args.features_dir)
    except DataIntegrityError as exc:
        print(f"[train] {exc}", file=sys.stderr)
        for code, entry in exc.issues.as_dict().items():
            print(f"  {code}: {entry['count']}  e.g. {entry['examples'][:2]}", file=sys.stderr)
        return 1
    print(f"[train] next: python -m ml.scripts.freeze_model --run {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

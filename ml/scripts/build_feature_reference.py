"""Build the serving feature reference for the frozen release (train and validation splits only).

    python -m ml.scripts.build_feature_reference

Writes ``ml/artifacts/reference/feature_reference.json``. The release in ``ml/artifacts/release`` and every
report are left unchanged. See ``ml/reference/build.py`` for what the reference contains.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ml.features.schema import schema_fingerprint
from ml.reference.build import build_reference
from ml.training.data import TRAINING_SPLITS, load_splits
from ml.training.targets import DataIntegrityError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=Path("ml/datasets"))
    parser.add_argument("--release-dir", type=Path, default=Path("ml/artifacts/release"))
    parser.add_argument("--selection-report", type=Path, default=Path("ml/reports/model_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("ml/artifacts/reference/feature_reference.json"))
    args = parser.parse_args(argv)

    try:
        data, _ = load_splits(args.dataset_root, TRAINING_SPLITS, expected_fingerprint=schema_fingerprint())
    except DataIntegrityError as exc:
        print(f"[reference] dataset failed validation: {exc}", file=sys.stderr)
        return 1
    reference = build_reference(
        train=data["train"], validation=data["validation"], release_dir=args.release_dir,
        selection_report=args.selection_report,
        extraction_log=args.dataset_root / "features" / "extraction_log.jsonl",
        samples_manifest=args.dataset_root / "manifests" / "samples.jsonl",
        features_csv=args.dataset_root / "features" / "features.csv",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(reference, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    rule = reference["ood_rule"]
    print(f"[reference] {args.output}: k = {rule['k']} (validation flag rate {rule['validation_flag_rate']}, "
          f"train {rule['train_flag_rate']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

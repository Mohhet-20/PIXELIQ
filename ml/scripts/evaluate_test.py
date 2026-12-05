"""The single, final evaluation of the frozen release bundle on the locked test split.

Refuses to run unless the release is frozen (freeze_model) and its files still match the freeze checksums.
Every evaluation is appended to ml/reports/test_evaluations.jsonl; reports are never overwritten (the first is
test_evaluation.{json,md}, later ones test_evaluation_<n>.{json,md}).
  * the same model again: refused unless --allow-repeat (recorded as a repeat);
  * a new model after the test split was used for another one: refused unless --extension REASON is given;
    the report is labelled as an extension and lists every earlier use of the test split.
Results must not be used to change the model.

Example:
  python -m ml.scripts.evaluate_test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.scripts._common import add_dataset_root
from ml.training.bundle import BundleError
from ml.training.pipeline import evaluate_test_once

DEFAULT_RELEASE_DIR = Path("ml/artifacts/release")
DEFAULT_REPORTS_DIR = Path("ml/reports")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--features-dir", type=Path, help="default: <dataset-root>/features")
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--allow-repeat", action="store_true",
                        help="evaluate a model that was already evaluated (recorded as a repeat)")
    parser.add_argument("--extension", metavar="REASON",
                        help="evaluate a new frozen model on a test split already used for another model; the "
                             "reason and every earlier use are written into the report")
    args = parser.parse_args(argv)
    try:
        result = evaluate_test_once(args.release_dir, args.reports_dir, args.dataset_root,
                                    features_dir=args.features_dir, allow_repeat=args.allow_repeat,
                                    extension_reason=args.extension)
    except BundleError as exc:
        print(f"[test] refused: {exc}", file=sys.stderr)
        return 1
    defects, quality = result["evaluation"]["defects"], result["evaluation"]["quality"]
    severity = result["evaluation"]["severity"]
    print(f"[test] evaluation {result['evaluation_number']} ({result['kind']}) of {result['model_version']}: "
          f"defect macro F1 {defects['macro_f1']:.4f}, severity mean macro-MAE {severity['mean_macro_mae']:.4f}, "
          f"quality macro F1 {quality['macro_f1']:.4f} -> {args.reports_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

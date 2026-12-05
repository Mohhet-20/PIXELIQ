"""Generate degraded variants for every prepared source, using the configuration recorded by
prepare_dataset. Re-running with unchanged inputs reuses verified existing files; a changed
configuration or source manifest requires --force (which discards previous generated data).

Writes generated/<split>/<sample_id>.<fmt>, manifests/samples.jsonl, manifests/skipped_samples.jsonl
and manifests/generation_state.json.

Example:
  python -m ml.scripts.generate_degradations --workers 8
"""

from __future__ import annotations

import argparse
import os
import sys

from ml.data_engineering.generation import GenerationError, run_generation
from ml.scripts._common import add_dataset_root, load_pipeline_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_root(parser)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit-sources", type=int, help="only the first N sources (smoke runs)")
    parser.add_argument("--force", action="store_true", help="discard generated data from another fingerprint")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.dataset_root)
    try:
        state = run_generation(args.dataset_root, cfg, workers=args.workers, force=args.force,
                               limit_sources=args.limit_sources, log=lambda m: print(m, flush=True))
    except GenerationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"[generate] sources={state['sources_processed']} written={state['samples_written']} "
          f"reused={state['samples_reused']} skipped={state['samples_skipped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

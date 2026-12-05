"""Download openly licensed source photographs from Wikimedia Commons "Quality images".

Examples:
    # New random selection (server-side random sampling; the selection is frozen in metadata.jsonl)
    python -m ml.scripts.acquire_commons --out ml/datasets/source/wikimedia_commons_qi --count 650

    # Reproduce an existing selection exactly (verifies SHA-256 of every file)
    python -m ml.scripts.acquire_commons --out DIR --from-metadata path/to/metadata.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.data_engineering.acquisition import AcquisitionConfig, acquire, download_from_metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("ml/datasets/source/wikimedia_commons_qi"))
    parser.add_argument("--count", type=int, default=AcquisitionConfig.target_count)
    parser.add_argument("--max-per-author", type=int, default=AcquisitionConfig.max_per_author)
    parser.add_argument("--thumb-width", type=int, default=AcquisitionConfig.thumb_width)
    parser.add_argument("--delay", type=float, default=AcquisitionConfig.request_delay_s,
                        help="seconds between downloads (be polite to Wikimedia servers)")
    parser.add_argument("--from-metadata", type=Path, help="re-download exactly the files in this metadata.jsonl")
    args = parser.parse_args(argv)
    cfg = AcquisitionConfig(target_count=args.count, max_per_author=args.max_per_author,
                            thumb_width=args.thumb_width, request_delay_s=args.delay)
    log = lambda message: print(message, flush=True)  # noqa: E731
    if args.from_metadata is not None:
        result = download_from_metadata(args.from_metadata, args.out, cfg, log=log)
        return 0 if not result["mismatched"] else 1
    record = acquire(args.out, cfg, log=log)
    print(f"selected={record['selected']} downloaded={record['downloaded']} -> {args.out}")
    return 0 if record["downloaded"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

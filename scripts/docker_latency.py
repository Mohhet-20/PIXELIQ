"""Server-side latency of a running deployment, from the timings each analysis reports.

Posts one image repeatedly (3 warm-up requests, then N timed ones) and summarises the server's own stage
timings. Uses only the Python standard library, so it runs on a Docker host without the project installed.
Every request is stored in the deployment's history.

    python3 scripts/docker_latency.py http://127.0.0.1:8080 samples/images/02_blur.png 30

"Inference + decision" is the server time minus feature extraction (``total``, decoding included) and the
explanation stages (sensitivity, regional maps), as in ``backend/scripts/benchmark.py``.
"""

from __future__ import annotations

import json
import statistics
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Any

EXPLANATION_STAGES = ("sensitivity", "regional")


def post(base: str, data: bytes) -> dict[str, Any]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"latency-probe\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    # main() accepts only http(s) base URLs, so no file: or custom scheme can reach urlopen.
    request = urllib.request.Request(f"{base}/api/v1/analyze", body, headers)  # noqa: S310
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        result: dict[str, Any] = json.load(response)
    return result


def describe(values: list[float]) -> str:
    ordered = sorted(values)
    return f"median {statistics.median(ordered):.1f} p95 {ordered[round(0.95 * (len(ordered) - 1))]:.1f}"


def main(argv: list[str]) -> int:
    base, path, count = argv[1].rstrip("/"), Path(argv[2]), int(argv[3])
    if not base.startswith(("http://", "https://")):
        print("the base URL must start with http:// or https://", file=sys.stderr)
        return 2
    data = path.read_bytes()
    for _ in range(3):
        post(base, data)
    rows = [post(base, data) for _ in range(count)]
    print(f"{count} requests of {path.name} ({len(data) / 2**20:.2f} MiB):")
    print("  server processing  ", describe([r["processing_time_ms"] for r in rows]))
    for stage in ("preprocess", "total", "inference", *EXPLANATION_STAGES):
        print(f"  {stage:<19}", describe([r["timings_ms"][stage] for r in rows]))
    decision = [r["processing_time_ms"] - r["timings_ms"]["total"]
                - sum(r["timings_ms"].get(stage, 0.0) for stage in EXPLANATION_STAGES) for r in rows]
    print("  inference+decision ", describe(decision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

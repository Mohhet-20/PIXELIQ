"""Reproducible performance benchmark for the PIXELIQ backend.

Measures, on this machine:

* model release and feature-reference load time (in-process, repeated);
* server start-up time: process launch until ``GET /ready`` answers 200 (real uvicorn, temporary database);
* end-to-end ``POST /api/v1/analyze`` latency per image size and format (client wall time), with the server's
  own per-stage timings (decode, feature extraction, inference) taken from each response;
* server memory: resident/working set after start-up and peak after the run;
* behaviour under concurrent clients (throughput, latency, refusals).

Images are generated deterministically from a seed (no dataset needed); ``--images-dir`` adds real images.

    python backend/scripts/benchmark.py --out benchmark.json            # from the repository root
    python backend/scripts/benchmark.py --repeats 5 --quick             # smoke run

The analysis writes to a temporary SQLite database that is deleted afterwards.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "backend" / "src")]

# (width, height, format): typical phone/camera sizes around the 1024 px analysis size.
SIZES = [(640, 480), (1024, 768), (2048, 1536), (4000, 3000)]
FORMATS = ["PNG", "JPEG"]


# --- images -------------------------------------------------------------------------------------------------

def photo_like(width: int, height: int, seed: int) -> np.ndarray:
    """A deterministic photo-like RGB image: smooth illumination, fine texture, and hard-edged shapes."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([
        120 + 70 * np.sin(x / width * 3.1 + c) * np.cos(y / height * 2.3 - c) for c in (0.0, 1.3, 2.6)
    ], axis=-1)
    base += rng.normal(0, 6, (height, width, 1)).astype(np.float32)
    scale = max(width, height) / 1024
    for _ in range(40):
        w, h = (int(v * scale) for v in rng.integers(20, 120, 2))
        x0, y0 = int(rng.integers(0, max(1, width - w))), int(rng.integers(0, max(1, height - h)))
        base[y0:y0 + h, x0:x0 + w] = rng.integers(20, 235, 3)
    image: np.ndarray = np.clip(base, 0, 255).astype(np.uint8)
    return image


def encode(array: np.ndarray, fmt: str) -> bytes:
    buffer = io.BytesIO()
    options = {"quality": 90} if fmt == "JPEG" else {}
    Image.fromarray(array).save(buffer, format=fmt, **options)
    return buffer.getvalue()


# --- environment and memory ---------------------------------------------------------------------------------

def environment() -> dict[str, Any]:
    import cv2
    import sklearn

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "scikit_learn": sklearn.__version__,
    }
    with contextlib.suppress(Exception):
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                            text=True, check=True).stdout.strip()
    return info


class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memory_mib(pid: int) -> dict[str, float] | None:
    """Current and peak resident memory of a process (working set on Windows, VmRSS/VmHWM on Linux)."""
    if sys.platform == "win32":
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        handle = kernel32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
        if not handle:
            return None
        try:
            counters = _MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return {"current": counters.WorkingSetSize / 2**20, "peak": counters.PeakWorkingSetSize / 2**20}
        finally:
            kernel32.CloseHandle(handle)
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
        kib = {key: float(fields[key].split()[0]) for key in ("VmRSS", "VmHWM") if key in fields}
        if len(kib) == 2:
            return {"current": kib["VmRSS"] / 1024, "peak": kib["VmHWM"] / 1024}
    return None


def wait_for_exit(pid: int, timeout: float) -> None:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if handle:
            kernel32.WaitForSingleObject(handle, int(timeout * 1000))
            kernel32.CloseHandle(handle)
        return
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.1)


# --- measurements -------------------------------------------------------------------------------------------

def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def pct(q: float) -> float:
        return float(np.percentile(ordered, q))
    return {"n": len(ordered), "min": ordered[0], "median": statistics.median(ordered), "p95": pct(95),
            "max": ordered[-1]}


def load_times(repeats: int) -> dict[str, Any]:
    from pixeliq.core.settings import Settings
    from pixeliq.ml.registry import load_release
    from pixeliq.ml.reliability import load_reference

    settings = Settings(_env_file=None)
    model_dir, reference_path = REPO_ROOT / settings.model_dir, REPO_ROOT / settings.reference_path
    release_ms, reference_ms = [], []
    for _ in range(repeats):
        started = time.perf_counter()
        release = load_release(model_dir)
        loaded = time.perf_counter()
        load_reference(reference_path, release)
        release_ms.append((loaded - started) * 1000)
        reference_ms.append((time.perf_counter() - loaded) * 1000)
    return {"first_release_load_ms": release_ms[0], "release_load_ms": summary(release_ms),
            "reference_load_ms": summary(reference_ms),
            "note": "includes checksum verification of the model file; later loads hit the OS file cache"}


class Server:
    """A real uvicorn process on a temporary database. The child prints its own PID (a venv python.exe on
    Windows is a launcher, so the Popen PID is not the server's)."""

    def __init__(self, port: int, database: Path) -> None:
        self.port = port
        bootstrap = ("import os, sys; print(os.getpid(), flush=True); sys.path.insert(0, 'backend/src'); "
                     "import uvicorn; uvicorn.run('pixeliq.main:create_app', factory=True, host='127.0.0.1', "
                     f"port={port}, log_level='warning', access_log=False)")
        env = {**os.environ, "PIXELIQ_DATABASE_URL": f"sqlite:///{database.as_posix()}", "PIXELIQ_LOG_LEVEL": "WARNING"}
        self.launched = time.perf_counter()
        self.process = subprocess.Popen([sys.executable, "-c", bootstrap], cwd=REPO_ROOT, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        assert self.process.stdout is not None
        self.pid = int(self.process.stdout.readline())
        self.startup_s = self._wait_ready()

    def _wait_ready(self, timeout: float = 120) -> float:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            ready_url = f"http://127.0.0.1:{self.port}/ready"
            with contextlib.suppress(OSError), urllib.request.urlopen(ready_url, timeout=2) as response:
                if response.status == 200:
                    return time.perf_counter() - self.launched
            time.sleep(0.05)
        raise RuntimeError("the server did not become ready")

    def stop(self) -> None:
        # Stop the server itself first: terminating a Windows venv launcher does not stop its child.
        if self.pid != self.process.pid:
            with contextlib.suppress(OSError):
                os.kill(self.pid, signal.SIGTERM)
        self.process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=10)
        wait_for_exit(self.pid, timeout=10)  # the server must release the database before it is deleted


def post(port: int, data: bytes, filename: str) -> tuple[int, float, dict[str, Any]]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1/analyze", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.load(response)
            status = response.status
    except urllib.error.HTTPError as error:
        payload, status = json.load(error), error.code
    return status, (time.perf_counter() - started) * 1000, payload


def latency_run(port: int, name: str, data: bytes, repeats: int, warmup: int) -> dict[str, Any]:
    for _ in range(warmup):
        post(port, data, name)
    client, processing, stages = [], [], Counter[str]()
    stage_values: dict[str, list[float]] = {}
    inference_and_decision: list[float] = []
    for _ in range(repeats):
        status, elapsed, payload = post(port, data, name)
        if status != 201:
            raise RuntimeError(f"{name}: HTTP {status} {payload}")
        client.append(elapsed)
        processing.append(payload["processing_time_ms"])
        for stage, value in payload["timings_ms"].items():
            stage_values.setdefault(stage, []).append(value)
            stages[stage] += 1
        inference_and_decision.append(_inference_and_decision(payload))
    last = payload
    return {
        "image": name, "bytes": len(data), "width": last["image"]["width"], "height": last["image"]["height"],
        "format": last["image"]["format"],
        "analysed_at": f"{last['image']['analysis_width']}x{last['image']['analysis_height']}",
        "reliability": last["reliability"]["status"],
        "client_ms": summary(client), "server_processing_ms": summary(processing),
        "server_stage_median_ms": {stage: statistics.median(values) for stage, values in stage_values.items()},
        "server_stage_p95_ms": {stage: float(np.percentile(values, 95)) for stage, values in stage_values.items()},
        "inference_and_decision_ms": summary(inference_and_decision),
    }


# Stages that produce explanations shown next to the result, not the result itself.
EXPLANATION_STAGES = ("sensitivity", "regional")


def _inference_and_decision(payload: dict[str, Any]) -> float:
    """Server time minus feature extraction (``total``, which includes decoding) and the explanation stages:
    the model call plus everything that turns its output into the result (reliability, agreement, evidence)."""
    timings = payload["timings_ms"]
    excluded = timings["total"] + sum(timings.get(stage, 0.0) for stage in EXPLANATION_STAGES)
    return float(payload["processing_time_ms"] - excluded)


def concurrency_run(port: int, data: bytes, clients: int, requests_per_client: int) -> dict[str, Any]:
    results: list[tuple[int, float]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(clients)

    def worker() -> None:
        barrier.wait()
        for _ in range(requests_per_client):
            status, elapsed, _ = post(port, data, "concurrency.png")
            with lock:
                results.append((status, elapsed))

    threads = [threading.Thread(target=worker) for _ in range(clients)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    ok = [elapsed for status, elapsed in results if status == 201]
    return {"clients": clients, "requests": len(results), "statuses": dict(Counter(str(s) for s, _ in results)),
            "wall_s": wall, "completed_per_s": len(ok) / wall,
            "latency_ms_201": summary(ok) if ok else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=20, help="timed requests per image (default 20)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--images-dir", type=Path, help="also benchmark every image file in this folder")
    parser.add_argument("--concurrency", default="1,2,4,8", help="client counts for the concurrency run")
    parser.add_argument("--requests-per-client", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="only the 1024x768 PNG and JPEG images")
    parser.add_argument("--out", type=Path, help="write the full results as JSON")
    args = parser.parse_args()

    # Folder names only: absolute paths would leak local user names into a shared report.
    parameters = vars(args) | {"images_dir": args.images_dir.name if args.images_dir else None,
                               "out": args.out.name if args.out else None}
    report: dict[str, Any] = {"environment": environment(), "parameters": parameters}
    print("environment:", json.dumps(report["environment"]))
    report["load"] = load_times(5)
    print(f"model release load: first {report['load']['first_release_load_ms']:.0f} ms, "
          f"median {report['load']['release_load_ms']['median']:.0f} ms; reference median "
          f"{report['load']['reference_load_ms']['median']:.1f} ms")

    images: list[tuple[str, bytes]] = []
    for width, height in [(1024, 768)] if args.quick else SIZES:
        array = photo_like(width, height, args.seed)
        images += [(f"generated_{width}x{height}.{fmt.lower()}", encode(array, fmt)) for fmt in FORMATS]
    if args.images_dir:
        images += [(path.name, path.read_bytes()) for path in sorted(args.images_dir.iterdir()) if path.is_file()]

    with tempfile.TemporaryDirectory(prefix="pixeliq-bench-") as tmp:
        server = Server(args.port, Path(tmp) / "bench.db")
        try:
            report["startup"] = {"process_launch_to_ready_s": server.startup_s, "memory_mib": memory_mib(server.pid)}
            print(f"server ready in {server.startup_s:.2f} s; memory {report['startup']['memory_mib']}")
            report["latency"] = []
            for name, data in images:
                row = latency_run(args.port, name, data, args.repeats, args.warmup)
                report["latency"].append(row)
                print(f"{name:<34} {row['bytes'] / 2**20:6.2f} MiB  client median {row['client_ms']['median']:7.1f} "
                      f"p95 {row['client_ms']['p95']:7.1f} ms  inference+decision median "
                      f"{row['inference_and_decision_ms']['median']:5.1f} "
                      f"p95 {row['inference_and_decision_ms']['p95']:5.1f} ms")
            reference_image = next(data for name, data in images if name == "generated_1024x768.png")
            report["concurrency"] = []
            for clients in (int(c) for c in args.concurrency.split(",")):
                row = concurrency_run(args.port, reference_image, clients, args.requests_per_client)
                report["concurrency"].append(row)
                print(f"{clients} clients: {row['statuses']} {row['completed_per_s']:.2f} analyses/s, "
                      f"latency {row['latency_ms_201']}")
            report["memory_after_run_mib"] = memory_mib(server.pid)
            print("memory after run:", report["memory_after_run_mib"])
        finally:
            server.stop()

    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

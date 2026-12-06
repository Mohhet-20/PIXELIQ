"""OpenMP thread limit around model inference.

scikit-learn's HistGradientBoosting models predict with OpenMP threads, one team per call and by default as many
threads as logical CPUs. One analysis predicts a single row through 13 models (plus a small batch for the
sensitivity table), so starting and synchronising those threads costs more than the prediction itself, and two
concurrent analyses oversubscribe the CPU. Limiting OpenMP to one thread changes only scheduling: the trees and
their sums are the same, so the outputs are identical (``backend/tests/test_inference_threads.py``).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

from threadpoolctl import ThreadpoolController

_controller: ThreadpoolController | None = None


def inference_thread_limit(limit: int) -> AbstractContextManager[object]:
    """Limit OpenMP threads for the calling thread while the context is open; 0 keeps the library default."""
    global _controller
    if limit <= 0:
        return nullcontext()
    if _controller is None:  # created after scikit-learn has loaded its OpenMP runtime
        _controller = ThreadpoolController()
    limited: AbstractContextManager[object] = _controller.limit(limits=limit, user_api="openmp")
    return limited

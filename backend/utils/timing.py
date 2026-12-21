"""
Timing utilities for MedIntel.

Provides:
  - `timed(label)` decorator that logs elapsed ms and records to TimingCollector.
  - `TimingCollector` singleton for accumulating measurements.
  - `get_stats()` to retrieve p50 / p95 per label (used by /metrics endpoint).
"""
from __future__ import annotations

import logging
import statistics
import time
import threading
from collections import defaultdict, deque
from functools import wraps
from typing import Callable

logger = logging.getLogger(__name__)


class TimingCollector:
    """In-memory latency samples per label (last 1,000 each), guarded by a lock
    because FastAPI runs plain-def endpoints on several threads."""

    def __init__(self) -> None:
        self._samples: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self._lock = threading.Lock()

    def record(self, label: str, elapsed_ms: float) -> None:
        with self._lock:
            self._samples[label].append(elapsed_ms)

    def get_stats(self) -> dict[str, dict]:
        """Return p50, p95, mean, count for every recorded label."""
        result = {}
        with self._lock:
            snapshot = {k: list(v) for k, v in self._samples.items()}
        for label, samples in snapshot.items():
            if not samples:
                continue
            sorted_s = sorted(samples)
            n = len(sorted_s)
            result[label] = {
                "count": n,
                "p50_ms": round(statistics.median(sorted_s), 1),
                "p95_ms": round(sorted_s[max(0, int(n * 0.95) - 1)], 1),
                "mean_ms": round(sum(sorted_s) / n, 1),
                "min_ms": round(sorted_s[0], 1),
                "max_ms": round(sorted_s[-1], 1),
            }
        return result

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()


# Module-level singleton — import this anywhere to record or read stats
collector = TimingCollector()


def timed(label: str) -> Callable:
    """
    Decorator factory. Wraps a function, records elapsed time in `collector`,
    and logs a DEBUG line.

    Usage::

        @timed("vector_search_reports")
        def retrieve_from_reports(query, top_k=None): ...
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            collector.record(label, elapsed_ms)
            logger.debug("[%s] %.0fms", label, elapsed_ms)
            return result
        return wrapper
    return decorator

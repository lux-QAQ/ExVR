from __future__ import annotations

import time
from contextlib import contextmanager

import utils.globals as g


def record_timing(name: str, duration_ms: float) -> None:
    if not g.config.get("Performance", {}).get("enable", True):
        return
    with g.perf_lock:
        stat = g.perf_stats.setdefault(
            name,
            {"count": 0, "avg_ms": 0.0, "max_ms": 0.0, "last_ms": 0.0},
        )
        count = int(stat["count"]) + 1
        stat["count"] = count
        stat["last_ms"] = float(duration_ms)
        stat["avg_ms"] += (float(duration_ms) - stat["avg_ms"]) / count
        stat["max_ms"] = max(float(stat["max_ms"]), float(duration_ms))


@contextmanager
def perf_timer(name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        record_timing(name, (time.perf_counter() - start) * 1000.0)


def snapshot_perf() -> dict:
    with g.perf_lock:
        return {name: values.copy() for name, values in g.perf_stats.items()}


def reset_perf() -> None:
    with g.perf_lock:
        g.perf_stats.clear()

"""Minimal warmup + median timing helper and JSON result writer."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def time_stats_ms(
    fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 10
) -> dict[str, float]:
    """Measure ``fn`` after warmup and return ``min/median/p95/max`` milliseconds.

    Every GPU dispatch is synchronized with ``sync_all_devices()`` before the
    sample is recorded, so batched queued work is included in the timing. The
    returned ``median`` matches the historical :func:`time_ms` value.
    """
    from .runtime import sync_all_devices

    for _ in range(warmup):
        fn()
        sync_all_devices()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync_all_devices()
        samples.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def time_ms(fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 10) -> float:
    """Return the median millisecond timing for ``fn`` (see :func:`time_stats_ms`)."""
    return time_stats_ms(fn, warmup=warmup, repeats=repeats)["median"]


def gpu_slug(device_name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", device_name.lower()).strip("_")
    return s or "unknown_gpu"


def save_benchmark_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out

"""Minimal warmup + median timing helper and JSON result writer."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def time_ms(fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 10) -> float:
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
    return float(np.median(samples))


def gpu_slug(device_name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", device_name.lower()).strip("_")
    return s or "unknown_gpu"


def save_benchmark_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out

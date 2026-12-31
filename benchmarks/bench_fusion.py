"""Repeatable @pahoe.fuse benchmark (CPU NumPy vs eager pahoe vs fused).

Compares four timing modes for three float32 workloads across 1k..1M elements:
  - CPU NumPy (median of batched host calls)
  - eager pahoe, synchronized after every call
  - eager pahoe, pipelined batch with one sync
  - @pahoe.fuse, synchronized after every call
  - @pahoe.fuse, pipelined batch with one sync

Run on a Vulkan-capable host:
    PYTHONPATH=python python benchmarks/bench_fusion.py
"""

from __future__ import annotations

import argparse
import platform
import time
from typing import Any, Callable, Sequence

import numpy as np
import pahoe


@pahoe.fuse
def fused_elementwise(a: pahoe.Array, b: pahoe.Array, c: pahoe.Array) -> pahoe.Array:
    return a + b * c + np.sin(a)


@pahoe.fuse
def fused_mse(a: pahoe.Array, b: pahoe.Array) -> pahoe.Array:
    return np.mean((a - b) ** 2)


@pahoe.fuse
def fused_elu(a: pahoe.Array) -> pahoe.Array:
    return np.where(a > 0.0, a, 0.2 * (np.exp(a) - 1.0))


def eager_elementwise(a: pahoe.Array, b: pahoe.Array, c: pahoe.Array) -> pahoe.Array:
    return a + b * c + np.sin(a)


def eager_mse(a: pahoe.Array, b: pahoe.Array) -> pahoe.Array:
    return np.mean((a - b) ** 2)


def eager_elu(a: pahoe.Array) -> pahoe.Array:
    return np.where(a > 0.0, a, 0.2 * (np.exp(a) - 1.0))


def cpu_elementwise(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return a + b * c + np.sin(a)


def cpu_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.mean((a - b) ** 2)


def cpu_elu(a: np.ndarray) -> np.ndarray:
    return np.where(a > 0.0, a, 0.2 * (np.exp(a) - 1.0))


def _median_us(fn: Callable[[], Any], *, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(np.asarray(samples, dtype=np.float64)))


def _cpu_us(fn: Callable[[], Any], n: int, *, warmup: int, repeats: int) -> float:
    # Batch tiny host calls so the timer resolution does not dominate 1k-element runs.
    inner = max(1, min(200, 200_000 // max(n, 1)))
    return _median_us(lambda: [fn() for _ in range(inner)], warmup=warmup, repeats=repeats) / inner


def _gpu_synced_us(fn: Callable[[], Any], dev: pahoe.Device, *, warmup: int, repeats: int) -> float:
    def run() -> None:
        fn()
        dev.sync()

    return _median_us(run, warmup=warmup, repeats=repeats)


def _gpu_pipelined_us(
    fn: Callable[[], Any], dev: pahoe.Device, *, batch: int, warmup: int, repeats: int
) -> float:
    def run() -> None:
        out = None
        for _ in range(batch):
            out = fn()
        dev.sync()
        return out

    return _median_us(run, warmup=warmup, repeats=repeats) / batch


def _dispatch_count(fn: Callable[[], Any], dev: pahoe.Device) -> tuple[int, int]:
    dev.sync()
    dev.reset_stats()
    fn()
    st = dev.stats()
    dev.sync()
    return st.dispatches, st.staged_ops


def _parity_error(got: np.ndarray, ref: np.ndarray) -> tuple[bool, float]:
    got = np.asarray(got)
    ref = np.asarray(ref)
    ok = bool(np.allclose(got, ref, rtol=1e-4, atol=1e-5, equal_nan=True))
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    finite = diff[np.isfinite(diff)]
    max_abs = float(finite.max()) if finite.size else float("nan")
    return ok, max_abs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7, help="timing samples per variant (default: 7)")
    parser.add_argument("--warmup", type=int, default=2, help="warmup calls per variant (default: 2)")
    parser.add_argument("--batch", type=int, default=20, help="pipelined calls per sync (default: 20)")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000, 1_000_000], help="array sizes"
    )
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    with pahoe.Device(0) as dev:
        info = dev.info()
        print(f"Device: {info.name} · {info.api_version} · {info.driver_name} {info.driver_info}")
        print(f"Host: {platform.machine()} · Python {platform.python_version()} · NumPy {np.__version__}")
        print(f"pahoehoe {pahoe.__version__} · repeats={args.repeats} warmup={args.warmup} batch={args.batch}")
        print()
        print(
            "| n | workload | CPU NumPy µs | eager sync µs | eager batch µs | fused sync µs | "
            "fused batch µs | fused batch vs CPU | dispatches eager/fused | parity max abs err |"
        )
        print(
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )

        all_ok = True
        for n in args.sizes:
            an = rng.normal(size=n).astype(np.float32)
            bn = rng.normal(size=n).astype(np.float32)
            cn = rng.normal(size=n).astype(np.float32)
            a = pahoe.asarray(an, device=dev)
            b = pahoe.asarray(bn, device=dev)
            c = pahoe.asarray(cn, device=dev)

            workloads = [
                (
                    "elementwise",
                    lambda an=an, bn=bn, cn=cn: cpu_elementwise(an, bn, cn),
                    lambda a=a, b=b, c=c: eager_elementwise(a, b, c),
                    lambda a=a, b=b, c=c: fused_elementwise(a, b, c),
                ),
                (
                    "mse",
                    lambda an=an, bn=bn: cpu_mse(an, bn),
                    lambda a=a, b=b: eager_mse(a, b),
                    lambda a=a, b=b: fused_mse(a, b),
                ),
                (
                    "elu",
                    lambda an=an: cpu_elu(an),
                    lambda a=a: eager_elu(a),
                    lambda a=a: fused_elu(a),
                ),
            ]
            for name, cpu_fn, eager_fn, fused_fn in workloads:
                cpu_us = _cpu_us(cpu_fn, n, warmup=args.warmup, repeats=args.repeats)
                eager_sync = _gpu_synced_us(eager_fn, dev, warmup=args.warmup, repeats=args.repeats)
                eager_batch = _gpu_pipelined_us(
                    eager_fn, dev, batch=args.batch, warmup=args.warmup, repeats=args.repeats
                )
                fused_sync = _gpu_synced_us(fused_fn, dev, warmup=args.warmup, repeats=args.repeats)
                fused_batch = _gpu_pipelined_us(
                    fused_fn, dev, batch=args.batch, warmup=args.warmup, repeats=args.repeats
                )
                eager_dispatch, eager_staged = _dispatch_count(eager_fn, dev)
                fused_dispatch, fused_staged = _dispatch_count(fused_fn, dev)
                got = fused_fn().to_numpy()
                ref = cpu_fn()
                ok, max_abs = _parity_error(got, ref)
                all_ok = all_ok and ok and eager_staged == 0 and fused_staged == 0
                speedup = cpu_us / max(fused_batch, 1e-9)
                print(
                    f"| {n:,} | {name} | {cpu_us:.2f} | {eager_sync:.2f} | {eager_batch:.2f} | "
                    f"{fused_sync:.2f} | {fused_batch:.2f} | {speedup:.2f}× | "
                    f"{eager_dispatch}/{fused_dispatch} | {max_abs:.3e} |"
                )
            del a, b, c
            dev.trim_pool()

        print()
        print(
            "*Timings are medians of per-call microseconds over the same process; "
            "`batch` queues `--batch` calls into one command buffer and syncs once. "
            "Parity checks fused output against CPU NumPy (`rtol=1e-4, atol=1e-5`).*"
        )
        return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

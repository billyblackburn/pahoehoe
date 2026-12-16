"""Repeatable Slang + Vulkan compute benchmark runner for pahoehoe.

Writes a compact JSON report to ``benchmarks/results/<gpu_slug>.json`` so
multi-GPU comparisons never require duplicating notebooks per device.

Run:
    PYTHONPATH=python python benchmarks/run.py
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

import pahoe


def main() -> None:
    rng = np.random.default_rng(0)
    results: dict = {}

    with pahoe.Device(0) as dev:
        results["device"] = dev.name
        results["vulkan_api"] = dev.api_version
        results["slangc_version"] = pahoe.slangc_version()

        # 1. Generic axpby_silu (1M float32)
        n = 1_048_576
        a = rng.normal(size=n).astype(np.float32)
        b = rng.normal(size=n).astype(np.float32)
        ba, bb = dev.from_numpy(a), dev.from_numpy(b)
        bout = dev.buffer((n,), np.float32)
        k_silu = dev.load_slang("ops/axpby_act.slang", entry="axpby_silu", num_buffers=3, push_bytes=12)
        push_silu = struct.pack("<Iff", n, 1.25, -0.75)
        grid_silu = ((n + 255) // 256, 1, 1)

        gpu_ms = pahoe.time_ms(lambda: k_silu.dispatch([ba, bb, bout], grid_silu, push=push_silu))
        cpu_ms = pahoe.time_ms(lambda: (1.25 * a - 0.75 * b) / (1.0 + np.exp(-(1.25 * a - 0.75 * b))))
        results["axpby_silu_1M"] = {
            "n": n,
            "gpu_ms": round(gpu_ms, 3),
            "cpu_ms": round(cpu_ms, 3),
            "speedup": round(cpu_ms / max(gpu_ms, 1e-6), 2),
            "gb_s": round((n * 12) / (gpu_ms * 1e-3) / 1e9, 1),
        }

        # 2. Tiled GEMM (512x512x512)
        m = k = n_col = 512
        A = rng.normal(size=(m, k)).astype(np.float32)
        B = rng.normal(size=(k, n_col)).astype(np.float32)
        bA, bB, bC = dev.from_numpy(A), dev.from_numpy(B), dev.buffer((m, n_col), np.float32)
        k_gemm = dev.load_slang("ops/matmul.slang", entry="matmul_tiled", num_buffers=3, push_bytes=12)
        push_gemm = struct.pack("<III", m, n_col, k)
        grid_gemm = ((n_col + 15) // 16, (m + 15) // 16, 1)

        gemm_gpu_ms = pahoe.time_ms(lambda: k_gemm.dispatch([bA, bB, bC], grid_gemm, push=push_gemm))
        gemm_cpu_ms = pahoe.time_ms(lambda: A @ B)
        gflops = (2.0 * m * n_col * k) / (gemm_gpu_ms * 1e-3) / 1e9
        results["matmul_512"] = {
            "shape": [m, n_col, k],
            "gpu_ms": round(gemm_gpu_ms, 3),
            "cpu_ms": round(gemm_cpu_ms, 3),
            "speedup": round(gemm_cpu_ms / max(gemm_gpu_ms, 1e-6), 2),
            "gflops": round(gflops, 1),
        }

        # 3. [Differentiable] bwd_diff SiLU MSE (1M float32)
        x = rng.normal(size=n).astype(np.float32)
        w = rng.normal(size=n).astype(np.float32)
        bias = rng.normal(size=n).astype(np.float32)
        tgt = rng.normal(size=n).astype(np.float32)
        bufs = [
            dev.from_numpy(x), dev.from_numpy(w), dev.from_numpy(bias), dev.from_numpy(tgt),
            dev.buffer((n,), np.float32), dev.buffer((n,), np.float32),
            dev.buffer((n,), np.float32), dev.buffer((n,), np.float32),
        ]
        k_diff = dev.load_slang("autodiff/mlp_diff.slang", entry="silu_mse_bwd", num_buffers=8, push_bytes=4)
        diff_gpu_ms = pahoe.time_ms(lambda: k_diff.dispatch(bufs, grid_silu, push=struct.pack("<I", n)))
        results["silu_mse_bwd_1M"] = {
            "n": n,
            "gpu_ms": round(diff_gpu_ms, 3),
            "gb_s": round((n * 32) / (diff_gpu_ms * 1e-3) / 1e9, 1),
        }

    out = Path(__file__).resolve().parent / "results" / f"{pahoe.gpu_slug(results['device'])}.json"
    pahoe.save_benchmark_json(out, results)
    print(f"Saved {out}")
    for key in ("axpby_silu_1M", "matmul_512", "silu_mse_bwd_1M"):
        print(f"  {key}: {results[key]}")


if __name__ == "__main__":
    main()

"""Repeatable Slang + Vulkan compute benchmark runner for pahoehoe.

Writes a compact JSON report to ``benchmarks/results/<gpu_slug>.json`` so
multi-GPU comparisons never require duplicating benchmark scripts per device. Every
entry records warmup/repeat counts and min/median/p95/max timings alongside
the median ``gpu_ms`` / ``cpu_ms`` values; the report header records git,
Vulkan driver, and host metadata for reproducible comparisons.

Run:
    PYTHONPATH=python python benchmarks/run.py
"""

from __future__ import annotations

import datetime
import platform
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pahoe

try:
    from pahoe_workloads import gguf as pw_gguf
    from pahoe_workloads import mcmc as pw_mcmc
except ImportError:
    pw_gguf = None
    pw_mcmc = None


def _git_metadata() -> tuple[str | None, bool]:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit or None, bool(status)
    except Exception:
        return None, False


def _round_stats(stats: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 4) for k, v in stats.items()}


def _time_one(fn, *, warmup: int = 2, repeats: int = 10) -> tuple[float, dict]:
    stats = pahoe.time_stats_ms(fn, warmup=warmup, repeats=repeats)
    return stats["median"], {"warmup": warmup, "repeats": repeats, "ms": _round_stats(stats)}


def _time_pair(
    gpu_fn,
    cpu_fn,
    *,
    gpu_warmup: int = 2,
    gpu_repeats: int = 10,
    cpu_warmup: int = 2,
    cpu_repeats: int = 10,
) -> tuple[float, float, dict]:
    gpu_stats = pahoe.time_stats_ms(gpu_fn, warmup=gpu_warmup, repeats=gpu_repeats)
    cpu_stats = pahoe.time_stats_ms(cpu_fn, warmup=cpu_warmup, repeats=cpu_repeats)
    timing = {
        "gpu": {"warmup": gpu_warmup, "repeats": gpu_repeats, "ms": _round_stats(gpu_stats)},
        "cpu": {"warmup": cpu_warmup, "repeats": cpu_repeats, "ms": _round_stats(cpu_stats)},
    }
    return gpu_stats["median"], cpu_stats["median"], timing


def main() -> None:
    rng = np.random.default_rng(0)
    commit, dirty = _git_metadata()

    with pahoe.Device(0) as dev:
        info = dev.info()
        results: dict = {
            "schema_version": 2,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit,
            "git_dirty": dirty,
            "device": info.name,
            "vulkan_api": info.api_version,
            "driver_name": info.driver_name,
            "driver_info": info.driver_info,
            "driver_version": int(info.driver_version),
            "driver_version_hex": f"0x{info.driver_version:08x}",
            "vendor_id": int(info.vendor_id),
            "device_id": int(info.device_id),
            "vendor_id_hex": f"0x{info.vendor_id:04x}",
            "device_id_hex": f"0x{info.device_id:04x}",
            "subgroup_size": info.subgroup_size,
            "memory_mode": info.memory_mode,
            "validation_enabled": info.validation_enabled,
            "slangc_version": pahoe.slangc_version(),
            "pahoe_version": pahoe.__version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "timing_method": {
                "clock": "time.perf_counter",
                "sync": "sync_all_devices() (pahoe_flush) after every call",
                "reported_ms": "median; min/p95/max recorded in each benchmark timing block",
            },
        }

        # 1. Generic axpby_silu (1M float32)
        n = 1_048_576
        a = rng.normal(size=n).astype(np.float32)
        b = rng.normal(size=n).astype(np.float32)
        ba, bb = dev.from_numpy(a), dev.from_numpy(b)
        bout = dev.buffer((n,), np.float32)
        k_silu = dev.load_slang("ops/axpby_act.slang", entry="axpby_silu", num_buffers=3, push_bytes=12)
        push_silu = struct.pack("<Iff", n, 1.25, -0.75)
        grid_silu = ((n + 255) // 256, 1, 1)

        gpu_ms, cpu_ms, timing = _time_pair(
            lambda: k_silu.dispatch([ba, bb, bout], grid_silu, push=push_silu),
            lambda: (1.25 * a - 0.75 * b) / (1.0 + np.exp(-(1.25 * a - 0.75 * b))),
        )
        results["axpby_silu_1M"] = {
            "n": n,
            "gpu_ms": round(gpu_ms, 3),
            "cpu_ms": round(cpu_ms, 3),
            "speedup": round(cpu_ms / max(gpu_ms, 1e-6), 2),
            "gb_s": round((n * 12) / (gpu_ms * 1e-3) / 1e9, 1),
            "timing": timing,
        }

        # 2. 128-thread 8x4 float4-LDS GEMM (512, 1024, 2048)
        for dim in (512, 1024, 2048):
            A = rng.normal(size=(dim, dim)).astype(np.float32)
            B = rng.normal(size=(dim, dim)).astype(np.float32)
            pA, pB = pahoe.asarray(A, device=dev), pahoe.asarray(B, device=dev)
            gemm_gpu_ms, gemm_cpu_ms, timing = _time_pair(
                lambda: pA @ pB,
                lambda: A @ B,
                gpu_warmup=5 if dim >= 2048 else 8,
                gpu_repeats=10 if dim >= 2048 else 15,
                cpu_warmup=2 if dim >= 2048 else 3,
                cpu_repeats=5 if dim >= 2048 else 10,
            )
            gflops = (2.0 * dim * dim * dim) / (gemm_gpu_ms * 1e-3) / 1e9
            results[f"matmul_{dim}"] = {
                "shape": [dim, dim, dim],
                "gpu_ms": round(gemm_gpu_ms, 3),
                "cpu_ms": round(gemm_cpu_ms, 3),
                "speedup": round(gemm_cpu_ms / max(gemm_gpu_ms, 1e-6), 2),
                "gflops": round(gflops, 1),
                "timing": timing,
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
        diff_gpu_ms, gpu_timing = _time_one(
            lambda: k_diff.dispatch(bufs, grid_silu, push=struct.pack("<I", n))
        )
        results["silu_mse_bwd_1M"] = {
            "n": n,
            "gpu_ms": round(diff_gpu_ms, 3),
            "gb_s": round((n * 32) / (diff_gpu_ms * 1e-3) / 1e9, 1),
            "timing": {"gpu": gpu_timing},
        }

        # 4. Subgroup Softmax (1024 x 512)
        sm_np = rng.normal(size=(1024, 512)).astype(np.float32)
        sm_arr = pahoe.asarray(sm_np, device=dev)
        def _np_softmax(a):
            s = a - a.max(axis=-1, keepdims=True)
            e = np.exp(s)
            return e / e.sum(axis=-1, keepdims=True)
        sm_gpu_ms, sm_cpu_ms, timing = _time_pair(
            lambda: pahoe.nn.softmax(sm_arr), lambda: _np_softmax(sm_np)
        )
        results["softmax_1024x512"] = {
            "shape": [1024, 512],
            "gpu_ms": round(sm_gpu_ms, 3),
            "cpu_ms": round(sm_cpu_ms, 3),
            "speedup": round(sm_cpu_ms / max(sm_gpu_ms, 1e-6), 2),
            "timing": timing,
        }

        # 5. Subgroup RMSNorm (1024 x 512)
        w_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        w_arr = pahoe.asarray(w_np, device=dev)
        rms_gpu_ms, rms_cpu_ms, timing = _time_pair(
            lambda: pahoe.nn.rmsnorm(sm_arr, w_arr),
            lambda: sm_np / np.sqrt(np.mean(sm_np ** 2, axis=-1, keepdims=True) + 1e-6) * w_np,
        )
        results["rmsnorm_1024x512"] = {
            "shape": [1024, 512],
            "gpu_ms": round(rms_gpu_ms, 3),
            "cpu_ms": round(rms_cpu_ms, 3),
            "speedup": round(rms_cpu_ms / max(rms_gpu_ms, 1e-6), 2),
            "timing": timing,
        }

        # 6. Online-Softmax Fused Attention (1 x 4 heads x 256 seq x 64 dim, causal)
        B, H, N_seq, D_head = 1, 4, 256, 64
        q_np = rng.normal(scale=0.5, size=(B, H, N_seq, D_head)).astype(np.float32)
        k_np = rng.normal(scale=0.5, size=(B, H, N_seq, D_head)).astype(np.float32)
        v_np = rng.normal(scale=0.5, size=(B, H, N_seq, D_head)).astype(np.float32)
        q_a, k_a, v_a = (
            pahoe.asarray(q_np, device=dev),
            pahoe.asarray(k_np, device=dev),
            pahoe.asarray(v_np, device=dev),
        )
        mask = np.triu(np.ones((N_seq, N_seq), dtype=bool), k=1)
        scale = 1.0 / np.sqrt(D_head)
        def _np_attn():
            sc = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) * scale
            sc = np.where(mask, -1e9, sc)
            sc -= sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            return np.matmul(p, v_np)
        attn_gpu_ms, attn_cpu_ms, timing = _time_pair(
            lambda: pahoe.nn.fused_attention(q_a, k_a, v_a, causal=True),
            _np_attn,
        )
        results["fused_attention_4h_256x64"] = {
            "shape": [B, H, N_seq, D_head],
            "causal": True,
            "gpu_ms": round(attn_gpu_ms, 3),
            "cpu_ms": round(attn_cpu_ms, 3),
            "speedup": round(attn_cpu_ms / max(attn_gpu_ms, 1e-6), 2),
            "timing": timing,
        }

        # 6b. Fused GGUF quantized matmul: Y[64, 2048] = X[64, 2048] @ W[2048, 2048]^T
        # Weights stay packed in GGUF Q4_0/Q8_0 blocks; no float32 weight matrix is materialized.
        if pw_gguf is not None:
            q_M, q_N, q_K = 64, 2048, 2048
            q_x_np = rng.normal(size=(q_M, q_K)).astype(np.float32)
            q_w_np = rng.normal(scale=0.02, size=(q_N, q_K)).astype(np.float32)
            q_x = pahoe.asarray(q_x_np, device=dev)
            for qtype, block_bytes in (("Q4_0", 18), ("Q8_0", 34)):
                q_path = None
                with tempfile.TemporaryDirectory() as q_td:
                    q_path = Path(q_td) / f"bench_{qtype}.gguf"
                    pw_gguf.save_gguf(q_path, {"w": q_w_np}, tensor_types={"w": qtype})
                    q_weight = pw_gguf.GGUFReader(q_path).load_quantized("w", device=dev)
                assert isinstance(q_weight, pw_gguf.GGUFWeight)
                # Time the fused Slang dequant+matmul dispatch only (reader/load are setup above).
                q_gpu_ms, q_timing = _time_one(
                    lambda: pw_gguf.quantized_matmul(q_x, q_weight),
                    warmup=3,
                    repeats=10,
                )
                q_flops = 2.0 * q_M * q_N * q_K
                q_weight_bytes = q_N * (q_K // 32) * block_bytes
                q_key = f"gguf_{qtype.lower()}_matmul_{q_M}x{q_N}x{q_K}"
                results[q_key] = {
                    "M": q_M,
                    "N": q_N,
                    "K": q_K,
                    "qtype": qtype,
                    "weight_bytes": q_weight_bytes,
                    "gpu_ms": round(q_gpu_ms, 3),
                    "gflops": round(q_flops / (q_gpu_ms * 1e-3) / 1e9, 1),
                    "weight_gb_s": round(q_weight_bytes / (q_gpu_ms * 1e-3) / 1e9, 1),
                    "timing": {"gpu": q_timing},
                }

        # 7. Parallel-chain Bayesian HMC (256 chains x 160 draws = 40,960 draws, Slang bwd_diff)
        if pw_mcmc is not None:
            hmc_x = rng.uniform(-2.0, 2.0, size=60).astype(np.float32)
            hmc_y = (2.2 * hmc_x - 0.7 + rng.normal(0.0, 0.45, size=60)).astype(np.float32)
            hmc_res = pw_mcmc.sample_hmc(
                "linear_regression",
                x=hmc_x,
                y=hmc_y,
                n_chains=256,
                n_warmup=150,
                n_draws=160,
                step_size=0.04,
                n_leapfrog=10,
                seed=42,
                device=dev,
            )
            results["hmc_40k"] = {
                "n_chains": 256,
                "n_draws": 160,
                "total_draws": 256 * 160,
                "gpu_ms": round(hmc_res.elapsed_ms, 3),
                "draws_per_sec": round(hmc_res.draws_per_sec, 1),
                "accept_rate": round(hmc_res.accept_rate, 4),
            }

    out = Path(__file__).resolve().parent / "results" / f"{pahoe.gpu_slug(results['device'])}.json"
    pahoe.save_benchmark_json(out, results)
    print(f"Saved {out}")
    for key in (
        "axpby_silu_1M",
        "matmul_512",
        "matmul_1024",
        "matmul_2048",
        "silu_mse_bwd_1M",
        "softmax_1024x512",
        "rmsnorm_1024x512",
        "fused_attention_4h_256x64",
        "gguf_q4_0_matmul_64x2048x2048",
        "gguf_q8_0_matmul_64x2048x2048",
        "hmc_40k",
    ):
        if key in results:
            print(f"  {key}: {results[key]}")


if __name__ == "__main__":
    main()

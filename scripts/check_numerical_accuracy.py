#!/usr/bin/env python3
"""Measure float32 Vulkan/Slang numerical accuracy vs float64-rounded reference.

Prints a Markdown-friendly summary table (and optional ``--json`` output) for:
  - Unary transcendentals: exp, exp2, log, tanh, sin/cos (inside [-pi, pi] and wide range)
  - Reduction order drift: float32 sum of 2,000,000 elements vs float64 reference

Uses only stdlib + NumPy + pahoehoe. Run across ICDs via ``VK_DRIVER_FILES`` or ``--device``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pahoe


def _ulp_distance_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute exact unsigned ULP distance between two finite float32 arrays."""
    ia = a.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
    # Map two's-complement sign-magnitude to a monotonic ordered integer space.
    oa = np.where(ia < 0, 0x80000000 - ia, ia)
    ob = np.where(ib < 0, 0x80000000 - ib, ib)
    return np.abs(oa - ob)


def _measure_unary(
    dev: pahoe.Device,
    name: str,
    domain: str,
    x32: np.ndarray,
    gpu_fn,
    ref_f64_fn,
    *,
    report_ulp: bool = True,
) -> dict:
    with pahoe.use_device(dev):
        x_gpu = pahoe.asarray(x32, device=dev)
        y_gpu = gpu_fn(x_gpu).to_numpy()
    ref_f64 = ref_f64_fn(x32.astype(np.float64))
    ref_f32 = ref_f64.astype(np.float32)

    valid = np.isfinite(y_gpu) & np.isfinite(ref_f32)
    valid_idx = np.flatnonzero(valid)
    abs_err = np.abs(y_gpu[valid].astype(np.float64) - ref_f64[valid])
    max_abs = float(np.max(abs_err)) if abs_err.size else float("nan")
    denom = np.maximum(np.abs(ref_f64[valid]), 1e-30)
    max_rel = float(np.max(abs_err / denom)) if (report_ulp and valid.any()) else None
    ulps = _ulp_distance_f32(y_gpu[valid], ref_f32[valid]) if (report_ulp and valid.any()) else np.empty(0)
    max_ulp = int(np.max(ulps)) if ulps.size else None
    median_ulp = float(np.median(ulps)) if ulps.size else None
    worst_abs_input = float(x32[valid_idx[int(np.argmax(abs_err))]]) if abs_err.size else None
    worst_ulp_input = float(x32[valid_idx[int(np.argmax(ulps))]]) if ulps.size else None
    return {
        "op": name,
        "domain": domain,
        "n": int(x32.size),
        "max_ulp": max_ulp,
        "median_ulp": median_ulp,
        "max_rel_err_vs_f64": max_rel,
        "max_abs_err_vs_f64": max_abs,
        "worst_input_abs": worst_abs_input,
        "worst_input_ulp": worst_ulp_input,
    }


def _measure_sum(dev: pahoe.Device, n: int = 2_000_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x32 = rng.standard_normal(n, dtype=np.float32)
    ref_f64 = float(np.sum(x32.astype(np.float64)))
    np_f32 = float(np.sum(x32))
    with pahoe.use_device(dev):
        gpu_f32 = float(np.sum(pahoe.asarray(x32, device=dev)).to_numpy())
    return {
        "op": f"sum ({n // 1_000_000}M f32)",
        "domain": "N(0, 1)",
        "n": n,
        "gpu_abs_err_vs_f64": abs(gpu_f32 - ref_f64),
        "numpy_abs_err_vs_f64": abs(np_f32 - ref_f64),
        "ratio_vs_numpy": (abs(gpu_f32 - ref_f64) / abs(np_f32 - ref_f64)) if np_f32 != ref_f64 else None,
    }


def run_suite(device_index: int = 0, n: int = 65536, sum_n: int = 2_000_000) -> dict:
    with pahoe.Device(device_index) as dev:
        info = dev.info()
        def lin(lo: float, hi: float) -> np.ndarray:
            return np.linspace(lo, hi, n, dtype=np.float32)
        # Log-spaced positive values spanning decades (for log)
        log_pos = np.geomspace(1e-30, 1e30, n, dtype=np.float32)
        rows = [
            _measure_unary(dev, "exp", "[-20, 20]", lin(-20.0, 20.0), np.exp, np.exp),
            _measure_unary(dev, "exp2", "[-100, 100]", lin(-100.0, 100.0), np.exp2, np.exp2),
            _measure_unary(dev, "expm1", "[-10, 10]", lin(-10.0, 10.0), np.expm1, np.expm1),
            _measure_unary(dev, "log", "[1e-30, 1e30]", log_pos, np.log, np.log),
            _measure_unary(dev, "log2", "[1e-30, 1e30]", log_pos, np.log2, np.log2),
            _measure_unary(dev, "log10", "[1e-30, 1e30]", log_pos, np.log10, np.log10),
            _measure_unary(dev, "log1p", "[-0.999, 1e4]", lin(-0.999, 1e4), np.log1p, np.log1p),
            _measure_unary(dev, "sqrt", "[0, 1e10]", lin(0.0, 1e10), np.sqrt, np.sqrt),
            _measure_unary(dev, "cbrt", "[-1e10, 1e10]", lin(-1e10, 1e10), np.cbrt, np.cbrt),
            _measure_unary(dev, "sinh", "[-15, 15]", lin(-15.0, 15.0), np.sinh, np.sinh),
            _measure_unary(dev, "cosh", "[-15, 15]", lin(-15.0, 15.0), np.cosh, np.cosh),
            _measure_unary(dev, "tanh", "[-20, 20]", lin(-20.0, 20.0), np.tanh, np.tanh),
            _measure_unary(dev, "sin", "[-pi, pi]", lin(-math.pi, math.pi), np.sin, np.sin, report_ulp=False),
            _measure_unary(dev, "cos", "[-pi, pi]", lin(-math.pi, math.pi), np.cos, np.cos, report_ulp=False),
            _measure_unary(dev, "sin", "[0, 1e5]", lin(0.0, 1e5), np.sin, np.sin, report_ulp=False),
            _measure_unary(dev, "cos", "[0, 1e5]", lin(0.0, 1e5), np.cos, np.cos, report_ulp=False),
            _measure_unary(dev, "sin", "[0, 1e9]", lin(0.0, 1e9), np.sin, np.sin, report_ulp=False),
            _measure_unary(dev, "cos", "[0, 1e9]", lin(0.0, 1e9), np.cos, np.cos, report_ulp=False),
            _measure_unary(dev, "tan", "[-1.5, 1.5]", lin(-1.5, 1.5), np.tan, np.tan),
            _measure_unary(dev, "asin", "[-1, 1]", lin(-1.0, 1.0), np.arcsin, np.arcsin, report_ulp=False),
            _measure_unary(dev, "acos", "[-1, 1]", lin(-1.0, 1.0), np.arccos, np.arccos, report_ulp=False),
            _measure_unary(dev, "atan", "[-1e4, 1e4]", lin(-1e4, 1e4), np.arctan, np.arctan),
            _measure_unary(dev, "asinh", "[-1e4, 1e4]", lin(-1e4, 1e4), np.arcsinh, np.arcsinh),
            _measure_unary(dev, "acosh", "[1, 1e4]", lin(1.0, 1e4), np.arccosh, np.arccosh),
            _measure_unary(dev, "atanh", "[-0.999, 0.999]", lin(-0.999, 0.999), np.arctanh, np.arctanh),
        ]
        sum_row = _measure_sum(dev, n=sum_n)
        return {
            "device": info.name,
            "driver": f"{info.driver_name} ({info.driver_info})" if getattr(info, "driver_info", None) else getattr(info, "driver_name", ""),
            "vulkan_api": getattr(info, "api_version", ""),
            "vendor_id": getattr(info, "vendor_id", None),
            "samples_per_op": n,
            "ops": rows,
            "reduction": sum_row,
        }


def _print_markdown(report: dict) -> None:
    print(f"### {report['device']} — {report['driver']} (Vulkan {report['vulkan_api']}, n={report['samples_per_op']:,})\n")
    print("| Op | Domain | Max ULP | Median ULP | Max rel err | Max abs err (vs f64) |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for r in report["ops"]:
        ulp = str(r["max_ulp"]) if r["max_ulp"] is not None else "n/a (near zeros)"
        med = f"{r['median_ulp']:.1f}" if r["median_ulp"] is not None else "—"
        rel = f"{r['max_rel_err_vs_f64']:.2e}" if r["max_rel_err_vs_f64"] is not None else "—"
        print(f"| `{r['op']}` | `{r['domain']}` | {ulp} | {med} | {rel} | {r['max_abs_err_vs_f64']:.2e} |")
    sr = report["reduction"]
    ratio = f" ({sr['ratio_vs_numpy']:.1f}× NumPy err)" if sr["ratio_vs_numpy"] is not None else ""
    print(
        f"\n- **`{sr['op']}` ({sr['domain']}):** "
        f"GPU abs err vs f64 = `{sr['gpu_abs_err_vs_f64']:.2e}`, "
        f"NumPy abs err vs f64 = `{sr['numpy_abs_err_vs_f64']:.2e}`{ratio}."
    )


def _print_worst_inputs(report: dict) -> None:
    print("\nWorst-case inputs (finite samples):\n")
    print("| Op | Domain | Worst x (max abs) | Worst x (max ULP) |")
    print("| --- | --- | ---: | ---: |")
    for r in report["ops"]:
        wa = f"{r['worst_input_abs']:.8g}" if r["worst_input_abs"] is not None else "—"
        wu = f"{r['worst_input_ulp']:.8g}" if r["worst_input_ulp"] is not None else "—"
        print(f"| `{r['op']}` | `{r['domain']}` | {wa} | {wu} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Vulkan device index (default: 0)")
    parser.add_argument("--n", type=int, default=65536, help="Samples per unary op (default: 65536)")
    parser.add_argument("--sum-n", type=int, default=2_000_000, help="Elements for float32 sum drift check")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    parser.add_argument("--worst", action="store_true", help="Append worst-case input table to Markdown output")
    args = parser.parse_args()

    report = run_suite(device_index=args.device, n=args.n, sum_n=args.sum_n)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_markdown(report)
        if args.worst:
            _print_worst_inputs(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

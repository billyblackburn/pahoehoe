"""CLI entrypoint: ``pahoe doctor``, ``pahoe profile``, ``pahoe compare``, ``pahoe run``, and ``pahoe cache-clear``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import pahoe
from pahoe._pretty import green, red, render_box, use_color
from pahoe.slang_rt import inprocess_slang_error

_DOCTOR_PROBE_SLANG = """
[[vk::binding(0, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float val; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(4, 1, 1)]
void doctor_probe(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = pc.val + float(tid.x);
}
"""


def _cmd_doctor(device_index: int, *, list_devices: bool = False, as_json: bool = False) -> int:
    if list_devices:
        n = pahoe.Device.count()
        devs_out: list[dict[str, Any]] = []
        for i in range(n):
            try:
                with pahoe.Device(i) as dev:
                    info = dev.info()
                    devs_out.append({
                        "index": i,
                        "name": info.name,
                        "vulkan_api": info.api_version,
                        "subgroup_size": info.subgroup_size,
                        "memory_mode": info.memory_mode,
                        "driver_name": info.driver_name,
                        "driver_info": info.driver_info,
                    })
            except Exception as exc:
                devs_out.append({"index": i, "error": str(exc)})
        if as_json:
            print(json.dumps({"device_count": n, "devices": devs_out}, indent=2))
        else:
            ansi = use_color()
            rows: list[tuple[str, str]] = []
            for d in devs_out:
                if "error" in d:
                    rows.append((f"[{d['index']}]", red(f"✗ unavailable ({d['error']})", ansi)))
                else:
                    rows.append(
                        (
                            f"[{d['index']}]",
                            f"{d['name']} · Vulkan {d['vulkan_api']} · "
                            f"subgroup {d['subgroup_size']} · {d['memory_mode']}",
                        )
                    )
            if not rows:
                rows.append(("", red("✗ No Vulkan physical devices found", ansi)))
            print(render_box(f"Vulkan Devices ({n})", [(None, rows)], color=ansi))
        return 0 if n > 0 else 1

    cdir = pahoe.cache_dir()
    spvs = list(cdir.glob("*.spv"))
    total_kb = round(sum(p.stat().st_size for p in spvs) / 1024.0, 1)

    report: dict[str, Any] = {
        "pahoehoe": pahoe.__version__,
        "shaders_dir": str(pahoe.shader_dir()),
        "spv_cache": {"path": str(cdir), "files": len(spvs), "kib": total_kb},
        "slangc": None,
        "inprocess_rt": {"ok": False},
        "device": None,
        "smoke_test": {"ok": False},
    }

    try:
        report["slangc"] = pahoe.slangc_version()
    except Exception as exc:
        report["slangc"] = f"unavailable ({exc})"

    if pahoe.is_inprocess_slang_available():
        probe = pahoe.compile_source_inprocess(_DOCTOR_PROBE_SLANG, entry="doctor_probe", module_name="doctor_probe")
        if probe.ok:
            report["inprocess_rt"] = {"ok": True, "spv_bytes": len(probe.spv), "compile_ms": round(probe.compile_ms, 1)}
        else:
            report["inprocess_rt"] = {"ok": False, "error": probe.diagnostics.strip()}
    else:
        report["inprocess_rt"] = {"ok": False, "error": inprocess_slang_error()}

    rc = 0
    try:
        with pahoe.Device(device_index) as dev:
            info = dev.info()
            report["device"] = {
                "index": device_index,
                "name": info.name,
                "vulkan_api": info.api_version,
                "driver_name": info.driver_name,
                "driver_info": info.driver_info,
                "vendor_id": f"0x{info.vendor_id:04x}",
                "device_id": f"0x{info.device_id:04x}",
                "driver_version": f"0x{info.driver_version:08x}",
                "subgroup_size": info.subgroup_size,
                "max_workgroup_size": list(info.max_workgroup_size),
                "max_push_constant_size": info.max_push_constant_size,
                "memory_mode": info.memory_mode,
                "validation": info.validation_enabled,
            }
            # End-to-end smoke test: compile -> dispatch -> download -> verify values
            if report["inprocess_rt"]["ok"]:
                kern = pahoe.compile_kernel(_DOCTOR_PROBE_SLANG, device=dev)
                out = pahoe.zeros((4,), device=dev)
                kern(out=out, val=10.0)
                vals = [float(v) for v in out.to_numpy().tolist()]
                ok_vals = vals == [10.0, 11.0, 12.0, 13.0]
                report["smoke_test"] = {"ok": ok_vals, "values": vals}
                if not ok_vals:
                    rc = 1
            else:
                report["smoke_test"] = {"ok": False, "error": "inprocess_rt unavailable"}
    except Exception as exc:
        report["device"] = {"index": device_index, "error": str(exc)}
        report["smoke_test"] = {"ok": False, "error": str(exc)}
        rc = 1

    if as_json:
        print(json.dumps(report, indent=2))
        return rc

    ansi = use_color()
    ip = report["inprocess_rt"]
    ip_status = (
        green(f"✓ OK (compiled {ip['spv_bytes']} B SPIR-V in {ip['compile_ms']:.1f} ms)", ansi)
        if ip["ok"]
        else red(f"✗ unavailable ({ip.get('error')})", ansi)
    )
    runtime_rows: list[tuple[str, str]] = [
        ("pahoehoe", str(report["pahoehoe"])),
        ("shaders_dir", str(report["shaders_dir"])),
        ("spv_cache", f"{cdir} ({len(spvs)} files, {total_kb:.1f} KiB)"),
        ("slangc", str(report["slangc"])),
        ("inprocess_rt", ip_status),
    ]

    sections: list[tuple[str | None, list[tuple[str, str]]]] = [("Runtime", runtime_rows)]
    dev_r = report["device"]
    if dev_r and "error" not in dev_r:
        dev_rows: list[tuple[str, str]] = [
            ("name", str(dev_r["name"])),
            ("vulkan_api", str(dev_r["vulkan_api"])),
        ]
        driver_desc = " ".join(part for part in (dev_r["driver_name"], dev_r["driver_info"]) if part)
        if driver_desc:
            dev_rows.append(("driver", driver_desc))
        dev_rows.extend(
            [
                (
                    "pci_ids",
                    f"vendor={dev_r['vendor_id']} device={dev_r['device_id']} driver_version={dev_r['driver_version']}",
                ),
                ("subgroup_size", str(dev_r["subgroup_size"])),
                ("max_wg_size", str(tuple(dev_r["max_workgroup_size"]))),
                ("max_push_const", f"{dev_r['max_push_constant_size']} B"),
                ("memory_mode", str(dev_r["memory_mode"])),
                ("validation", str(dev_r["validation"])),
            ]
        )
        sections.append((f"Device [{device_index}]", dev_rows))
        st = report["smoke_test"]
        st_text = (
            green(f"✓ OK ({st.get('values')})", ansi)
            if st["ok"]
            else red(f"✗ FAILED ({st.get('error', st.get('values'))})", ansi)
        )
        sections.append(("Smoke Test", [("result", st_text)]))
    else:
        err_msg = dev_r.get("error") if dev_r else "unknown"
        sections.append((f"Device [{device_index}]", [("status", red(f"✗ unavailable ({err_msg})", ansi))]))

    print(render_box(f"pahoehoe doctor · v{report['pahoehoe']}", sections, color=ansi))
    return rc


def _load_table_file(path_str: str) -> Any:
    """Load a tabular dataset (.parquet, .csv, .ipc/.arrow/.feather, .ndjson/.jsonl) for CLI EDA."""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Input dataset not found: {p}")
    ext = p.suffix.lower()

    # Prefer Polars if installed (handles Parquet, CSV, IPC, NDJSON cleanly via Arrow)
    try:
        import polars as pl

        if ext in (".parquet", ".pq"):
            return pl.read_parquet(p)
        if ext == ".csv":
            return pl.read_csv(p, infer_schema_length=10_000)
        if ext in (".ipc", ".arrow", ".feather"):
            return pl.read_ipc(p)
        if ext in (".ndjson", ".jsonl"):
            return pl.read_ndjson(p)
    except ImportError:
        pass

    # Fallback to PyArrow if installed
    try:
        import pyarrow.csv as pacsv
        import pyarrow.feather as pafeather
        import pyarrow.parquet as pq

        if ext in (".parquet", ".pq"):
            return pq.read_table(p)
        if ext == ".csv":
            return pacsv.read_csv(p)
        if ext in (".ipc", ".arrow", ".feather"):
            return pafeather.read_table(p)
    except ImportError:
        pass

    # Zero-dependency stdlib CSV fallback -> dict[str, pahoe.arrow.Column]
    if ext == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows or not reader.fieldnames:
            raise ValueError(f"CSV file {p} is empty or missing a header row")
        cols: dict[str, Any] = {}
        for col_name in reader.fieldnames:
            raw_vals = [r.get(col_name, "") for r in rows]
            parsed: list[float] = []
            is_num = True
            for v in raw_vals:
                if v == "" or v is None:
                    parsed.append(float("nan"))
                else:
                    try:
                        parsed.append(float(v))
                    except ValueError:
                        is_num = False
                        break
            if is_num:
                arr = np.asarray(parsed, dtype=np.float64)
                cols[col_name] = pahoe.arrow.from_numpy(arr, name=col_name)
        if not cols:
            raise ValueError(
                f"No numeric columns parsed in {p} via stdlib CSV fallback; install 'polars' or 'pyarrow' for full schema support."
            )
        return cols

    raise ImportError(
        f"Reading {ext!r} files requires optional dependency 'polars' or 'pyarrow'. "
        "Install with: pip install 'pahoehoe[arrow]'"
    )


def _cmd_profile(
    path: str,
    *,
    device_index: int = 0,
    num_bins: int = 16,
    correlations: bool = True,
    as_json: bool = False,
) -> int:
    data = _load_table_file(path)
    with pahoe.Device(device_index) as dev:
        prof = pahoe.eda.profile(data, num_bins=num_bins, correlations=correlations, device=dev)
    if as_json:
        print(prof.to_json())
    else:
        print(prof.to_markdown())
    return 0


def _cmd_compare(
    baseline: str,
    current: str,
    *,
    device_index: int = 0,
    psi_threshold: float = 0.2,
    fail_on_drift: bool = False,
    as_json: bool = False,
) -> int:
    base_data = _load_table_file(baseline)
    cur_data = _load_table_file(current)
    with pahoe.Device(device_index) as dev:
        rep = pahoe.eda.compare(base_data, cur_data, psi_threshold=psi_threshold, device=dev)
    if as_json:
        print(rep.to_json())
    else:
        print(rep.to_markdown())
    if fail_on_drift and not rep.passed:
        return 2
    return 0


def _parse_kv(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE argument, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty key in argument {item!r}")
        out[k] = v.strip()
    return out


def _cmd_run(
    shader_file: str,
    *,
    entry: str | None = None,
    n: int = 16,
    describe_only: bool = False,
    params: list[str] | None = None,
    inputs: list[str] | None = None,
    outputs: list[str] | None = None,
    device_index: int = 0,
    as_json: bool = False,
) -> int:
    p = Path(shader_file)
    if not p.exists():
        raise FileNotFoundError(f"Slang shader file not found: {p}")
    src = p.read_text(encoding="utf-8")

    with pahoe.Device(device_index) as dev:
        kern = pahoe.compile_kernel(src, entry=entry, device=dev)
        refl = kern.reflection
        cinfo = kern.runtime_compile_info
        meta: dict[str, Any] = {
            "shader": str(p),
            "device": dev.info().name,
            "entry": refl.entry,
            "describe": kern.describe(),
            "threadgroup": list(refl.threadgroup),
            "buffers": [
                {"name": b.name, "binding": b.binding, "writable": b.writable}
                for b in refl.buffers
            ],
            "push_fields": [
                {"name": f.name, "dtype": f.dtype, "offset": f.offset, "size": f.size}
                for f in refl.push_fields
            ],
            "push_bytes": refl.push_bytes,
            "spv_bytes": len(cinfo.spv) if cinfo else None,
            "compile_ms": round(cinfo.compile_ms, 2) if cinfo else None,
        }

        if describe_only:
            if as_json:
                print(json.dumps(meta, indent=2))
            else:
                print(kern.describe())
                print(
                    f"device={meta['device']} | spv={meta['spv_bytes']} B | "
                    f"compile={meta['compile_ms']} ms | push={meta['push_bytes']} B"
                )
            return 0

        in_map = _parse_kv(inputs or [])
        out_map = _parse_kv(outputs or [])
        param_raw = _parse_kv(params or [])

        # Allocate/load reflected buffers
        buf_kwargs: dict[str, pahoe.Array] = {}
        inferred_n = int(n)
        for b in refl.buffers:
            if b.name in in_map:
                arr_np = np.load(in_map[b.name])
                arr_gpu = pahoe.asarray(arr_np, device=dev)
                buf_kwargs[b.name] = arr_gpu
                inferred_n = arr_gpu.size
            elif b.writable:
                buf_kwargs[b.name] = pahoe.zeros((inferred_n,), dtype=np.float32, device=dev)
            else:
                buf_kwargs[b.name] = pahoe.arange(0, inferred_n, dtype=np.float32, device=dev)

        # Parse push constants according to reflected field dtypes
        push_kwargs: dict[str, Any] = {}
        auto_names = {"n", "count", "len", "length", "num_elements", "width", "height"}
        for fld in refl.push_fields:
            if fld.name in param_raw:
                raw_v = param_raw[fld.name]
                if fld.dtype in ("uint32", "int32"):
                    push_kwargs[fld.name] = int(raw_v)
                else:
                    push_kwargs[fld.name] = float(raw_v)
            elif fld.name not in auto_names:
                push_kwargs[fld.name] = 0 if fld.dtype in ("uint32", "int32") else 1.0

        unknown_params = set(param_raw) - {f.name for f in refl.push_fields}
        if unknown_params:
            raise ValueError(
                f"Unknown --param key(s) {sorted(unknown_params)}; "
                f"valid push fields: {[f.name for f in refl.push_fields]}"
            )

        t0 = time.perf_counter()
        kern(**buf_kwargs, **push_kwargs)
        pahoe.sync_all_devices()
        dispatch_ms = (time.perf_counter() - t0) * 1e3

        outputs_summary: dict[str, Any] = {}
        for b in refl.buffers:
            if b.writable or b.name in out_map:
                arr_np = buf_kwargs[b.name].to_numpy()
                if b.name in out_map:
                    np.save(out_map[b.name], arr_np)
                flat = arr_np.reshape(-1)
                outputs_summary[b.name] = {
                    "shape": list(arr_np.shape),
                    "dtype": str(arr_np.dtype),
                    "min": float(np.min(flat)) if flat.size else None,
                    "max": float(np.max(flat)) if flat.size else None,
                    "mean": float(np.mean(flat)) if flat.size else None,
                    "head": [float(v) for v in flat[:8].tolist()],
                    "saved_to": out_map.get(b.name),
                }

        meta["dispatch_ms"] = round(dispatch_ms, 3)
        meta["outputs"] = outputs_summary

        if as_json:
            print(json.dumps(meta, indent=2))
        else:
            print(f"{kern.describe()}  [{meta['device']}]")
            print(f"dispatch: {meta['dispatch_ms']:.3f} ms | compile: {meta['compile_ms']} ms")
            for name, info in outputs_summary.items():
                saved = f" -> {info['saved_to']}" if info["saved_to"] else ""
                print(f"  {name}{saved}: shape={info['shape']} dtype={info['dtype']} head={info['head']}")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pahoe", description="pahoehoe Slang-first Vulkan compute CLI")
    parser.add_argument("--version", action="version", version=f"pahoehoe {pahoe.__version__}")
    sub = parser.add_subparsers(dest="cmd")

    p_doc = sub.add_parser("doctor", help="Inspect Vulkan device, Slang compiler, and run end-to-end smoke test")
    p_doc.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")
    p_doc.add_argument("--list", action="store_true", help="List all available Vulkan physical devices")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")

    p_prof = sub.add_parser("profile", help="Run GPU EDA profiling on a Parquet/CSV/IPC dataset")
    p_prof.add_argument("path", help="Path to .parquet, .csv, .ipc/.arrow, or .ndjson dataset")
    p_prof.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")
    p_prof.add_argument("--bins", type=int, default=16, help="Histogram bin count (default: 16)")
    p_prof.add_argument("--no-corr", action="store_true", help="Skip pairwise Pearson correlations")
    p_prof.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")

    p_cmp = sub.add_parser("compare", help="Run GPU EDA drift comparison between baseline and current datasets")
    p_cmp.add_argument("baseline", help="Baseline dataset path (.parquet, .csv, .ipc)")
    p_cmp.add_argument("current", help="Current dataset path (.parquet, .csv, .ipc)")
    p_cmp.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")
    p_cmp.add_argument("--psi-threshold", type=float, default=0.2, help="PSI drift threshold (default: 0.2)")
    p_cmp.add_argument("--fail-on-drift", action="store_true", help="Exit with code 2 if drift is detected")
    p_cmp.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")

    p_run = sub.add_parser("run", help="Compile, reflect, and optionally dispatch a .slang compute shader")
    p_run.add_argument("shader", help="Path to a .slang compute shader file")
    p_run.add_argument("--entry", default=None, help="Entry-point function name (auto-detected if single)")
    p_run.add_argument("--n", type=int, default=16, help="Default element count for auto-allocated buffers")
    p_run.add_argument("--describe", action="store_true", help="Compile and print reflected signature without running")
    p_run.add_argument("--param", action="append", default=[], help="Push-constant uniform as NAME=VALUE (repeatable)")
    p_run.add_argument("--input", action="append", default=[], help="Load input buffer from .npy as NAME=PATH")
    p_run.add_argument("--output", action="append", default=[], help="Save output buffer to .npy as NAME=PATH")
    p_run.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")
    p_run.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")

    sub.add_parser("cache-clear", help="Remove all cached .spv files")

    args = parser.parse_args(argv)
    if args.cmd in (None, "doctor"):
        return _cmd_doctor(
            getattr(args, "device", 0),
            list_devices=getattr(args, "list", False),
            as_json=getattr(args, "as_json", False),
        )
    if args.cmd == "profile":
        return _cmd_profile(
            args.path,
            device_index=args.device,
            num_bins=args.bins,
            correlations=not args.no_corr,
            as_json=args.as_json,
        )
    if args.cmd == "compare":
        return _cmd_compare(
            args.baseline,
            args.current,
            device_index=args.device,
            psi_threshold=args.psi_threshold,
            fail_on_drift=args.fail_on_drift,
            as_json=args.as_json,
        )
    if args.cmd == "run":
        return _cmd_run(
            args.shader,
            entry=args.entry,
            n=args.n,
            describe_only=args.describe,
            params=args.param,
            inputs=args.input,
            outputs=args.output,
            device_index=args.device,
            as_json=args.as_json,
        )
    if args.cmd == "cache-clear":
        removed = pahoe.clear_cache()
        print(f"Removed {removed} cached .spv files from {pahoe.cache_dir()}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CLI entrypoint: ``pahoe doctor [--json] [--list]`` and ``pahoe cache-clear``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import pahoe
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
            print(f"Found {n} Vulkan physical device(s):")
            for d in devs_out:
                if "error" in d:
                    print(f"  [{d['index']}] unavailable ({d['error']})")
                else:
                    print(
                        f"  [{d['index']}] {d['name']} "
                        f"(Vulkan {d['vulkan_api']}, subgroup={d['subgroup_size']}, {d['memory_mode']})"
                    )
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

    print(f"pahoehoe      : {report['pahoehoe']}")
    print(f"shaders_dir   : {report['shaders_dir']}")
    print(f"spv_cache     : {cdir} ({len(spvs)} files, {total_kb:.1f} KiB)")
    print(f"slangc        : {report['slangc']}")
    ip = report["inprocess_rt"]
    if ip["ok"]:
        print(f"inprocess_rt  : OK (compiled {ip['spv_bytes']} B SPIR-V in {ip['compile_ms']:.1f} ms)")
    else:
        print(f"inprocess_rt  : unavailable ({ip.get('error')})")
    dev_r = report["device"]
    if dev_r and "error" not in dev_r:
        print(f"device[{device_index}]     : {dev_r['name']}")
        print(f"vulkan_api    : {dev_r['vulkan_api']}")
        driver_desc = " ".join(part for part in (dev_r["driver_name"], dev_r["driver_info"]) if part)
        if driver_desc:
            print(f"driver        : {driver_desc}")
        print(
            f"pci_ids       : vendor={dev_r['vendor_id']} "
            f"device={dev_r['device_id']} driver_version={dev_r['driver_version']}"
        )
        print(f"subgroup_size : {dev_r['subgroup_size']}")
        print(f"max_wg_size   : {tuple(dev_r['max_workgroup_size'])}")
        print(f"max_push_const: {dev_r['max_push_constant_size']} B")
        print(f"memory_mode   : {dev_r['memory_mode']}")
        print(f"validation    : {dev_r['validation']}")
        st = report["smoke_test"]
        print(f"smoke_test    : {'OK' if st['ok'] else 'FAILED'} ({st.get('values', st.get('error'))})")
    else:
        print(f"device[{device_index}]     : unavailable ({dev_r.get('error') if dev_r else 'unknown'})")
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pahoe", description="pahoehoe Slang-first Vulkan compute CLI")
    parser.add_argument("--version", action="version", version=f"pahoehoe {pahoe.__version__}")
    sub = parser.add_subparsers(dest="cmd")

    p_doc = sub.add_parser("doctor", help="Inspect Vulkan device, Slang compiler, and run end-to-end smoke test")
    p_doc.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")
    p_doc.add_argument("--list", action="store_true", help="List all available Vulkan physical devices")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")

    sub.add_parser("cache-clear", help="Remove all cached .spv files")

    args = parser.parse_args(argv)
    if args.cmd in (None, "doctor"):
        return _cmd_doctor(
            getattr(args, "device", 0),
            list_devices=getattr(args, "list", False),
            as_json=getattr(args, "as_json", False),
        )
    if args.cmd == "cache-clear":
        removed = pahoe.clear_cache()
        print(f"Removed {removed} cached .spv files from {pahoe.cache_dir()}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CLI entrypoint: ``python -m pahoe doctor`` and ``python -m pahoe cache-clear``."""

from __future__ import annotations

import argparse
import sys

import pahoe


def _cmd_doctor(device_index: int) -> int:
    print(f"pahoehoe      : {pahoe.__version__}")
    print(f"shaders_dir   : {pahoe.shader_dir()}")
    cdir = pahoe.cache_dir()
    spvs = list(cdir.glob("*.spv"))
    total_kb = sum(p.stat().st_size for p in spvs) / 1024.0
    print(f"spv_cache     : {cdir} ({len(spvs)} files, {total_kb:.1f} KiB)")
    try:
        print(f"slangc        : {pahoe.slangc_version()}")
    except Exception as exc:
        print(f"slangc        : unavailable ({exc})")
    print(f"inprocess_rt  : {pahoe.is_inprocess_slang_available()}")
    try:
        with pahoe.Device(device_index) as dev:
            info = dev.info()
            print(f"device[{device_index}]     : {info.name}")
            print(f"vulkan_api    : {info.api_version}")
            print(f"driver        : {info.driver_name} {info.driver_info}".rstrip())
            print(
                f"ids           : vendor=0x{info.vendor_id:04x} device=0x{info.device_id:04x} "
                f"driver_version=0x{info.driver_version:08x}"
            )
            print(f"subgroup_size : {info.subgroup_size}")
            print(f"max_wg_size   : {info.max_workgroup_size}")
            print(f"max_push_const: {info.max_push_constant_size} B")
            print(f"memory_mode   : {info.memory_mode}")
            print(f"validation    : {info.validation_enabled}")
    except Exception as exc:
        print(f"device[{device_index}]     : unavailable ({exc})")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pahoe", description="pahoehoe Slang-first Vulkan compute CLI")
    sub = parser.add_subparsers(dest="cmd")

    p_doc = sub.add_parser("doctor", help="Inspect Vulkan device, Slang compiler, and SPV cache")
    p_doc.add_argument("--device", type=int, default=0, help="Vulkan physical device index (default: 0)")

    sub.add_parser("cache-clear", help="Remove all cached .spv files")

    args = parser.parse_args(argv)
    if args.cmd in (None, "doctor"):
        return _cmd_doctor(getattr(args, "device", 0))
    if args.cmd == "cache-clear":
        removed = pahoe.clear_cache()
        print(f"Removed {removed} cached .spv files from {pahoe.cache_dir()}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

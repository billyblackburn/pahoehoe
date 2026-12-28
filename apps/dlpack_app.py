"""DLPack kDLVulkan Zero-Copy Tensor Pipeline — plain-Python surface app (no marimo).

Producer device A computes an animated scalar field into a shareable buffer
(``pahoe.dlpack.empty_shareable``) and exports it as a ``kDLVulkan`` (device
type 7) DLPack PyCapsule.  Consumer device B imports the capsule zero-copy and
runs a GPU tonemapping kernel into an RGBA frame; only the final RGBA frame is
downloaded for display.  A CPU DLPack roundtrip and raw FD handoff are also
checked at startup.

Run:
    python apps/dlpack_app.py                            # 1 headless frame + summary
    python apps/dlpack_app.py --frames 3 --out dlpack_app.png
    python apps/dlpack_app.py --serve
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pahoe
from pahoe import dlpack

_APPS_DIR = Path(__file__).resolve().parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

_PRODUCE_SLANG = """
[[vk::binding(0, 0)]] RWStructuredBuffer<float> field;
struct ProducePC {
    uint W;
    uint H;
    float t;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<ProducePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void produce(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H)) * 2.0f - 1.0f;
    float r = length(uv);
    float a = atan2(uv.y, uv.x);
    float v = 0.5f + 0.5f * sin(r * 14.0f - pc.t * 2.4f + sin(a * 3.0f + pc.t) * 1.7f) * exp(-r * 0.8f);
    field[tid.y * pc.W + tid.x] = saturate(v);
}
"""

_CONSUME_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba_out;
struct ConsumePC {
    uint W;
    uint H;
    float exposure;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<ConsumePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void consume(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    uint i = tid.y * pc.W + tid.x;
    float v = clamp(field[i] * pc.exposure, 0.0f, 1.0f);
    float3 c0 = float3(0.02f, 0.03f, 0.12f);
    float3 c1 = float3(0.10f, 0.45f, 0.85f);
    float3 c2 = float3(0.95f, 0.45f, 0.20f);
    float3 c3 = float3(1.00f, 0.95f, 0.75f);
    float3 c = (v < 0.333f) ? lerp(c0, c1, v * 3.0f)
             : (v < 0.667f) ? lerp(c1, c2, (v - 0.333f) * 3.0f)
             : lerp(c2, c3, (v - 0.667f) * 3.0f);
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H)) * 2.0f - 1.0f;
    float vig = saturate(1.0f - 0.22f * dot(uv, uv));
    c *= vig;
    uint r8 = uint(saturate(c.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(c.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(c.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"""


def _cpu_dlpack_roundtrip(dev: pahoe.Device) -> float:
    src = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    gpu = pahoe.from_dlpack(src, device=dev)
    back = np.from_dlpack(gpu)
    return float(np.max(np.abs(back - src)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — DLPack kDLVulkan Zero-Copy Pipeline (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--width", type=int, default=384, help="Square output size (default: 384).")
    parser.add_argument("--exposure", type=float, default=1.0, help="Tonemap exposure (default: 1.0).")
    args = parser.parse_args(argv)
    if args.width < 16:
        parser.error("--width must be >= 16")

    size = int(args.width)
    with pahoe.Device(0) as dev_a, pahoe.Device(0) as dev_b:
        info = dev_a.info()
        caps = dlpack.capabilities(dev_a)
        zero_copy = bool(caps.vulkan_external_memory)
        cpu_err = _cpu_dlpack_roundtrip(dev_a)
        if cpu_err != 0.0:
            raise AssertionError(f"CPU DLPack roundtrip mismatch: max_abs_err={cpu_err}")

        producer = pahoe.compile_kernel(_PRODUCE_SLANG, entry="produce", device=dev_a)
        consumer = pahoe.compile_kernel(_CONSUME_SLANG, entry="consume", device=dev_b)
        rgba_buf = dev_b.buffer((size * size,), np.uint32)
        if zero_copy:
            shared = dlpack.empty_shareable((size, size), np.float32, device=dev_a)
        else:
            shared = pahoe.zeros((size, size), dtype=pahoe.float32, device=dev_a)

        fd_note = "n/a"
        if zero_copy:
            shared.buffer.upload(np.full((size, size), 0.25, dtype=np.float32))
            with dlpack.export_external_buffer(shared, copy=False) as handle:
                imported_probe = dlpack.import_external_buffer(handle, shape=(size, size), dtype=np.float32, device=dev_b)
                fd_note = f"{handle.handle_type} copied={handle.is_copied}"
                imported_probe.buffer.close()
            shared.buffer.upload(np.zeros((size, size), dtype=np.float32))

        grid = ((size + 15) // 16, (size + 15) // 16, 1)
        state = {
            "lock": threading.Lock(),
            "frame": 0,
            "target_fps": int(args.fps),
            "fps_ema": 60.0,
            "gpu_ms": 0.0,
            "prod_dispatches": 0,
            "cons_dispatches": 0,
            "prod_uploads": 0,
            "prod_downloads": 0,
            "cons_uploads": 0,
            "cons_downloads": 0,
        }

        def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
            with state["lock"]:
                frame_idx = int(state["frame"])
                t_val = frame_idx * (2.0 * math.pi / 120.0)
                dev_a.reset_stats()
                dev_b.reset_stats()
                t0 = time.perf_counter()
                producer(field=shared, W=size, H=size, t=t_val, pad=0.0, grid=grid)
                if zero_copy:
                    cap = shared.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev_a.index), copy=False)
                    imported = dlpack.import_vulkan_dlpack(cap, device=dev_b)
                    consumer(field=imported, rgba_out=rgba_buf, W=size, H=size, exposure=float(args.exposure), pad=0.0, grid=grid)
                    rgba = rgba_buf.to_numpy().view(np.uint8).reshape(size, size, 4).copy()
                    imported.buffer.close()
                else:
                    # Single-device fallback: still exercises the same producer/consumer kernels.
                    consumer(field=shared, rgba_out=rgba_buf, W=size, H=size, exposure=float(args.exposure), pad=0.0, grid=grid)
                    rgba = rgba_buf.to_numpy().view(np.uint8).reshape(size, size, 4).copy()
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                st_a, st_b = dev_a.stats(), dev_b.stats()
                if zero_copy:
                    if st_a.uploads != 0 or st_a.downloads != 0:
                        raise AssertionError(f"DLPack producer crossed host boundary: {st_a}")
                    if st_b.uploads != 0 or st_b.downloads != 1:
                        raise AssertionError(f"DLPack consumer expected 0 uploads / 1 display download, got: {st_b}")
                state["prod_dispatches"] = int(st_a.dispatches)
                state["prod_uploads"] = int(st_a.uploads)
                state["prod_downloads"] = int(st_a.downloads)
                state["cons_dispatches"] = int(st_b.dispatches)
                state["cons_uploads"] = int(st_b.uploads)
                state["cons_downloads"] = int(st_b.downloads)
                state["gpu_ms"] = gpu_ms
                fps_val = state["fps_ema"]
                state["frame"] = frame_idx + 1

            mode = "kDLVulkan zero-copy" if zero_copy else "single-device fallback"
            hud = (
                f"{fps_val:.1f} FPS  |  DLPack {mode}  |  {size}x{size}  |  "
                f"A: {st_a.uploads}up/{st_a.downloads}down  B: {st_b.uploads}up/{st_b.downloads}down  |  GPU {gpu_ms:.2f} ms"
            )
            return rgba, hud

        description = (
            f"<p>Producer device A computes an animated scalar field into a "
            f"<code>pahoe.dlpack.empty_shareable</code> buffer and exports a <code>kDLVulkan</code> (device type 7) "
            f"DLPack PyCapsule; consumer device B imports it zero-copy and tonemaps to RGBA on "
            f"<code>{info.name}</code>.</p>"
            f"<p>Mode: <b>{'kDLVulkan zero-copy' if zero_copy else 'single-device fallback (no external memory)'}</b> · "
            f"CPU DLPack roundtrip max error <code>{cpu_err:.1e}</code> · FD handoff <code>{fd_note}</code> · "
            "per frame: producer 0 uploads / 0 downloads, consumer 0 uploads / 1 final display download.</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--width</code>, <code>--exposure</code>, "
            "<code>--frames</code>, <code>--out</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — DLPack kDLVulkan Zero-Copy Tensor Pipeline",
            width=size,
            height=size,
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"dlpack_app.py OK: size={size}x{size} frames={args.frames} zero_copy={zero_copy} mode="
            f"{'kDLVulkan' if zero_copy else 'single-device'} "
            f"producer={state['prod_uploads']}up/{state['prod_downloads']}down/{state['prod_dispatches']}disp "
            f"consumer={state['cons_uploads']}up/{state['cons_downloads']}down/{state['cons_dispatches']}disp "
            f"cpu_roundtrip_err={cpu_err:.1e} fd={fd_note} gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

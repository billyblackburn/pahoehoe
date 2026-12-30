"""pahoe.Image GPU Image Pipeline — plain-Python surface app (no marimo).

Demonstrates the ``pahoe.Image`` surface end to end: an uploaded RGBA8 pattern
runs through GPU ``NV12`` (BT.709 limited) -> ``RGBA8`` -> linear resize ->
custom Slang ``Texture2D`` + ``SamplerState`` -> ``RWTexture2D`` warped/vignette
kernel -> ``RGBA8``, with zero host transfers inside the image graph and a
single display download per frame.

Run:
    python apps/image_app.py                             # 1 headless frame + summary
    python apps/image_app.py --frames 3 --out image_app.png
    python apps/image_app.py --serve                     # live HTML + MJPEG viewer
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pahoe

_APPS_DIR = Path(__file__).resolve().parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

_IMAGE_FILTER_SLANG = """
[[vk::binding(0, 0)]] Texture2D<float4> tex;
[[vk::binding(1, 0)]] SamplerState samp;
[[vk::binding(2, 0)]] RWTexture2D<float4> outTex;

struct FilterPC {
    uint W;
    uint H;
    float time;
    float strength;
};
[[vk::push_constant]] ConstantBuffer<FilterPC> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H));
    float2 c = uv - 0.5f;
    float r = length(c);
    float ang = pc.strength * exp(-r * 3.5f) * sin(pc.time + r * 18.0f);
    float cs = cos(ang);
    float sn = sin(ang);
    float2 warped = float2(c.x * cs - c.y * sn, c.x * sn + c.y * cs) + 0.5f;
    float2 rip = 0.006f * float2(sin(uv.y * 28.0f + pc.time * 2.0f), cos(uv.x * 24.0f - pc.time * 1.6f));
    float2 suv = clamp(warped + rip, float2(0.0f, 0.0f), float2(1.0f, 1.0f));
    float4 col = tex.SampleLevel(samp, suv, 0);
    float vig = saturate(1.0f - 0.35f * dot(c, c));
    outTex[tid.xy] = float4(col.rgb * vig, 1.0f);
}
"""


def _create_image(dev: pahoe.Device, width: int, height: int, fmt: str, usage: tuple[str, ...]):
    for tiling, handle_type in (("auto", "auto"), ("linear", "opaque_fd"), ("optimal", "opaque_fd")):
        if dev.image_capabilities(
            width=width,
            height=height,
            format=fmt,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
        ).supported:
            return dev.create_image(width, height, format=fmt, usage=usage, tiling=tiling, handle_type=handle_type)
    return None


def _make_pattern(width: int, height: int, frame: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / max(1, width - 1)
    v = yy / max(1, height - 1)
    phase = frame * 0.09
    r = 0.5 + 0.5 * np.sin(6.2831853 * (u * 1.3 + phase))
    g = 0.5 + 0.5 * np.sin(6.2831853 * (v * 1.7 - phase * 0.7 + 0.33))
    b = 0.5 + 0.5 * np.sin(6.2831853 * ((u + v) * 0.9 + phase * 1.3 + 0.66))
    # Moving rings + checker blocks + bright diagonal band as sharp edges for resize/color checks.
    cx, cy = 0.5 + 0.28 * np.cos(phase * 1.4), 0.5 + 0.25 * np.sin(phase * 1.1)
    rad = np.sqrt((u - cx) ** 2 + (v - cy) ** 2)
    rings = np.sin(rad * 46.0 - phase * 3.0) > 0.0
    checker = ((xx // max(1, width // 16) + yy // max(1, height // 12) + frame // 8) % 2) == 0
    rgb = np.stack([r, g, b], axis=-1)
    rgb[rings] = rgb[rings] * 0.55 + np.array([0.95, 0.55, 0.18], dtype=np.float32) * 0.45
    rgb[checker & ~rings] *= 0.72
    band = np.abs((u + v) - (1.0 + 0.25 * np.sin(phase * 1.7))) < 0.035
    rgb[band] = np.array([0.97, 0.98, 1.0], dtype=np.float32)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — pahoe.Image GPU Pipeline (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--width", type=int, default=480, help="Output width (input is half size; default: 480).")
    parser.add_argument("--height", type=int, default=360, help="Output height (input is half size; default: 360).")
    parser.add_argument("--strength", type=float, default=0.9, help="Swirl kernel strength (default: 0.9).")
    args = parser.parse_args(argv)
    if args.width < 32 or args.height < 32 or args.width % 4 != 0 or args.height % 4 != 0:
        parser.error("--width/--height must be >= 32 and divisible by 4")

    w, h = int(args.width), int(args.height)
    in_w, in_h = w // 2, h // 2
    with pahoe.Device(0) as dev:
        info = dev.info()
        src_img = _create_image(dev, in_w, in_h, "rgba8", ("transfer_src", "transfer_dst", "sampled"))
        dst_img = _create_image(
            dev, w, h, "rgba32f", ("transfer_src", "transfer_dst", "sampled", "storage")
        )
        if src_img is None or dst_img is None:
            print(f"SKIP: {info.name} lacks an external image configuration for this pipeline")
            return 0
        sampler = dev.create_sampler(mag_filter="linear", min_filter="linear", address_u="clamp_to_edge", address_v="clamp_to_edge")
        kernel = pahoe.compile_kernel(_IMAGE_FILTER_SLANG, entry="main", device=dev, use_cache=False)

        state = {
            "lock": threading.Lock(),
            "frame": 0,
            "target_fps": int(args.fps),
            "fps_ema": 60.0,
            "gpu_ms": 0.0,
            "dispatches": 0,
        }
        grid = ((w + 7) // 8, (h + 7) // 8, 1)

        def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
            with state["lock"]:
                frame_idx = int(state["frame"])
                src_img.from_numpy(_make_pattern(in_w, in_h, frame_idx))
                dev.reset_stats()
                t0 = time.perf_counter()
                nv12 = src_img.convert("nv12", matrix="bt709", range="limited")
                rgba_rt = nv12.convert("rgba8", matrix="bt709", range="limited")
                resized = rgba_rt.resize(w, h, filter="linear")
                kernel(
                    tex=resized,
                    samp=sampler,
                    outTex=dst_img,
                    W=w,
                    H=h,
                    time=frame_idx * 0.08,
                    strength=float(args.strength),
                    grid=grid,
                )
                final_img = dst_img.convert("rgba8")
                rgba = final_img.to_numpy().copy()
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                nv12.close()
                rgba_rt.close()
                resized.close()
                final_img.close()
                stats = dev.stats()
                if stats.uploads != 0:
                    raise AssertionError(f"Image pipeline performed host uploads={stats.uploads}; expected 0")
                if stats.downloads != 1:
                    raise AssertionError(
                        f"Image pipeline performed downloads={stats.downloads}; expected only the final display copy"
                    )
                state["gpu_ms"] = gpu_ms
                state["dispatches"] = int(stats.dispatches)
                fps_val = state["fps_ema"]
                state["frame"] = frame_idx + 1

            if rgba.ndim != 3 or rgba.shape[2] != 4:
                raise AssertionError(f"unexpected rgba8 frame shape {rgba.shape}")
            hud = (
                f"{fps_val:.1f} FPS  |  pahoe.Image M0-M2  |  {in_w}x{in_h}->{w}x{h}  |  "
                f"rgba8->nv12->rgba8->resize->kernel->rgba8  |  GPU {gpu_ms:.2f} ms"
            )
            return rgba, hud

        description = (
            f"<p>Full <code>pahoe.Image</code> GPU pipeline on <code>{info.name}</code> ({info.driver_name}): "
            f"uploaded <code>{in_w}×{in_h}</code> RGBA8 pattern → GPU NV12 BT.709 limited conversion → back to RGBA8 → "
            f"linear resize to <code>{w}×{h}</code> → custom Slang <code>Texture2D</code> + "
            f"<code>SamplerState</code> → <code>RWTexture2D</code> swirl/vignette kernel → RGBA8.</p>"
            f"<p>Image graph stats per frame: <code>uploads=0</code>, <code>downloads=1</code> (final display copy), "
            f"zero custom host transfers. For native Wayland/EGL presentation see "
            f"<code>examples/integrations/media/wayland_nv12_presenter_example.py</code> and "
            f"<code>vulkan_compute_to_egl_texture.py</code>.</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--width</code>, <code>--height</code>, "
            "<code>--strength</code>, <code>--frames</code>, <code>--out</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — pahoe.Image GPU Image Pipeline",
            width=w,
            height=h,
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"image_app.py OK: {in_w}x{in_h}->{w}x{h} frames={args.frames} "
            f"pipeline=rgba8->nv12->rgba8->resize->kernel->rgba8 dispatches={state['dispatches']} "
            f"uploads=0 downloads=1/frame gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

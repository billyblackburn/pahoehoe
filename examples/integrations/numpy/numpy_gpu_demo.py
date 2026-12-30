"""NumPy on Vulkan — ordinary NumPy code running on a ``pahoe.Array`` (GPU).

Highlights pahoehoe's NumPy NEP-13/NEP-18 protocols: the same ``np.sqrt``,
``np.sin``, ``np.exp`` expressions run unchanged on a ``pahoe.Array``. Each frame
computes an animated interference field through the NumPy API, colorizes it with
a Slang storage-image kernel, and (optionally) streams it zero-copy into OBS via
``obs-vkinterop``.

Run headless parity/benchmark:
    python examples/integrations/numpy/numpy_gpu_demo.py
    python examples/integrations/numpy/numpy_gpu_demo.py --save frame.png

Stream live into OBS (source channel ``numpy``, or `--obs-channel`):
    PYTHONPATH=../obs-vkinterop/python python examples/integrations/numpy/numpy_gpu_demo.py \
        --obs-channel numpy --seconds 30
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pahoe

OUT_W, OUT_H = 1920, 1080
FIELD_W, FIELD_H = 960, 540


def _grid_arrays(gw: int = FIELD_W, gh: int = FIELD_H, aspect: float = OUT_H / OUT_W):
    xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None] * aspect
    return np.broadcast_to(xs, (gh, gw)).copy(), np.broadcast_to(ys, (gh, gw)).copy()


def make_grid(dev: pahoe.Device, gw: int = FIELD_W, gh: int = FIELD_H):
    x_np, y_np = _grid_arrays(gw, gh)
    return pahoe.asarray(x_np, device=dev), pahoe.asarray(y_np, device=dev)


def field_frame(x, y, t, cx, cy):
    """Code shown on screen; runs unchanged on NumPy arrays or pahoe.Array."""
    r1 = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r2 = np.sqrt((x + cx) ** 2 + (y + cy * 0.6) ** 2)
    wave = np.sin(r1 * 24 - t * 4)
    wave = wave + np.sin(r2 * 30 + t * 3.2)
    env = np.exp(-r1 * 2.2) + np.exp(-r2 * 2.6)
    field = wave * (0.25 + 0.75 * env)
    return field * np.exp(-(x * x + y * y) * 0.35)


_COLORIZE_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst;

struct ColorPC {
    uint width;
    uint height;
    uint gw;
    uint gh;
};
[[vk::push_constant]] ConstantBuffer<ColorPC> pc;

float3 pal(float t) {
    float3 c0 = float3(0.006f, 0.010f, 0.030f);
    float3 c1 = float3(0.030f, 0.060f, 0.180f);
    float3 c2 = float3(0.020f, 0.550f, 0.850f);
    float3 c3 = float3(0.150f, 0.950f, 0.800f);
    float3 c4 = float3(1.000f, 0.880f, 0.520f);
    float3 c5 = float3(1.000f, 0.450f, 0.250f);
    float x = saturate(t) * 5.0f;
    if (x < 1.0f) return lerp(c0, c1, x);
    if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
    if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
    if (x < 4.0f) return lerp(c3, c4, x - 3.0f);
    return lerp(c4, c5, x - 4.0f);
}

float sample_field(float2 uv) {
    float2 sp = uv * float2(pc.gw, pc.gh) - 0.5f;
    int2 i = int2(floor(sp));
    float2 f = frac(sp);
    int2 hi_max = int2(int(pc.gw) - 1, int(pc.gh) - 1);
    int2 lo = clamp(i, int2(0, 0), hi_max);
    int2 hi = clamp(i + 1, int2(0, 0), hi_max);
    uint gw = pc.gw;
    float v00 = field[uint(lo.y) * gw + uint(lo.x)];
    float v10 = field[uint(lo.y) * gw + uint(hi.x)];
    float v01 = field[uint(hi.y) * gw + uint(lo.x)];
    float v11 = field[uint(hi.y) * gw + uint(hi.x)];
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void colorize(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float2 uv = (float2(tid.x, tid.y) + 0.5f) / float2(pc.width, pc.height);
    float v = sample_field(uv);
    float t = saturate(pow(saturate(abs(v) * 0.9f), 0.72f));
    float3 col = pal(t);
    col += float3(0.05f, 0.12f, 0.20f) * saturate(abs(v) * 0.5f);
    float2 q = uv - 0.5f;
    col *= lerp(0.65f, 1.0f, saturate(1.0f - dot(q, q) * 1.2f));
    // Dim the top strip so the OBS title/subtitle stays readable.
    col *= lerp(0.35f, 1.0f, smoothstep(0.15f, 0.235f, uv.y));
    dst[uint2(tid.x, tid.y)] = float4(saturate(col), 1.0f);
}
"""


def _frame_params(t: float) -> tuple[float, float]:
    a = t * 0.9
    return float(0.30 * math.cos(a)), float(0.22 * math.sin(a * 0.8))


def _save_png(path: Path, rgba: np.ndarray) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("--save requires optional Pillow (pillow)") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(path)


def _run_benchmark(dev: pahoe.Device, args, x, y, x_np, y_np, color_kern, off_img) -> int:
    t_check = 1.0
    cx, cy = _frame_params(t_check)
    cpu = field_frame(x_np, y_np, t_check, cx, cy)
    gpu = field_frame(x, y, t_check, cx, cy).to_numpy()
    max_diff = float(np.max(np.abs(cpu - gpu)))
    if not np.allclose(cpu, gpu, rtol=0.0, atol=1e-4):
        raise RuntimeError(f"NumPy parity failed: max abs diff {max_diff:.3g}")

    t0 = time.perf_counter()
    for f in range(5):
        tt = f / 60.0
        cx, cy = _frame_params(tt)
        field_frame(x_np, y_np, tt, cx, cy)
    cpu_ms = (time.perf_counter() - t0) / 5.0 * 1000.0

    dev.reset_stats()
    grid = ((OUT_W + 7) // 8, (OUT_H + 7) // 8, 1)
    t0 = time.perf_counter()
    for f in range(args.frames):
        tt = f / 60.0
        cx, cy = _frame_params(tt)
        field = field_frame(x, y, tt, cx, cy)
        color_kern(
            field=field.buffer,
            dst=off_img,
            width=OUT_W,
            height=OUT_H,
            gw=FIELD_W,
            gh=FIELD_H,
            grid=grid,
        )
    dev.sync()
    elapsed = time.perf_counter() - t0
    stats = dev.stats()
    print(f"parity: max |NumPy - pahoe| = {max_diff:.3g} (float32, grid {FIELD_W}x{FIELD_H})")
    print(f"CPU NumPy: {cpu_ms:.2f} ms/frame")
    print(
        f"pahoe Vulkan: {elapsed / args.frames * 1000.0:.2f} ms/frame "
        f"({args.frames / elapsed:.1f} FPS, {stats.dispatches} dispatches)"
    )
    print(f"streaming-loop transfers: uploads={stats.uploads} downloads={stats.downloads}")

    if args.save:
        cx, cy = _frame_params(0.0)
        field = field_frame(x, y, 0.0, cx, cy)
        color_kern(
            field=field.buffer,
            dst=off_img,
            width=OUT_W,
            height=OUT_H,
            gw=FIELD_W,
            gh=FIELD_H,
            grid=grid,
        )
        dev.sync()
        _save_png(Path(args.save), off_img.to_numpy())
        print(f"saved {args.save}")
    return 0


def _open_obs_channel(
    dev: pahoe.Device,
    width: int,
    height: int,
    channel: str,
    *,
    slots: int = 3,
    sender_lib: str | None = None,
):
    try:
        from obs_vkinterop import OBS_VKINTEROP_DRM_FORMAT_ABGR8888, ExternalSender
    except ImportError as exc:
        raise RuntimeError(
            "OBS streaming needs obs-vkinterop's Python wrapper: add "
            "obs-vkinterop/python to PYTHONPATH (and build obs-vkinterop/build)"
        ) from exc

    images = []
    handles = []
    slot_specs = []
    try:
        for _ in range(slots):
            img = dev.create_image(
                width,
                height,
                format="rgba8",
                usage=("transfer_src", "transfer_dst", "storage"),
                tiling="drm_modifier",
                handle_type="dma_buf",
                drm_modifier=0,
            )
            images.append(img)
            handle = img.export_image(handle_type="dma_buf")
            handles.append(handle)
            layout = handle.plane_layouts[0]
            slot_specs.append((handle.fd, layout.row_pitch, layout.offset, handle.drm_modifier))
        sem = dev.create_external_semaphore(timeline=True, initial_value=0, handle_type="opaque_fd")
    except Exception:
        for h in handles:
            h.close()
        for img in images:
            img.close()
        raise

    try:
        sender = ExternalSender(
            width,
            height,
            slot_specs,
            drm_format=OBS_VKINTEROP_DRM_FORMAT_ABGR8888,
            channel=channel,
            sync_fd=sem.fd,
            wait_seconds=15.0,
            lib_path=Path(sender_lib) if sender_lib else None,
        )
    except Exception as exc:
        sem.close()
        for h in handles:
            h.close()
        for img in images:
            img.close()
        raise RuntimeError(
            f"OBS channel '{channel}' failed ({exc}). Is OBS Studio open with a "
            f"'vkinterop Zero-Copy DMA-BUF' source on channel '{channel}'?"
        ) from exc
    for h in handles:
        h.close()
    return images, sem, sender


def _run_obs_stream(dev: pahoe.Device, args, x, y, color_kern, channel: str) -> int:
    images, sem, sender = _open_obs_channel(
        dev,
        OUT_W,
        OUT_H,
        channel,
        sender_lib=args.sender_lib,
    )
    try:
        dev.reset_stats()
        grid = ((OUT_W + 7) // 8, (OUT_H + 7) // 8, 1)
        t0 = time.perf_counter()
        last_report = t0
        report_frames = 0
        frame = 0
        print(
            f"[numpy] connected: channel={channel} {OUT_W}x{OUT_H} "
            f"sync={'explicit' if sender.explicit_sync else 'implicit'}",
            flush=True,
        )
        while args.seconds <= 0.0 or (frame / args.fps) < args.seconds:
            slot = frame % len(images)
            t = (time.perf_counter() - t0) * args.speed
            cx, cy = _frame_params(t)
            field = field_frame(x, y, t, cx, cy)
            color_kern(
                field=field.buffer,
                dst=images[slot],
                width=OUT_W,
                height=OUT_H,
                gw=FIELD_W,
                gh=FIELD_H,
                grid=grid,
            )
            sync_point = frame + 1
            dev.flush_sync(signal_sem=sem, signal_value=sync_point, wait=False)
            sender.send_slot(slot, sync_point)
            frame += 1
            report_frames += 1
            now = time.perf_counter()
            if args.stats_interval > 0 and now - last_report >= args.stats_interval:
                stats = dev.stats()
                print(
                    f"[numpy] {report_frames / (now - last_report):5.1f} FPS | frames={frame} | "
                    f"dispatches={stats.dispatches} | uploads={stats.uploads} downloads={stats.downloads} | "
                    f"{'explicit DRM syncobj' if sender.explicit_sync else 'implicit DMA-BUF'}",
                    flush=True,
                )
                last_report = now
                report_frames = 0
            sleep_s = (t0 + frame / args.fps) - time.perf_counter()
            if sleep_s > 0.0005:
                time.sleep(sleep_s)

        dev.sync()
        stats = dev.stats()
        if stats.uploads != 0 or stats.downloads != 0:
            raise RuntimeError(
                f"OBS streaming loop touched host transfers: uploads={stats.uploads} downloads={stats.downloads}"
            )
        elapsed = max(1e-9, time.perf_counter() - t0)
        print(
            f"[numpy] done: frames={frame} fps={frame / elapsed:.1f} "
            f"dispatches={stats.dispatches} uploads=0 downloads=0",
            flush=True,
        )
        return 0
    finally:
        sender.close()
        try:
            dev.sync()
        except Exception:
            pass
        for img in images:
            img.close()
        sem.close()


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="NumPy on Vulkan — NumPy API on pahoe.Array")
    ap.add_argument("--frames", type=int, default=30, help="Frames for headless benchmark (default: 30)")
    ap.add_argument("--save", default=None, help="Save a rendered PNG frame to PATH")
    ap.add_argument("--obs-channel", default=None, help="Stream zero-copy to OBS on this channel")
    ap.add_argument("--sender-lib", default=None, help="Path to libvkinterop_obs_sender.so override")
    ap.add_argument("--seconds", type=float, default=0.0, help="OBS stream duration in seconds (0 = until Ctrl+C)")
    ap.add_argument("--fps", type=float, default=60.0, help="Target OBS FPS (default: 60)")
    ap.add_argument("--speed", type=float, default=1.0, help="Animation speed multiplier")
    ap.add_argument("--stats-interval", type=float, default=2.0, help="OBS stats print interval (0 disables)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.frames <= 0:
        raise SystemExit("--frames must be positive")

    with pahoe.Device(0) as dev:
        x, y = make_grid(dev)  # pahoe.Array
        x_np, y_np = _grid_arrays()
        color_kern = pahoe.compile_kernel(_COLORIZE_SLANG, entry="colorize", device=dev)
        try:
            if args.obs_channel:
                print(f"[numpy] device={dev.name} grid={FIELD_W}x{FIELD_H} -> {OUT_W}x{OUT_H} @ {args.fps:g} FPS", flush=True)
                return _run_obs_stream(dev, args, x, y, color_kern, args.obs_channel)

            off_img = dev.create_image(
                OUT_W,
                OUT_H,
                format="rgba8",
                usage=("transfer_src", "transfer_dst", "storage"),
                tiling="drm_modifier",
                handle_type="dma_buf",
                drm_modifier=0,
            )
            try:
                return _run_benchmark(dev, args, x, y, x_np, y_np, color_kern, off_img)
            finally:
                off_img.close()
        finally:
            color_kern.close()


if __name__ == "__main__":
    raise SystemExit(main())

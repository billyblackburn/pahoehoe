"""Array API 2025.12 GPU Julia Set — plain-Python surface app (no marimo).

Every per-frame operation goes through the standard ``pahoe.array_api`` namespace
(``xp.*``): escape-time iteration, smooth coloring, uint32 RGBA packing, and a
single explicit ``.to_numpy()`` at the display boundary.  No custom Slang kernels
and no NumPy dispatch are used inside the render loop.

Run:
    python apps/array_api_app.py                         # 1 headless frame + summary
    python apps/array_api_app.py --size 256 --frames 3 --out-dir frames/
    python apps/array_api_app.py --serve                 # live HTML + MJPEG viewer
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
from pahoe import array_api as xp

_APPS_DIR = Path(__file__).resolve().parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

TAU = 2.0 * math.pi


def build_engine(dev: pahoe.Device, args: argparse.Namespace):
    size = int(args.size)
    iters = int(args.iters)
    yy, xx = np.mgrid[0:size, 0:size]
    x_np = ((xx / max(1, size - 1)) * 3.2 - 1.6).astype(np.float32)
    y_np = ((yy / max(1, size - 1)) * 2.4 - 1.2).astype(np.float32)
    x_grid = xp.asarray(x_np, device=dev)
    y_grid = xp.asarray(y_np, device=dev)
    alpha_word = xp.full((size, size), 0xFF000000, dtype=xp.uint32, device=dev)

    state = {
        "lock": threading.Lock(),
        "frame": 0,
        "target_fps": int(args.fps),
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "dispatches": 0,
        "last_c": (0.0, 0.0),
    }

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with state["lock"]:
            frame_idx = int(state["frame"])
            theta = (TAU * (frame_idx % 360)) / 360.0 + 0.70
            cr = 0.7885 * math.cos(theta)
            ci = 0.7885 * math.sin(theta)
            state["last_c"] = (cr, ci)

            dev.reset_stats()
            t0 = time.perf_counter()
            zr = x_grid
            zi = y_grid
            count = xp.zeros((size, size), dtype=xp.float32, device=dev)
            active = xp.ones((size, size), dtype=xp.bool, device=dev)
            cr_arr = xp.full((size, size), cr, dtype=xp.float32, device=dev)
            ci_arr = xp.full((size, size), ci, dtype=xp.float32, device=dev)
            for i in range(iters):
                zr2 = xp.multiply(zr, zr)
                zi2 = xp.multiply(zi, zi)
                zi_new = xp.add(xp.multiply(xp.multiply(2.0, zr), zi), ci_arr)
                zr_new = xp.add(xp.subtract(zr2, zi2), cr_arr)
                zi = xp.where(active, zi_new, zi)
                zr = xp.where(active, zr_new, zr)
                mag2 = xp.add(xp.multiply(zr, zr), xp.multiply(zi, zi))
                escaped = xp.logical_and(active, xp.greater(mag2, 4.0))
                count = xp.where(escaped, float(i), count)
                active = xp.logical_and(active, xp.logical_not(escaped))

            tt = xp.sqrt(xp.clip(xp.divide(count, float(iters)), 0.0, 1.0))
            t4 = xp.multiply(tt, 4.0)
            s0 = xp.clip(t4, 0.0, 1.0)
            s1 = xp.clip(xp.subtract(t4, 1.0), 0.0, 1.0)
            s2 = xp.clip(xp.subtract(t4, 2.0), 0.0, 1.0)
            s3 = xp.clip(xp.subtract(t4, 3.0), 0.0, 1.0)

            def _ramp(c0: float, c1: float, c2: float, c3: float, c4: float):
                seg0 = xp.add(c0, xp.multiply(c1 - c0, s0))
                seg1 = xp.add(c1, xp.multiply(c2 - c1, s1))
                seg2 = xp.add(c2, xp.multiply(c3 - c2, s2))
                seg3 = xp.add(c3, xp.multiply(c4 - c3, s3))
                return xp.where(
                    xp.less(tt, 0.25),
                    seg0,
                    xp.where(xp.less(tt, 0.5), seg1, xp.where(xp.less(tt, 0.75), seg2, seg3)),
                )

            r = _ramp(0.01, 0.14, 0.10, 0.98, 1.00)
            g = _ramp(0.02, 0.24, 0.74, 0.58, 0.97)
            b = _ramp(0.12, 0.72, 0.86, 0.18, 0.82)
            alive = xp.where(active, 0.0, 1.0)
            r = xp.multiply(r, alive)
            g = xp.multiply(g, alive)
            b = xp.multiply(b, alive)
            r32 = xp.astype(xp.floor(xp.add(xp.multiply(r, 255.0), 0.5)), xp.uint32)
            g32 = xp.astype(xp.floor(xp.add(xp.multiply(g, 255.0), 0.5)), xp.uint32)
            b32 = xp.astype(xp.floor(xp.add(xp.multiply(b, 255.0), 0.5)), xp.uint32)
            packed = xp.bitwise_or(
                xp.bitwise_or(r32, xp.bitwise_left_shift(g32, 8)),
                xp.bitwise_or(xp.bitwise_left_shift(b32, 16), alpha_word),
            )
            rgba = packed.to_numpy().view(np.uint8).reshape(size, size, 4).copy()
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            stats = dev.stats()
            if stats.uploads != 0:
                raise AssertionError(
                    f"Array API render loop performed host uploads={stats.uploads}; expected pure GPU ops"
                )
            if stats.downloads != 1:
                raise AssertionError(
                    f"Array API render loop performed downloads={stats.downloads}; expected exactly the final display copy"
                )
            state["gpu_ms"] = gpu_ms
            state["dispatches"] = int(stats.dispatches)
            fps_val = state["fps_ema"]
            state["frame"] = frame_idx + 1

        hud = (
            f"{fps_val:.1f} FPS  |  Array API 2025.12  |  {size}x{size}  |  iters={iters}  |  "
            f"c={cr:.3f}{ci:+.3f}i  |  GPU {gpu_ms:.2f} ms"
        )
        return rgba, hud

    state["_refs"] = (x_grid, y_grid, alpha_word)
    return state, render_rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — Array API 2025.12 GPU Julia Set (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--size", type=int, default=384, help="Square render size (default: 384).")
    parser.add_argument("--iters", type=int, default=48, help="Escape-time iterations per pixel (default: 48).")
    args = parser.parse_args(argv)
    if args.size < 16:
        parser.error("--size must be >= 16")
    if args.iters < 1:
        parser.error("--iters must be >= 1")

    with pahoe.Device(0) as dev:
        info = dev.info()
        state, render_rgba = build_engine(dev, args)
        cr, ci = state["last_c"]
        description = (
            f"<p>Animated Julia set computed entirely through the standard <code>pahoe.array_api</code> namespace "
            f"(<code>xp.*</code>) on <code>{info.name}</code> ({info.driver_name}) — no custom kernels, no NumPy "
            f"dispatch inside the frame loop.</p>"
            f"<p>{args.size}×{args.size} · {args.iters} iterations · animated <code>c = 0.7885·e^(iθ)</code> · "
            "one explicit host download for display, zero uploads per frame.</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--size</code>, <code>--iters</code>, "
            "<code>--frames</code>, <code>--out</code>, <code>--out-dir</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — 60 FPS Array API 2025.12 Julia Set",
            width=args.size,
            height=args.size,
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        cr, ci = state["last_c"]
        print(
            f"array_api_app.py OK: size={args.size}x{args.size} iters={args.iters} frames={args.frames} "
            f"dispatches={state['dispatches']} uploads=0 downloads=1/frame c={cr:.3f}{ci:+.3f}i "
            f"gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

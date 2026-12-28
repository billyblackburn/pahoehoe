"""NumPy NEP-13/18 Gray-Scott — plain-Python surface app (no marimo).

The exact same ``_gs_step()`` function (standard ``np.roll`` + arithmetic
operators, zero custom Slang kernels) runs first on CPU NumPy as a parity check
and then on GPU ``pahoe.Array`` objects through ``__array_function__`` /
``__array_ufunc__`` dispatch.  Only the seed upload and one final scalar-field
download per frame cross the host boundary.

Run:
    python apps/numpy_app.py                             # 1 headless frame + summary
    python apps/numpy_app.py --size 128 --frames 3 --out numpy_app.png
    python apps/numpy_app.py --preset Coral --serve      # live HTML + MJPEG viewer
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

PRESETS = {
    "Mitosis": {"feed": 0.0367, "kill": 0.0649, "Du": 0.16, "Dv": 0.08},
    "Coral": {"feed": 0.0545, "kill": 0.0620, "Du": 0.16, "Dv": 0.08},
    "Maze": {"feed": 0.0290, "kill": 0.0570, "Du": 0.16, "Dv": 0.08},
    "Solitons": {"feed": 0.0300, "kill": 0.0620, "Du": 0.16, "Dv": 0.08},
    "Chaos": {"feed": 0.0260, "kill": 0.0510, "Du": 0.16, "Dv": 0.08},
}


def _gs_step(u, v, du: float, dv: float, feed: float, kill: float):
    """One Gray-Scott step written purely in standard NumPy calls/operators."""
    lap_u = (
        np.roll(u, 1, axis=0)
        + np.roll(u, -1, axis=0)
        + np.roll(u, 1, axis=1)
        + np.roll(u, -1, axis=1)
        - 4.0 * u
    )
    lap_v = (
        np.roll(v, 1, axis=0)
        + np.roll(v, -1, axis=0)
        + np.roll(v, 1, axis=1)
        + np.roll(v, -1, axis=1)
        - 4.0 * v
    )
    uvv = u * v * v
    u_next = u + du * lap_u - uvv + feed * (1.0 - u)
    v_next = v + dv * lap_v + uvv - (feed + kill) * v
    return u_next, v_next


def _seed(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = np.ones((size, size), dtype=np.float32)
    v = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    n_drops = max(10, size // 24)
    for _ in range(n_drops):
        cx = rng.uniform(0.08, 0.92) * size
        cy = rng.uniform(0.08, 0.92) * size
        rad = rng.uniform(0.012, 0.032) * size
        region = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
        u[region] = 0.5
        v[region] = 0.25
    return u, v


def _radial_background(rgba: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xx - (w - 1) * 0.5) / max(w * 0.55, 1.0)) ** 2 + ((yy - (h - 1) * 0.5) / max(h * 0.55, 1.0)) ** 2
    vignette = np.clip(1.0 - 0.30 * d2, 0.35, 1.0)[..., None]
    return np.clip(rgba.astype(np.float32) * vignette, 0.0, 255.0).astype(np.uint8)


def _colormap(v: np.ndarray, gain: float = 2.4) -> np.ndarray:
    t = np.clip(np.power(np.clip(v * gain, 0.0, 1.0), 0.78, dtype=np.float32), 0.0, 1.0)
    stops = np.array(
        [
            [0.001, 0.000, 0.014],
            [0.316, 0.071, 0.485],
            [0.716, 0.215, 0.475],
            [0.987, 0.535, 0.382],
            [0.987, 0.991, 0.749],
        ],
        dtype=np.float32,
    )
    pos = t * (len(stops) - 1)
    idx = np.minimum(pos.astype(np.int32), len(stops) - 2)
    frac = (pos - idx)[..., None]
    rgb = stops[idx] * (1.0 - frac) + stops[idx + 1] * frac
    rgb = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
    return _radial_background(np.concatenate([rgb, alpha], axis=-1))


def _parity_check(dev: pahoe.Device, du: float, dv: float, feed: float, kill: float) -> float:
    rng = np.random.default_rng(7)
    u0 = (rng.random((24, 24), dtype=np.float32) * 0.4 + 0.3).astype(np.float32)
    v0 = (rng.random((24, 24), dtype=np.float32) * 0.2 + 0.05).astype(np.float32)
    cpu_u, cpu_v = _gs_step(u0, v0, du, dv, feed, kill)
    gpu_u, gpu_v = _gs_step(
        pahoe.asarray(u0, device=dev),
        pahoe.asarray(v0, device=dev),
        du,
        dv,
        feed,
        kill,
    )
    err_u = float(np.max(np.abs(gpu_u.to_numpy() - cpu_u)))
    err_v = float(np.max(np.abs(gpu_v.to_numpy() - cpu_v)))
    return max(err_u, err_v)


def build_engine(dev: pahoe.Device, args: argparse.Namespace):
    preset = PRESETS[args.preset]
    du = float(args.du if args.du is not None else preset["Du"])
    dv = float(args.dv if args.dv is not None else preset["Dv"])
    feed = float(args.feed if args.feed is not None else preset["feed"])
    kill = float(args.kill if args.kill is not None else preset["kill"])
    size = int(args.size)
    parity_err = _parity_check(dev, du, dv, feed, kill)
    if parity_err > 1e-4:
        raise AssertionError(f"CPU NumPy vs GPU NumPy parity failed: max_abs_err={parity_err:.3e}")

    state = {
        "lock": threading.Lock(),
        "size": size,
        "du": du,
        "dv": dv,
        "feed": feed,
        "kill": kill,
        "substeps": int(args.substeps),
        "seed": int(args.seed),
        "step": 0,
        "u": None,
        "v": None,
        "reset_needed": True,
        "target_fps": int(args.fps),
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "dispatches": 0,
        "parity_err": parity_err,
    }

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with state["lock"]:
            if state["reset_needed"] or state["u"] is None:
                u0, v0 = _seed(size, state["seed"])
                state["u"] = pahoe.asarray(u0, device=dev)
                state["v"] = pahoe.asarray(v0, device=dev)
                state["step"] = 0
                state["reset_needed"] = False

            u, v = state["u"], state["v"]
            dev.reset_stats()
            t0 = time.perf_counter()
            for _ in range(state["substeps"]):
                u, v = _gs_step(u, v, state["du"], state["dv"], state["feed"], state["kill"])
            state["u"], state["v"] = u, v
            state["step"] += state["substeps"]
            v_host = v.to_numpy()
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            stats = dev.stats()
            if stats.uploads != 0:
                raise AssertionError(f"NumPy surface step performed host uploads={stats.uploads}")
            if stats.downloads != 1:
                raise AssertionError(
                    f"NumPy surface step performed downloads={stats.downloads}; expected only the final display copy"
                )
            state["gpu_ms"] = gpu_ms
            state["dispatches"] = int(stats.dispatches)
            fps_val = state["fps_ema"]
            step_val = state["step"]
            gpu_ms = state["gpu_ms"]

        rgba = _colormap(v_host)
        hud = (
            f"{fps_val:.1f} FPS  |  NumPy NEP-13/18  |  {size}x{size}  |  step={step_val:,}  |  "
            f"GPU {gpu_ms:.2f} ms"
        )
        return rgba, hud

    return state, render_rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — NumPy NEP-13/18 Gray-Scott (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="Mitosis", help="Reaction regime preset.")
    parser.add_argument("--size", type=int, default=256, help="Square grid size (default: 256).")
    parser.add_argument("--substeps", type=int, default=4, help="Simulation steps per frame (default: 4).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random drops (default: 42).")
    parser.add_argument("--feed", type=float, default=None, help="Override feed rate f.")
    parser.add_argument("--kill", type=float, default=None, help="Override kill rate k.")
    parser.add_argument("--du", type=float, default=None, help="Override diffusion Du.")
    parser.add_argument("--dv", type=float, default=None, help="Override diffusion Dv.")
    args = parser.parse_args(argv)
    if args.size < 16:
        parser.error("--size must be >= 16")
    if args.substeps < 1:
        parser.error("--substeps must be >= 1")

    with pahoe.Device(0) as dev:
        info = dev.info()
        state, render_rgba = build_engine(dev, args)
        description = (
            f"<p>Identical standard NumPy code (<code>np.roll</code> + arithmetic operators, no custom Slang kernels) "
            f"runs on GPU <code>pahoe.Array</code> objects via NEP-13/18 dispatch on <code>{info.name}</code> "
            f"({info.driver_name}).</p>"
            f"<p><code>{args.size}×{args.size}</code> · <code>{args.substeps}</code> steps/frame · preset "
            f"<code>{args.preset}</code> · CPU-vs-GPU one-step parity max error <code>{state['parity_err']:.2e}</code> · "
            "zero uploads and one display download per frame.</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--preset</code>, <code>--size</code>, "
            "<code>--substeps</code>, <code>--seed</code>, <code>--feed</code>, <code>--kill</code>, "
            "<code>--du</code>, <code>--dv</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — 60 FPS NumPy NEP-13/18 Reaction-Diffusion",
            width=state["size"],
            height=state["size"],
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"numpy_app.py OK: size={args.size}x{args.size} steps={state['step']} frames={args.frames} "
            f"dispatches={state['dispatches']} uploads=0 downloads=1/frame "
            f"parity_max_err={state['parity_err']:.2e} gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

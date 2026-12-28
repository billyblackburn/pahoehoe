"""Apache Arrow C Data GPU Telemetry — plain-Python surface app (no marimo).

Imports a nullable PyArrow table through the Arrow C Data Interface, runs a
Kleene-null GPU filter and GPU grouped aggregation with ``pahoe.arrow``, exports
the result back to PyArrow, checks it against a NumPy reference, and renders a
bar chart of the GPU result.  Requires optional PyArrow (``pip install
pahoehoe[arrow]``) and degrades to an honest skip when it is unavailable.

Note on host staging: the threshold Column is uploaded per frame before the
measured GPU stage, and pahoe's Arrow filter/groupby perform small internal host
metadata syncs (visible in the summary as ``meta_uploads``/``meta_downloads``);
the row data stays in Arrow C Data validity/value buffers and GPU kernels.

Run:
    python apps/arrow_app.py                             # 1 headless frame + summary
    python apps/arrow_app.py --frames 3 --out arrow_app.png
    python apps/arrow_app.py --threshold 2.8 --serve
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

_APPS_DIR = Path(__file__).resolve().parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

_W, _H = 480, 300
_BG_TOP = np.array([10, 16, 34], dtype=np.float32)
_BG_BOT = np.array([5, 8, 20], dtype=np.float32)


def _sensor_palette(n: int) -> np.ndarray:
    # Distinct HSV hues converted to RGB without importing colorsys per frame.
    hues = (np.arange(n, dtype=np.float32) / max(1, n) * 0.83 + 0.02) % 1.0
    i = np.floor(hues * 6.0).astype(np.int32) % 6
    f = hues * 6.0 - np.floor(hues * 6.0)
    q, t = 1.0 - f, f
    zeros = np.zeros_like(hues)
    ones = np.ones_like(hues)
    r = np.choose(i, [ones, q, zeros, zeros, t, ones])
    g = np.choose(i, [t, ones, ones, q, zeros, zeros])
    b = np.choose(i, [zeros, zeros, t, ones, ones, q])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 0.82 * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _new_canvas() -> np.ndarray:
    # Vertical gradient background + subtle corner vignette.
    yy = np.linspace(0.0, 1.0, _H, dtype=np.float32)[:, None, None]
    img = _BG_TOP * (1.0 - yy) + _BG_BOT * yy
    img = np.broadcast_to(img, (_H, _W, 3)).astype(np.float32).copy()
    y, x = np.mgrid[0:_H, 0:_W].astype(np.float32)
    r2 = ((x - _W * 0.5) / (_W * 0.62)) ** 2 + ((y - _H * 0.45) / (_H * 0.62)) ** 2
    img *= np.clip(1.08 - 0.28 * r2, 0.6, 1.08)[..., None]
    rgba = np.empty((_H, _W, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(img, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def _render_bars(
    result: dict,
    n_sensors: int,
    threshold: float,
    n_rows: int,
    selected_total: int,
    palette: np.ndarray,
) -> np.ndarray:
    img = _new_canvas()
    by_sensor = {int(s): (float(m), int(c)) for s, m, c in zip(result["sensor"], result["reading_mean"], result["reading_count"])}
    max_count = max([c for _m, c in by_sensor.values()] + [1])
    left, right, top, bottom = 20, _W - 20, 18, _H - 42
    plot_w = right - left
    plot_h = bottom - top
    slot = plot_w / max(1, n_sensors)

    # Faint horizontal grid lines at 25/50/75% of the count axis.
    for frac in (0.25, 0.5, 0.75):
        gy = int(bottom - frac * plot_h)
        img[gy, left:right, :3] = np.clip(img[gy, left:right, :3].astype(np.int32) + 14, 0, 255).astype(np.uint8)

    mean_lo, mean_hi = 1.5, 5.0

    def mean_y(val: float) -> int:
        clamped = min(max(val, mean_lo), mean_hi)
        return int(bottom - (clamped - mean_lo) / (mean_hi - mean_lo) * plot_h)

    # Threshold guide line on the reading axis.
    ty = mean_y(threshold)
    for gx in range(left, right, 10):
        img[ty : ty + 2, gx : min(gx + 5, right), :3] = (120, 140, 170)

    for s in range(n_sensors):
        x0 = int(round(left + s * slot + slot * 0.16))
        x1 = max(x0 + 2, int(round(left + (s + 1) * slot - slot * 0.16)))
        mean_val, count_val = by_sensor.get(s, (None, 0))
        col = palette[s % len(palette)].astype(np.float32)
        # Count bar (sensor hue, dimmed for a dark UI).
        if count_val > 0:
            bh = max(2, int(round(count_val / max_count * plot_h * 0.86)))
            y0 = bottom - bh
            shades = np.linspace(0.50, 0.95, max(1, bh), dtype=np.float32)[:, None]
            img[y0:bottom, x0:x1, :3] = np.clip(col[None, None, :] * shades[:, None, :], 0, 255).astype(np.uint8)
            img[y0 : y0 + 2, x0:x1, :3] = np.clip(col * 1.15 + 20, 0, 255).astype(np.uint8)
        # Mean marker (amber horizontal bar + tick).
        if mean_val is not None:
            my = mean_y(mean_val)
            mx0 = max(left, x0 - 2)
            mx1 = min(right, x1 + 2)
            img[max(0, my - 2) : min(_H, my + 2), mx0:mx1, :3] = (251, 191, 36)
            img[max(0, my - 4) : max(0, my - 2), x0:x1, :3] = (254, 240, 138)

    # Baseline + gutter labels rendered as tiny 3x5 bitmap glyphs would be overkill;
    # the HUD bar carries exact numbers and the legend sits in the viewer HTML.
    img[bottom : bottom + 2, left:right, :3] = (71, 85, 105)
    img[top:bottom, left - 2 : left - 1, :3] = (71, 85, 105)
    return img


def _make_source(pa, rows: int, n_sensors: int, seed: int):
    rng = np.random.default_rng(seed)
    sensor = rng.integers(0, n_sensors, size=rows).astype(np.int32)
    t = rng.random(rows).astype(np.float32)
    vals = (
        3.0 + 1.2 * np.sin(2.0 * np.pi * (t * 1.3 + sensor / max(1, n_sensors))) + rng.normal(0.0, 0.35, rows)
    ).astype(np.float32)
    null_mask = rng.random(rows) < 0.05
    vals_pa = vals.copy()
    vals_pa[null_mask] = np.nan
    ok_vals = rng.random(rows) > 0.08
    ok_null = rng.random(rows) < 0.07
    source = pa.table(
        {
            "sensor": pa.array(sensor, type=pa.int32()),
            "t": pa.array(t, type=pa.float32()),
            "reading": pa.array(vals_pa, type=pa.float32(), mask=null_mask),
            "ok": pa.array(ok_vals, type=pa.bool_(), mask=ok_null),
        }
    )
    return source, sensor, t, vals, null_mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — Apache Arrow C Data GPU Telemetry (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--rows", type=int, default=12000, help="Number of telemetry rows (default: 12000).")
    parser.add_argument("--sensors", type=int, default=12, help="Number of sensors (default: 12).")
    parser.add_argument("--threshold", type=float, default=None, help="Static reading threshold (default: animated 2.0..3.4).")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7).")
    args = parser.parse_args(argv)
    if args.rows < 64 or args.sensors < 1:
        parser.error("--rows must be >= 64 and --sensors >= 1")

    try:
        import pyarrow as pa  # noqa: F401
    except ImportError:
        print("SKIP: arrow_app.py requires optional pyarrow (pip install 'pahoehoe[arrow]')")
        return 0

    from pahoe import arrow as pa_gpu

    with pahoe.Device(0) as dev:
        info = dev.info()
        source, sensor_np, _t_np, vals_np, null_mask = _make_source(pa, int(args.rows), int(args.sensors), int(args.seed))
        gpu_tbl = pa_gpu.Table.from_pyarrow(source, device=dev)
        reading = gpu_tbl["reading"]
        filled = pa_gpu.fill_null(reading, 0.0)
        clean = gpu_tbl.with_column("reading", filled)
        palette = _sensor_palette(int(args.sensors))
        n_rows = int(args.rows)
        clean_vals = np.where(null_mask, 0.0, vals_np).astype(np.float32)

        state = {
            "lock": threading.Lock(),
            "frame": 0,
            "target_fps": int(args.fps),
            "fps_ema": 60.0,
            "gpu_ms": 0.0,
            "dispatches": 0,
            "meta_uploads": 0,
            "meta_downloads": 0,
            "selected": 0,
            "max_mean_err": 0.0,
            "threshold": 0.0,
        }

        def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
            with state["lock"]:
                frame_idx = int(state["frame"])
                threshold = (
                    float(args.threshold)
                    if args.threshold is not None
                    else 2.7 + 0.7 * math.sin(2.0 * math.pi * (frame_idx % 120) / 120.0)
                )
                thresh_col = pa_gpu.from_numpy(np.full(n_rows, threshold, dtype=np.float32), device=dev)
                dev.reset_stats()
                t0 = time.perf_counter()
                mask = pa_gpu.kleene_and(pa_gpu.is_not_null(reading), pa_gpu.gt(filled, thresh_col))
                filtered = clean.filter(mask)
                grouped = filtered.groupby("sensor").agg({"reading": ["mean", "count"]})
                result = grouped.to_pyarrow().to_pydict()
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                stats = dev.stats()

                # CPU NumPy reference for the exact same Kleene filter + per-sensor aggregate.
                selected_mask = (~null_mask) & (clean_vals > threshold)
                selected_total = int(selected_mask.sum())
                sensors_out = [int(s) for s in result["sensor"]]
                means_out = [float(m) for m in result["reading_mean"]]
                counts_out = [int(c) for c in result["reading_count"]]
                if sum(counts_out) != selected_total:
                    raise AssertionError(
                        f"Arrow GPU selected {sum(counts_out)} rows but NumPy reference selected {selected_total}"
                    )
                max_err = 0.0
                for s_val, m_val, c_val in zip(sensors_out, means_out, counts_out):
                    ref = clean_vals[selected_mask & (sensor_np == s_val)]
                    if int(ref.size) != c_val:
                        raise AssertionError(f"sensor {s_val}: GPU count {c_val} != NumPy count {ref.size}")
                    max_err = max(max_err, abs(float(ref.mean()) - m_val))
                if max_err > 1e-4:
                    raise AssertionError(f"Arrow GPU groupby mean mismatch: max_abs_err={max_err:.3e}")

                state["gpu_ms"] = gpu_ms
                state["dispatches"] = int(stats.dispatches)
                state["meta_uploads"] = int(stats.uploads)
                state["meta_downloads"] = int(stats.downloads)
                state["selected"] = selected_total
                state["max_mean_err"] = max_err
                state["threshold"] = threshold
                fps_val = state["fps_ema"]
                state["frame"] = frame_idx + 1

            rgba = _render_bars(result, int(args.sensors), threshold, n_rows, selected_total, palette)
            hud = (
                f"{fps_val:.1f} FPS  |  Arrow C Data  |  {n_rows:,} rows  |  selected={selected_total:,}  |  "
                f"thr={threshold:.2f}  |  GPU {gpu_ms:.2f} ms"
            )
            return rgba, hud

        description = (
            f"<p>Nullable PyArrow table imported via the Arrow C Data Interface (<code>__arrow_c_array__</code>), "
            f"filtered with Kleene null semantics and grouped on GPU via <code>pahoe.arrow</code> on "
            f"<code>{info.name}</code>, then exported back to PyArrow.</p>"
            f"<p><code>{n_rows:,}</code> rows · <code>{args.sensors}</code> sensors · per-frame GPU filter + "
            "groupby checked against a NumPy reference. Bar height = selected count per sensor; amber marker = "
            "GPU mean reading; dashed line = current threshold. Small internal host metadata syncs occur inside "
            "pahoe's Arrow filter/groupby (shown in the summary).</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--rows</code>, <code>--sensors</code>, "
            "<code>--threshold</code>, <code>--seed</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — Apache Arrow C Data GPU Telemetry",
            width=_W,
            height=_H,
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"arrow_app.py OK: rows={n_rows:,} sensors={args.sensors} frames={args.frames} "
            f"selected={state['selected']:,} dispatches={state['dispatches']} "
            f"meta_uploads={state['meta_uploads']} meta_downloads={state['meta_downloads']} "
            f"max_mean_err={state['max_mean_err']:.2e} gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

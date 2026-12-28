"""NetworkX Backend Plugin — plain-Python surface app (no marimo).

Builds a Barabási–Albert graph, runs NetworkX algorithms with
``backend="pahoe"`` (GPU PageRank via ``pahoe.sparse.CSRMatrix`` + cached Slang
kernels, BFS shortest-path lengths, connected components), checks PageRank
against NetworkX's pure-Python reference, and renders an animated GPU glow
visualization of the result.  Requires optional NetworkX (``pip install
pahoehoe[networkx]``) and skips cleanly when it is unavailable.

Run:
    python apps/networkx_app.py                          # 1 headless frame + summary
    python apps/networkx_app.py --frames 3 --out networkx_app.png
    python apps/networkx_app.py --serve                  # live HTML + MJPEG viewer
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pahoe

_APPS_DIR = Path(__file__).resolve().parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

_W, _H = 480, 480
_STOPS = np.array(
    [
        [0.05, 0.10, 0.35],
        [0.08, 0.55, 0.85],
        [0.95, 0.55, 0.20],
        [1.00, 0.95, 0.80],
    ],
    dtype=np.float32,
)


def _interp_colors(rank_norm: np.ndarray) -> np.ndarray:
    pos = np.clip(rank_norm, 0.0, 1.0) * (len(_STOPS) - 1)
    idx = np.minimum(pos.astype(np.int32), len(_STOPS) - 2)
    frac = (pos - idx)[:, None]
    return _STOPS[idx] * (1.0 - frac) + _STOPS[idx + 1] * frac


def _render_graph(
    pr_vals: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    angle: float,
) -> np.ndarray:
    n = int(pr_vals.shape[0])
    pmin, pmax = float(pr_vals.min()), float(pr_vals.max())
    rank_norm = (pr_vals - pmin) / max(pmax - pmin, 1e-12)
    colors = _interp_colors(rank_norm).astype(np.float32)

    theta = (np.arange(n, dtype=np.float32) / max(1, n)) * (2.0 * np.pi) + angle
    radius = 0.39 + 0.07 * (rank_norm - 0.5)
    nx_pos = 0.5 + radius * np.cos(theta)
    ny_pos = 0.5 + radius * np.sin(theta)
    px = nx_pos * _W
    py = ny_pos * _H

    # Dark radial-gradient background.
    yy, xx = np.mgrid[0:_H, 0:_W].astype(np.float32)
    d2 = ((xx - _W * 0.5) / (_W * 0.62)) ** 2 + ((yy - _H * 0.5) / (_H * 0.62)) ** 2
    canvas = np.empty((_H, _W, 3), dtype=np.float32)
    canvas[..., 0] = 0.014 * (1.05 - 0.35 * d2)
    canvas[..., 1] = 0.022 * (1.05 - 0.35 * d2)
    canvas[..., 2] = 0.055 * (1.05 - 0.35 * d2)

    # Additive line splats along every edge (soft link glow, 5-tap thickness).
    steps = 34
    u = np.linspace(0.0, 1.0, steps, dtype=np.float32)[None, :]
    ex = px[edge_u, None] * (1.0 - u) + px[edge_v, None] * u
    ey = py[edge_u, None] * (1.0 - u) + py[edge_v, None] * u
    edge_cols = (colors[edge_u] + colors[edge_v]) * 0.5
    base = np.repeat(edge_cols, steps, axis=0).astype(np.float32) * 0.20
    ex_i = np.rint(ex).astype(np.int32).ravel()
    ey_i = np.rint(ey).astype(np.int32).ravel()
    for ox, oy, weight in ((0, 0, 1.0), (1, 0, 0.45), (-1, 0, 0.45), (0, 1, 0.45), (0, -1, 0.45)):
        ix = np.clip(ex_i + ox, 0, _W - 1)
        iy = np.clip(ey_i + oy, 0, _H - 1)
        np.add.at(canvas, (iy, ix), base * weight)

    # Node glow splats scaled by PageRank.
    for i in range(n):
        sigma = 3.2 + 5.0 * float(rank_norm[i])
        amp = 0.55 + 1.35 * float(rank_norm[i])
        rad = int(np.ceil(sigma * 3.0))
        cx, cy = float(px[i]), float(py[i])
        x0, x1 = max(0, int(cx) - rad), min(_W, int(cx) + rad + 1)
        y0, y1 = max(0, int(cy) - rad), min(_H, int(cy) + rad + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
        gy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        g2 = gx * gx + gy * gy
        glow = np.exp(-g2 / (2.0 * sigma * sigma)) * amp
        core = np.exp(-g2 / max(1.0, 0.35 * sigma * sigma)) * (amp * 1.6)
        canvas[y0:y1, x0:x1, :] += (glow + core)[..., None] * colors[i][None, None, :]

    tonemapped = 1.0 - np.exp(-canvas * 1.15)
    srgb = np.power(np.clip(tonemapped, 0.0, 1.0), 1.0 / 2.2)
    rgba = np.empty((_H, _W, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — NetworkX Backend Plugin (plain-Python surface app)")
    add_common_args(parser)
    parser.add_argument("--nodes", type=int, default=160, help="Number of graph nodes (default: 160).")
    parser.add_argument("--m", type=int, default=2, help="Edges per new node in Barabási–Albert graph (default: 2).")
    parser.add_argument("--seed", type=int, default=7, help="Graph seed (default: 7).")
    args = parser.parse_args(argv)
    if args.nodes < 8 or args.m < 1 or args.m >= args.nodes:
        parser.error("--nodes must be >= 8 and 1 <= --m < --nodes")

    try:
        import networkx as nx
    except ImportError:
        print("SKIP: networkx_app.py requires optional networkx (pip install 'pahoehoe[networkx]')")
        return 0

    from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_python
    from pahoe import networkx_backend  # noqa: F401

    warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
    if hasattr(nx, "config") and hasattr(nx.config, "warnings_to_ignore"):
        nx.config.warnings_to_ignore.add("cache")

    with pahoe.use_device(0) as dev:
        info = dev.info()
        graph = nx.barabasi_albert_graph(int(args.nodes), int(args.m), seed=int(args.seed))
        n_nodes = graph.number_of_nodes()
        edge_u = np.array([u for u, _v in graph.edges()], dtype=np.int32)
        edge_v = np.array([v for _u, v in graph.edges()], dtype=np.int32)
        n_edges = int(edge_u.size)

        # One-time GPU backend verification: connected components + BFS distance lengths.
        comps = list(nx.connected_components(graph, backend="pahoe"))
        dist = nx.single_source_shortest_path_length(graph, 0, backend="pahoe")
        far_node = max(dist, key=dist.get)
        path = nx.shortest_path(graph, 0, far_node, backend="pahoe")
        if len(comps) != 1 or len(dist) != n_nodes or len(path) != dist[far_node] + 1:
            raise AssertionError("NetworkX pahoe backend BFS/components verification failed")
        ref_pr = _pagerank_python(graph)

        state = {
            "lock": threading.Lock(),
            "frame": 0,
            "t": 0.0,
            "target_fps": int(args.fps),
            "fps_ema": 60.0,
            "gpu_ms": 0.0,
            "dispatches": 0,
            "max_pr_err": 0.0,
            "top_node": 0,
            "comps": len(comps),
            "far_dist": int(dist[far_node]),
        }

        def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
            with state["lock"]:
                dev.reset_stats()
                t0 = time.perf_counter()
                pr = nx.pagerank(graph, backend="pahoe")
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                stats = dev.stats()
                if stats.dispatches <= 0:
                    raise AssertionError("NetworkX pahoe backend did not dispatch any GPU kernels")
                pr_arr = np.array([pr[i] for i in range(n_nodes)], dtype=np.float32)
                max_err = max(abs(pr[i] - ref_pr[i]) for i in range(n_nodes))
                if max_err > 1e-8:
                    raise AssertionError(f"NetworkX PageRank mismatch vs pure-Python reference: {max_err:.3e}")
                top_node = int(np.argmax(pr_arr))
                state["t"] = float(state["t"]) + float(dt_step)
                state["frame"] = int(state["frame"]) + 1
                state["gpu_ms"] = gpu_ms
                state["dispatches"] = int(stats.dispatches)
                state["max_pr_err"] = float(max_err)
                state["top_node"] = top_node
                fps_val = state["fps_ema"]
                angle = float(state["t"]) * 0.35

            rgba = _render_graph(pr_arr, edge_u, edge_v, angle)
            hud = (
                f"{fps_val:.1f} FPS  |  NetworkX backend=pahoe  |  N={n_nodes} E={n_edges}  |  "
                f"top PR=node {top_node} ({float(pr_arr[top_node]):.4f})  |  GPU {gpu_ms:.2f} ms"
            )
            return rgba, hud

        description = (
            f"<p>Barabási–Albert graph (<code>N={n_nodes}</code>, <code>E={n_edges}</code>) analyzed through "
            f"NetworkX's official backend dispatch (<code>backend=\"pahoe\"</code>) on <code>{info.name}</code> "
            f"({info.driver_name}).</p>"
            f"<p>GPU kernels run PageRank (<code>pahoe.sparse.CSRMatrix</code>) every frame and BFS shortest-path "
            f"lengths / connected components / shortest path once at startup. Results return as Python dicts/sets "
            f"at the NetworkX API boundary; the rotating layout is display-only. PageRank max error vs pure-Python "
            f"reference: <code>{state['max_pr_err']:.2e}</code>.</p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--nodes</code>, <code>--m</code>, "
            "<code>--seed</code>, <code>--frames</code>, <code>--out</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            state,
            args,
            title="pahoehoe — NetworkX Backend Plugin (backend=\"pahoe\")",
            width=_W,
            height=_H,
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"networkx_app.py OK: backend=pahoe nodes={n_nodes} edges={n_edges} comps={state['comps']} "
            f"bfs_far_dist={state['far_dist']} pagerank_max_err={state['max_pr_err']:.2e} "
            f"dispatches={state['dispatches']} frames={args.frames} gpu={state['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

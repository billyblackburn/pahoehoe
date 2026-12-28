"""GPU Gray-Scott Reaction-Diffusion — plain-Python showcase app (no marimo).

Pure Slang 9-point periodic Laplacian ping-pong + GPU colormap pass streaming
live from Vulkan through a stdlib localhost HTML + MJPEG viewer (optional Pillow
for JPEG streaming).  Presets jump to classic coral / mitosis / maze / soliton /
chaos regimes; seed modes place fresh V nuclei.

Run:
    python apps/showcase/gray_scott.py                    # 1 headless frame + summary
    python apps/showcase/gray_scott.py --preset Coral --size 256 --serve
    python apps/showcase/gray_scott.py --frames 4 --out-dir frames/
"""

from __future__ import annotations

import argparse
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pahoe

_APPS_DIR = Path(__file__).resolve().parent.parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

PRESETS = {
    "Mitosis": {
        "feed": 0.0367,
        "kill": 0.0649,
        "Du": 0.16,
        "Dv": 0.08,
        "note": "dividing cell blobs (f=0.0367, k=0.0649)",
    },
    "Coral": {
        "feed": 0.0545,
        "kill": 0.0620,
        "Du": 0.16,
        "Dv": 0.08,
        "note": "branching coral growth (f=0.0545, k=0.0620)",
    },
    "Maze": {
        "feed": 0.0290,
        "kill": 0.0570,
        "Du": 0.16,
        "Dv": 0.08,
        "note": "labyrinth stripes and fingerprint ridges (f=0.0290, k=0.0570)",
    },
    "Solitons": {
        "feed": 0.0300,
        "kill": 0.0620,
        "Du": 0.16,
        "Dv": 0.08,
        "note": "localized self-trapped spots (f=0.0300, k=0.0620)",
    },
    "Chaos": {
        "feed": 0.0260,
        "kill": 0.0510,
        "Du": 0.16,
        "Dv": 0.08,
        "note": "turbulent waves and breaking fronts (f=0.0260, k=0.0510)",
    },
}
COLORMAPS = {
    "Magma": 1,
    "Viridis": 0,
    "Inferno": 2,
    "Glacier": 3,
    "Ember": 4,
}

_COLORMAP_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float2> state;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba_out;

struct CmapPC {
    uint width;
    uint height;
    uint mode;
    float gain;
};
[[vk::push_constant]] ConstantBuffer<CmapPC> pc;

float3 ramp5(float t, float3 c0, float3 c1, float3 c2, float3 c3, float3 c4) {
    float x = saturate(t) * 4.0f;
    if (x < 1.0f) return lerp(c0, c1, x);
    if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
    if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
    return lerp(c3, c4, x - 3.0f);
}

float3 map_color(float t, uint mode) {
    if (mode == 0u) {
        return ramp5(t, float3(0.267f, 0.005f, 0.329f), float3(0.229f, 0.322f, 0.545f),
                        float3(0.128f, 0.567f, 0.551f), float3(0.369f, 0.788f, 0.382f),
                        float3(0.993f, 0.906f, 0.144f));
    }
    if (mode == 1u) {
        return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.316f, 0.071f, 0.485f),
                        float3(0.716f, 0.215f, 0.475f), float3(0.987f, 0.535f, 0.382f),
                        float3(0.987f, 0.991f, 0.749f));
    }
    if (mode == 2u) {
        return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.345f, 0.062f, 0.430f),
                        float3(0.735f, 0.216f, 0.330f), float3(0.978f, 0.557f, 0.035f),
                        float3(0.988f, 1.000f, 0.644f));
    }
    if (mode == 3u) {
        return ramp5(t, float3(0.004f, 0.016f, 0.090f), float3(0.016f, 0.153f, 0.402f),
                        float3(0.036f, 0.443f, 0.690f), float3(0.278f, 0.769f, 0.851f),
                        float3(0.953f, 0.996f, 1.000f));
    }
    return ramp5(t, float3(0.000f, 0.000f, 0.000f), float3(0.270f, 0.030f, 0.020f),
                    float3(0.650f, 0.160f, 0.020f), float3(0.960f, 0.500f, 0.060f),
                    float3(1.000f, 0.930f, 0.620f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colormap_pass(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;
    uint i = y * pc.width + x;
    float ndv = saturate(pow(max(state[i].y * pc.gain, 0.0f), 0.78f));
    float3 c = map_color(ndv, pc.mode);
    uint r8 = uint(saturate(c.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(c.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(c.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"""


def _make_seed(size: int, mode: str, seed: int) -> np.ndarray:
    uv = np.empty((size, size, 2), dtype=np.float32)
    uv[..., 0] = 1.0
    uv[..., 1] = 0.0
    yy, xx = np.mgrid[0:size, 0:size]

    def splat(region) -> None:
        uv[region, 0] = 0.5
        uv[region, 1] = 0.25

    if mode == "drops":
        rng = np.random.default_rng(seed)
        n_drops = max(12, size // 24)
        for _ in range(n_drops):
            cx = rng.uniform(0.07, 0.93) * size
            cy = rng.uniform(0.07, 0.93) * size
            rad = rng.uniform(0.009, 0.030) * size
            splat((xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad)
    elif mode == "ring":
        cx = cy = (size - 1) * 0.5
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        r_in = 0.24 * size
        r_out = 0.34 * size
        splat((r2 >= r_in * r_in) & (r2 <= r_out * r_out))
    else:
        x0, x1 = int(size * 0.42), int(size * 0.58)
        y0, y1 = int(size * 0.42), int(size * 0.58)
        mask = np.zeros((size, size), dtype=bool)
        mask[y0:y1, x0:x1] = True
        splat(mask)
    return uv


def build_engine(dev: pahoe.Device, args: argparse.Namespace):
    step_kern = dev.cached_kernel(
        "domains/gray_scott.slang",
        entry="gray_scott_step",
        num_buffers=2,
        push_bytes=24,
    )
    cmap_kern = pahoe.compile_kernel(_COLORMAP_SLANG, entry="colormap_pass", device=dev)

    preset = PRESETS[args.preset]
    engine = {
        "lock": threading.Lock(),
        "playing": not bool(args.paused),
        "target_fps": 60,
        "size": int(args.size),
        "buf_size": 0,
        "buf_a": None,
        "buf_b": None,
        "rgba_buf": None,
        "seed_mode": str(args.seed_mode),
        "seed": int(args.seed),
        "reset_needed": True,
        "feed": float(args.feed if args.feed is not None else preset["feed"]),
        "kill": float(args.kill if args.kill is not None else preset["kill"]),
        "Du": float(args.du if args.du is not None else preset["Du"]),
        "Dv": float(args.dv if args.dv is not None else preset["Dv"]),
        "substeps": int(args.substeps),
        "colormap": COLORMAPS[args.colormap],
        "step": 0,
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
    }

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with engine["lock"]:
            size = int(engine["size"])
            if engine["buf_a"] is None or engine["buf_size"] != size:
                engine["buf_a"] = dev.buffer((size, size, 2), np.float32)
                engine["buf_b"] = dev.buffer((size, size, 2), np.float32)
                engine["rgba_buf"] = dev.buffer((size, size), np.uint32)
                engine["buf_size"] = size
                engine["reset_needed"] = True

            if engine["reset_needed"]:
                uv = _make_seed(size, engine["seed_mode"], int(engine["seed"]))
                engine["buf_a"].upload(uv)
                engine["buf_b"].upload(uv)
                engine["step"] = 0
                engine["reset_needed"] = False

            a, b = engine["buf_a"], engine["buf_b"]
            grid = ((size + 15) // 16, (size + 15) // 16, 1)
            k_steps = int(engine["substeps"]) if engine["playing"] else 0
            pc_step = struct.pack(
                "<IIffff",
                size,
                size,
                float(engine["Du"]),
                float(engine["Dv"]),
                float(engine["feed"]),
                float(engine["kill"]),
            )
            t0 = time.perf_counter()
            for _ in range(k_steps):
                step_kern.dispatch([a, b], grid, push=pc_step)
                a, b = b, a
            if k_steps:
                engine["buf_a"], engine["buf_b"] = a, b
                engine["step"] += k_steps

            cmap_kern.dispatch(
                [a, engine["rgba_buf"]],
                grid,
                push=struct.pack("<IIIf", size, size, int(engine["colormap"]), 2.4),
            )
            rgba = engine["rgba_buf"].to_numpy().view(np.uint8).reshape(size, size, 4).copy()
            engine["gpu_ms"] = (time.perf_counter() - t0) * 1000.0
            fps_val = engine["fps_ema"]
            step_val = engine["step"]
            gpu_ms = engine["gpu_ms"]

        status = f"{fps_val:.1f} FPS" if engine["playing"] else "PAUSED"
        hud = f"{status}  |  {size}x{size}  |  step={step_val:,}  |  GPU {gpu_ms:.2f} ms"
        return rgba, hud

    engine["_refs"] = (step_kern, cmap_kern)
    return engine, render_rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — GPU Gray-Scott Reaction-Diffusion (plain-Python showcase app)")
    add_common_args(parser)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="Mitosis", help="Reaction regime preset.")
    parser.add_argument("--size", type=int, default=512, help="Square grid size (default: 512).")
    parser.add_argument("--substeps", type=int, default=8, help="Simulation steps per frame (default: 8).")
    parser.add_argument("--colormap", choices=list(COLORMAPS.keys()), default="Magma", help="Colormap (default: Magma).")
    parser.add_argument("--seed-mode", choices=["drops", "ring", "center"], default="drops", help="Initial V nuclei pattern.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for drops (default: 42).")
    parser.add_argument("--feed", type=float, default=None, help="Override feed rate f.")
    parser.add_argument("--kill", type=float, default=None, help="Override kill rate k.")
    parser.add_argument("--du", type=float, default=None, help="Override diffusion Du.")
    parser.add_argument("--dv", type=float, default=None, help="Override diffusion Dv.")
    parser.add_argument("--paused", action="store_true", help="Render the seeded field without stepping the simulation.")
    args = parser.parse_args(argv)
    if args.size < 16:
        parser.error("--size must be >= 16")
    if args.substeps < 1:
        parser.error("--substeps must be >= 1")

    with pahoe.Device(0) as dev:
        info = dev.info()
        engine, render_rgba = build_engine(dev, args)
        preset = PRESETS[args.preset]
        description = (
            f"<p>Pure Slang 9-point periodic Laplacian ping-pong + GPU colormap pass on "
            f"<code>{info.name}</code> ({info.driver_name}).</p>"
            f"<p><b>{args.preset}:</b> {preset['note']} · grid <code>{engine['size']}×{engine['size']}</code> · "
            f"<code>{engine['substeps']}</code> substeps/frame · colormap <code>{args.colormap}</code> · seed <code>{engine['seed_mode']}</code></p>"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--preset</code>, <code>--feed</code>, <code>--kill</code>, "
            "<code>--du</code>, <code>--dv</code>, <code>--substeps</code>, <code>--colormap</code>, "
            "<code>--seed-mode</code>, <code>--seed</code>, <code>--size</code>, <code>--paused</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            engine,
            args,
            title="pahoehoe — 60 FPS Live GPU Gray-Scott Reaction-Diffusion",
            width=engine["size"],
            height=engine["size"],
            description_html=description,
            controls_html=controls,
        )
        if args.serve:
            return 0
        print(
            f"[gray_scott] size={engine['size']} feed={engine['feed']} kill={engine['kill']} "
            f"step={engine['step']} gpu={engine['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

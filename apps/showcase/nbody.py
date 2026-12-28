"""GPU N-Body Galaxy Simulator — plain-Python showcase app (no marimo).

Pure Slang tiled O(N^2) gravity + GPU sub-pixel anti-aliased Gaussian starfield,
quarter-resolution bloom, and ACES tonemapper streaming live from Vulkan through
a stdlib localhost HTML + MJPEG viewer (optional Pillow for JPEG streaming).

Run:
    python apps/showcase/nbody.py                       # 1 headless frame + summary
    python apps/showcase/nbody.py --frames 3 --out nbody.png
    python apps/showcase/nbody.py --n-bodies 4096 --preset spiral_disk --serve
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

_RENDER_SLANG = """
struct RenderPC {
    uint N;
    uint W;
    float scale_px;
    float cos_t;
    float sin_t;
    float cos_y;
    float sin_y;
    float exposure;
};
[[vk::push_constant]] ConstantBuffer<RenderPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4> pos;
[[vk::binding(1, 0)]] StructuredBuffer<float4> vel;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> fb_r;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> fb_g;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> fb_b;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> rgba_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void clear_fb(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.W * pc.W) return;
    fb_r[i] = 0u;
    fb_g[i] = 0u;
    fb_b[i] = 0u;
}

float3 star_color(float speed, float mass) {
    float t = saturate(speed * 0.22f);
    float3 cool = float3(0.24f, 0.56f, 1.00f);
    float3 mid  = float3(0.62f, 0.88f, 1.00f);
    float3 warm = float3(1.00f, 0.78f, 0.44f);
    float3 col = (t < 0.5f) ? lerp(cool, mid, t * 2.0f) : lerp(mid, warm, (t - 0.5f) * 2.0f);
    if (mass > 5.0f) col = float3(1.00f, 0.90f, 0.72f);
    return col;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splat_stars(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.N) return;

    float4 p = pos[i];
    float4 v = vel[i];

    float x1 = p.x * pc.cos_y - p.z * pc.sin_y;
    float z1 = p.x * pc.sin_y + p.z * pc.cos_y;
    float y2 = p.y * pc.cos_t - z1 * pc.sin_t;
    float z2 = p.y * pc.sin_t + z1 * pc.cos_t;

    float persp = 14.0f / max(14.0f - z2, 3.0f);
    float halfW = 0.5f * float(pc.W);
    float fx = x1 * pc.scale_px * persp + halfW;
    float fy = -y2 * pc.scale_px * persp + halfW;

    int cx = int(floor(fx));
    int cy = int(floor(fy));
    bool is_core = (p.w > 5.0f);
    int rad = is_core ? 8 : 3;
    if (cx < -rad || cx >= int(pc.W) + rad || cy < -rad || cy >= int(pc.W) + rad) return;

    float speed = length(v.xyz);
    float3 col = star_color(speed, p.w);
    float depth_fade = saturate(0.55f + 0.45f * persp);
    float base_amp = (is_core ? 5200.0f : 340.0f) * depth_fade;
    float inv_core2 = is_core ? 0.14f : 1.15f;
    float inv_halo2 = is_core ? 0.032f : 0.22f;

    for (int dy = -rad; dy <= rad; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= int(pc.W)) continue;
        float fdy = float(y) - fy;
        for (int dx = -rad; dx <= rad; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(pc.W)) continue;
            float fdx = float(x) - fx;
            float d2 = fdx * fdx + fdy * fdy;

            float g = exp(-d2 * inv_core2) + 0.28f * exp(-d2 * inv_halo2);
            if (g < 0.004f) continue;

            uint idx = uint(y) * pc.W + uint(x);
            float amp = base_amp * g;
            InterlockedAdd(fb_r[idx], uint(col.x * amp));
            InterlockedAdd(fb_g[idx], uint(col.y * amp));
            InterlockedAdd(fb_b[idx], uint(col.z * amp));
        }
    }
}

float3 aces_tonemap(float3 x) {
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void tonemap(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.W * pc.W;
    if (i >= total) return;

    uint y = i / pc.W;
    uint x = i - y * pc.W;
    float2 uv = (float2(float(x), float(y)) / float(pc.W)) * 2.0f - 1.0f;
    float vig = saturate(1.0f - 0.35f * dot(uv, uv));
    float3 bg = float3(0.012f, 0.018f, 0.042f) * vig;

    float3 hdr = float3(float(fb_r[i]), float(fb_g[i]), float(fb_b[i])) * (pc.exposure / 255.0f);
    float3 mapped = aces_tonemap(bg + hdr);
    float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
    uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"""

_BLOOM_DOWN_SLANG = """
[[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
[[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
[[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> OUT4;

struct BloomPC {
    uint W;
    uint BW;
    float exposure;
    float threshold;
    float strength;
    float pad0;
    float pad1;
    float pad2;
};
[[vk::push_constant]] ConstantBuffer<BloomPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void bloom_downsample(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.BW * pc.BW) return;
    uint bx = i % pc.BW;
    uint by = i / pc.BW;
    float3 acc = float3(0.0f);
    for (uint dy = 0u; dy < 4u; ++dy) {
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint idx = (by * 4u + dy) * pc.W + (bx * 4u + dx);
            float3 hdr = float3(
                float(FB_R.Load(idx * 4u)),
                float(FB_G.Load(idx * 4u)),
                float(FB_B.Load(idx * 4u))
            ) * (pc.exposure / 255.0f);
            acc += max(hdr - pc.threshold, float3(0.0f));
        }
    }
    acc *= (1.0f / 16.0f);
    OUT4[i] = float4(acc, 0.0f);
}
"""

_BLOOM_BLUR_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float4> IN4;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> OUT4;

struct BlurPC {
    uint BW;
    uint dir;
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<BlurPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void bloom_blur(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.BW * pc.BW) return;
    int bx = int(i % pc.BW);
    int by = int(i / pc.BW);
    int lim = int(pc.BW) - 1;
    const float SIGMA = 4.0f;
    const float INV2S2 = 1.0f / (2.0f * SIGMA * SIGMA);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int k = -6; k <= 6; ++k) {
        int sx = bx;
        int sy = by;
        if (pc.dir == 0u) sx = clamp(bx + k, 0, lim);
        else sy = clamp(by + k, 0, lim);
        float w = exp(-float(k * k) * INV2S2);
        acc += IN4[uint(sy * int(pc.BW) + sx)].xyz * w;
        wsum += w;
    }
    acc *= (1.0f / wsum);
    OUT4[i] = float4(acc, 0.0f);
}
"""

_BLOOM_COMP_SLANG = """
[[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
[[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
[[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
[[vk::binding(3, 0)]] StructuredBuffer<float4> BL4;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> RGBA_OUT;

struct CompPC {
    uint W;
    uint BW;
    float exposure;
    float strength;
};
[[vk::push_constant]] ConstantBuffer<CompPC> pc;

float3 aces_bloom(float3 x) {
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

float3 bloom_bilerp4(StructuredBuffer<float4> t, uint bw, float fx, float fy) {
    float maxc = float(bw - 1u);
    fx = clamp(fx, 0.0f, maxc);
    fy = clamp(fy, 0.0f, maxc);
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1u, bw - 1u);
    uint y1 = min(y0 + 1u, bw - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float3 a = lerp(t[y0 * bw + x0].xyz, t[y0 * bw + x1].xyz, tx);
    float3 b = lerp(t[y1 * bw + x0].xyz, t[y1 * bw + x1].xyz, tx);
    return lerp(a, b, ty);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bloom_tonemap(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.W * pc.W) return;
    uint y = i / pc.W;
    uint x = i - y * pc.W;
    float2 uv = (float2(float(x), float(y)) / float(pc.W)) * 2.0f - 1.0f;
    float vig = saturate(1.0f - 0.35f * dot(uv, uv));
    float3 bg = float3(0.012f, 0.018f, 0.042f) * vig;
    float fx = (float(x) + 0.5f) * 0.25f - 0.5f;
    float fy = (float(y) + 0.5f) * 0.25f - 0.5f;
    float3 hdr = float3(
        float(FB_R.Load(i * 4u)),
        float(FB_G.Load(i * 4u)),
        float(FB_B.Load(i * 4u))
    ) * (pc.exposure / 255.0f);
    float3 bloom = bloom_bilerp4(BL4, pc.BW, fx, fy) * pc.strength;
    float3 mapped = aces_bloom(bg + hdr + bloom);
    float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
    uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
    RGBA_OUT[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"""


def _init_particles(dev: pahoe.Device, preset_name: str, n_val: int, g_init: float):
    rng = np.random.default_rng(42)
    pos = np.zeros((n_val, 4), dtype=np.float32)
    vel = np.zeros((n_val, 4), dtype=np.float32)
    if preset_name == "twin_galaxies":
        half = n_val // 2
        for g_idx, (cx, cy, cz, vx0, vy0, tilt) in enumerate(
            [(-2.4, -0.7, 0.0, 0.42, 0.22, 0.35), (2.4, 0.7, 0.0, -0.42, -0.22, -0.45)]
        ):
            s = g_idx * half
            e = n_val if g_idx == 1 else half
            m_cnt = e - s
            r = np.clip(rng.exponential(scale=1.1, size=m_cnt).astype(np.float32) + 0.12, 0.12, 3.8)
            ang = rng.uniform(0.0, 2.0 * np.pi, size=m_cnt).astype(np.float32)
            x_loc = r * np.cos(ang)
            y_loc = r * np.sin(ang)
            z_loc = rng.normal(0.0, 0.08, size=m_cnt).astype(np.float32)
            v_orb = np.sqrt(g_init * 22.0 / np.sqrt(r * r + 0.35)).astype(np.float32)
            vx_loc = -v_orb * np.sin(ang)
            vy_loc = v_orb * np.cos(ang)
            ct, st = float(np.cos(tilt)), float(np.sin(tilt))
            pos[s:e, 0] = cx + x_loc
            pos[s:e, 1] = cy + y_loc * ct - z_loc * st
            pos[s:e, 2] = cz + y_loc * st + z_loc * ct
            pos[s:e, 3] = rng.uniform(0.005, 0.025, size=m_cnt).astype(np.float32)
            pos[s, 0:3] = [cx, cy, cz]
            pos[s, 3] = 18.0
            vel[s:e, 0] = vx0 + vx_loc
            vel[s:e, 1] = vy0 + vy_loc * ct
            vel[s:e, 2] = vy_loc * st
            vel[s, 0:3] = [vx0, vy0, 0.0]
    elif preset_name == "spiral_disk":
        r = np.clip(rng.exponential(scale=1.6, size=n_val).astype(np.float32) + 0.15, 0.15, 5.2)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_val).astype(np.float32)
        pos[:, 0] = r * np.cos(ang)
        pos[:, 1] = r * np.sin(ang)
        pos[:, 2] = rng.normal(0.0, 0.10, size=n_val).astype(np.float32)
        pos[:, 3] = rng.uniform(0.008, 0.03, size=n_val).astype(np.float32)
        pos[0, :3] = 0.0
        pos[0, 3] = 30.0
        v_orb = np.sqrt(g_init * 34.0 / np.sqrt(r * r + 0.3)).astype(np.float32)
        vel[:, 0] = -v_orb * np.sin(ang)
        vel[:, 1] = v_orb * np.cos(ang)
        vel[0, :3] = 0.0
    else:
        u = rng.uniform(0.01, 0.99, size=n_val).astype(np.float32)
        r = np.clip(1.6 / np.sqrt(u ** (-2.0 / 3.0) - 1.0), 0.05, 5.0)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_val).astype(np.float32)
        cos_t = rng.uniform(-1.0, 1.0, size=n_val).astype(np.float32)
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
        pos[:, 0] = r * sin_t * np.cos(phi)
        pos[:, 1] = r * sin_t * np.sin(phi)
        pos[:, 2] = r * cos_t
        pos[:, 3] = rng.uniform(0.01, 0.05, size=n_val).astype(np.float32)
        vel[:, :3] = rng.normal(0.0, 0.65, size=(n_val, 3)).astype(np.float32)
    return (
        dev.from_numpy(pos.reshape(-1)),
        dev.from_numpy(vel.reshape(-1)),
        dev.buffer((n_val * 4,), np.float32),
        dev.buffer((n_val * 4,), np.float32),
    )


def build_engine(dev: pahoe.Device, args: argparse.Namespace):
    w_img = int(args.width)
    bw_img = w_img // 4
    nbody_kern = dev.cached_kernel(
        "domains/nbody.slang",
        entry="nbody_step",
        num_buffers=4,
        push_bytes=16,
    )
    clear_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="clear_fb", device=dev)
    splat_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="splat_stars", device=dev)
    tonemap_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="tonemap", device=dev)
    bloom_down_kern = pahoe.compile_kernel(_BLOOM_DOWN_SLANG, entry="bloom_downsample", device=dev)
    bloom_blur_kern = pahoe.compile_kernel(_BLOOM_BLUR_SLANG, entry="bloom_blur", device=dev)
    bloom_comp_kern = pahoe.compile_kernel(_BLOOM_COMP_SLANG, entry="bloom_tonemap", device=dev)

    fb_r = dev.buffer((w_img * w_img,), "uint32")
    fb_g = dev.buffer((w_img * w_img,), "uint32")
    fb_b = dev.buffer((w_img * w_img,), "uint32")
    rgba_buf = dev.buffer((w_img * w_img,), "uint32")
    bloom_a = dev.buffer((bw_img * bw_img, 4), np.float32)
    bloom_b = dev.buffer((bw_img * bw_img, 4), np.float32)

    engine = {
        "lock": threading.Lock(),
        "playing": True,
        "preset": str(args.preset),
        "N": int(args.n_bodies),
        "substeps": int(args.substeps),
        "dt": float(args.dt),
        "G": float(args.gravity),
        "eps": float(args.eps),
        "tilt": float(args.tilt),
        "zoom": float(args.zoom),
        "exposure": float(args.exposure),
        "bloom": not bool(args.no_bloom),
        "bloom_strength": float(args.bloom_strength),
        "target_fps": 60,
        "reset_needed": True,
        "step": 0,
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "p_a": None,
        "v_a": None,
        "p_b": None,
        "v_b": None,
    }

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with engine["lock"]:
            if engine["reset_needed"] or engine["p_a"] is None:
                p_a, v_a, p_b, v_b = _init_particles(dev, engine["preset"], engine["N"], engine["G"])
                engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"] = p_a, v_a, p_b, v_b
                engine["step"] = 0
                engine["reset_needed"] = False

            n_val = engine["N"]
            playing = engine["playing"]
            k_steps = engine["substeps"] if playing else 0
            dt_val = engine["dt"]
            g_val = engine["G"]
            eps2 = engine["eps"] ** 2
            tilt_v = engine["tilt"]
            zoom_v = engine["zoom"]
            exp_v = engine["exposure"]
            use_bloom = engine["bloom"] and engine["bloom_strength"] > 0.0
            bloom_strength_v = engine["bloom_strength"]
            p_a, v_a, p_b, v_b = engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"]

            t0 = time.perf_counter()
            grid_n = ((n_val + 255) // 256, 1, 1)
            grid_px = ((w_img * w_img + 255) // 256, 1, 1)
            grid_bw = ((bw_img * bw_img + 255) // 256, 1, 1)
            if k_steps > 0:
                push = struct.pack("<Ifff", n_val, dt_val, eps2, g_val)
                for _ in range(k_steps):
                    nbody_kern.dispatch([p_a, v_a, p_b, v_b], grid_n, push=push)
                    p_a, p_b = p_b, p_a
                    v_a, v_b = v_b, v_a
                engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"] = p_a, v_a, p_b, v_b
                engine["step"] += k_steps

            cur_step = engine["step"]
            rad_t = float(np.deg2rad(tilt_v))
            rad_y = float(cur_step) * 0.003
            scale_px = (w_img * 0.42 * zoom_v) / 5.5
            rkw = dict(
                pos=p_a,
                vel=v_a,
                fb_r=fb_r,
                fb_g=fb_g,
                fb_b=fb_b,
                rgba_out=rgba_buf,
                N=n_val,
                W=w_img,
                scale_px=scale_px,
                cos_t=float(np.cos(rad_t)),
                sin_t=float(np.sin(rad_t)),
                cos_y=float(np.cos(rad_y)),
                sin_y=float(np.sin(rad_y)),
                exposure=exp_v,
            )
            clear_kern(**rkw, grid=grid_px)
            splat_kern(**rkw, grid=grid_n)
            if use_bloom:
                bloom_pc = struct.pack(
                    "<2I6f", w_img, bw_img, float(exp_v), 0.30, float(bloom_strength_v), 0.0, 0.0, 0.0
                )
                bloom_down_kern.dispatch([fb_r, fb_g, fb_b, bloom_a], grid_bw, push=bloom_pc)
                bloom_blur_kern.dispatch([bloom_a, bloom_b], grid_bw, push=struct.pack("<4I", bw_img, 0, 0, 0))
                bloom_blur_kern.dispatch([bloom_b, bloom_a], grid_bw, push=struct.pack("<4I", bw_img, 1, 0, 0))
                bloom_comp_kern.dispatch(
                    [fb_r, fb_g, fb_b, bloom_a, rgba_buf],
                    grid_px,
                    push=struct.pack("<2I2f", w_img, bw_img, float(exp_v), float(bloom_strength_v)),
                )
            else:
                tonemap_kern(**rkw, grid=grid_px)
            rgba = rgba_buf.to_numpy().view(np.uint8).reshape(w_img, w_img, 4).copy()
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            engine["gpu_ms"] = gpu_ms
            fps_val = engine["fps_ema"]

        status = f"{fps_val:.1f} FPS" if playing else "PAUSED"
        hud = f"{status}  |  N={n_val:,}  |  step={cur_step:,}  |  GPU {gpu_ms:.2f} ms"
        return rgba, hud

    # Keep compiled kernels and buffers alive alongside the closure for the device lifetime.
    engine["_refs"] = (nbody_kern, clear_kern, splat_kern, tonemap_kern, bloom_down_kern, bloom_blur_kern, bloom_comp_kern, fb_r, fb_g, fb_b, rgba_buf, bloom_a, bloom_b)
    return engine, render_rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — GPU N-Body Galaxy Simulator (plain-Python showcase app)")
    add_common_args(parser)
    parser.add_argument(
        "--preset",
        choices=["twin_galaxies", "spiral_disk", "star_cluster"],
        default="twin_galaxies",
        help="Initial galaxy scenario (default: twin_galaxies).",
    )
    parser.add_argument("--n-bodies", type=int, default=2048, help="Number of bodies N (default: 2048).")
    parser.add_argument("--width", type=int, default=560, help="Square render width divisible by 4 (default: 560).")
    parser.add_argument("--substeps", type=int, default=2, help="Gravity steps per rendered frame (default: 2).")
    parser.add_argument("--dt", type=float, default=0.010, help="Simulation timestep (default: 0.010).")
    parser.add_argument("--gravity", type=float, default=1.0, help="Gravity constant G (default: 1.0).")
    parser.add_argument("--eps", type=float, default=0.18, help="Softening epsilon (default: 0.18).")
    parser.add_argument("--tilt", type=float, default=30.0, help="Camera tilt in degrees (default: 30).")
    parser.add_argument("--zoom", type=float, default=1.35, help="Camera zoom (default: 1.35).")
    parser.add_argument("--exposure", type=float, default=1.0, help="Tonemap exposure (default: 1.0).")
    parser.add_argument("--no-bloom", action="store_true", help="Disable the quarter-res bloom pass.")
    parser.add_argument("--bloom-strength", type=float, default=0.45, help="Bloom strength (default: 0.45).")
    args = parser.parse_args(argv)
    if args.width < 16 or args.width % 4 != 0:
        parser.error("--width must be >= 16 and divisible by 4")
    if args.n_bodies < 2:
        parser.error("--n-bodies must be >= 2")

    with pahoe.Device(0) as dev:
        info = dev.info()
        engine, render_rgba = build_engine(dev, args)
        description = (
            f"<p>Pure Slang tiled O(N²) gravity + GPU sub-pixel Gaussian starfield, quarter-res bloom "
            f"and ACES tonemapper on <code>{info.name}</code> ({info.driver_name}).</p>"
            f"<p>Preset <code>{engine['preset']}</code> · N=<code>{engine['N']:,}</code> · "
            f"{args.width}×{args.width} · {engine['substeps']} steps/frame</p>"
        )
        controls = (
            "<p>Adjust with CLI flags (restart to change): <code>--preset</code>, <code>--n-bodies</code>, "
            "<code>--substeps</code>, <code>--dt</code>, <code>--gravity</code>, <code>--eps</code>, "
            "<code>--tilt</code>, <code>--zoom</code>, <code>--exposure</code>, <code>--no-bloom</code>, "
            "<code>--bloom-strength</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            engine,
            args,
            title="pahoehoe — 60 FPS GPU N-Body Galaxy Simulator",
            width=args.width,
            height=args.width,
            description_html=description,
            controls_html=controls,
            hud_bar_height=28,
        )
        if args.serve:
            return 0
        print(
            f"[nbody] preset={engine['preset']} N={engine['N']} step={engine['step']} "
            f"size={args.width}x{args.width} gpu={engine['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover - headless always renders at least one frame
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

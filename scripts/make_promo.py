#!/usr/bin/env python3
"""Render pahoehoe's 30-second promo (MP4 + poster + GIF) from a live GPU N-body run.

The right-hand panel is a real pahoehoe Vulkan/Slang computation (4,096-star
N-body + GPU splat/tonemap) rendered frame-by-frame; the left panel shows the
two simplest ways to use pahoehoe:

  01  unchanged NumPy calls on a pahoehoe.Array
  02  a tiny custom Slang compute kernel

Requirements: numpy, pahoehoe, Pillow (`pixi run` env), and ffmpeg on PATH.
Run:

    python scripts/make_promo.py

Outputs:
    docs/assets/promo.mp4       30 s, 1280x720, 30 fps, silent H.264
    docs/assets/promo_poster.png
    docs/assets/promo_loop.gif  short README-safe autoplay loop
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pahoe
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_BOLD = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf"

CW, CH = 1280, 720
GALAXY_X, GALAXY_Y, GALAXY_SIZE = 620, 40, 640
PANEL_BOX = (28, 36, 604, 684)
TEXT_X = 58
TEXT_RIGHT = 574

BG = (7, 11, 20)
CARD = (12, 18, 32)
CARD_LINE = (30, 41, 59)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
DIM = (100, 116, 139)
CYAN = (94, 200, 255)
PINK = (255, 95, 158)
GREEN = (134, 239, 172)
AMBER = (253, 199, 117)

_RENDER_ALPHA_SLANG = """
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

float3 star_color(uint idx, uint half_n, float speed, float mass) {
    float t = saturate(speed * 0.22f);
    if (idx < half_n) {
        float3 c0 = float3(0.18f, 0.52f, 1.00f);
        float3 c1 = float3(0.45f, 0.92f, 1.00f);
        float3 col = lerp(c0, c1, t);
        if (mass > 5.0f) col = float3(0.82f, 0.96f, 1.00f);
        return col;
    }
    float3 c0 = float3(1.00f, 0.34f, 0.56f);
    float3 c1 = float3(1.00f, 0.80f, 0.35f);
    float3 col = lerp(c0, c1, t);
    if (mass > 5.0f) col = float3(1.00f, 0.92f, 0.72f);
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
    int rad = is_core ? 10 : 4;
    if (cx < -rad || cx >= int(pc.W) + rad || cy < -rad || cy >= int(pc.W) + rad) return;

    float speed = length(v.xyz);
    float3 col = star_color(i, pc.N / 2u, speed, p.w);
    float depth_fade = saturate(0.55f + 0.45f * persp);
    float base_amp = (is_core ? 6400.0f : 420.0f) * depth_fade;
    float inv_core2 = is_core ? 0.11f : 0.95f;
    float inv_halo2 = is_core ? 0.025f : 0.18f;

    for (int dy = -rad; dy <= rad; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= int(pc.W)) continue;
        float fdy = float(y) - fy;
        for (int dx = -rad; dx <= rad; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(pc.W)) continue;
            float fdx = float(x) - fx;
            float d2 = fdx * fdx + fdy * fdy;

            float g = exp(-d2 * inv_core2) + 0.30f * exp(-d2 * inv_halo2);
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
void tonemap_alpha(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.W * pc.W;
    if (i >= total) return;

    float3 hdr = float3(float(fb_r[i]), float(fb_g[i]), float(fb_b[i])) * (pc.exposure / 255.0f);
    float peak = max(hdr.x, max(hdr.y, hdr.z));
    float3 mapped = aces_tonemap(hdr);
    float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));

    float alpha = saturate(pow(saturate(peak * 1.6f), 0.65f));
    uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
    uint a8 = uint(alpha * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (uint(b8) << 16u) | (a8 << 24u);
}
"""

_BLOOM_DOWN_SLANG = """
[[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
[[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
[[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> OUT_R;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> OUT_G;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> OUT_B;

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
    // 2x2 box downsample to half resolution: preserves star sparkle while staying cheap.
    for (uint dy = 0u; dy < 2u; ++dy) {
        for (uint dx = 0u; dx < 2u; ++dx) {
            uint x = bx * 2u + dx;
            uint y = by * 2u + dy;
            uint idx = y * pc.W + x;
            float3 hdr = float3(
                float(FB_R.Load(idx * 4u)),
                float(FB_G.Load(idx * 4u)),
                float(FB_B.Load(idx * 4u))
            ) * (pc.exposure / 255.0f);
            acc += max(hdr - pc.threshold, float3(0.0f));
        }
    }
    acc *= 0.25f;
    OUT_R[i] = acc.x;
    OUT_G[i] = acc.y;
    OUT_B[i] = acc.z;
}
"""

_BLOOM_BLUR_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float> IN_R;
[[vk::binding(1, 0)]] StructuredBuffer<float> IN_G;
[[vk::binding(2, 0)]] StructuredBuffer<float> IN_B;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> OUT_R;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> OUT_G;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> OUT_B;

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
    const float SIGMA = 5.0f;
    const float INV2S2 = 1.0f / (2.0f * SIGMA * SIGMA);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int k = -6; k <= 6; ++k) {
        int sx = bx;
        int sy = by;
        if (pc.dir == 0u) sx = clamp(bx + k, 0, lim);
        else sy = clamp(by + k, 0, lim);
        float w = exp(-float(k * k) * INV2S2);
        uint j = uint(sy * int(pc.BW) + sx);
        acc += float3(IN_R[j], IN_G[j], IN_B[j]) * w;
        wsum += w;
    }
    acc *= (1.0f / wsum);
    OUT_R[i] = acc.x;
    OUT_G[i] = acc.y;
    OUT_B[i] = acc.z;
}
"""

_BLOOM_COMP_SLANG = """
[[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
[[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
[[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
[[vk::binding(3, 0)]] StructuredBuffer<float> BL_R;
[[vk::binding(4, 0)]] StructuredBuffer<float> BL_G;
[[vk::binding(5, 0)]] StructuredBuffer<float> BL_B;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> RGBA_OUT;

struct CompPC {
    uint W;
    uint BW;
    float exposure;
    float strength;
};
[[vk::push_constant]] ConstantBuffer<CompPC> pc;

float3 aces_tonemap_bloom(float3 x) {
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

float bloom_bilerp(StructuredBuffer<float> t, uint bw, float fx, float fy) {
    float maxc = float(bw - 1u);
    fx = clamp(fx, 0.0f, maxc);
    fy = clamp(fy, 0.0f, maxc);
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1u, bw - 1u);
    uint y1 = min(y0 + 1u, bw - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float a = lerp(t[y0 * bw + x0], t[y0 * bw + x1], tx);
    float b = lerp(t[y1 * bw + x0], t[y1 * bw + x1], tx);
    return lerp(a, b, ty);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bloom_tonemap_alpha(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.W * pc.W) return;
    uint x = i % pc.W;
    uint y = i / pc.W;
    float fx = (float(x) + 0.5f) * 0.5f - 0.5f;
    float fy = (float(y) + 0.5f) * 0.5f - 0.5f;
    float3 hdr = float3(
        float(FB_R.Load(i * 4u)),
        float(FB_G.Load(i * 4u)),
        float(FB_B.Load(i * 4u))
    ) * (pc.exposure / 255.0f);
    float3 bloom = float3(
        bloom_bilerp(BL_R, pc.BW, fx, fy),
        bloom_bilerp(BL_G, pc.BW, fx, fy),
        bloom_bilerp(BL_B, pc.BW, fx, fy)
    ) * pc.strength;
    hdr += bloom;
    float peak = max(hdr.x, max(hdr.y, hdr.z));
    float3 mapped = aces_tonemap_bloom(hdr);
    float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
    float alpha = saturate(pow(saturate(peak * 1.6f), 0.65f));
    uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
    uint a8 = uint(alpha * 255.0f + 0.5f);
    RGBA_OUT[i] = r8 | (g8 << 8u) | (uint(b8) << 16u) | (a8 << 24u);
}
"""

CODE_NUMPY = [
    ("import numpy as np, pahoe", CYAN),
    ("x = pahoe.asarray(x_np)", TEXT),
    ("e = np.exp(x)          # GPU", TEXT),
    ("s = np.cumsum(x, axis=1)  # GPU", TEXT),
    ("X = np.fft.rfft2(x)    # GPU", TEXT),
]

CODE_SLANG = [
    ("k = pahoe.compile_kernel(src)", CYAN),
    ("x = pahoe.asarray(x_np)", CYAN),
    ("out = pahoe.zeros(1024, device=dev)", CYAN),
    ("k(a=x, b=out)", TEXT),
]


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _fit_mono(draw: ImageDraw.ImageDraw, lines: list[str], start: int, max_width: int) -> ImageFont.FreeTypeFont:
    size = start
    while size > 10:
        font = _font(FONT_MONO, size)
        if max(draw.textlength(line, font=font) for line in lines if line) <= max_width:
            return font
        size -= 1
    return _font(FONT_MONO, 10)


def _init_galaxies(
    n: int,
    *,
    seed: int = 42,
    g_val: float = 1.0,
    offset_x: float = 2.2,
    offset_y: float = 0.6,
    approach_x: float = 0.44,
    approach_y: float = 0.24,
    tilt_a: float = 0.38,
    tilt_b: float = -0.48,
    spin: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, 4), dtype=np.float32)
    vel = np.zeros((n, 4), dtype=np.float32)
    half = n // 2
    pair = [
        (-offset_x, -offset_y, 0.0, approach_x, approach_y, tilt_a),
        (offset_x, offset_y, 0.0, -approach_x, -approach_y, tilt_b),
    ]
    for g_idx, (cx, cy, cz, vx0, vy0, tilt) in enumerate(pair):
        s = g_idx * half
        e = n if g_idx == 1 else half
        m = e - s
        r = np.clip(rng.exponential(scale=1.15, size=m).astype(np.float32) + 0.12, 0.12, 3.8)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=m).astype(np.float32)
        x_loc = r * np.cos(ang)
        y_loc = r * np.sin(ang)
        z_loc = rng.normal(0.0, 0.08, size=m).astype(np.float32)
        v_orb = np.sqrt(g_val * 22.0 * spin / np.sqrt(r * r + 0.35)).astype(np.float32)
        vx_loc = -v_orb * np.sin(ang)
        vy_loc = v_orb * np.cos(ang)
        ct, st = float(np.cos(tilt)), float(np.sin(tilt))
        pos[s:e, 0] = cx + x_loc
        pos[s:e, 1] = cy + y_loc * ct - z_loc * st
        pos[s:e, 2] = cz + y_loc * st + z_loc * ct
        pos[s:e, 3] = rng.uniform(0.005, 0.025, size=m).astype(np.float32)
        pos[s, 0:3] = [cx, cy, cz]
        pos[s, 3] = 18.0
        vel[s:e, 0] = vx0 + vx_loc
        vel[s:e, 1] = vy0 + vy_loc * ct
        vel[s:e, 2] = vy0 * 0.0 + vy_loc * st
        vel[s, 0:3] = [vx0, vy0, 0.0]
    return pos, vel


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _smoothstep(a: float, b: float, t: float) -> float:
    if b == a:
        return 1.0 if t >= b else 0.0
    u = _clamp01((t - a) / (b - a))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


@dataclass(frozen=True)
class _SceneParams:
    tilt: float
    zoom: float
    exposure: float
    yaw_rate: float
    gravity: float
    eps: float
    steps_per_frame: float


def _scene_params(t: float, total: float, base_substeps: float, base_gravity: float, base_eps: float) -> _SceneParams:
    """Time-varying camera + physics schedule across intro, scene 01, scene 02, outro."""
    if t < 4.0:
        u = _smoothstep(0.0, 4.0, t)
        return _SceneParams(
            tilt=_lerp(0.42, 0.50, u),
            zoom=_lerp(1.16, 1.08, u),
            exposure=_lerp(1.15, 1.24, u),
            yaw_rate=0.18 + 0.04 * math.sin(0.9 * t),
            gravity=base_gravity * 0.95,
            eps=base_eps,
            steps_per_frame=0.0,
        )
    if t < 14.0:
        u = _smoothstep(4.0, 14.0, t)
        return _SceneParams(
            tilt=_lerp(0.36, 0.64, u) + 0.07 * math.sin(0.8 * t),
            zoom=_lerp(1.15, 1.80, u) + 0.030 * math.sin(1.1 * t),
            exposure=_lerp(1.18, 1.34, u),
            yaw_rate=_lerp(0.36, 0.58, u),
            gravity=base_gravity * _lerp(0.92, 1.10, u),
            eps=base_eps,
            steps_per_frame=base_substeps * _lerp(0.68, 1.20, u),
        )
    if t < 24.0:
        u = _smoothstep(14.0, 24.0, t)
        return _SceneParams(
            tilt=_lerp(0.74, 0.34, u) + 0.06 * math.sin(1.2 * t),
            zoom=_lerp(1.55, 1.22, u) + 0.030 * math.sin(1.4 * t),
            exposure=_lerp(1.24, 1.40, u),
            yaw_rate=_lerp(0.64, 0.44, u),
            gravity=base_gravity * _lerp(1.02, 1.16, u),
            eps=base_eps * 0.90,
            steps_per_frame=base_substeps * _lerp(0.45, 1.25, u),
        )
    u = _smoothstep(24.0, min(total, 30.0), t)
    return _SceneParams(
        tilt=_lerp(0.48, 0.68, u) + 0.03 * math.sin(0.6 * t),
        zoom=_lerp(1.30, 1.00, u),
        exposure=_lerp(1.34, 1.22, u),
        yaw_rate=_lerp(0.36, 0.14, u),
        gravity=base_gravity * _lerp(1.12, 0.92, u),
        eps=base_eps * _lerp(0.90, 1.0, u),
        steps_per_frame=base_substeps * _lerp(0.55, 0.30, u),
    )


def _base_canvas() -> Image.Image:
    """Dark gradient canvas with a recessed square for the live galaxy render."""
    img = Image.new("RGB", (CW, CH), BG)
    px = img.load()
    for y in range(CH):
        t = y / (CH - 1)
        r = int(7 + 5 * t)
        g = int(11 + 7 * t)
        b = int(20 + 12 * t)
        for x in range(CW):
            px[x, y] = (r, g, b)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (GALAXY_X - 2, GALAXY_Y - 2, GALAXY_X + GALAXY_SIZE + 1, GALAXY_Y + GALAXY_SIZE + 1),
        radius=18,
        fill=(3, 5, 10),
        outline=(30, 41, 59),
        width=2,
    )
    return img


def _draw_card(draw: ImageDraw.ImageDraw, accent: tuple[int, int, int], tag: str) -> None:
    x0, y0, x1, y1 = PANEL_BOX
    draw.rounded_rectangle(PANEL_BOX, radius=22, fill=CARD, outline=CARD_LINE, width=2)
    draw.rounded_rectangle((x0, y0, x1, y0 + 7), radius=3, fill=accent)
    if tag:
        tag_font = _font(FONT_MONO_BOLD, 14)
        tw = int(draw.textlength(tag, font=tag_font))
        pill = (x1 - tw - 34, y0 + 22, x1 - 20, y0 + 48)
        draw.rounded_rectangle(pill, radius=13, fill=(18, 27, 44), outline=accent, width=1)
        draw.text((pill[0] + 10, pill[1] + 5), tag, font=tag_font, fill=accent)


def _build_panels() -> list[Image.Image]:
    """Build transparent overlay panels for: intro, NumPy example, Slang kernel, outro."""
    panels: list[Image.Image] = []

    # 0 — Intro
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    _draw_card(d, CYAN, "VULKAN + SLANG")
    d.text((TEXT_X, 78), "pahoehoe", font=_font(FONT_BOLD, 74), fill=TEXT)
    d.rectangle((TEXT_X, 172, TEXT_X + 124, 179), fill=CYAN)
    d.text((TEXT_X, 212), "NumPy stays.", font=_font(FONT_BOLD, 46), fill=TEXT)
    d.text((TEXT_X, 268), "Kernels fly.", font=_font(FONT_BOLD, 46), fill=CYAN)
    body_font = _font(FONT_REG, 24)
    d.multiline_text(
        (TEXT_X, 356),
        "GPU NumPy and custom Slang kernels\non Linux — NumPy is the contract.",
        font=body_font,
        fill=TEXT,
        spacing=10,
    )
    chips = [("numpy only", GREEN), ("Linux · Vulkan", CYAN), ("Slang kernels", PINK)]
    cy = 482
    cx = TEXT_X
    chip_font = _font(FONT_MONO_BOLD, 17)
    for label, colour in chips:
        w = int(d.textlength(label, font=chip_font)) + 30
        d.rounded_rectangle((cx, cy, cx + w, cy + 38), radius=19, fill=(17, 26, 43), outline=colour, width=1)
        d.text((cx + 15, cy + 9), label, font=chip_font, fill=colour)
        cx += w + 10
    d.text((TEXT_X, 568), "Live demo → real GPU N-body on Vulkan", font=_font(FONT_REG, 20), fill=MUTED)
    d.text((TEXT_X, 604), "github.com/billyblackburn/pahoehoe", font=_font(FONT_MONO, 18), fill=TEXT)
    panels.append(im)

    # 1 — NumPy, unchanged
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    _draw_card(d, CYAN, "01 / NUMPY")
    d.text((TEXT_X, 86), "Same NumPy calls.", font=_font(FONT_BOLD, 42), fill=TEXT)
    d.text((TEXT_X, 146), "Just upload once with pahoe.asarray().", font=_font(FONT_REG, 22), fill=MUTED)
    code_font = _fit_mono(d, [line for line, _ in CODE_NUMPY], 22, TEXT_RIGHT - TEXT_X)
    comment_x = TEXT_X + int(d.textlength("x" * 28, font=code_font))
    y = 222
    for line, colour in CODE_NUMPY:
        if line:
            # Highlight and column-align the trailing "# GPU" comment in green.
            if "# GPU" in line:
                code, comment = line.split("#", 1)
                d.text((TEXT_X, y), code.rstrip(), font=code_font, fill=colour)
                d.text((comment_x, y), "#" + comment, font=code_font, fill=GREEN)
            else:
                d.text((TEXT_X, y), line, font=code_font, fill=colour)
        y += 50
    d.rounded_rectangle((TEXT_X, 574, TEXT_RIGHT, 636), radius=14, fill=(15, 24, 40), outline=CARD_LINE)
    d.text((TEXT_X + 16, 590), "NumPy API  →  Slang kernels on Vulkan", font=_fit_mono(d, ["NumPy API  →  Slang kernels on Vulkan"], 18, TEXT_RIGHT - TEXT_X - 30), fill=GREEN)
    panels.append(im)

    # 2 — Custom Slang kernel
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    _draw_card(d, PINK, "02 / SLANG")
    d.text((TEXT_X, 86), "Own the hot loop.", font=_font(FONT_BOLD, 42), fill=TEXT)
    d.text((TEXT_X, 146), "A tiny custom kernel, compiled in-process.", font=_font(FONT_REG, 22), fill=MUTED)
    code_font = _fit_mono(d, [line for line, _ in CODE_SLANG], 22, TEXT_RIGHT - TEXT_X)
    y = 238
    for line, colour in CODE_SLANG:
        if line:
            d.text((TEXT_X, y), line, font=code_font, fill=colour)
        y += 62
    d.rounded_rectangle((TEXT_X, 556, TEXT_RIGHT, 636), radius=14, fill=(15, 24, 40), outline=CARD_LINE)
    d.text((TEXT_X + 16, 568), "Slang:", font=_font(FONT_MONO_BOLD, 17), fill=AMBER)
    d.text((TEXT_X + 88, 568), "b[tid.x] = a[tid.x] * 3.0", font=_fit_mono(d, ["b[tid.x] = a[tid.x] * 3.0"], 18, TEXT_RIGHT - TEXT_X - 108), fill=TEXT)
    d.text((TEXT_X + 16, 602), "compile_kernel() → reflected dispatch", font=_fit_mono(d, ["compile_kernel() → reflected dispatch"], 17, TEXT_RIGHT - TEXT_X - 30), fill=GREEN)
    panels.append(im)

    # 3 — Outro
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    _draw_card(d, GREEN, "pip install pahoehoe")
    d.text((TEXT_X, 88), "One dependency.", font=_font(FONT_BOLD, 48), fill=TEXT)
    d.text((TEXT_X, 150), "NumPy only.", font=_font(FONT_BOLD, 48), fill=GREEN)
    bullets = [
        "NumPy · SciPy · FFT · sort · scans",
        "Slang kernels + bwd_diff autodiff",
        "CPU stays in charge. GPU does the hot loops.",
    ]
    bullet_font = _fit_mono(d, bullets, 19, TEXT_RIGHT - TEXT_X - 30)
    by = 248
    for text in bullets:
        d.ellipse((TEXT_X, by + 9, TEXT_X + 9, by + 18), fill=CYAN)
        d.text((TEXT_X + 24, by), text, font=bullet_font, fill=TEXT)
        by += 46
    d.rounded_rectangle((TEXT_X, 420, TEXT_RIGHT, 512), radius=14, fill=(15, 24, 40), outline=CARD_LINE)
    d.text((TEXT_X + 18, 434), "pip install pahoehoe", font=_font(FONT_MONO_BOLD, 22), fill=GREEN)
    d.text((TEXT_X + 18, 472), "github.com/billyblackburn/pahoehoe", font=_font(FONT_MONO, 17), fill=MUTED)
    d.text((TEXT_X, 552), "4,096 stars · real-time GPU compute", font=_font(FONT_REG, 20), fill=MUTED)
    d.text((TEXT_X, 590), "Stock Vulkan. Bundled Slang. No rewrite.", font=_font(FONT_BOLD, 22), fill=TEXT)
    panels.append(im)
    return panels


def _draw_play_badge(img: Image.Image) -> Image.Image:
    out = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = 760, 588, 1212, 656
    d.rounded_rectangle((x0, y0, x1, y1), radius=34, fill=(5, 8, 15, 205), outline=(94, 200, 255, 220), width=2)
    d.ellipse((x0 + 16, y0 + 15, x0 + 54, y0 + 53), fill=(94, 200, 255, 255))
    d.polygon([(x0 + 29, y0 + 24), (x0 + 29, y0 + 44), (x0 + 45, y0 + 34)], fill=(5, 8, 15, 255))
    d.text((x0 + 70, y0 + 19), "Watch the 30s GPU demo", font=_font(FONT_BOLD, 21), fill=(226, 232, 240, 255))
    return Image.alpha_composite(out, overlay).convert("RGB")


def _scene_for_time(t: float, total: float) -> int:
    # Scenes: 0 intro 0-4s, 1 NumPy 4-14s, 2 Slang 14-24s, 3 outro 24-end
    if total <= 4.0:
        return 0
    boundaries = [0.0, 4.0, 14.0, 24.0, total]
    for i in range(4):
        if boundaries[i] <= t < boundaries[i + 1]:
            return i
    return 3


def _panel_at(t: float, total: float, panels: list[Image.Image]) -> Image.Image:
    idx = _scene_for_time(t, total)
    fade = 0.40
    starts = [0.0, 4.0, 14.0, 24.0]
    panel = panels[idx]
    if idx > 0 and t - starts[idx] < fade:
        a = max(0.0, min(1.0, (t - starts[idx]) / fade))
        return Image.blend(panels[idx - 1], panel, a)
    return panel


def main() -> None:
    ap = argparse.ArgumentParser(description="Render pahoehoe's 30s promo video/poster/GIF")
    ap.add_argument("--seconds", type=float, default=30.0, help="Total duration (default 30)")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second (default 30)")
    ap.add_argument("--stars", type=int, default=4096, help="N-body star count (default 4096)")
    ap.add_argument("--substeps", type=int, default=2, help="Base N-body steps per rendered frame (default 2)")
    ap.add_argument("--dt", type=float, default=0.010, help="N-body timestep (default 0.010)")
    ap.add_argument("--warmup", type=int, default=0, help="Warmup N-body steps before each simulation scene")
    ap.add_argument("--gravity", type=float, default=1.0, help="Base N-body gravitational constant (schedule scales it)")
    ap.add_argument("--eps", type=float, default=0.16, help="Base N-body softening length (schedule scales it)")
    ap.add_argument("--gif-start", type=float, default=4.5, help="GIF start time in seconds")
    ap.add_argument("--no-bloom", action="store_true", help="Disable the GPU bloom pass")
    ap.add_argument("--bloom-strength", type=float, default=0.50, help="Bloom composite strength (default 0.50)")
    ap.add_argument("--bloom-threshold", type=float, default=0.30, help="HDR threshold for bloom (default 0.30)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "assets")
    ap.add_argument("--no-gif", action="store_true", help="Skip README loop GIF")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "promo.mp4"
    poster_path = out_dir / "promo_poster.png"
    gif_path = out_dir / "promo_loop.gif"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")

    dev = pahoe.Device(0)
    print(f"[promo] GPU: {dev.name}", flush=True)
    nbody_kern = dev.cached_kernel("domains/nbody.slang", entry="nbody_step", num_buffers=4, push_bytes=16)
    clear_kern = pahoe.compile_kernel(_RENDER_ALPHA_SLANG, entry="clear_fb", device=dev)
    splat_kern = pahoe.compile_kernel(_RENDER_ALPHA_SLANG, entry="splat_stars", device=dev)
    tonemap_kern = pahoe.compile_kernel(_RENDER_ALPHA_SLANG, entry="tonemap_alpha", device=dev)
    bloom_down_kern = pahoe.compile_kernel(_BLOOM_DOWN_SLANG, entry="bloom_downsample", device=dev)
    bloom_blur_kern = pahoe.compile_kernel(_BLOOM_BLUR_SLANG, entry="bloom_blur", device=dev)
    bloom_comp_kern = pahoe.compile_kernel(_BLOOM_COMP_SLANG, entry="bloom_tonemap_alpha", device=dev)

    n = int(args.stars)
    width = GALAXY_SIZE
    # Scene 01: classic blue/gold spiral pair. Scene 02: a closer, tilted,
    # faster head-on encounter with tighter cores and a different seed.
    pos_a_np, vel_a_np = _init_galaxies(n)
    pos_b_np, vel_b_np = _init_galaxies(
        n,
        seed=7,
        g_val=1.05,
        offset_x=2.0,
        offset_y=-0.35,
        approach_x=0.56,
        approach_y=0.05,
        tilt_a=0.95,
        tilt_b=-0.70,
        spin=1.08,
    )
    pos_scene1 = np.ascontiguousarray(pos_a_np.reshape(-1), dtype=np.float32)
    vel_scene1 = np.ascontiguousarray(vel_a_np.reshape(-1), dtype=np.float32)
    pos_scene2 = np.ascontiguousarray(pos_b_np.reshape(-1), dtype=np.float32)
    vel_scene2 = np.ascontiguousarray(vel_b_np.reshape(-1), dtype=np.float32)
    pos_a = dev.from_numpy(pos_scene1)
    pos_b = dev.buffer((n * 4,), np.float32)
    vel_a = dev.from_numpy(vel_scene1)
    vel_b = dev.buffer((n * 4,), np.float32)
    fb_r = dev.buffer((width * width,), "uint32")
    fb_g = dev.buffer((width * width,), "uint32")
    fb_b = dev.buffer((width * width,), "uint32")
    rgba_buf = dev.buffer((width * width,), "uint32")
    bw = width // 2
    bloom_a = [dev.buffer((bw * bw,), np.float32) for _ in range(3)]
    bloom_b = [dev.buffer((bw * bw,), np.float32) for _ in range(3)]

    grid_n = ((n + 255) // 256, 1, 1)
    grid_px = ((width * width + 255) // 256, 1, 1)
    grid_bw = ((bw * bw + 255) // 256, 1, 1)
    def reset_sim(pos_init: np.ndarray, vel_init: np.ndarray, gravity: float, eps: float) -> None:
        """Load a twin-galaxy initial state (+ optional warmup steps)."""
        nonlocal pos_a, pos_b, vel_a, vel_b
        pos_a.upload(pos_init)
        vel_a.upload(vel_init)
        pc = struct.pack("<Ifff", n, args.dt, eps * eps, gravity)
        for _ in range(max(0, args.warmup)):
            nbody_kern.dispatch([pos_a, vel_a, pos_b, vel_b], grid_n, push=pc)
            pos_a, pos_b = pos_b, pos_a
            vel_a, vel_b = vel_b, vel_a

    intro_p = _scene_params(0.0, args.seconds, args.substeps, args.gravity, args.eps)
    reset_sim(pos_scene1, vel_scene1, intro_p.gravity, intro_p.eps)

    base = _base_canvas()
    panels = _build_panels()
    total_frames = int(round(args.seconds * args.fps))
    poster_idx = min(total_frames - 1, int(round(8.5 * args.fps)))
    poster_img: Image.Image | None = None

    ff = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{CW}x{CH}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None

    t_start = time.perf_counter()
    reset_scene2 = False
    sim_acc = 0.0
    yaw = 0.0
    dt_frame = 1.0 / float(args.fps)
    for frame_idx in range(total_frames):
        t = frame_idx / float(args.fps)
        p = _scene_params(t, args.seconds, args.substeps, args.gravity, args.eps)
        # Hold the twin galaxies at the starting pose during the intro, then
        # launch the collision when scene 01 begins at t=4 s. Scene 02 switches
        # to a new initial pair/physics/camera setup for a fresh, closer pass.
        if t >= 14.0 and not reset_scene2:
            reset_sim(pos_scene2, vel_scene2, p.gravity, p.eps)
            sim_acc = 0.0
            reset_scene2 = True
        if frame_idx > 0:
            yaw += p.yaw_rate * dt_frame
        if t >= 4.0 and p.steps_per_frame > 0.0:
            sim_acc += p.steps_per_frame
            pc = struct.pack("<Ifff", n, args.dt, p.eps * p.eps, p.gravity)
            while sim_acc >= 1.0:
                nbody_kern.dispatch([pos_a, vel_a, pos_b, vel_b], grid_n, push=pc)
                pos_a, pos_b = pos_b, pos_a
                vel_a, vel_b = vel_b, vel_a
                sim_acc -= 1.0

        tilt = p.tilt
        zoom = p.zoom
        rkw = dict(
            pos=pos_a,
            vel=vel_a,
            fb_r=fb_r,
            fb_g=fb_g,
            fb_b=fb_b,
            rgba_out=rgba_buf,
            N=n,
            W=width,
            scale_px=((width * 0.42 * 1.15) / 5.5) * zoom,
            cos_t=math.cos(tilt),
            sin_t=math.sin(tilt),
            cos_y=math.cos(yaw),
            sin_y=math.sin(yaw),
            exposure=p.exposure,
        )
        clear_kern(**rkw, grid=grid_px)
        splat_kern(**rkw, grid=grid_n)
        if args.no_bloom:
            tonemap_kern(**rkw, grid=grid_px)
        else:
            bloom_pc = struct.pack(
                "<2I6f", width, bw, p.exposure, args.bloom_threshold, args.bloom_strength, 0.0, 0.0, 0.0
            )
            bloom_down_kern.dispatch(
                [fb_r, fb_g, fb_b, bloom_a[0], bloom_a[1], bloom_a[2]], grid_bw, push=bloom_pc
            )
            blur_pc = struct.pack("<4I", bw, 0, 0, 0)
            bloom_blur_kern.dispatch(
                [bloom_a[0], bloom_a[1], bloom_a[2], bloom_b[0], bloom_b[1], bloom_b[2]], grid_bw, push=blur_pc
            )
            blur_pc = struct.pack("<4I", bw, 1, 0, 0)
            bloom_blur_kern.dispatch(
                [bloom_b[0], bloom_b[1], bloom_b[2], bloom_a[0], bloom_a[1], bloom_a[2]], grid_bw, push=blur_pc
            )
            comp_pc = struct.pack("<2I2f", width, bw, p.exposure, args.bloom_strength)
            bloom_comp_kern.dispatch(
                [fb_r, fb_g, fb_b, bloom_a[0], bloom_a[1], bloom_a[2], rgba_buf], grid_px, push=comp_pc
            )
        raw = rgba_buf.to_numpy()
        rgba = raw.view(np.uint8).reshape(width, width, 4)
        galaxy = Image.fromarray(rgba, mode="RGBA")

        frame = base.copy()
        frame.paste(galaxy, (GALAXY_X, GALAXY_Y), galaxy)
        panel = _panel_at(t, args.seconds, panels)
        frame = Image.alpha_composite(frame.convert("RGBA"), panel).convert("RGB")

        # Fade in/out from black over 0.5 s.
        fade = 0.5
        if t < fade or t > args.seconds - fade:
            k = min(t / fade, (args.seconds - t) / fade, 1.0)
            k = max(0.0, k)
            frame = Image.blend(Image.new("RGB", (CW, CH), (0, 0, 0)), frame, k)

        if frame_idx == poster_idx:
            poster_img = frame.copy()
        ff.stdin.write(frame.tobytes())
        if frame_idx == 0 or (frame_idx + 1) % max(1, args.fps * 2) == 0 or frame_idx + 1 == total_frames:
            elapsed = time.perf_counter() - t_start
            print(f"[promo] frame {frame_idx + 1}/{total_frames} ({t:4.1f}s)  {elapsed:5.1f}s elapsed", flush=True)

    ff.stdin.close()
    rc = ff.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg encode failed with rc={rc}")
    if poster_img is None:
        poster_img = frame.copy()
    _draw_play_badge(poster_img).save(poster_path, optimize=True)
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[promo] wrote {mp4_path} ({size_mb:.2f} MB), {poster_path.name}", flush=True)

    if not args.no_gif:
        gif_start = min(args.gif_start, max(0.0, args.seconds - 4.5))
        gif_dur = min(4.5, args.seconds - gif_start)
        gif_cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{gif_start:.2f}",
            "-t",
            f"{gif_dur:.2f}",
            "-i",
            str(mp4_path),
            "-filter_complex",
            "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
            "-loop",
            "0",
            str(gif_path),
        ]
        subprocess.run(gif_cmd, check=True)
        print(f"[promo] wrote {gif_path} ({gif_path.stat().st_size / 1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()

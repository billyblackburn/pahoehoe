"""WRI Global Power Plant GPU Map — plain-Python showcase app (no marimo).

Renders the WRI Global Power Plant Database as additive GPU glow splats with
timeline, fuel/capacity/exposure controls, anomaly rings, and region zoom,
streaming live through a stdlib localhost HTML + MJPEG viewer (optional Pillow
for JPEG streaming).  The 12 MB CSV is downloaded once to
``~/.cache/pahoehoe/datasets/global_power_plant_database.csv``.

Run:
    python apps/showcase/power_plants_map.py                     # 1 headless frame + summary
    python apps/showcase/power_plants_map.py --region Europe --color-mode capacity --serve
    python apps/showcase/power_plants_map.py --year 2000 --fuel Solar --fuel Wind --out plants.png
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pahoe

_APPS_DIR = Path(__file__).resolve().parent.parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402

FUEL_NAMES = ["Solar", "Wind", "Hydro", "Gas", "Coal", "Nuclear", "Oil", "Bio / Geo / Waste", "Other"]
FUEL_HEX = ["#facc15", "#2dd4bf", "#60a5fa", "#fb923c", "#f87171", "#e879f9", "#a78bfa", "#4ade80", "#94a3b8"]
_FUEL_MAP = {
    "Solar": 0,
    "Wind": 1,
    "Hydro": 2,
    "Gas": 3,
    "Coal": 4,
    "Nuclear": 5,
    "Oil": 6,
    "Biomass": 7,
    "Waste": 7,
    "Geothermal": 7,
    "Storage": 8,
    "Cogeneration": 8,
    "Petcoke": 8,
    "Other": 8,
    "Wave and Tidal": 8,
}
DATA_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
    "output_database/global_power_plant_database.csv"
)
CACHE_PATH = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"
REGIONS = {
    "World": (0.0, 0.0, 1.0),
    "North America": (-100.0, 40.0, 2.7),
    "Europe": (15.0, 50.0, 4.2),
    "East Asia": (115.0, 32.0, 3.2),
    "South Asia": (78.0, 22.0, 3.6),
    "South America": (-60.0, -15.0, 3.0),
    "Africa": (20.0, 5.0, 2.8),
    "Oceania": (135.0, -25.0, 3.6),
}
COLOR_MODES = {"fuel": 0, "capacity": 1, "year": 2, "cf": 3}

_PLANT_MAP_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float4> pts_a;
[[vk::binding(1, 0)]] StructuredBuffer<float4> pts_b;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> fb_r;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> fb_g;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> fb_b;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> rgba_out;

struct PlantPC {
    uint W;
    uint H;
    uint N;
    uint fuel_mask;
    uint year;
    uint color_mode;
    uint flags;       // bit 0 = include unknown year, bit 1 = draw anomaly rings
    float min_mw;
    float size_var;
    float point_size;
    float glow;
    float exposure;
    float zoom;
    float center_lon;
    float center_lat;
};
[[vk::push_constant]] ConstantBuffer<PlantPC> pc;

float3 mix5(float t, float3 c0, float3 c1, float3 c2, float3 c3, float3 c4) {
    float x = saturate(t) * 4.0f;
    if (x < 1.0f) return lerp(c0, c1, x);
    if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
    if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
    return lerp(c3, c4, x - 3.0f);
}

float3 fuel_color(uint f) {
    if (f == 0u) return float3(0.98f, 0.80f, 0.08f);
    if (f == 1u) return float3(0.18f, 0.83f, 0.75f);
    if (f == 2u) return float3(0.38f, 0.65f, 0.98f);
    if (f == 3u) return float3(0.98f, 0.57f, 0.24f);
    if (f == 4u) return float3(0.97f, 0.44f, 0.44f);
    if (f == 5u) return float3(0.91f, 0.47f, 0.98f);
    if (f == 6u) return float3(0.65f, 0.55f, 0.98f);
    if (f == 7u) return float3(0.29f, 0.87f, 0.50f);
    return float3(0.58f, 0.64f, 0.71f);
}

float3 capacity_color(float t) {
    return mix5(
        t,
        float3(0.05f, 0.05f, 0.25f),
        float3(0.15f, 0.38f, 0.75f),
        float3(0.20f, 0.75f, 0.75f),
        float3(0.95f, 0.75f, 0.20f),
        float3(1.00f, 0.95f, 0.85f)
    );
}

float3 year_color(float t) {
    return mix5(
        t,
        float3(0.267f, 0.005f, 0.329f),
        float3(0.229f, 0.322f, 0.545f),
        float3(0.128f, 0.567f, 0.551f),
        float3(0.369f, 0.788f, 0.382f),
        float3(0.993f, 0.906f, 0.144f)
    );
}

float3 cf_color(float t) {
    return mix5(
        t,
        float3(0.001f, 0.000f, 0.014f),
        float3(0.345f, 0.062f, 0.430f),
        float3(0.735f, 0.216f, 0.330f),
        float3(0.978f, 0.557f, 0.035f),
        float3(0.988f, 1.000f, 0.644f)
    );
}

float3 aces_tonemap(float3 x) {
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clear_fb(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.W * pc.H) return;
    fb_r[i] = 0u;
    fb_g[i] = 0u;
    fb_b[i] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splat_plants(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.N) return;
    float4 a = pts_a[i];
    float4 b = pts_b[i];
    float cap = a.z;
    if (cap < pc.min_mw) return;

    uint fuel = uint(b.y + 0.5f);
    if (((pc.fuel_mask >> fuel) & 1u) == 0u) return;

    float year_known = b.z;
    float yr = a.w;
    if (year_known < 0.5f) {
        if ((pc.flags & 1u) == 0u) return;
    } else if (yr > float(pc.year)) {
        return;
    }

    float2 center = float2((pc.center_lon + 180.0f) / 360.0f, (90.0f - pc.center_lat) / 180.0f);
    float2 uv = (float2((a.x + 180.0f) / 360.0f, (90.0f - a.y) / 180.0f) - center) * pc.zoom + float2(0.5f, 0.5f);

    float3 col;
    if (pc.color_mode == 0u) {
        col = fuel_color(fuel);
    } else if (pc.color_mode == 1u) {
        col = capacity_color(saturate(log(max(cap, 1.0f)) / 10.0f));
    } else if (pc.color_mode == 2u) {
        if (year_known < 0.5f) {
            col = float3(0.38f, 0.42f, 0.50f);
        } else {
            col = year_color(saturate((yr - 1896.0f) / 124.0f));
        }
    } else {
        col = cf_color(saturate(b.x));
    }

    float cfac = saturate(log(max(cap, 1.0f)) / 10.0f);
    float r = max(pc.point_size * lerp(1.0f, 0.45f + 1.5f * cfac, pc.size_var) * 1.10f, 0.45f);
    float fx = uv.x * float(pc.W);
    float fy = uv.y * float(pc.H);
    int rad = int(ceil(r * (1.60f + 0.60f * pc.glow)));
    rad = min(rad, 12);
    int cx = int(floor(fx));
    int cy = int(floor(fy));
    if (cx + rad < 0 || cx - rad >= int(pc.W) || cy + rad < 0 || cy - rad >= int(pc.H)) return;

    float inv_core2 = 1.0f / max(r * r, 0.25f);
    float inv_halo2 = 1.0f / max(5.0f * r * r, 1.0f);
    float amp = 70.0f;
    uint W = pc.W;
    for (int dy = -rad; dy <= rad; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= int(pc.H)) continue;
        float fdy = float(y) - fy;
        for (int dx = -rad; dx <= rad; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(W)) continue;
            float fdx = float(x) - fx;
            float d2 = fdx * fdx + fdy * fdy;
            float core = 1.0f / (1.0f + 0.72f * d2 * inv_core2);
            float halo = 1.0f / (1.0f + 0.72f * d2 * inv_halo2);
            float g = core * core + 0.35f * pc.glow * halo * halo;
            if (g < 0.012f) continue;
            uint idx = uint(y) * W + uint(x);
            InterlockedAdd(fb_r[idx], uint(col.x * g * amp));
            InterlockedAdd(fb_g[idx], uint(col.y * g * amp));
            InterlockedAdd(fb_b[idx], uint(col.z * g * amp));
        }
    }

    if ((pc.flags & 2u) != 0u && b.w > 0.5f) {
        float rr = max(5.0f, r * 2.6f);
        int rrad = int(ceil(rr + 2.5f));
        float rw2 = max(0.85f, rr * 0.30f);
        rw2 = rw2 * rw2;
        for (int dy = -rrad; dy <= rrad; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= int(pc.H)) continue;
            float fdy = float(y) - fy;
            for (int dx = -rrad; dx <= rrad; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= int(W)) continue;
                float fdx = float(x) - fx;
                float d = sqrt(fdx * fdx + fdy * fdy);
                float dr = d - rr;
                float g = exp(-(dr * dr) / rw2);
                if (g < 0.02f) continue;
                uint idx = uint(y) * W + uint(x);
                InterlockedAdd(fb_r[idx], uint(1.00f * g * 230.0f));
                InterlockedAdd(fb_g[idx], uint(0.35f * g * 230.0f));
                InterlockedAdd(fb_b[idx], uint(0.78f * g * 230.0f));
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void tonemap(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.W * pc.H;
    if (i >= total) return;
    uint W = pc.W;
    uint x = i % W;
    uint y = i / W;
    float2 uv = (float2(float(x) + 0.5f, float(y) + 0.5f)) / float2(float(pc.W), float(pc.H));
    float2 center = float2((pc.center_lon + 180.0f) / 360.0f, (90.0f - pc.center_lat) / 180.0f);
    float2 mp = (uv - 0.5f) / max(pc.zoom, 1e-3f) + center;
    float lon = mp.x * 360.0f - 180.0f;
    float lat = 90.0f - mp.y * 180.0f;
    float dlon = abs(frac((lon + 180.0f) / 30.0f + 0.5f) - 0.5f) * 30.0f;
    float dlat = abs(frac((lat + 90.0f) / 30.0f + 0.5f) - 0.5f) * 30.0f;
    float grid = max(
        smoothstep(1.0f, 0.0f, dlon * float(W) * pc.zoom / 360.0f),
        smoothstep(1.0f, 0.0f, dlat * float(pc.H) * pc.zoom / 180.0f)
    );
    float3 bg = float3(0.010f, 0.016f, 0.038f) + float3(0.016f, 0.026f, 0.052f) * grid;
    float3 hdr = float3(float(fb_r[i]), float(fb_g[i]), float(fb_b[i])) * (pc.exposure / 255.0f);
    float3 mapped = aces_tonemap(bg + hdr);
    float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
    uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"""


def _legend_html(color_mode: int) -> str:
    if color_mode == 0:
        items = "".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:11px;color:#cbd5e1;">'
            f'<span style="width:9px;height:9px;border-radius:50%;background:{FUEL_HEX[i]};'
            f'box-shadow:0 0 6px {FUEL_HEX[i]};"></span>{FUEL_NAMES[i]}</span>'
            for i in range(len(FUEL_NAMES))
        )
        return (
            f'<div style="display:flex;flex-wrap:wrap;align-items:center;font-size:12px;padding:4px 2px;">{items}'
            '<span style="display:inline-flex;align-items:center;gap:5px;color:#cbd5e1;">'
            '<span style="width:9px;height:9px;border-radius:50%;border:2px solid #ff5cc4;box-sizing:border-box;"></span>'
            "CF &gt; 100% anomaly</span></div>"
        )
    specs = {
        1: ("1 MW", "22.5 GW", "linear-gradient(90deg,#0d0d40,#2661bf,#33bfbf,#f2bf33,#fff2d9)"),
        2: ("1896", "2020", "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)"),
        3: ("CF 0%", "CF > 100%", "linear-gradient(90deg,#050510,#581068,#bb3754,#fa8e09,#fcf2a4)"),
    }
    lo, hi, grad = specs[color_mode]
    return (
        '<div style="display:flex;align-items:center;gap:10px;font-size:12px;color:#cbd5e1;padding:4px 2px;">'
        f'<span style="white-space:nowrap;">{lo}</span>'
        f'<span style="display:block;flex:0 0 280px;width:280px;height:8px;border-radius:4px;background:{grad};"></span>'
        f'<span style="white-space:nowrap;">{hi}</span></div>'
    )


def _resolve_dataset(data_arg: Path | None) -> tuple[Path | None, str | None]:
    if data_arg is not None:
        if not data_arg.is_file():
            return None, f"data file not found: {data_arg}"
        return data_arg, None
    if not CACHE_PATH.is_file():
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
        except Exception as exc:  # network unavailable in sandbox
            return None, f"could not download WRI CSV ({type(exc).__name__}: {exc})"
    return CACHE_PATH, None


def build_engine(dev: pahoe.Device, csv_path: Path, args: argparse.Namespace):
    import polars as pl  # optional dependency (lazy import so --data-missing/SKIP paths work without it)

    map_w = int(args.width)
    map_h = map_w // 2
    npix = map_w * map_h

    raw_df = pl.read_csv(csv_path, infer_schema_length=10_000)
    n_plants = len(raw_df)
    fuel_np = np.array([_FUEL_MAP.get(str(v), 8) for v in raw_df["primary_fuel"].to_list()], dtype=np.uint8)
    lon = raw_df["longitude"].to_numpy().astype(np.float32)
    lat = raw_df["latitude"].to_numpy().astype(np.float32)
    cap = np.maximum(raw_df["capacity_mw"].fill_null(0.0).to_numpy().astype(np.float32), 0.0)
    year_raw = raw_df["commissioning_year"].fill_null(0.0).to_numpy().astype(np.float32)
    year_known = (year_raw > 0.0).astype(np.float32)
    year_np = np.where(year_raw > 0.0, np.clip(year_raw, 1896.0, 2020.0), 0.0).astype(np.float32)
    gen = raw_df["estimated_generation_gwh_2017"].fill_null(0.0).to_numpy().astype(np.float32)
    cf = np.where(cap > 0.0, gen / (np.maximum(cap, 1e-6) * 8.76), 0.0).astype(np.float32)
    anomaly = (cf > 1.0).astype(np.float32)

    pts_a = np.ascontiguousarray(np.column_stack([lon, lat, cap, year_np]).astype(np.float32))
    pts_b = np.ascontiguousarray(
        np.column_stack([cf, fuel_np.astype(np.float32), year_known, anomaly]).astype(np.float32)
    )

    pts_a_buf = dev.from_numpy(pts_a)
    pts_b_buf = dev.from_numpy(pts_b)
    fb_r = dev.buffer((npix,), np.uint32)
    fb_g = dev.buffer((npix,), np.uint32)
    fb_b = dev.buffer((npix,), np.uint32)
    rgba_buf = dev.buffer((npix,), np.uint32)
    clear_kern = pahoe.compile_kernel(_PLANT_MAP_SLANG, entry="clear_fb", device=dev)
    splat_kern = pahoe.compile_kernel(_PLANT_MAP_SLANG, entry="splat_plants", device=dev)
    tonemap_kern = pahoe.compile_kernel(_PLANT_MAP_SLANG, entry="tonemap", device=dev)

    fuel_mask = (1 << len(FUEL_NAMES)) - 1
    if args.fuel:
        fuel_mask = 0
        for name in args.fuel:
            fuel_mask |= 1 << FUEL_NAMES.index(name)
    lon0, lat0, zoom_val = REGIONS[args.region]
    year_start = float(max(1896, min(2020, int(args.year))))

    engine = {
        "lock": threading.Lock(),
        "playing": bool(args.play),
        "year": year_start,
        "last_year_slider": int(year_start),
        "timeline_speed": float(args.timeline_speed),
        "min_mw": float(args.min_mw),
        "fuel_mask": int(fuel_mask),
        "include_unknown": not bool(args.exclude_unknown),
        "color_mode": COLOR_MODES[args.color_mode],
        "size_var": float(args.size_var),
        "point_size": float(args.point_size),
        "glow": float(args.glow),
        "exposure": float(args.exposure),
        "zoom": float(zoom_val),
        "center_lon": float(lon0),
        "center_lat": float(lat0),
        "show_anomalies": not bool(args.no_anomalies),
        "target_fps": 60,
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "visible_count": n_plants,
        "visible_gw": float(cap.sum() / 1000.0),
        "stats_key": None,
    }

    def _pack_push(year_i: int) -> bytes:
        flags = (1 if engine["include_unknown"] else 0) | (2 if engine["show_anomalies"] else 0)
        return struct.pack(
            "<IIIIIIIffffffff",
            map_w,
            map_h,
            n_plants,
            int(engine["fuel_mask"]),
            int(year_i),
            int(engine["color_mode"]),
            flags,
            float(engine["min_mw"]),
            float(engine["size_var"]),
            float(engine["point_size"]),
            float(engine["glow"]),
            float(engine["exposure"]),
            float(engine["zoom"]),
            float(engine["center_lon"]),
            float(engine["center_lat"]),
        )

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with engine["lock"]:
            t0 = time.perf_counter()
            if engine["playing"]:
                if engine["year"] >= 2020.0:
                    engine["year"] = 1896.0
                engine["year"] = min(2020.0, engine["year"] + float(engine["timeline_speed"]) * float(dt_step))
            year_i = int(max(1896, min(2020, math.floor(float(engine["year"])))))
            push = _pack_push(year_i)
            grid_px = ((npix + 255) // 256, 1, 1)
            grid_pts = ((n_plants + 255) // 256, 1, 1)
            clear_kern.dispatch([pts_a_buf, pts_b_buf, fb_r, fb_g, fb_b, rgba_buf], grid_px, push=push)
            splat_kern.dispatch([pts_a_buf, pts_b_buf, fb_r, fb_g, fb_b, rgba_buf], grid_pts, push=push)
            tonemap_kern.dispatch([pts_a_buf, pts_b_buf, fb_r, fb_g, fb_b, rgba_buf], grid_px, push=push)
            rgba = rgba_buf.to_numpy().view(np.uint8).reshape(map_h, map_w, 4).copy()

            fuel_mask_val = int(engine["fuel_mask"])
            min_mw_val = float(engine["min_mw"])
            include_unknown_val = bool(engine["include_unknown"])
            stats_key = (year_i, fuel_mask_val, min_mw_val, include_unknown_val)
            if stats_key != engine["stats_key"]:
                fuel_ok = ((np.uint32(fuel_mask_val) >> fuel_np) & np.uint32(1)) != 0
                year_ok = np.where(year_known > 0.5, year_np <= float(year_i), include_unknown_val)
                selected = (cap >= min_mw_val) & fuel_ok & year_ok
                engine["visible_count"] = int(selected.sum())
                engine["visible_gw"] = float(cap[selected].sum()) / 1000.0
                engine["stats_key"] = stats_key
            visible_count = engine["visible_count"]
            visible_gw = engine["visible_gw"]
            engine["gpu_ms"] = (time.perf_counter() - t0) * 1000.0
            fps_val = engine["fps_ema"]
            playing = bool(engine["playing"])
            gpu_ms = engine["gpu_ms"]

        status = f"{fps_val:.1f} FPS" if playing else f"{fps_val:.1f} FPS (paused)"
        hud = f"{status}  |  {year_i}  |  {visible_count:,} plants  |  {visible_gw:,.0f} GW  |  GPU {gpu_ms:.2f} ms"
        return rgba, hud

    engine["_refs"] = (pts_a_buf, pts_b_buf, fb_r, fb_g, fb_b, rgba_buf, clear_kern, splat_kern, tonemap_kern)
    return engine, render_rgba, map_w, map_h, n_plants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — WRI Global Power Plant GPU Map (plain-Python showcase app)")
    add_common_args(parser)
    parser.add_argument("--data", type=Path, default=None, help="Path to global_power_plant_database.csv (default: cache/download).")
    parser.add_argument("--year", type=int, default=2020, help="Timeline year <= (1896..2020, default: 2020).")
    parser.add_argument("--play", action="store_true", help="Animate the timeline from --year.")
    parser.add_argument("--timeline-speed", type=float, default=12.0, help="Timeline speed in years/second (default: 12).")
    parser.add_argument("--min-mw", type=float, default=0.0, help="Minimum plant capacity in MW (default: 0).")
    parser.add_argument("--fuel", action="append", choices=FUEL_NAMES, default=[], help="Fuel filter (repeatable; default: all).")
    parser.add_argument("--exclude-unknown", action="store_true", help="Hide plants with unknown commissioning year.")
    parser.add_argument("--color-mode", choices=list(COLOR_MODES.keys()), default="fuel", help="Color mode (default: fuel).")
    parser.add_argument("--size-var", type=float, default=0.35, help="Size by MW 0..1 (default: 0.35).")
    parser.add_argument("--point-size", type=float, default=1.0, help="Point scale (default: 1.0).")
    parser.add_argument("--glow", type=float, default=0.65, help="Glow halo strength (default: 0.65).")
    parser.add_argument("--exposure", type=float, default=1.0, help="Tonemap exposure (default: 1.0).")
    parser.add_argument("--region", choices=list(REGIONS.keys()), default="World", help="Region zoom preset.")
    parser.add_argument("--no-anomalies", action="store_true", help="Disable CF > 100% anomaly rings.")
    parser.add_argument("--width", type=int, default=560, help="Map width; height is width/2 (default: 560).")
    args = parser.parse_args(argv)
    if args.width < 64 or args.width % 2 != 0:
        parser.error("--width must be >= 64 and even")
    if not 1896 <= args.year <= 2020:
        parser.error("--year must be between 1896 and 2020")

    csv_path, err = _resolve_dataset(args.data)
    if csv_path is None:
        print(f"SKIP: WRI power plant dataset unavailable ({err})")
        return 0
    try:
        import polars  # noqa: F401
    except ImportError:
        print("SKIP: power_plants_map.py requires optional polars (pip install polars / pahoehoe[arrow])")
        return 0

    with pahoe.Device(0) as dev:
        info = dev.info()
        engine, render_rgba, map_w, map_h, n_plants = build_engine(dev, csv_path, args)
        legend = _legend_html(engine["color_mode"])
        description = (
            f"<p>All <b>{n_plants:,} WRI power plants</b> rendered live as additive GPU glow splats on "
            f"<code>{info.name}</code> — zero CUDA, zero plotting library.</p>"
            f"<p>Year <code>{int(engine['year'])}</code> · color <code>{args.color_mode}</code> · "
            f"region <code>{args.region}</code> · min <code>{engine['min_mw']:.0f} MW</code> · "
            f"play <code>{engine['playing']}</code></p>{legend}"
        )
        controls = (
            "<p>Controls (restart with CLI flags): <code>--year</code>, <code>--play</code>, "
            "<code>--timeline-speed</code>, <code>--min-mw</code>, <code>--fuel</code>, "
            "<code>--exclude-unknown</code>, <code>--color-mode</code>, <code>--size-var</code>, "
            "<code>--point-size</code>, <code>--glow</code>, <code>--exposure</code>, "
            "<code>--region</code>, <code>--no-anomalies</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            engine,
            args,
            title="pahoehoe — 60 FPS Live WRI Global Power Plant GPU Map",
            width=map_w,
            height=map_h,
            description_html=description,
            controls_html=controls,
            jpeg_quality=86,
        )
        if args.serve:
            return 0
        print(
            f"[power_plants_map] plants={engine['visible_count']:,} gw={engine['visible_gw']:,.0f} "
            f"gpu={engine['gpu_ms']:.2f} ms"
            + (f" out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

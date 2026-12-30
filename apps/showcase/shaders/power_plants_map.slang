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

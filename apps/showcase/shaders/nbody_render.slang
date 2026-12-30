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

[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst;

struct ColorPC {
    uint width;
    uint height;
    uint gw;
    uint gh;
};
[[vk::push_constant]] ConstantBuffer<ColorPC> pc;

float3 pal(float t) {
    float3 c0 = float3(0.006f, 0.010f, 0.030f);
    float3 c1 = float3(0.030f, 0.060f, 0.180f);
    float3 c2 = float3(0.020f, 0.550f, 0.850f);
    float3 c3 = float3(0.150f, 0.950f, 0.800f);
    float3 c4 = float3(1.000f, 0.880f, 0.520f);
    float3 c5 = float3(1.000f, 0.450f, 0.250f);
    float x = saturate(t) * 5.0f;
    if (x < 1.0f) return lerp(c0, c1, x);
    if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
    if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
    if (x < 4.0f) return lerp(c3, c4, x - 3.0f);
    return lerp(c4, c5, x - 4.0f);
}

float sample_field(float2 uv) {
    float2 sp = uv * float2(pc.gw, pc.gh) - 0.5f;
    int2 i = int2(floor(sp));
    float2 f = frac(sp);
    int2 hi_max = int2(int(pc.gw) - 1, int(pc.gh) - 1);
    int2 lo = clamp(i, int2(0, 0), hi_max);
    int2 hi = clamp(i + 1, int2(0, 0), hi_max);
    uint gw = pc.gw;
    float v00 = field[uint(lo.y) * gw + uint(lo.x)];
    float v10 = field[uint(lo.y) * gw + uint(hi.x)];
    float v01 = field[uint(hi.y) * gw + uint(lo.x)];
    float v11 = field[uint(hi.y) * gw + uint(hi.x)];
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void colorize(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float2 uv = (float2(tid.x, tid.y) + 0.5f) / float2(pc.width, pc.height);
    float v = sample_field(uv);
    float t = saturate(pow(saturate(abs(v) * 0.9f), 0.72f));
    float3 col = pal(t);
    col += float3(0.05f, 0.12f, 0.20f) * saturate(abs(v) * 0.5f);
    float2 q = uv - 0.5f;
    col *= lerp(0.65f, 1.0f, saturate(1.0f - dot(q, q) * 1.2f));
    // Dim the top strip so the OBS title/subtitle stays readable.
    col *= lerp(0.35f, 1.0f, smoothstep(0.15f, 0.235f, uv.y));
    dst[uint2(tid.x, tid.y)] = float4(saturate(col), 1.0f);
}

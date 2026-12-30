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

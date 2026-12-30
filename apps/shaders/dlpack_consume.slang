[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba_out;
struct ConsumePC {
    uint W;
    uint H;
    float exposure;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<ConsumePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void consume(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    uint i = tid.y * pc.W + tid.x;
    float v = clamp(field[i] * pc.exposure, 0.0f, 1.0f);
    float3 c0 = float3(0.02f, 0.03f, 0.12f);
    float3 c1 = float3(0.10f, 0.45f, 0.85f);
    float3 c2 = float3(0.95f, 0.45f, 0.20f);
    float3 c3 = float3(1.00f, 0.95f, 0.75f);
    float3 c = (v < 0.333f) ? lerp(c0, c1, v * 3.0f)
             : (v < 0.667f) ? lerp(c1, c2, (v - 0.333f) * 3.0f)
             : lerp(c2, c3, (v - 0.667f) * 3.0f);
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H)) * 2.0f - 1.0f;
    float vig = saturate(1.0f - 0.22f * dot(uv, uv));
    c *= vig;
    uint r8 = uint(saturate(c.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(c.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(c.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}

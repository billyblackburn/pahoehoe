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

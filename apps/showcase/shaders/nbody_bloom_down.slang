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

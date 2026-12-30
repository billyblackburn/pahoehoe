[[vk::binding(0, 0)]] RWStructuredBuffer<float> field;
struct ProducePC {
    uint W;
    uint H;
    float t;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<ProducePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void produce(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H)) * 2.0f - 1.0f;
    float r = length(uv);
    float a = atan2(uv.y, uv.x);
    float v = 0.5f + 0.5f * sin(r * 14.0f - pc.t * 2.4f + sin(a * 3.0f + pc.t) * 1.7f) * exp(-r * 0.8f);
    field[tid.y * pc.W + tid.x] = saturate(v);
}

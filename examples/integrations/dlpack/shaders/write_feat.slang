[[vk::binding(0, 0)]] StructuredBuffer<float> blur;
[[vk::binding(1, 0)]] StructuredBuffer<float> edges;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> feat;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void write_feat(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    feat[i] = blur[i];
    feat[pc.n + i] = edges[i];
}

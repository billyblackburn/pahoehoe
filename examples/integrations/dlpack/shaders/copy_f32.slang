[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dst;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void copy_f32(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) dst[tid.x] = src[tid.x];
}

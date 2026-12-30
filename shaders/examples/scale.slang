[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void scale_kernel(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.n) return;
    out_buf[tid.x] = x[tid.x] * pc.scale;
}

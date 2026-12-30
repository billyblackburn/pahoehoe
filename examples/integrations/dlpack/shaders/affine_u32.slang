[[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
struct P { uint n; uint mult; uint add; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void affine(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
}

// array/typed_cast.slang — 32-bit typed casts between float32 / int32 / bool slots.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as 0/1 in a 32-bit slot).

[[vk::binding(0, 0)]] StructuredBuffer<uint> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Y;

struct CastPC {
    uint n;
    uint src_dt;
    uint dst_dt;
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<CastPC> pc;

uint cast_bits(uint u, uint src_dt, uint dst_dt) {
    if (src_dt == dst_dt) return u;
    if (src_dt == 0u) {
        float v = asfloat(u);
        if (dst_dt == 1u) return asuint(int(v));
        return ((u & 0x7FFFFFFFu) != 0u) ? 1u : 0u;
    }
    if (src_dt == 1u) {
        int v = asint(u);
        if (dst_dt == 0u) return asuint(float(v));
        return (v != 0) ? 1u : 0u;
    }
    int b = (asint(u) != 0) ? 1 : 0;
    if (dst_dt == 0u) return asuint(float(b));
    return asuint(b);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_cast(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    Y[i] = cast_bits(X[i], pc.src_dt, pc.dst_dt);
}

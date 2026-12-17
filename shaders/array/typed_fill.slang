// array/typed_fill.slang — Typed constant fill and arange creation kernels.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as 0/1 in a 32-bit slot).

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> Out;

struct FillPC {
    uint n;
    uint arg0;  // fill: value bits | arange: start bits
    uint arg1;  // fill: unused     | arange: step bits
    uint dt;
};

[[vk::push_constant]]
ConstantBuffer<FillPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_fill(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    Out[i] = pc.arg0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_arange(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (pc.dt == 0u) {
        Out[i] = asuint(asfloat(pc.arg0) + float(i) * asfloat(pc.arg1));
    } else {
        Out[i] = asuint(asint(pc.arg0) + int(i) * asint(pc.arg1));
    }
}

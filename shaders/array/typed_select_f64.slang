// array/typed_select_f64.slang — Capability-gated float64 strided 4D slice copy.
// Used by flip()/descending sort for float64 arrays.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> In0;
[[vk::binding(1, 0)]] StructuredBuffer<double> In1;
[[vk::binding(2, 0)]] StructuredBuffer<double> In2;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> Out;

struct SelectPC64 {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    uint4 out_shape;
    uint4 s0;
    uint4 s1;
    int4 s2;
};

[[vk::push_constant]]
ConstantBuffer<SelectPC64> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_slice_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    int ia = (int(pc.s1.x) + int(c0) * pc.s2.x) * int(pc.s0.x)
           + (int(pc.s1.y) + int(c1) * pc.s2.y) * int(pc.s0.y)
           + (int(pc.s1.z) + int(c2) * pc.s2.z) * int(pc.s0.z)
           + (int(pc.s1.w) + int(c3) * pc.s2.w) * int(pc.s0.w);
    Out[i] = In0[uint(ia)];
}

// array/where_f64.slang — Capability-gated float64 4D-broadcast where(cond, x, y).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> C;
[[vk::binding(1, 0)]] StructuredBuffer<double> X;
[[vk::binding(2, 0)]] StructuredBuffer<double> Y;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> Out;

struct WherePC64 {
    uint n;
    uint cond_dt;
    uint pad0;
    uint pad1;
    uint4 out_shape;
    uint4 c_strides;
    uint4 x_strides;
    int4 y_strides;
};

[[vk::push_constant]]
ConstantBuffer<WherePC64> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void where_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    uint ic = c0 * pc.c_strides.x + c1 * pc.c_strides.y + c2 * pc.c_strides.z + c3 * pc.c_strides.w;
    uint ix = c0 * pc.x_strides.x + c1 * pc.x_strides.y + c2 * pc.x_strides.z + c3 * pc.x_strides.w;
    uint iy = c0 * uint(pc.y_strides.x) + c1 * uint(pc.y_strides.y)
            + c2 * uint(pc.y_strides.z) + c3 * uint(pc.y_strides.w);
    bool truth = (C[ic] != 0u);
    Out[i] = truth ? X[ix] : Y[iy];
}

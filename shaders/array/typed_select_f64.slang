// array/typed_select_f64.slang — Capability-gated float64 strided 4D slice/transpose,
// broadcast, and axis concat copy. Used by slicing, flip(), descending sort, permute_dims(),
// broadcast_to(), and concat() for float64 arrays.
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

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    uint ia = c0 * pc.s0.x + c1 * pc.s0.y + c2 * pc.s0.z + c3 * pc.s0.w;
    Out[i] = In0[ia];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void c128_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    uint ia = c0 * pc.s0.x + c1 * pc.s0.y + c2 * pc.s0.z + c3 * pc.s0.w;
    Out[2u * i] = In0[2u * ia];
    Out[2u * i + 1u] = In0[2u * ia + 1u];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_concat_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1 * pc.p3;
    if (i >= total) return;

    uint inner = pc.p3;
    uint src_axis = pc.p1;
    uint dst_axis = pc.p2;
    uint dst_off = pc.out_shape.x;

    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint ax_idx = tmp % src_axis;
    uint out_idx = tmp / src_axis;

    uint dst_i = ((out_idx * dst_axis) + (dst_off + ax_idx)) * inner + in_idx;
    Out[dst_i] = In0[i];
}

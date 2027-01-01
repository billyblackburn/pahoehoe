// array/typed_select.slang — 4D broadcast where(cond, a, b), strided ND slicing,
// axis concat copy, and ND transpose for raw 32-bit typed slots (float32/int32/bool).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> In0;
[[vk::binding(1, 0)]] StructuredBuffer<uint> In1;
[[vk::binding(2, 0)]] StructuredBuffer<uint> In2;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> Out;

struct SelectPC {
    uint p0;           // where/slice/transpose: n | concat: outer
    uint p1;           // where: cond_dt | concat: src_axis
    uint p2;           // concat: dst_axis
    uint p3;           // concat: inner
    uint4 out_shape;   // where/slice/transpose: 4D shape | concat: (dst_offset, 0, 0, 0)
    uint4 s0;          // where: cond_strides | slice/transpose: in_strides
    uint4 s1;          // where: a_strides    | slice: starts
    int4  s2;          // where: b_strides    | slice: steps (signed for negative flip/step)
};

[[vk::push_constant]]
ConstantBuffer<SelectPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_where_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    uint ic = c0 * pc.s0.x + c1 * pc.s0.y + c2 * pc.s0.z + c3 * pc.s0.w;
    uint ia = c0 * pc.s1.x + c1 * pc.s1.y + c2 * pc.s1.z + c3 * pc.s1.w;
    uint ib = c0 * uint(pc.s2.x) + c1 * uint(pc.s2.y) + c2 * uint(pc.s2.z) + c3 * uint(pc.s2.w);
    uint cv = In0[ic];
    bool truth = (pc.p1 == 0u) ? ((cv & 0x7FFFFFFFu) != 0u) : (asint(cv) != 0);
    Out[i] = truth ? In1[ia] : In2[ib];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_slice_4d(uint3 tid : SV_DispatchThreadID) {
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
void typed_transpose_nd(uint3 tid : SV_DispatchThreadID) {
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
void typed_concat_copy(uint3 tid : SV_DispatchThreadID) {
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

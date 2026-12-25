// array/complex128_shape.slang — Capability-gated complex128 shape/mask kernels.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double2> In;
[[vk::binding(1, 0)]] RWStructuredBuffer<double2> Out;

struct ShapePC128 {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    int k0;
    int k1;
    int k2;
    int k3;
    uint4 v0;
    uint4 v1;
    int4 v2;
};

[[vk::push_constant]]
ConstantBuffer<ShapePC128> pc;

[shader("compute")] [numthreads(256, 1, 1)]
void c128_tri(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint mn = pc.p1 * pc.p2;
    uint rem = i % mn;
    uint r = rem / pc.p2;
    uint c = rem % pc.p2;
    bool keep = (pc.p3 == 0u) ? (int(c) <= int(r) + pc.k0) : (int(c) >= int(r) + pc.k0);
    Out[i] = keep ? In[i] : double2(0.0lf, 0.0lf);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_tile_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = c0 % pc.v1.x;
    uint s1 = c1 % pc.v1.y;
    uint s2 = c2 % pc.v1.z;
    uint s3 = c3 % pc.v1.w;
    uint ia = s0 * uint(pc.v2.x) + s1 * uint(pc.v2.y) + s2 * uint(pc.v2.z) + s3 * uint(pc.v2.w);
    Out[i] = In[ia];
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_repeat_axis(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1 * pc.p2 * pc.p3;
    if (i >= total) return;
    uint src_axis = pc.p1;
    uint reps = pc.p2;
    uint inner = pc.p3;
    uint dst_axis = src_axis * reps;
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint dst_ax = tmp % dst_axis;
    uint out_idx = tmp / dst_axis;
    uint src_ax = dst_ax / reps;
    Out[i] = In[(out_idx * src_axis + src_ax) * inner + in_idx];
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_roll_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = (c0 + uint(pc.v2.x)) % pc.v0.x;
    uint s1 = (c1 + uint(pc.v2.y)) % pc.v0.y;
    uint s2 = (c2 + uint(pc.v2.z)) % pc.v0.z;
    uint s3 = (c3 + uint(pc.v2.w)) % pc.v0.w;
    uint ia = s0 * pc.v1.x + s1 * pc.v1.y + s2 * pc.v1.z + s3 * pc.v1.w;
    Out[i] = In[ia];
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_concat_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1 * pc.p3;
    if (i >= total) return;
    uint inner = pc.p3;
    uint src_axis = pc.p1;
    uint dst_axis = pc.p2;
    uint dst_off = uint(pc.k0);
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint ax_idx = tmp % src_axis;
    uint out_idx = tmp / src_axis;
    uint dst_i = ((out_idx * dst_axis) + (dst_off + ax_idx)) * inner + in_idx;
    Out[dst_i] = In[i];
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_slice_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    int ia = (pc.k0 + int(c0) * pc.v2.x) * int(pc.v1.x)
           + (pc.k1 + int(c1) * pc.v2.y) * int(pc.v1.y)
           + (pc.k2 + int(c2) * pc.v2.z) * int(pc.v1.z)
           + (pc.k3 + int(c3) * pc.v2.w) * int(pc.v1.w);
    Out[i] = In[uint(ia)];
}

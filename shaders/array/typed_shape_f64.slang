// array/typed_shape_f64.slang — Capability-gated float64 shape/creation kernels.
// Covers eye, triangular masking, roll, tile, repeat, and diagonal extract/construct.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> In;
[[vk::binding(1, 0)]] RWStructuredBuffer<double> Out;

struct ShapePC64 {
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
    uint4 v2;
};

[[vk::push_constant]]
ConstantBuffer<ShapePC64> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_eye(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1;
    if (i >= total) return;
    uint row = i / pc.p1;
    uint col = i % pc.p1;
    Out[i] = (int(row) + pc.k0 == int(col)) ? 1.0lf : 0.0lf;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_tri(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint mn = pc.p1 * pc.p2;
    uint rem = i % mn;
    uint r = rem / pc.p2;
    uint c = rem % pc.p2;
    bool keep = (pc.p3 == 0u) ? (int(c) <= int(r) + pc.k0) : (int(c) >= int(r) + pc.k0);
    Out[i] = keep ? In[i] : 0.0lf;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_roll_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;

    uint s0 = (c0 + pc.v2.x) % pc.v0.x;
    uint s1 = (c1 + pc.v2.y) % pc.v0.y;
    uint s2 = (c2 + pc.v2.z) % pc.v0.z;
    uint s3 = (c3 + pc.v2.w) % pc.v0.w;
    uint ia = s0 * pc.v1.x + s1 * pc.v1.y + s2 * pc.v1.z + s3 * pc.v1.w;
    Out[i] = In[ia];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_tile_4d(uint3 tid : SV_DispatchThreadID) {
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
    uint ia = s0 * pc.v2.x + s1 * pc.v2.y + s2 * pc.v2.z + s3 * pc.v2.w;
    Out[i] = In[ia];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_repeat_axis(uint3 tid : SV_DispatchThreadID) {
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

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_diag_extract(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p3;
    if (i >= total) return;
    uint b = i / pc.p3;
    uint d = i % pc.p3;
    uint M = pc.p1;
    uint N = pc.p2;
    Out[i] = In[b * M * N + (uint(pc.k0) + d) * N + (uint(pc.k1) + d)];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_diag_construct(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint M = pc.p0;
    uint total = M * M;
    if (i >= total) return;
    uint r = i / M;
    uint c = i % M;
    int diff = int(c) - int(r);
    if (diff == pc.k0) {
        uint d = uint((pc.k0 >= 0) ? r : c);
        Out[i] = (d < pc.p1) ? In[d] : 0.0lf;
    } else {
        Out[i] = 0.0lf;
    }
}

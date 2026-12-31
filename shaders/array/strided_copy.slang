// array/strided_copy.slang — Generalized strided copy/gather/scatter up to 4D.
// Byte-width-agnostic (zero shaderFloat64 / shaderInt64 / 8-16-bit storage required).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 64-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer Src;
[[vk::binding(1, 0)]] RWByteAddressBuffer Dst;

struct StridedPC {
    uint n;
    int  src_offset;
    int  dst_offset;
    uint src_scalar;
    uint4 shape;
    int4  src_strides;
    int4  dst_strides;
};

[[vk::push_constant]]
ConstantBuffer<StridedPC> pc;

int2 calc_indices(uint i) {
    uint rem = i;
    int c3 = int(rem % pc.shape.w); rem /= pc.shape.w;
    int c2 = int(rem % pc.shape.z); rem /= pc.shape.z;
    int c1 = int(rem % pc.shape.y); rem /= pc.shape.y;
    int c0 = int(rem);

    int s_idx = pc.src_offset;
    if (pc.src_scalar == 0u) {
        s_idx += c0 * pc.src_strides.x
               + c1 * pc.src_strides.y
               + c2 * pc.src_strides.z
               + c3 * pc.src_strides.w;
    }
    int d_idx = pc.dst_offset
              + c0 * pc.dst_strides.x
              + c1 * pc.dst_strides.y
              + c2 * pc.dst_strides.z
              + c3 * pc.dst_strides.w;
    return int2(s_idx, d_idx);
}

// 32-bit elements: float32, int32, uint32, bool_ (stored as 4-byte int32 slots).
[shader("compute")]
[numthreads(256, 1, 1)]
void strided_copy_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int2 idx = calc_indices(i);
    uint v = Src.Load(uint(idx.x) * 4u);
    Dst.Store(uint(idx.y) * 4u, v);
}

// 64-bit elements: float64, complex64, int64, uint64.
[shader("compute")]
[numthreads(256, 1, 1)]
void strided_copy_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int2 idx = calc_indices(i);
    uint2 v = Src.Load2(uint(idx.x) * 8u);
    Dst.Store2(uint(idx.y) * 8u, v);
}

// 128-bit elements: complex128.
[shader("compute")]
[numthreads(256, 1, 1)]
void strided_copy_128(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int2 idx = calc_indices(i);
    uint4 v = Src.Load4(uint(idx.x) * 16u);
    Dst.Store4(uint(idx.y) * 16u, v);
}

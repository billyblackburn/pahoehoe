// array/slice_set.slang — GPU basic slice assignment (__setitem__) up to 4D.
// Byte-width-agnostic (zero shaderFloat64 / shaderInt64 / 8-16-bit storage required).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 96-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer Src;
[[vk::binding(1, 0)]] RWByteAddressBuffer Dst;

struct SliceSetPC {
    uint n;
    uint contiguous;
    uint dst_base;
    uint src_scalar;
    uint4 oshp;
    uint4 dstr;
    int4 starts;
    int4 steps;
    uint4 vstr;
};

[[vk::push_constant]]
ConstantBuffer<SliceSetPC> pc;

uint2 calc_offsets(uint i) {
    uint rem = i;
    uint c3 = rem % pc.oshp.w; rem /= pc.oshp.w;
    uint c2 = rem % pc.oshp.z; rem /= pc.oshp.z;
    uint c1 = rem % pc.oshp.y; rem /= pc.oshp.y;
    uint c0 = rem;
    int dst_i = (pc.starts.x + int(c0) * pc.steps.x) * int(pc.dstr.x)
              + (pc.starts.y + int(c1) * pc.steps.y) * int(pc.dstr.y)
              + (pc.starts.z + int(c2) * pc.steps.z) * int(pc.dstr.z)
              + (pc.starts.w + int(c3) * pc.steps.w) * int(pc.dstr.w);
    uint src_i = c0 * pc.vstr.x + c1 * pc.vstr.y + c2 * pc.vstr.z + c3 * pc.vstr.w;
    return uint2(uint(dst_i), src_i);
}

// 32-bit elements: float32, int32, uint32, bool_.
// Contiguous grid: ceil(n / 1024); general grid: ceil(n / 256).
[shader("compute")]
[numthreads(256, 1, 1)]
void slice_set_32(uint3 tid : SV_DispatchThreadID) {
    if (pc.contiguous != 0u) {
        uint base = tid.x * 4u;
        uint dst_byte_base = (pc.dst_base + base) * 4u;
        if (base + 3u < pc.n) {
            uint4 val = (pc.src_scalar != 0u)
                ? uint4(Src.Load(0u))
                : Src.Load4(base * 4u);
            Dst.Store4(dst_byte_base, val);
            return;
        }
        for (uint k = 0u; k < 4u; ++k) {
            uint i = base + k;
            if (i < pc.n) {
                uint v = (pc.src_scalar != 0u) ? Src.Load(0u) : Src.Load(i * 4u);
                Dst.Store((pc.dst_base + i) * 4u, v);
            }
        }
        return;
    }
    uint i = tid.x;
    if (i >= pc.n) return;
    uint2 idx = calc_offsets(i);
    uint v = (pc.src_scalar != 0u) ? Src.Load(0u) : Src.Load(idx.y * 4u);
    Dst.Store(idx.x * 4u, v);
}

// 64-bit elements: float64, complex64, int64, uint64.
// Contiguous grid: ceil(n / 512); general grid: ceil(n / 256).
[shader("compute")]
[numthreads(256, 1, 1)]
void slice_set_64(uint3 tid : SV_DispatchThreadID) {
    if (pc.contiguous != 0u) {
        uint base = tid.x * 2u;
        if (base + 1u < pc.n) {
            uint4 val;
            if (pc.src_scalar != 0u) {
                uint2 s = Src.Load2(0u);
                val = uint4(s.x, s.y, s.x, s.y);
            } else {
                val = Src.Load4(base * 8u);
            }
            Dst.Store4((pc.dst_base + base) * 8u, val);
            return;
        }
        if (base < pc.n) {
            uint2 s = (pc.src_scalar != 0u) ? Src.Load2(0u) : Src.Load2(base * 8u);
            Dst.Store2((pc.dst_base + base) * 8u, s);
        }
        return;
    }
    uint i = tid.x;
    if (i >= pc.n) return;
    uint2 idx = calc_offsets(i);
    uint2 s = (pc.src_scalar != 0u) ? Src.Load2(0u) : Src.Load2(idx.y * 8u);
    Dst.Store2(idx.x * 8u, s);
}

// 128-bit elements: complex128.
// Grid: ceil(n / 256).
[shader("compute")]
[numthreads(256, 1, 1)]
void slice_set_128(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (pc.contiguous != 0u) {
        uint4 v = (pc.src_scalar != 0u) ? Src.Load4(0u) : Src.Load4(i * 16u);
        Dst.Store4((pc.dst_base + i) * 16u, v);
        return;
    }
    uint2 idx = calc_offsets(i);
    uint4 v = (pc.src_scalar != 0u) ? Src.Load4(0u) : Src.Load4(idx.y * 16u);
    Dst.Store4(idx.x * 16u, v);
}

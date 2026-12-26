// array/int64_ops.slang — Capability-gated shaderInt64 GPU kernels for int64 & uint64.
// Contains ZERO double references so shaderFloat64 is never required.
// DType codes: 0 = int64, 1 = uint64.
// Cast external dtype codes: 0=int8, 1=uint8, 2=int16, 3=uint16, 4=uint32, 5=int32, 6=bool_, 7=float32, 8=int64, 9=uint64.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 (+3 for i64_where) + 96-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;
[[vk::binding(3, 0)]] ByteAddressBuffer WCond;

struct Int64PC {
    uint p0;       // n (or outer for reduce)
    uint p1;       // op (or reduce_len for reduce, or src_dt for cast)
    uint p2;       // ndim (or inner for reduce, or dst_dt for cast)
    uint p3;       // scalar_mode (or op for reduce)
    uint dt;       // 0 = int64, 1 = uint64
    uint flags;    // bit 0: out_is_bool32
    uint s_lo;     // 64-bit scalar low word
    uint s_hi;     // 64-bit scalar high word
    uint4 v0;      // out_shape
    uint4 v1;      // a_strides
    uint4 v2;      // b_strides
    int4 v3;       // starts (for slice_4d)
};

[[vk::push_constant]]
ConstantBuffer<Int64PC> pc;

uint64_t pack_u64(uint2 v) {
    return uint64_t(v.x) | (uint64_t(v.y) << 32u);
}

uint2 unpack_u64(uint64_t x) {
    return uint2(uint(x), uint(x >> 32u));
}

uint64_t load_u64(ByteAddressBuffer buf, uint idx) {
    return pack_u64(buf.Load2(idx * 8u));
}

void store_u64(uint idx, uint64_t x) {
    Y.Store2(idx * 8u, unpack_u64(x));
}

int64_t i64_min_val() {
    return int64_t(0x8000000000000000ULL);
}

int64_t s64_floor_div(int64_t a, int64_t b) {
    if (b == 0L) return 0L;
    if (a == i64_min_val() && b == -1L) return a;
    int64_t q = a / b;
    int64_t r = a - q * b;
    if (r != 0L && ((r < 0L) != (b < 0L))) q -= 1L;
    return q;
}

int64_t s64_remainder(int64_t a, int64_t b) {
    if (b == 0L) return 0L;
    if (a == i64_min_val() && b == -1L) return 0L;
    int64_t q = a / b;
    int64_t r = a - q * b;
    if (r != 0L && ((r < 0L) != (b < 0L))) r += b;
    return r;
}

int64_t s64_fmod(int64_t a, int64_t b) {
    if (b == 0L) return 0L;
    if (a == i64_min_val() && b == -1L) return 0L;
    int64_t q = a / b;
    return a - q * b;
}

uint64_t u64_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    uint64_t b = base;
    uint64_t e = exp;
    while (e > 0ULL) {
        if ((e & 1ULL) != 0ULL) res *= b;
        b *= b;
        e >>= 1u;
    }
    return res;
}

uint64_t apply_unary_64(uint64_t v, uint op, uint dt) {
    bool is_s = (dt == 0u);
    int64_t sv = int64_t(v);
    if (op == 0u) return 0ULL - v;
    if (op == 1u) return (is_s && sv < 0L) ? (0ULL - v) : v;
    if (op == 2u) return v * v;
    if (op == 3u) {
        if (!is_s) return (v != 0ULL) ? 1ULL : 0ULL;
        return (sv > 0L) ? 1ULL : ((sv < 0L) ? uint64_t(-1L) : 0ULL);
    }
    if (op == 4u) return ~v;
    if (op == 5u) return (v == 0ULL) ? 1ULL : 0ULL;
    if (op == 6u || op == 7u) return 0ULL;
    if (op == 8u) return 1ULL;
    if (op == 9u) return (is_s && sv < 0L) ? 1ULL : 0ULL;
    return v;
}

uint64_t apply_binary_64(uint64_t a, uint64_t b, uint op, uint dt) {
    bool is_s = (dt == 0u);
    int64_t sa = int64_t(a);
    int64_t sb = int64_t(b);
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 4u: return is_s ? ((sb < 0L) ? 0ULL : u64_pow(a, b)) : u64_pow(a, b);
        case 5u: return is_s ? uint64_t((sa >= sb) ? sa : sb) : ((a >= b) ? a : b);
        case 6u: return is_s ? uint64_t((sa <= sb) ? sa : sb) : ((a <= b) ? a : b);
        case 7u: return (a == b) ? 1ULL : 0ULL;
        case 8u: return (is_s ? (sa < sb) : (a < b)) ? 1ULL : 0ULL;
        case 9u: return (is_s ? (sa <= sb) : (a <= b)) ? 1ULL : 0ULL;
        case 10u: return (is_s ? (sa > sb) : (a > b)) ? 1ULL : 0ULL;
        case 11u: return (is_s ? (sa >= sb) : (a >= b)) ? 1ULL : 0ULL;
        case 12u: return (a != b) ? 1ULL : 0ULL;
        case 13u: return is_s ? uint64_t(s64_floor_div(sa, sb)) : ((b == 0ULL) ? 0ULL : (a / b));
        case 14u: return is_s ? uint64_t(s64_remainder(sa, sb)) : ((b == 0ULL) ? 0ULL : (a % b));
        case 15u: return is_s ? uint64_t(s64_fmod(sa, sb)) : ((b == 0ULL) ? 0ULL : (a % b));
        case 23u: return ((a != 0ULL) && (b != 0ULL)) ? 1ULL : 0ULL;
        case 24u: return ((a != 0ULL) || (b != 0ULL)) ? 1ULL : 0ULL;
        case 25u: return ((a != 0ULL) != (b != 0ULL)) ? 1ULL : 0ULL;
        case 26u: return a & b;
        case 27u: return a | b;
        case 28u: return a ^ b;
        case 29u: return (b >= 64ULL) ? 0ULL : (a << uint(b));
        case 30u: {
            if (is_s) {
                if (b >= 64ULL) return (sa < 0L) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
                return uint64_t(sa >> uint(b));
            }
            return (b >= 64ULL) ? 0ULL : (a >> uint(b));
        }
        default: return 0ULL;
    }
}

uint64_t load_ext_as_u64(uint idx, uint src_dt, uint dst_dt) {
    if (src_dt == 8u || src_dt == 9u) return load_u64(A, idx);
    if (src_dt <= 1u) {
        uint word = A.Load((idx >> 2u) * 4u);
        uint raw = (word >> ((idx & 3u) * 8u)) & 0xFFu;
        return (src_dt == 0u) ? uint64_t(int64_t((int(raw) << 24) >> 24)) : uint64_t(raw);
    }
    if (src_dt <= 3u) {
        uint word = A.Load((idx >> 1u) * 4u);
        uint raw = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
        return (src_dt == 2u) ? uint64_t(int64_t((int(raw) << 16) >> 16)) : uint64_t(raw);
    }
    uint u = A.Load(idx * 4u);
    if (src_dt == 4u) return uint64_t(u);
    if (src_dt == 5u) return uint64_t(int64_t(asint(u)));
    if (src_dt == 6u) return (u != 0u) ? 1ULL : 0ULL;
    if (src_dt == 7u) {
        float fv = asfloat(u);
        return (dst_dt == 9u) ? uint64_t(fv) : uint64_t(int64_t(fv));
    }
    return 0ULL;
}

uint cast_u64_to_32(uint64_t v, uint src_dt, uint dst_dt) {
    bool is_s = (src_dt == 8u);
    if (dst_dt == 6u) return (v != 0ULL) ? 1u : 0u;
    if (dst_dt == 7u) return asuint(is_s ? float(int64_t(v)) : float(v));
    if (dst_dt <= 1u) return uint(v) & 0xFFu;
    if (dst_dt <= 3u) return uint(v) & 0xFFFFu;
    return uint(v);
}

// Vectorized 2x64b/thread copy. Grid: ceil(n / 512).
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_copy(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 2u;
    if (base + 1u < pc.p0) {
        Y.Store4(base * 8u, A.Load4(base * 8u));
        return;
    }
    if (base < pc.p0) Y.Store2(base * 8u, A.Load2(base * 8u));
}

// Vectorized 2x64b/thread fill. Grid: ceil(n / 512).
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_fill(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 2u;
    uint4 pat = uint4(pc.s_lo, pc.s_hi, pc.s_lo, pc.s_hi);
    if (base + 1u < pc.p0) {
        Y.Store4(base * 8u, pat);
        return;
    }
    if (base < pc.p0) Y.Store2(base * 8u, uint2(pc.s_lo, pc.s_hi));
}

// Unary & predicates (contiguous 2x64b/thread fast path for 64-bit outputs).
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_unary(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint op = pc.p1;
    uint dt = pc.dt;
    bool out_bool32 = (pc.flags & 1u) != 0u;
    if (out_bool32) {
        uint i = tid.x;
        if (i >= n) return;
        Y.Store(i * 4u, uint(apply_unary_64(load_u64(A, i), op, dt)));
        return;
    }
    uint base = tid.x * 2u;
    if (base + 1u < n) {
        uint4 x = A.Load4(base * 8u);
        uint2 y0 = unpack_u64(apply_unary_64(pack_u64(x.xy), op, dt));
        uint2 y1 = unpack_u64(apply_unary_64(pack_u64(x.zw), op, dt));
        Y.Store4(base * 8u, uint4(y0.x, y0.y, y1.x, y1.y));
        return;
    }
    if (base < n) store_u64(base, apply_unary_64(load_u64(A, base), op, dt));
}

// Binary (contiguous 2x64b/thread fast path + 4D broadcast).
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_binary(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint op = pc.p1;
    uint ndim = pc.p2;
    uint smode = pc.p3;
    uint dt = pc.dt;
    bool out_bool32 = (pc.flags & 1u) != 0u;
    uint64_t scalar = pack_u64(uint2(pc.s_lo, pc.s_hi));

    if (!out_bool32 && ndim == 0u) {
        uint base = tid.x * 2u;
        if (base + 1u < n) {
            uint4 ax = (smode == 2u) ? uint4(pc.s_lo, pc.s_hi, pc.s_lo, pc.s_hi) : A.Load4(base * 8u);
            uint4 bx = (smode == 1u) ? uint4(pc.s_lo, pc.s_hi, pc.s_lo, pc.s_hi) : B.Load4(base * 8u);
            uint2 y0 = unpack_u64(apply_binary_64(pack_u64(ax.xy), pack_u64(bx.xy), op, dt));
            uint2 y1 = unpack_u64(apply_binary_64(pack_u64(ax.zw), pack_u64(bx.zw), op, dt));
            Y.Store4(base * 8u, uint4(y0.x, y0.y, y1.x, y1.y));
            return;
        }
        if (base < n) {
            uint64_t a = (smode == 2u) ? scalar : load_u64(A, base);
            uint64_t b = (smode == 1u) ? scalar : load_u64(B, base);
            store_u64(base, apply_binary_64(a, b, op, dt));
        }
        return;
    }

    uint i = tid.x;
    if (i >= n) return;
    uint64_t a = scalar;
    uint64_t b = scalar;
    if (smode == 1u) {
        a = load_u64(A, i);
    } else if (smode == 2u) {
        b = load_u64(B, i);
    } else if (ndim == 0u) {
        a = load_u64(A, i);
        b = load_u64(B, i);
    } else {
        uint rem = i;
        uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
        uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
        uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
        uint c0 = rem;
        uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
        uint ib = c0 * pc.v2.x + c1 * pc.v2.y + c2 * pc.v2.z + c3 * pc.v2.w;
        a = load_u64(A, ia);
        b = load_u64(B, ib);
    }
    uint64_t r = apply_binary_64(a, b, op, dt);
    if (out_bool32) Y.Store(i * 4u, uint(r));
    else store_u64(i, r);
}

// Cast between int64/uint64 and {int8, uint8, int16, uint16, uint32, int32, bool_, float32, int64, uint64}.
// p0 = n, p1 = src_dt, p2 = dst_dt.
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_cast(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint src_dt = pc.p1;
    uint dst_dt = pc.p2;
    if (dst_dt == 8u || dst_dt == 9u) {
        uint i = tid.x;
        if (i >= n) return;
        store_u64(i, load_ext_as_u64(i, src_dt, dst_dt));
        return;
    }
    if (dst_dt <= 1u) {
        uint w = tid.x;
        uint base = w * 4u;
        if (base >= n) return;
        uint out_word = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (base + k >= n) break;
            out_word |= (cast_u64_to_32(load_u64(A, base + k), src_dt, dst_dt) << (k * 8u));
        }
        Y.Store(w * 4u, out_word);
        return;
    }
    if (dst_dt <= 3u) {
        uint w = tid.x;
        uint base = w * 2u;
        if (base >= n) return;
        uint out_word = 0u;
        for (uint k = 0u; k < 2u; ++k) {
            if (base + k >= n) break;
            out_word |= (cast_u64_to_32(load_u64(A, base + k), src_dt, dst_dt) << (k * 16u));
        }
        Y.Store(w * 4u, out_word);
        return;
    }
    uint i = tid.x;
    if (i >= n) return;
    Y.Store(i * 4u, cast_u64_to_32(load_u64(A, i), src_dt, dst_dt));
}

static const uint WG64 = 256u;
groupshared uint64_t smem_u64[WG64];

// Workgroup reduction over int64/uint64.
// p0 = outer, p1 = reduce_len, p2 = inner, p3 = op (0=sum,1=prod,2=max,3=min,4=all,5=any), dt = 0/1.
[shader("compute")]
[numthreads(256, 1, 1)]
void i64_reduce(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.p0 * pc.p2;
    if (out_idx >= total_out) return;
    uint op = pc.p3;
    bool is_s = (pc.dt == 0u);
    uint o = out_idx / pc.p2;
    uint j = out_idx % pc.p2;
    uint base = o * pc.p1 * pc.p2 + j;

    uint64_t acc = 0ULL;
    if (op == 1u || op == 4u) acc = 1ULL;
    else if (op == 2u) acc = is_s ? 0x8000000000000000ULL : 0ULL;
    else if (op == 3u) acc = is_s ? 0x7FFFFFFFFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL;

    for (uint r = lid.x; r < pc.p1; r += WG64) {
        uint64_t v = load_u64(A, base + r * pc.p2);
        if (op == 0u) acc += v;
        else if (op == 1u) acc *= v;
        else if (op == 2u) acc = is_s ? uint64_t((int64_t(acc) >= int64_t(v)) ? int64_t(acc) : int64_t(v)) : ((acc >= v) ? acc : v);
        else if (op == 3u) acc = is_s ? uint64_t((int64_t(acc) <= int64_t(v)) ? int64_t(acc) : int64_t(v)) : ((acc <= v) ? acc : v);
        else if (op == 4u) acc = (acc != 0ULL && v != 0ULL) ? 1ULL : 0ULL;
        else if (op == 5u) acc = (acc != 0ULL || v != 0ULL) ? 1ULL : 0ULL;
    }
    smem_u64[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG64 / 2u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            uint64_t cur = smem_u64[lid.x];
            uint64_t other = smem_u64[lid.x + stride];
            if (op == 0u) smem_u64[lid.x] = cur + other;
            else if (op == 1u) smem_u64[lid.x] = cur * other;
            else if (op == 2u) smem_u64[lid.x] = is_s ? uint64_t((int64_t(cur) >= int64_t(other)) ? int64_t(cur) : int64_t(other)) : ((cur >= other) ? cur : other);
            else if (op == 3u) smem_u64[lid.x] = is_s ? uint64_t((int64_t(cur) <= int64_t(other)) ? int64_t(cur) : int64_t(other)) : ((cur <= other) ? cur : other);
            else if (op == 4u) smem_u64[lid.x] = (cur != 0ULL && other != 0ULL) ? 1ULL : 0ULL;
            else if (op == 5u) smem_u64[lid.x] = (cur != 0ULL || other != 0ULL) ? 1ULL : 0ULL;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid.x == 0u) {
        if (op == 4u || op == 5u) Y.Store(out_idx * 4u, uint(smem_u64[0]));
        else store_u64(out_idx, smem_u64[0]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void i64_where(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint c = WCond.Load(i * 4u);
    store_u64(i, (c != 0u) ? load_u64(A, i) : load_u64(B, i));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void i64_slice_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    int ia = (pc.v3.x + int(c0) * int(pc.v2.x)) * int(pc.v1.x)
           + (pc.v3.y + int(c1) * int(pc.v2.y)) * int(pc.v1.y)
           + (pc.v3.z + int(c2) * int(pc.v2.z)) * int(pc.v1.z)
           + (pc.v3.w + int(c3) * int(pc.v2.w)) * int(pc.v1.w);
    store_u64(i, load_u64(A, uint(ia)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void i64_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
    store_u64(i, load_u64(A, ia));
}

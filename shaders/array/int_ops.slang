// array/int_ops.slang — Portable word-packed GPU integer kernels (ZERO shaderInt64/shaderFloat64
// and ZERO 8/16-bit storage extensions required).
// DType codes: 0=int8, 1=uint8, 2=int16, 3=uint16, 4=uint32, 5=int32, 6=bool_ (32-bit slot), 7=float32.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;

struct IntPC {
    uint p0;       // n (elements, or nwords for copy/fill, or outer for reduce)
    uint p1;       // op (or reduce_len for reduce, or dst_dt for cast)
    uint p2;       // ndim (or inner for reduce)
    uint p3;       // scalar_mode (or dt for unary/cast/reduce)
    uint dt_a;     // src_dt / dt
    uint dt_b;     // dst_dt / out_dt / scalar_bits
    uint s_bits;   // scalar value bits (or mask flags)
    uint flags;    // bit 0: out_is_bool32 / extra flags
    uint4 v0;      // out_shape (4D)
    uint4 v1;      // a_strides (4D)
    uint4 v2;      // b_strides (4D)
};

[[vk::push_constant]]
ConstantBuffer<IntPC> pc;

uint elem_width_bits(uint dt) {
    if (dt <= 1u) return 8u;
    if (dt <= 3u) return 16u;
    return 32u;
}

uint elems_per_word(uint dt) {
    if (dt <= 1u) return 4u;
    if (dt <= 3u) return 2u;
    return 1u;
}

bool is_signed_dt(uint dt) {
    return dt == 0u || dt == 2u || dt == 5u;
}

uint width_mask(uint dt) {
    if (dt <= 1u) return 0xFFu;
    if (dt <= 3u) return 0xFFFFu;
    return 0xFFFFFFFFu;
}

int sign_extend(uint raw, uint dt) {
    if (dt == 0u) return (int(raw) << 24) >> 24;
    if (dt == 2u) return (int(raw) << 16) >> 16;
    return asint(raw);
}

uint norm_bits(uint raw, uint dt) {
    if (dt == 0u) return asuint((int(raw) << 24) >> 24);
    if (dt == 1u) return raw & 0xFFu;
    if (dt == 2u) return asuint((int(raw) << 16) >> 16);
    if (dt == 3u) return raw & 0xFFFFu;
    if (dt == 6u) return (raw != 0u) ? 1u : 0u;
    return raw;
}

uint pack_lane(uint val, uint dt) {
    return val & width_mask(dt);
}

uint load_elem_raw(ByteAddressBuffer buf, uint idx, uint dt) {
    if (dt <= 1u) {
        uint word = buf.Load((idx >> 2u) * 4u);
        uint raw = (word >> ((idx & 3u) * 8u)) & 0xFFu;
        return (dt == 0u) ? asuint((int(raw) << 24) >> 24) : raw;
    }
    if (dt <= 3u) {
        uint word = buf.Load((idx >> 1u) * 4u);
        uint raw = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
        return (dt == 2u) ? asuint((int(raw) << 16) >> 16) : raw;
    }
    return buf.Load(idx * 4u);
}

uint int_min_bits(uint dt) {
    if (dt == 0u) return 0xFFFFFF80u;
    if (dt == 2u) return 0xFFFF8000u;
    return 0x80000000u;
}

int s_floor_div(int a, int b, uint dt) {
    if (b == 0) return 0;
    if (a == asint(int_min_bits(dt)) && b == -1) return a;
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
    return q;
}

int s_remainder(int a, int b, uint dt) {
    if (b == 0) return 0;
    if (a == asint(int_min_bits(dt)) && b == -1) return 0;
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

int s_fmod(int a, int b, uint dt) {
    if (b == 0) return 0;
    if (a == asint(int_min_bits(dt)) && b == -1) return 0;
    int q = a / b;
    return a - q * b;
}

uint u_pow(uint base, uint exp) {
    uint res = 1u;
    uint b = base;
    uint e = exp;
    while (e > 0u) {
        if ((e & 1u) != 0u) res *= b;
        b *= b;
        e >>= 1u;
    }
    return res;
}

uint apply_unary(uint raw, uint op, uint dt) {
    bool is_s = is_signed_dt(dt);
    uint v = norm_bits(raw, dt);
    if (op == 0u) return norm_bits(0u - v, dt); // neg (two's-complement wrap)
    if (op == 1u) { // abs
        if (!is_s) return v;
        int sv = asint(v);
        return norm_bits((sv < 0) ? (0u - v) : v, dt);
    }
    if (op == 2u) return norm_bits(v * v, dt); // square
    if (op == 3u) { // sign
        if (!is_s) return (v != 0u) ? 1u : 0u;
        int sv = asint(v);
        return (sv > 0) ? 1u : ((sv < 0) ? asuint(-1) : 0u);
    }
    if (op == 4u) return (~raw) & width_mask(dt); // bitwise_invert
    if (op == 5u) return (v == 0u) ? 1u : 0u; // logical_not -> bool32
    if (op == 6u || op == 7u) return 0u; // isnan / isinf -> false
    if (op == 8u) return 1u; // isfinite -> true
    if (op == 9u) return (is_s && asint(v) < 0) ? 1u : 0u; // signbit
    return v;
}

uint apply_binary(uint raw_a, uint raw_b, uint op, uint dt) {
    bool is_s = is_signed_dt(dt);
    uint width = elem_width_bits(dt);
    uint ua = norm_bits(raw_a, dt);
    uint ub = norm_bits(raw_b, dt);
    int sa = asint(ua);
    int sb = asint(ub);

    switch (op) {
        case 0u: return pack_lane(ua + ub, dt);
        case 1u: return pack_lane(ua - ub, dt);
        case 2u: return pack_lane(ua * ub, dt);
        case 4u: return is_s ? ((sb < 0) ? 0u : pack_lane(u_pow(ua, uint(sb)), dt)) : pack_lane(u_pow(ua, ub), dt);
        case 5u: return pack_lane(is_s ? asuint(max(sa, sb)) : max(ua, ub), dt);
        case 6u: return pack_lane(is_s ? asuint(min(sa, sb)) : min(ua, ub), dt);
        case 7u: return (ua == ub) ? 1u : 0u;
        case 8u: return (is_s ? (sa < sb) : (ua < ub)) ? 1u : 0u;
        case 9u: return (is_s ? (sa <= sb) : (ua <= ub)) ? 1u : 0u;
        case 10u: return (is_s ? (sa > sb) : (ua > ub)) ? 1u : 0u;
        case 11u: return (is_s ? (sa >= sb) : (ua >= ub)) ? 1u : 0u;
        case 12u: return (ua != ub) ? 1u : 0u;
        case 13u: return pack_lane(is_s ? asuint(s_floor_div(sa, sb, dt)) : ((ub == 0u) ? 0u : (ua / ub)), dt);
        case 14u: return pack_lane(is_s ? asuint(s_remainder(sa, sb, dt)) : ((ub == 0u) ? 0u : (ua % ub)), dt);
        case 15u: return pack_lane(is_s ? asuint(s_fmod(sa, sb, dt)) : ((ub == 0u) ? 0u : (ua % ub)), dt);
        case 23u: return ((ua != 0u) && (ub != 0u)) ? 1u : 0u;
        case 24u: return ((ua != 0u) || (ub != 0u)) ? 1u : 0u;
        case 25u: return ((ua != 0u) != (ub != 0u)) ? 1u : 0u;
        case 26u: return pack_lane(ua & ub, dt);
        case 27u: return pack_lane(ua | ub, dt);
        case 28u: return pack_lane(ua ^ ub, dt);
        case 29u: { // left_shift
            uint sh = ub;
            if (sh >= width) return 0u;
            return pack_lane(ua << sh, dt);
        }
        case 30u: { // right_shift
            uint sh = ub;
            if (is_s) {
                if (sh >= width) return pack_lane((sa < 0) ? 0xFFFFFFFFu : 0u, dt);
                return pack_lane(asuint(sa >> sh), dt);
            }
            if (sh >= width) return 0u;
            return pack_lane(ua >> sh, dt);
        }
        default: return 0u;
    }
}

uint convert_val(uint raw, uint src_dt, uint dst_dt) {
    if (src_dt == dst_dt) return (dst_dt == 6u) ? ((raw != 0u) ? 1u : 0u) : pack_lane(raw, dst_dt);
    // Cast to bool_
    if (dst_dt == 6u) {
        if (src_dt == 7u) return (asfloat(raw) != 0.0f) ? 1u : 0u;
        return (norm_bits(raw, src_dt) != 0u) ? 1u : 0u;
    }
    // Cast to float32
    if (dst_dt == 7u) {
        if (src_dt == 7u) return raw;
        if (src_dt == 6u) return asuint((raw != 0u) ? 1.0f : 0.0f);
        if (is_signed_dt(src_dt)) return asuint(float(sign_extend(raw, src_dt)));
        return asuint(float(norm_bits(raw, src_dt)));
    }
    // From float32 to integer
    if (src_dt == 7u) {
        float fv = asfloat(raw);
        if (is_signed_dt(dst_dt)) return pack_lane(asuint(int(fv)), dst_dt);
        return pack_lane(uint(fv), dst_dt);
    }
    // From bool_ to integer
    if (src_dt == 6u) {
        return (raw != 0u) ? 1u : 0u;
    }
    // Integer -> integer (two's-complement truncate / sign- or zero-extend)
    return pack_lane(norm_bits(raw, src_dt), dst_dt);
}

// Vectorized word copy: p0 = nwords. Grid: ceil(nwords / 1024).
[shader("compute")]
[numthreads(256, 1, 1)]
void int_copy(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base + 3u < pc.p0) {
        Y.Store4(base * 4u, A.Load4(base * 4u));
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint w = base + k;
        if (w < pc.p0) Y.Store(w * 4u, A.Load(w * 4u));
    }
}

// Vectorized word fill: p0 = nwords, p1 = replicated 32-bit pattern. Grid: ceil(nwords / 1024).
[shader("compute")]
[numthreads(256, 1, 1)]
void int_fill(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    uint4 pat = uint4(pc.p1);
    if (base + 3u < pc.p0) {
        Y.Store4(base * 4u, pat);
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint w = base + k;
        if (w < pc.p0) Y.Store(w * 4u, pc.p1);
    }
}

// Word-owned unary & predicates:
// p0 = n (elems), p1 = op, p3 = dt, flags & 1 = out_is_bool32.
// Grid: ceil(n_out_words / 256) where n_out_words = n if bool32 else ceil(n / elems_per_word(dt)).
[shader("compute")]
[numthreads(256, 1, 1)]
void int_unary(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint op = pc.p1;
    uint dt = pc.p3;
    bool out_bool32 = (pc.flags & 1u) != 0u;
    if (out_bool32) {
        uint i = tid.x;
        if (i >= n) return;
        uint v = load_elem_raw(A, i, dt);
        Y.Store(i * 4u, apply_unary(v, op, dt));
        return;
    }
    uint epw = elems_per_word(dt);
    uint w = tid.x;
    uint elem_base = w * epw;
    if (elem_base >= n) return;
    if (epw == 1u) {
        uint v = A.Load(w * 4u);
        Y.Store(w * 4u, pack_lane(apply_unary(v, op, dt), dt));
        return;
    }
    uint bits = elem_width_bits(dt);
    uint in_word = A.Load(w * 4u);
    uint out_word = 0u;
    for (uint k = 0u; k < epw; ++k) {
        uint idx = elem_base + k;
        if (idx >= n) break;
        uint raw = (in_word >> (k * bits)) & width_mask(dt);
        uint r = pack_lane(apply_unary(raw, op, dt), dt);
        out_word |= (r << (k * bits));
    }
    Y.Store(w * 4u, out_word);
}

// Word-owned binary with contiguous fast path & 4D broadcast:
// p0 = n, p1 = op, p2 = ndim, p3 = scalar_mode (0=A op B, 1=A op s, 2=s op B),
// dt_a = dt, s_bits = scalar raw bits, flags & 1 = out_is_bool32,
// v0 = out_shape, v1 = a_strides, v2 = b_strides.
void decode_4d(uint i, out uint ia, out uint ib) {
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
    ib = c0 * pc.v2.x + c1 * pc.v2.y + c2 * pc.v2.z + c3 * pc.v2.w;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void int_binary(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint op = pc.p1;
    uint ndim = pc.p2;
    uint smode = pc.p3;
    uint dt = pc.dt_a;
    bool out_bool32 = (pc.flags & 1u) != 0u;

    if (out_bool32) {
        uint i = tid.x;
        if (i >= n) return;
        uint va = pc.s_bits;
        uint vb = pc.s_bits;
        if (smode == 1u) {
            va = load_elem_raw(A, i, dt);
        } else if (smode == 2u) {
            vb = load_elem_raw(B, i, dt);
        } else if (ndim == 0u) {
            va = load_elem_raw(A, i, dt);
            vb = load_elem_raw(B, i, dt);
        } else {
            uint ia, ib;
            decode_4d(i, ia, ib);
            va = load_elem_raw(A, ia, dt);
            vb = load_elem_raw(B, ib, dt);
        }
        Y.Store(i * 4u, apply_binary(va, vb, op, dt));
        return;
    }

    uint epw = elems_per_word(dt);
    uint w = tid.x;
    uint elem_base = w * epw;
    if (elem_base >= n) return;

    if (epw == 1u) {
        uint va = pc.s_bits;
        uint vb = pc.s_bits;
        if (smode == 1u) {
            va = A.Load(w * 4u);
        } else if (smode == 2u) {
            vb = B.Load(w * 4u);
        } else if (ndim == 0u) {
            va = A.Load(w * 4u);
            vb = B.Load(w * 4u);
        } else {
            uint ia, ib;
            decode_4d(w, ia, ib);
            va = A.Load(ia * 4u);
            vb = B.Load(ib * 4u);
        }
        Y.Store(w * 4u, apply_binary(va, vb, op, dt));
        return;
    }

    uint bits = elem_width_bits(dt);
    uint mask = width_mask(dt);
    uint out_word = 0u;
    if (ndim == 0u || smode != 0u) {
        uint aw = (smode == 2u) ? 0u : A.Load(w * 4u);
        uint bw = (smode == 1u) ? 0u : B.Load(w * 4u);
        for (uint k = 0u; k < epw; ++k) {
            if (elem_base + k >= n) break;
            uint va = (smode == 2u) ? pc.s_bits : ((aw >> (k * bits)) & mask);
            uint vb = (smode == 1u) ? pc.s_bits : ((bw >> (k * bits)) & mask);
            out_word |= (apply_binary(va, vb, op, dt) << (k * bits));
        }
    } else {
        for (uint k = 0u; k < epw; ++k) {
            uint idx = elem_base + k;
            if (idx >= n) break;
            uint ia, ib;
            decode_4d(idx, ia, ib);
            uint va = load_elem_raw(A, ia, dt);
            uint vb = load_elem_raw(B, ib, dt);
            out_word |= (apply_binary(va, vb, op, dt) << (k * bits));
        }
    }
    Y.Store(w * 4u, out_word);
}

// Word-owned cast across {int8, uint8, int16, uint16, uint32, int32, bool_, float32}.
// p0 = n, dt_a = src_dt, dt_b = dst_dt.
// Grid: ceil(ceil(n / elems_per_word(dst_dt)) / 256).
[shader("compute")]
[numthreads(256, 1, 1)]
void int_cast(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint src_dt = pc.dt_a;
    uint dst_dt = pc.dt_b;
    uint epw = elems_per_word(dst_dt);
    uint w = tid.x;
    uint elem_base = w * epw;
    if (elem_base >= n) return;
    if (epw == 1u) {
        uint v = load_elem_raw(A, w, src_dt);
        Y.Store(w * 4u, convert_val(v, src_dt, dst_dt));
        return;
    }
    uint bits = elem_width_bits(dst_dt);
    uint out_word = 0u;
    for (uint k = 0u; k < epw; ++k) {
        uint idx = elem_base + k;
        if (idx >= n) break;
        uint v = load_elem_raw(A, idx, src_dt);
        out_word |= (convert_val(v, src_dt, dst_dt) << (k * bits));
    }
    Y.Store(w * 4u, out_word);
}

// Race-free workgroup reduction over <=32-bit integers.
// Always writes 32-bit slots (sum/prod in int32 or uint32; all/any in bool32;
// min/max in 32-bit slot — Python packs back to sub-32-bit via int_cast!).
// p0 = outer, p1 = reduce_len, p2 = inner, p3 = op (0=sum,1=prod,2=max,3=min,4=all,5=any), dt_a = dt.
static const uint WG = 256u;
groupshared uint smem_u[WG];

[shader("compute")]
[numthreads(256, 1, 1)]
void int_reduce(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.p0 * pc.p2;
    if (out_idx >= total_out) return;
    uint op = pc.p3;
    uint dt = pc.dt_a;
    bool is_s = is_signed_dt(dt);
    uint o = out_idx / pc.p2;
    uint j = out_idx % pc.p2;
    uint base = o * pc.p1 * pc.p2 + j;

    uint acc = 0u;
    if (op == 1u) acc = 1u;
    else if (op == 4u) acc = 1u;
    else if (op == 2u) acc = is_s ? 0x80000000u : 0u;
    else if (op == 3u) acc = is_s ? 0x7FFFFFFFu : 0xFFFFFFFFu;

    for (uint r = lid.x; r < pc.p1; r += WG) {
        uint v = norm_bits(load_elem_raw(A, base + r * pc.p2, dt), dt);
        if (op == 0u) acc += v;
        else if (op == 1u) acc *= v;
        else if (op == 2u) acc = is_s ? asuint(max(asint(acc), asint(v))) : max(acc, v);
        else if (op == 3u) acc = is_s ? asuint(min(asint(acc), asint(v))) : min(acc, v);
        else if (op == 4u) acc = (acc != 0u && v != 0u) ? 1u : 0u;
        else if (op == 5u) acc = (acc != 0u || v != 0u) ? 1u : 0u;
    }
    smem_u[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            uint other = smem_u[lid.x + stride];
            uint cur = smem_u[lid.x];
            if (op == 0u) smem_u[lid.x] = cur + other;
            else if (op == 1u) smem_u[lid.x] = cur * other;
            else if (op == 2u) smem_u[lid.x] = is_s ? asuint(max(asint(cur), asint(other))) : max(cur, other);
            else if (op == 3u) smem_u[lid.x] = is_s ? asuint(min(asint(cur), asint(other))) : min(cur, other);
            else if (op == 4u) smem_u[lid.x] = (cur != 0u && other != 0u) ? 1u : 0u;
            else if (op == 5u) smem_u[lid.x] = (cur != 0u || other != 0u) ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid.x == 0u) {
        Y.Store(out_idx * 4u, smem_u[0]);
    }
}

// Word-owned where(cond_bool32, a, b) on same-shape buffers (caller broadcasts 4D first).
// Bindings: A = cond (bool32), B = x (dt_a), Y = out (dt_a); wait: 3 buffers can't bind x AND y!
// Instead, provide masked select with 2-way select: int_where reads cond from A?
// Note: use a 4th binding in int_where? No, keep ABI consistent: put y via separate shader or 4 bindings.
// Here we keep 3 buffers by running int_where_select in two passes? Even cleaner: declare binding 3 for Cond in int_where
// Wait — keep all entries using exact binding set 0, 0..2 or use 4 buffers in int_where!
// Slang reflects binding count per entry point cleanly (just like index.slang has 0..3).
[[vk::binding(3, 0)]] ByteAddressBuffer WCond;

[shader("compute")]
[numthreads(256, 1, 1)]
void int_where(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint dt = pc.dt_a;
    uint epw = elems_per_word(dt);
    uint w = tid.x;
    uint elem_base = w * epw;
    if (elem_base >= n) return;
    if (epw == 1u) {
        uint c = WCond.Load(w * 4u);
        Y.Store(w * 4u, (c != 0u) ? A.Load(w * 4u) : B.Load(w * 4u));
        return;
    }
    uint bits = elem_width_bits(dt);
    uint mask = width_mask(dt);
    uint aw = A.Load(w * 4u);
    uint bw = B.Load(w * 4u);
    uint out_word = 0u;
    for (uint k = 0u; k < epw; ++k) {
        uint idx = elem_base + k;
        if (idx >= n) break;
        uint c = WCond.Load(idx * 4u);
        uint va = (aw >> (k * bits)) & mask;
        uint vb = (bw >> (k * bits)) & mask;
        out_word |= (((c != 0u) ? va : vb) << (k * bits));
    }
    Y.Store(w * 4u, out_word);
}

// Word-owned 4D transpose / broadcast_to (zero write races on sub-32-bit packed words).
// p0 = n (output elems), dt_a = dt, v0 = out_shape, v1 = in_strides.
[shader("compute")]
[numthreads(256, 1, 1)]
void int_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint n = pc.p0;
    uint dt = pc.dt_a;
    uint epw = elems_per_word(dt);
    uint w = tid.x;
    uint elem_base = w * epw;
    if (elem_base >= n) return;
    if (epw == 1u) {
        uint rem = w;
        uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
        uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
        uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
        uint c0 = rem;
        uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
        Y.Store(w * 4u, A.Load(ia * 4u));
        return;
    }
    uint bits = elem_width_bits(dt);
    uint out_word = 0u;
    for (uint k = 0u; k < epw; ++k) {
        uint idx = elem_base + k;
        if (idx >= n) break;
        uint rem = idx;
        uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
        uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
        uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
        uint c0 = rem;
        uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
        uint v = pack_lane(load_elem_raw(A, ia, dt), dt);
        out_word |= (v << (k * bits));
    }
    Y.Store(w * 4u, out_word);
}

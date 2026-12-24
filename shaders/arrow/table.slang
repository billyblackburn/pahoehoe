// shaders/arrow/table.slang — GPU Arrow Table kernels:
//   - bitmap unpack/pack (LSB-packed Arrow validity <-> int32 0/1 flags)
//   - portable 32-bit/64-bit key hashing (zero shaderInt64 required)
//   - null-aware column gather with -1 sentinel (for LEFT/OUTER joins)
//   - segmented per-group min/max with null skipping
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct TablePC {
    uint n;
    uint num_words;
    uint has_valid;
    uint seed;
    uint col_len;
    uint mode;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<TablePC> pc;

static const uint TBL_WG = 256u;

uint load_u32(ByteAddressBuffer b, uint idx) { return b.Load(idx * 4u); }
uint2 load_u64_pair(ByteAddressBuffer b, uint idx) { return b.Load2(idx * 8u); }
void store_u32(RWByteAddressBuffer b, uint idx, uint v) { b.Store(idx * 4u, v); }
void store_u64_pair(RWByteAddressBuffer b, uint idx, uint2 v) { b.Store2(idx * 8u, v); }

uint bit_at(ByteAddressBuffer b, uint idx) {
    uint word = b.Load((idx >> 5u) * 4u);
    return (word >> (idx & 31u)) & 1u;
}

uint tail_mask(uint w, uint n) {
    uint base = w * 32u;
    if (base >= n) return 0u;
    uint rem = n - base;
    if (rem >= 32u) return 0xFFFFFFFFu;
    return (1u << rem) - 1u;
}

uint mix32(uint h) {
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}

// Unpack Arrow LSB validity bitmap (In0) -> int32 0/1 flags (Out).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void unpack_bits_to_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint v = (pc.has_valid != 0u) ? bit_at(In0, i) : 1u;
    store_u32(Out, i, v);
}

// Pack int32 0/1 flags (In0) -> Arrow LSB validity bitmap words (Out).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void pack_i32_to_bits(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint base = w * 32u;
    uint out_word = 0u;
    uint lim = min(32u, pc.n - min(base, pc.n));
    for (uint b = 0u; b < lim; ++b) {
        if (load_u32(In0, base + b) != 0u) {
            out_word |= (1u << b);
        }
    }
    store_u32(Out, w, out_word & tail_mask(w, pc.n));
}

// Combine running hash (In0) with 32-bit key column (In1) and validity bitmap (In2).
// mode=0: normal 32-bit value, mode=1: canonical float32 (-0.0 == +0.0, all NaNs equal).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void hash_combine_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint h = (pc.seed != 0u) ? load_u32(In0, i) : 0x9E3779B9u;
    uint valid = (pc.has_valid != 0u) ? bit_at(In2, i) : 1u;
    uint k;
    if (valid == 0u) {
        k = 0xD1B54A35u;
    } else {
        uint raw = load_u32(In1, i);
        if (pc.mode == 1u) {
            if ((raw & 0x7FFFFFFFu) > 0x7F800000u) raw = 0x7FC00000u;
            else if (raw == 0x80000000u) raw = 0u;
        }
        k = mix32(raw ^ 0x27D4EB2Du);
    }
    store_u32(Out, i, mix32(h * 0x01000193u ^ k));
}

// Combine running hash (In0) with 64-bit key column (In1, uint2) and validity bitmap (In2).
// mode=0: normal 64-bit value, mode=1: canonical float64 (-0.0 == +0.0, all NaNs equal).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void hash_combine_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint h = (pc.seed != 0u) ? load_u32(In0, i) : 0x9E3779B9u;
    uint valid = (pc.has_valid != 0u) ? bit_at(In2, i) : 1u;
    uint k;
    if (valid == 0u) {
        k = 0xD1B54A35u;
    } else {
        uint2 raw = load_u64_pair(In1, i);
        if (pc.mode == 1u) {
            uint hi_abs = raw.y & 0x7FFFFFFFu;
            if (hi_abs > 0x7FF00000u || (hi_abs == 0x7FF00000u && raw.x != 0u)) {
                raw = uint2(0u, 0x7FF80000u);
            } else if (raw.x == 0u && raw.y == 0x80000000u) {
                raw = uint2(0u, 0u);
            }
        }
        k = mix32(raw.x ^ mix32(raw.y ^ 0x165667B1u));
    }
    store_u32(Out, i, mix32(h * 0x01000193u ^ k));
}

// Gather 32-bit values (In0) using signed int32 indices (In1); idx < 0 writes 0.
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void gather_col_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int src = asint(load_u32(In1, i));
    if (src < 0 || uint(src) >= pc.col_len) {
        store_u32(Out, i, 0u);
    } else {
        store_u32(Out, i, load_u32(In0, uint(src)));
    }
}

// Gather 64-bit values (In0, uint2) using signed int32 indices (In1); idx < 0 writes (0,0).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void gather_col_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int src = asint(load_u32(In1, i));
    if (src < 0 || uint(src) >= pc.col_len) {
        store_u64_pair(Out, i, uint2(0u, 0u));
    } else {
        store_u64_pair(Out, i, load_u64_pair(In0, uint(src)));
    }
}

// Gather validity bitmap (In0) using signed int32 indices (In1) -> packed bitmap (Out).
// idx < 0 produces invalid (0).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void take_validity_bits(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint base = w * 32u;
    uint out_word = 0u;
    uint lim = min(32u, pc.n - min(base, pc.n));
    for (uint b = 0u; b < lim; ++b) {
        int src = asint(load_u32(In1, base + b));
        if (src >= 0 && uint(src) < pc.col_len) {
            uint v = (pc.has_valid != 0u) ? bit_at(In0, uint(src)) : 1u;
            if (v != 0u) out_word |= (1u << b);
        }
    }
    store_u32(Out, w, out_word & tail_mask(w, pc.n));
}

// Gather Arrow bool values (1-bit LSB packed In0) using signed int32 indices (In1) -> int32 0/1 (Out).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void gather_bool_to_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int src = asint(load_u32(In1, i));
    if (src < 0 || uint(src) >= pc.col_len) {
        store_u32(Out, i, 0u);
    } else {
        store_u32(Out, i, bit_at(In0, uint(src)));
    }
}

// Segmented min/max for sorted float32 values (In0) and validity flags (In1, int32 0/1).
// In2 stores (starts[g], ends[g]) packed as uint2. mode=0: min, mode=1: max.
// Writes result to Out[g]; writes validity (0/1) to seed? No — caller checks group valid count.
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void seg_minmax_f32(uint3 tid : SV_DispatchThreadID) {
    uint g = tid.x;
    if (g >= pc.n) return;
    uint2 span = load_u64_pair(In2, g);
    uint s = span.x;
    uint e = span.y;
    bool found = false;
    float best = 0.0f;
    for (uint i = s; i < e; ++i) {
        if (pc.has_valid != 0u && load_u32(In1, i) == 0u) continue;
        float v = asfloat(load_u32(In0, i));
        if (!found) {
            best = v;
            found = true;
        } else if (pc.mode == 0u) {
            best = (v < best) ? v : best;
        } else {
            best = (v > best) ? v : best;
        }
    }
    store_u32(Out, g, asuint(best));
}

// Segmented min/max for sorted int32 values (In0) and validity flags (In1, int32 0/1).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void seg_minmax_i32(uint3 tid : SV_DispatchThreadID) {
    uint g = tid.x;
    if (g >= pc.n) return;
    uint2 span = load_u64_pair(In2, g);
    uint s = span.x;
    uint e = span.y;
    bool found = false;
    int best = 0;
    for (uint i = s; i < e; ++i) {
        if (pc.has_valid != 0u && load_u32(In1, i) == 0u) continue;
        int v = asint(load_u32(In0, i));
        if (!found) {
            best = v;
            found = true;
        } else if (pc.mode == 0u) {
            best = (v < best) ? v : best;
        } else {
            best = (v > best) ? v : best;
        }
    }
    store_u32(Out, g, asuint(best));
}

// Segmented min/max for sorted uint32 values (In0) and validity flags (In1, int32 0/1).
[shader("compute")]
[numthreads(TBL_WG, 1, 1)]
void seg_minmax_u32(uint3 tid : SV_DispatchThreadID) {
    uint g = tid.x;
    if (g >= pc.n) return;
    uint2 span = load_u64_pair(In2, g);
    uint s = span.x;
    uint e = span.y;
    bool found = false;
    uint best = 0u;
    for (uint i = s; i < e; ++i) {
        if (pc.has_valid != 0u && load_u32(In1, i) == 0u) continue;
        uint v = load_u32(In0, i);
        if (!found) {
            best = v;
            found = true;
        } else if (pc.mode == 0u) {
            best = (v < best) ? v : best;
        } else {
            best = (v > best) ? v : best;
        }
    }
    store_u32(Out, g, best);
}

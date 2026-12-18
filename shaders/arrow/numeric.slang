// shaders/arrow/numeric.slang
// Null-aware Arrow numeric kernels across float32, float64, int32, int64, uint32, uint64.
// Supports elementwise binary ops, Arrow 1-bit packed comparisons, fill_null,
// coalesce, and workgroup-level null-ignoring reductions (sum, min, max).

struct NumericPush {
    uint n;
    uint op;      // binary: 0=add,1=sub,2=mul,3=div | cmp: 0=eq,1=ne,2=lt,3=le,4=gt,5=ge | red: 0=sum,1=min,2=max
    uint has_va;
    uint has_vb;
};

[[vk::push_constant]] ConstantBuffer<NumericPush> pc;

bool bit_valid(StructuredBuffer<uint> bitmap, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bitmap[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

// ===========================================================================
// 1. Null-safe binary arithmetic (bindings: 0=a, 1=va, 2=b, 3=vb, 4=out)
// ===========================================================================
void run_binary<T : __BuiltinArithmeticType>(
    StructuredBuffer<T> a,
    StructuredBuffer<uint> va,
    StructuredBuffer<T> b,
    StructuredBuffer<uint> vb,
    RWStructuredBuffer<T> out,
    uint i
) {
    if (i >= pc.n) return;
    if (!bit_valid(va, pc.has_va, i) || !bit_valid(vb, pc.has_vb, i)) {
        out[i] = T(0);
        return;
    }
    T x = a[i];
    T y = b[i];
    if (pc.op == 0u) out[i] = x + y;
    else if (pc.op == 1u) out[i] = x - y;
    else if (pc.op == 2u) out[i] = x * y;
    else out[i] = x / y;
}

[[vk::binding(0, 0)]] StructuredBuffer<float> bf32_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bf32_va;
[[vk::binding(2, 0)]] StructuredBuffer<float> bf32_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bf32_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> bf32_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bf32_va, pc.has_va, i) || !bit_valid(bf32_vb, pc.has_vb, i)) {
        bf32_out[i] = 0.0f;
        return;
    }
    float x = bf32_a[i];
    float y = bf32_b[i];
    if (pc.op == 0u) bf32_out[i] = x + y;
    else if (pc.op == 1u) bf32_out[i] = x - y;
    else if (pc.op == 2u) bf32_out[i] = x * y;
    else if (pc.op == 3u) bf32_out[i] = x / y;
    else bf32_out[i] = floor(x / y);
}

[[vk::binding(0, 0)]] StructuredBuffer<double> bf64_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bf64_va;
[[vk::binding(2, 0)]] StructuredBuffer<double> bf64_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bf64_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<double> bf64_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bf64_va, pc.has_va, i) || !bit_valid(bf64_vb, pc.has_vb, i)) {
        bf64_out[i] = 0.0;
        return;
    }
    double x = bf64_a[i];
    double y = bf64_b[i];
    if (pc.op == 0u) bf64_out[i] = x + y;
    else if (pc.op == 1u) bf64_out[i] = x - y;
    else if (pc.op == 2u) bf64_out[i] = x * y;
    else if (pc.op == 3u) bf64_out[i] = x / y;
    else bf64_out[i] = floor(x / y);
}

[[vk::binding(0, 0)]] StructuredBuffer<int> bi32_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bi32_va;
[[vk::binding(2, 0)]] StructuredBuffer<int> bi32_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bi32_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<int> bi32_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bi32_va, pc.has_va, i) || !bit_valid(bi32_vb, pc.has_vb, i)) {
        bi32_out[i] = 0;
        return;
    }
    int x = bi32_a[i];
    int y = bi32_b[i];
    if (pc.op == 0u) bi32_out[i] = x + y;
    else if (pc.op == 1u) bi32_out[i] = x - y;
    else if (pc.op == 2u) bi32_out[i] = x * y;
    else if (y == 0) bi32_out[i] = 0;
    else {
        // Mathematical floor division toward -inf (matches Polars/Python //).
        // Use r = x - q * y instead of % to avoid SPIR-V OpSMod vs OpSRem driver divergence.
        int q = x / y;
        int r = x - q * y;
        if (r != 0 && ((x < 0) != (y < 0))) q -= 1;
        bi32_out[i] = q;
    }
}

[[vk::binding(0, 0)]] StructuredBuffer<int64_t> bi64_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bi64_va;
[[vk::binding(2, 0)]] StructuredBuffer<int64_t> bi64_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bi64_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<int64_t> bi64_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_i64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bi64_va, pc.has_va, i) || !bit_valid(bi64_vb, pc.has_vb, i)) {
        bi64_out[i] = int64_t(0);
        return;
    }
    int64_t x = bi64_a[i];
    int64_t y = bi64_b[i];
    if (pc.op == 0u) bi64_out[i] = x + y;
    else if (pc.op == 1u) bi64_out[i] = x - y;
    else if (pc.op == 2u) bi64_out[i] = x * y;
    else if (y == int64_t(0)) bi64_out[i] = int64_t(0);
    else {
        int64_t q = x / y;
        int64_t r = x - q * y;
        if (r != int64_t(0) && ((x < int64_t(0)) != (y < int64_t(0)))) q -= int64_t(1);
        bi64_out[i] = q;
    }
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> bu32_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bu32_va;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bu32_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bu32_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> bu32_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_u32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bu32_va, pc.has_va, i) || !bit_valid(bu32_vb, pc.has_vb, i)) {
        bu32_out[i] = 0u;
        return;
    }
    uint x = bu32_a[i];
    uint y = bu32_b[i];
    if (pc.op == 0u) bu32_out[i] = x + y;
    else if (pc.op == 1u) bu32_out[i] = x - y;
    else if (pc.op == 2u) bu32_out[i] = x * y;
    else bu32_out[i] = (y != 0u) ? (x / y) : 0u;
}

[[vk::binding(0, 0)]] StructuredBuffer<uint64_t> bu64_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bu64_va;
[[vk::binding(2, 0)]] StructuredBuffer<uint64_t> bu64_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bu64_vb;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint64_t> bu64_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_u64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(bu64_va, pc.has_va, i) || !bit_valid(bu64_vb, pc.has_vb, i)) {
        bu64_out[i] = uint64_t(0);
        return;
    }
    uint64_t x = bu64_a[i];
    uint64_t y = bu64_b[i];
    if (pc.op == 0u) bu64_out[i] = x + y;
    else if (pc.op == 1u) bu64_out[i] = x - y;
    else if (pc.op == 2u) bu64_out[i] = x * y;
    else bu64_out[i] = (y != uint64_t(0)) ? (x / y) : uint64_t(0);
}

// ===========================================================================
// 2. Comparisons -> Arrow 1-bit packed bool words (1 thread per 32 elements)
// Bindings: 0=a, 1=va, 2=b, 3=vb, 4=out_bits
// ===========================================================================
bool cmp_val<T : __BuiltinArithmeticType>(T x, T y, uint op) {
    if (op == 0u) return x == y;
    if (op == 1u) return x != y;
    if (op == 2u) return x < y;
    if (op == 3u) return x <= y;
    if (op == 4u) return x > y;
    return x >= y;
}

void run_compare<T : __BuiltinArithmeticType>(
    StructuredBuffer<T> a,
    StructuredBuffer<uint> va,
    StructuredBuffer<T> b,
    StructuredBuffer<uint> vb,
    RWStructuredBuffer<uint> out_bits,
    uint w
) {
    uint base = w * 32u;
    if (base >= pc.n) return;
    uint vword_a = (pc.has_va != 0u) ? va[w] : 0xFFFFFFFFu;
    uint vword_b = (pc.has_vb != 0u) ? vb[w] : 0xFFFFFFFFu;
    uint valid_word = vword_a & vword_b;
    uint acc = 0u;
    uint lim = min(32u, pc.n - base);
    for (uint k = 0u; k < lim; ++k) {
        if (((valid_word >> k) & 1u) != 0u) {
            if (cmp_val<T>(a[base + k], b[base + k], pc.op)) {
                acc |= (1u << k);
            }
        }
    }
    out_bits[w] = acc;
}

[[vk::binding(4, 0)]] RWStructuredBuffer<uint> cmp_out_bits;

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_f32(uint3 tid : SV_DispatchThreadID) {
    run_compare<float>(bf32_a, bf32_va, bf32_b, bf32_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_f64(uint3 tid : SV_DispatchThreadID) {
    run_compare<double>(bf64_a, bf64_va, bf64_b, bf64_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_i32(uint3 tid : SV_DispatchThreadID) {
    run_compare<int>(bi32_a, bi32_va, bi32_b, bi32_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_i64(uint3 tid : SV_DispatchThreadID) {
    run_compare<int64_t>(bi64_a, bi64_va, bi64_b, bi64_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_u32(uint3 tid : SV_DispatchThreadID) {
    run_compare<uint>(bu32_a, bu32_va, bu32_b, bu32_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compare_u64(uint3 tid : SV_DispatchThreadID) {
    run_compare<uint64_t>(bu64_a, bu64_va, bu64_b, bu64_vb, cmp_out_bits, tid.x);
}

// ===========================================================================
// 2b. Word-wise validity mask clearing integer divide-by-zero slots (b == 0 -> null)
// Bindings: 0=a (unused), 1=va, 2=b, 3=vb, 4=out_v
// ===========================================================================
void run_validity_nonzero<T : __BuiltinArithmeticType>(
    StructuredBuffer<uint> va,
    StructuredBuffer<T> b,
    StructuredBuffer<uint> vb,
    RWStructuredBuffer<uint> out_v,
    uint w
) {
    uint base = w * 32u;
    if (base >= pc.n) return;
    uint vword_a = (pc.has_va != 0u) ? va[w] : 0xFFFFFFFFu;
    uint vword_b = (pc.has_vb != 0u) ? vb[w] : 0xFFFFFFFFu;
    uint valid_word = vword_a & vword_b;
    uint acc = 0u;
    uint lim = min(32u, pc.n - base);
    for (uint k = 0u; k < lim; ++k) {
        if (((valid_word >> k) & 1u) != 0u) {
            if (b[base + k] != T(0)) {
                acc |= (1u << k);
            }
        }
    }
    out_v[w] = acc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_nonzero_i32(uint3 tid : SV_DispatchThreadID) {
    run_validity_nonzero<int>(bi32_va, bi32_b, bi32_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_nonzero_i64(uint3 tid : SV_DispatchThreadID) {
    run_validity_nonzero<int64_t>(bi64_va, bi64_b, bi64_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_nonzero_u32(uint3 tid : SV_DispatchThreadID) {
    run_validity_nonzero<uint>(bu32_va, bu32_b, bu32_vb, cmp_out_bits, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_nonzero_u64(uint3 tid : SV_DispatchThreadID) {
    run_validity_nonzero<uint64_t>(bu64_va, bu64_b, bu64_vb, cmp_out_bits, tid.x);
}

// ===========================================================================
// 3. fill_null (bindings: 0=x, 1=vx, 2=scalar_buf[1], 3=out)
// ===========================================================================
void run_fill_null<T>(
    StructuredBuffer<T> x,
    StructuredBuffer<uint> vx,
    StructuredBuffer<T> fill_buf,
    RWStructuredBuffer<T> out,
    uint i
) {
    if (i >= pc.n) return;
    out[i] = bit_valid(vx, pc.has_va, i) ? x[i] : fill_buf[0];
}

[[vk::binding(3, 0)]] RWStructuredBuffer<float> fn_out_f32;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> fn_out_f64;
[[vk::binding(3, 0)]] RWStructuredBuffer<int> fn_out_i32;
[[vk::binding(3, 0)]] RWStructuredBuffer<int64_t> fn_out_i64;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> fn_out_u32;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint64_t> fn_out_u64;

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_f32(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<float>(bf32_a, bf32_va, bf32_b, fn_out_f32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_f64(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<double>(bf64_a, bf64_va, bf64_b, fn_out_f64, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_i32(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<int>(bi32_a, bi32_va, bi32_b, fn_out_i32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_i64(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<int64_t>(bi64_a, bi64_va, bi64_b, fn_out_i64, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_u32(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<uint>(bu32_a, bu32_va, bu32_b, fn_out_u32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fill_null_u64(uint3 tid : SV_DispatchThreadID) {
    run_fill_null<uint64_t>(bu64_a, bu64_va, bu64_b, fn_out_u64, tid.x);
}

// ===========================================================================
// 4. coalesce (bindings: 0=a, 1=va, 2=b, 3=out)
// ===========================================================================
void run_coalesce<T>(
    StructuredBuffer<T> a,
    StructuredBuffer<uint> va,
    StructuredBuffer<T> b,
    RWStructuredBuffer<T> out,
    uint i
) {
    if (i >= pc.n) return;
    out[i] = bit_valid(va, pc.has_va, i) ? a[i] : b[i];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_f32(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<float>(bf32_a, bf32_va, bf32_b, fn_out_f32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_f64(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<double>(bf64_a, bf64_va, bf64_b, fn_out_f64, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_i32(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<int>(bi32_a, bi32_va, bi32_b, fn_out_i32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_i64(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<int64_t>(bi64_a, bi64_va, bi64_b, fn_out_i64, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_u32(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<uint>(bu32_a, bu32_va, bu32_b, fn_out_u32, tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coalesce_u64(uint3 tid : SV_DispatchThreadID) {
    run_coalesce<uint64_t>(bu64_a, bu64_va, bu64_b, fn_out_u64, tid.x);
}

// ===========================================================================
// 5. Null-ignoring workgroup reductions (sum=0, min=1, max=2)
// Bindings: 0=x, 1=vx, 2=partial_val[num_wg], 3=partial_cnt[num_wg]
// Wave-size portable shared-memory tree reduction (256 threads).
// ===========================================================================
[[vk::binding(2, 0)]] RWStructuredBuffer<float> red_val_f32;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> red_val_f64;
[[vk::binding(2, 0)]] RWStructuredBuffer<int64_t> red_val_i64;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint64_t> red_val_u64;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> red_cnt;

groupshared double gs_d[256];
groupshared int64_t gs_i64[256];
groupshared uint64_t gs_u64[256];
groupshared uint gs_c[256];

double fmin_nonan(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return (a < b) ? a : b;
}

double fmax_nonan(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return (a > b) ? a : b;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_f32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint idx = gid.x * 256u + lid;
    uint c = 0u;
    double v = 0.0;
    if (idx < pc.n && bit_valid(bf32_va, pc.has_va, idx)) {
        v = double(bf32_a[idx]);
        c = 1u;
    }
    gs_d[lid] = v;
    gs_c[lid] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            uint ca = gs_c[lid];
            uint cb = gs_c[lid + s];
            double va = gs_d[lid];
            double vb = gs_d[lid + s];
            if (ca == 0u) {
                gs_d[lid] = vb;
            } else if (cb != 0u) {
                if (pc.op == 0u) gs_d[lid] = va + vb;
                else if (pc.op == 1u) gs_d[lid] = fmin_nonan(va, vb);
                else gs_d[lid] = fmax_nonan(va, vb);
            }
            gs_c[lid] = ca + cb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        red_val_f64[gid.x] = gs_d[0];
        red_cnt[gid.x] = gs_c[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_f64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint idx = gid.x * 256u + lid;
    uint c = 0u;
    double v = 0.0;
    if (idx < pc.n && bit_valid(bf64_va, pc.has_va, idx)) {
        v = bf64_a[idx];
        c = 1u;
    }
    gs_d[lid] = v;
    gs_c[lid] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            uint ca = gs_c[lid];
            uint cb = gs_c[lid + s];
            double va = gs_d[lid];
            double vb = gs_d[lid + s];
            if (ca == 0u) {
                gs_d[lid] = vb;
            } else if (cb != 0u) {
                if (pc.op == 0u) gs_d[lid] = va + vb;
                else if (pc.op == 1u) gs_d[lid] = fmin_nonan(va, vb);
                else gs_d[lid] = fmax_nonan(va, vb);
            }
            gs_c[lid] = ca + cb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        red_val_f64[gid.x] = gs_d[0];
        red_cnt[gid.x] = gs_c[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_i32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint idx = gid.x * 256u + lid;
    uint c = 0u;
    int64_t v = int64_t(0);
    if (idx < pc.n && bit_valid(bi32_va, pc.has_va, idx)) {
        v = int64_t(bi32_a[idx]);
        c = 1u;
    }
    gs_i64[lid] = v;
    gs_c[lid] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            uint ca = gs_c[lid];
            uint cb = gs_c[lid + s];
            int64_t va = gs_i64[lid];
            int64_t vb = gs_i64[lid + s];
            if (ca == 0u) {
                gs_i64[lid] = vb;
            } else if (cb != 0u) {
                if (pc.op == 0u) gs_i64[lid] = va + vb;
                else if (pc.op == 1u) gs_i64[lid] = (va < vb) ? va : vb;
                else gs_i64[lid] = (va > vb) ? va : vb;
            }
            gs_c[lid] = ca + cb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        red_val_i64[gid.x] = gs_i64[0];
        red_cnt[gid.x] = gs_c[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_i64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint idx = gid.x * 256u + lid;
    uint c = 0u;
    int64_t v = int64_t(0);
    if (idx < pc.n && bit_valid(bi64_va, pc.has_va, idx)) {
        v = bi64_a[idx];
        c = 1u;
    }
    gs_i64[lid] = v;
    gs_c[lid] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            uint ca = gs_c[lid];
            uint cb = gs_c[lid + s];
            int64_t va = gs_i64[lid];
            int64_t vb = gs_i64[lid + s];
            if (ca == 0u) {
                gs_i64[lid] = vb;
            } else if (cb != 0u) {
                if (pc.op == 0u) gs_i64[lid] = va + vb;
                else if (pc.op == 1u) gs_i64[lid] = (va < vb) ? va : vb;
                else gs_i64[lid] = (va > vb) ? va : vb;
            }
            gs_c[lid] = ca + cb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        red_val_i64[gid.x] = gs_i64[0];
        red_cnt[gid.x] = gs_c[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_u32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint idx = gid.x * 256u + lid;
    uint c = 0u;
    uint64_t v = uint64_t(0);
    if (idx < pc.n && bit_valid(bu32_va, pc.has_va, idx)) {
        v = uint64_t(bu32_a[idx]);
        c = 1u;
    }
    gs_u64[lid] = v;
    gs_c[lid] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            uint ca = gs_c[lid];
            uint cb = gs_c[lid + s];
            uint64_t va = gs_u64[lid];
            uint64_t vb = gs_u64[lid + s];
            if (ca == 0u) {
                gs_u64[lid] = vb;
            } else if (cb != 0u) {
                if (pc.op == 0u) gs_u64[lid] = va + vb;
                else if (pc.op == 1u) gs_u64[lid] = (va < vb) ? va : vb;
                else gs_u64[lid] = (va > vb) ? va : vb;
            }
            gs_c[lid] = ca + cb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        red_val_u64[gid.x] = gs_u64[0];
        red_cnt[gid.x] = gs_c[0];
    }
}

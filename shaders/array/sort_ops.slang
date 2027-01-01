// array/sort_ops.slang — Auxiliary GPU kernels for sort / unique / quantile / bincount /
// histogram / searchsorted / rankdata over 32-bit slots.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 48-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> In0;
[[vk::binding(1, 0)]] StructuredBuffer<uint> In1;
[[vk::binding(2, 0)]] StructuredBuffer<uint> In2;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> Out;

struct OpsPC {
    uint n;
    uint rows;
    uint row_len;
    uint method;
    uint side;
    uint use_counts;
    uint weighted;
    uint bins;
    uint omit_nan;
    float q;
    float lo;
    float hi;
};

[[vk::push_constant]]
ConstantBuffer<OpsPC> pc;

static const uint OPS_WG = 256u;

interface IKeyMap {
    static uint map(uint raw);
    static uint unmap(uint key);
}

struct KeyF32 : IKeyMap {
    static uint map(uint raw) {
        uint u = raw;
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    }
    static uint unmap(uint key) {
        return (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    }
}

// Equality-preserving float key map (-0.0 == +0.0) for unique / rank / searchsorted.
struct KeyF32Eq : IKeyMap {
    static uint map(uint raw) {
        uint u = raw;
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    }
    static uint unmap(uint key) {
        return (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    }
}

struct KeyI32 : IKeyMap {
    static uint map(uint raw) { return raw ^ 0x80000000u; }
    static uint unmap(uint key) { return key ^ 0x80000000u; }
}

struct KeyBool : IKeyMap {
    static uint map(uint raw) { return (asint(raw) != 0) ? 1u : 0u; }
    static uint unmap(uint key) { return (key != 0u) ? 1u : 0u; }
}

// Map raw 32-bit slots to order-preserving sortable uint32 keys.
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void map_keys<TKey : IKeyMap>(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[i] = TKey::map(In0[i]);
    }
}

// Initialize per-row payload indices: Out[i] = i % row_len.
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void init_iota(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[i] = (pc.row_len != 0u) ? (i % pc.row_len) : i;
    }
}

[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void searchsorted<TKey : IKeyMap>(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint n_a = pc.row_len;
    uint key = TKey::map(In1[i]);
    uint lo = 0u;
    uint hi = n_a;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint k = TKey::map(In0[mid]);
        bool move_lo = (pc.side == 0u) ? (k < key) : (k <= key);
        if (move_lo) lo = mid + 1u;
        else hi = mid;
    }
    Out[i] = lo;
}

[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void gather_u32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[i] = In0[In1[i]];
    }
}

[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void scatter_u32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[In1[i]] = In0[i];
    }
}

// 1 at group starts (row start or key[i] != key[i-1]), else 0.
// pc.row_len == 0 treats the whole buffer as one row.
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void adjacent_flags(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        uint row_start = (pc.row_len != 0u) ? (i % pc.row_len) : i;
        Out[i] = (row_start == 0u || In0[i] != In0[i - 1u]) ? 1u : 0u;
    }
}

// Compact sorted mapped keys using inclusive rank (cumsum of adjacent flags).
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void compact_unique<TKey : IKeyMap>(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (i == 0u || In1[i] != In1[i - 1u]) {
        Out[In1[i] - 1u] = TKey::unmap(In0[i]);
    }
}

// Count elements per unique id (Out must be zero-initialized).
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void unique_counts(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        InterlockedAdd(Out[In0[i] - 1u], 1u);
    }
}

[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void unique_first_indices(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (i == 0u || In0[i] != In0[i - 1u]) {
        Out[In0[i] - 1u] = In1[i];
    }
}

// inverse[original_index] = unique_id
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void scatter_inverse(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[In0[i]] = In1[i] - 1u;
    }
}

// Assign scipy-style ranks into original positions.
// In0 = mapped sorted keys, In1 = sorted row-local original indices,
// In2 = dense group prefix (only for method == 4).
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void rank_assign(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.rows * pc.row_len;
    uint idx = tid.x;
    if (idx >= total) return;
    uint row = idx / pc.row_len;
    uint pos = idx % pc.row_len;
    uint valid = pc.n;
    if (pos >= valid) return;
    uint base = row * pc.row_len;
    uint key = In0[base + pos];
    // NaNs map to the canonical high key and sort after every finite/inf value.
    // For nan_policy="omit", leave those output slots as NaN (pre-filled by the host).
    if (pc.omit_nan != 0u && key == 0xFFC00000u) return;
    uint lo = 0u;
    uint hi = valid;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (In0[base + mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    uint first = lo;
    lo = 0u;
    hi = valid;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (In0[base + mid] <= key) lo = mid + 1u;
        else hi = mid;
    }
    uint last_excl = lo;
    float rank;
    if (pc.method == 0u) {
        rank = (float(first + 1u) + float(last_excl)) * 0.5f;
    } else if (pc.method == 1u) {
        rank = float(first + 1u);
    } else if (pc.method == 2u) {
        rank = float(last_excl);
    } else if (pc.method == 3u) {
        rank = float(pos + 1u);
    } else {
        rank = float(asint(In2[base + pos]));
    }
    uint orig = In1[base + pos];
    Out[base + orig] = asuint(rank);
}

// Compute quantile along rows: In0 sorted float32 values [rows, length],
// In1 per-row valid counts (used when pc.use_counts != 0), Out float32 [rows].
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void quantile_rows(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= pc.rows) return;
    uint n = (pc.use_counts != 0u) ? In1[row] : pc.row_len;
    if (n == 0u) {
        Out[row] = asuint(asfloat(0x7FC00000u));
        return;
    }
    uint base = row * pc.row_len;
    if (pc.use_counts == 0u && isnan(asfloat(In0[base + n - 1u]))) {
        Out[row] = asuint(asfloat(0x7FC00000u));
        return;
    }
    float nf = float(n);
    float q = pc.q;
    uint method = pc.method;
    float lo_f = 0.0f;
    float hi_f = 0.0f;
    float gamma = 0.0f;
    bool discrete = false;
    float idx_f = 0.0f;

    if (method == 0u || method == 5u) {
        // linear / median (continuous linear interpolation at 0.5 for median)
        float qq = (method == 5u) ? 0.5f : q;
        float vp = (nf - 1.0f) * qq;
        if (vp < 0.0f) { lo_f = 0.0f; hi_f = 0.0f; }
        else if (vp >= nf - 1.0f) { lo_f = nf - 1.0f; hi_f = nf - 1.0f; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0f; gamma = vp - lo_f; }
    } else if (method == 1u) {
        // lower
        discrete = true;
        idx_f = floor((nf - 1.0f) * q);
    } else if (method == 2u) {
        // higher
        discrete = true;
        idx_f = ceil((nf - 1.0f) * q);
    } else if (method == 3u) {
        // midpoint
        float b = (nf - 1.0f) * q;
        float fl = floor(b);
        float ce = ceil(b);
        float vp = 0.5f * (fl + ce);
        if (vp < 0.0f) { lo_f = 0.0f; hi_f = 0.0f; }
        else if (vp >= nf - 1.0f) { lo_f = nf - 1.0f; hi_f = nf - 1.0f; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0f; gamma = (fl == ce) ? 0.0f : 0.5f; }
    } else if (method == 4u) {
        // nearest (ties to even index, matching NumPy's np.around)
        float vp = (nf - 1.0f) * q;
        float base_idx = floor(vp);
        float frac_idx = vp - base_idx;
        float near_idx;
        if (frac_idx < 0.5f) near_idx = base_idx;
        else if (frac_idx > 0.5f) near_idx = base_idx + 1.0f;
        else near_idx = ((uint(base_idx) & 1u) == 0u) ? base_idx : base_idx + 1.0f;
        discrete = true;
        idx_f = near_idx;
    } else if (method == 6u) {
        // inverted_cdf
        float v = nf * q - 1.0f;
        float fl = floor(v);
        float frac = v - fl;
        discrete = true;
        idx_f = (frac == 0.0f) ? fl : fl + 1.0f;
    } else if (method == 7u) {
        // averaged_inverted_cdf
        float vp = nf * q - 1.0f;
        if (vp < 0.0f) { lo_f = 0.0f; hi_f = 0.0f; }
        else if (vp >= nf - 1.0f) { lo_f = nf - 1.0f; hi_f = nf - 1.0f; }
        else {
            lo_f = floor(vp); hi_f = lo_f + 1.0f;
            float frac_v = vp - lo_f;
            gamma = (frac_v == 0.0f) ? 0.5f : 1.0f;
        }
    } else if (method == 8u) {
        // closest_observation (ties to even order statistic)
        float v = nf * q - 1.5f;
        float fl = floor(v);
        float frac = v - fl;
        int fi = int(fl);
        bool odd = ((fi < 0 ? -fi : fi) & 1) == 1;
        discrete = true;
        idx_f = (frac == 0.0f && odd) ? fl : fl + 1.0f;
    } else {
        // continuous Hyndman-Fan types 4,5,6,8,9
        float vp;
        if (method == 9u) vp = nf * q - 1.0f;
        else if (method == 10u) vp = nf * q - 0.5f;
        else if (method == 11u) vp = (nf + 1.0f) * q - 1.0f;
        else if (method == 12u) vp = nf * q + (1.0f + q) / 3.0f - 1.0f;
        else vp = nf * q + (3.0f + 2.0f * q) / 8.0f - 1.0f;
        if (vp < 0.0f) { lo_f = 0.0f; hi_f = 0.0f; }
        else if (vp >= nf - 1.0f) { lo_f = nf - 1.0f; hi_f = nf - 1.0f; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0f; gamma = vp - lo_f; }
    }

    uint lo;
    uint hi;
    if (discrete) {
        if (idx_f < 0.0f) idx_f = 0.0f;
        if (idx_f >= nf) idx_f = nf - 1.0f;
        lo = uint(idx_f);
        hi = lo;
    } else {
        if (lo_f < 0.0f) lo_f = 0.0f;
        if (lo_f >= nf) lo_f = nf - 1.0f;
        if (hi_f < 0.0f) hi_f = 0.0f;
        if (hi_f >= nf) hi_f = nf - 1.0f;
        lo = uint(lo_f);
        hi = uint(hi_f);
    }
    float x0 = asfloat(In0[base + lo]);
    float x1 = asfloat(In0[base + hi]);
    float val;
    if (method == 5u) {
        val = (lo == hi || gamma == 0.0f) ? x0 : (0.5f * (x0 + x1));
    } else {
        val = x0 + (x1 - x0) * gamma;
    }
    Out[row] = asuint(val);
}

// Unweighted integer bincount or weighted float32 bincount (CAS loop atomic add).
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void bincount_kernel(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint bin = uint(asint(In0[i]));
    if (pc.weighted == 0u) {
        InterlockedAdd(Out[bin], 1u);
    } else {
        float w = asfloat(In1[i]);
        uint old = Out[bin];
        while (true) {
            uint next = asuint(asfloat(old) + w);
            uint prev;
            InterlockedCompareExchange(Out[bin], old, next, prev);
            if (prev == old) break;
            old = prev;
        }
    }
}

// Nonuniform (or precomputed uniform) edge histogram: In2 holds float32 bin edges [bins+1].
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void histogram_edges_kernel(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float x = asfloat(In0[i]);
    if (isnan(x)) return;
    uint nb = pc.bins;
    float first_edge = asfloat(In2[0]);
    float last_edge = asfloat(In2[nb]);
    if (x < first_edge || x > last_edge) return;
    uint lo = 0u;
    uint hi = nb + 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (asfloat(In2[mid]) <= x) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return;
    uint bin = lo - 1u;
    if (bin >= nb) bin = nb - 1u;
    if (pc.weighted == 0u) {
        InterlockedAdd(Out[bin], 1u);
    } else {
        float w = asfloat(In1[i]);
        uint old = Out[bin];
        while (true) {
            uint next = asuint(asfloat(old) + w);
            uint prev;
            InterlockedCompareExchange(Out[bin], old, next, prev);
            if (prev == old) break;
            old = prev;
        }
    }
}

// Uniform-bin histogram; weighted variant uses the same CAS float atomic add.
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void histogram_kernel(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float x = asfloat(In0[i]);
    if (!(x >= pc.lo && x <= pc.hi)) return;
    uint bin;
    if (x == pc.hi) {
        bin = pc.bins - 1u;
    } else {
        float t = (x - pc.lo) / (pc.hi - pc.lo);
        bin = uint(t * float(pc.bins));
        if (bin >= pc.bins) bin = pc.bins - 1u;
    }
    if (pc.weighted == 0u) {
        InterlockedAdd(Out[bin], 1u);
    } else {
        float w = asfloat(In1[i]);
        uint old = Out[bin];
        while (true) {
            uint next = asuint(asfloat(old) + w);
            uint prev;
            InterlockedCompareExchange(Out[bin], old, next, prev);
            if (prev == old) break;
            old = prev;
        }
    }
}

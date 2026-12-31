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
    float vp = pc.q * float(n - 1u);
    uint lo = uint(floor(vp));
    if (lo >= n) lo = n - 1u;
    uint hi = (lo + 1u < n) ? (lo + 1u) : lo;
    float frac = vp - float(lo);
    float x0 = asfloat(In0[base + lo]);
    float x1 = asfloat(In0[base + hi]);
    float val;
    if (pc.method == 0u) {
        val = x0 + (x1 - x0) * frac;
    } else if (pc.method == 1u) {
        val = x0;
    } else if (pc.method == 2u) {
        val = x1;
    } else if (pc.method == 3u) {
        val = 0.5f * (x0 + x1);
    } else if (pc.method == 5u) {
        // NumPy median(): a[n/2] when odd (frac==0), 0.5*(x0+x1) when even.
        val = (frac == 0.0f) ? x0 : (0.5f * (x0 + x1));
    } else {
        // NumPy's nearest method rounds half-way cases to the nearest even index.
        float base_idx = floor(vp);
        float frac_idx = vp - base_idx;
        uint near_idx;
        if (frac_idx < 0.5f) {
            near_idx = uint(base_idx);
        } else if (frac_idx > 0.5f) {
            near_idx = uint(base_idx + 1.0f);
        } else {
            near_idx = ((uint(base_idx) & 1u) == 0u) ? uint(base_idx) : uint(base_idx + 1u);
        }
        if (near_idx >= n) near_idx = n - 1u;
        val = asfloat(In0[base + near_idx]);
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

// array/rank_ops_f64.slang — Capability-gated float64 searchsorted, index gather,
// key mapping, adjacent-row flags, and rank assignment.
// Raw byte-address bindings support mixed f64/uint32/uint64 buffers in one ABI:
// set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct RankPC64 {
    uint n;
    uint rows;
    uint row_len;
    uint method;
    uint side;
    uint omit_nan;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<RankPC64> pc;

static const uint RANK_WG = 256u;

uint load_u32(ByteAddressBuffer b, uint idx) {
    return b.Load(idx * 4u);
}

uint64_t load_u64(ByteAddressBuffer b, uint idx) {
    uint2 v = b.Load2(idx * 8u);
    return uint64_t(v.x) | (uint64_t(v.y) << 32u);
}

void store_u64(RWByteAddressBuffer b, uint idx, uint64_t v) {
    b.Store2(idx * 8u, uint2(uint(v), uint(v >> 32u)));
}

double load_f64(ByteAddressBuffer b, uint idx) {
    return bit_cast<double>(load_u64(b, idx));
}

void store_f64(RWByteAddressBuffer b, uint idx, double v) {
    store_u64(b, idx, bit_cast<uint64_t>(v));
}

// Equality-preserving order key (-0.0 == +0.0, all NaNs canonicalized above +inf).
static uint64_t map_key_f64(double raw) {
    uint64_t u = bit_cast<uint64_t>(raw);
    if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) return 0xFFF8000000000000ULL;
    if (u == 0x8000000000000000ULL) u = 0ULL;
    return (u & 0x8000000000000000ULL) ? ~u : (u ^ 0x8000000000000000ULL);
}

[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void map_keys_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        store_u64(Out, i, map_key_f64(load_f64(In0, i)));
    }
}

[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void adjacent_flags_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint row_start = (pc.row_len != 0u) ? (i % pc.row_len) : i;
    uint flag = 1u;
    if (row_start != 0u) {
        uint64_t cur = load_u64(In0, i);
        uint64_t prev = load_u64(In0, i - 1u);
        flag = (cur != prev) ? 1u : 0u;
    }
    Out.Store(i * 4u, flag);
}

[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void gather_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint src = load_u32(In1, i);
    store_u64(Out, i, load_u64(In0, src));
}

[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void searchsorted_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint n_a = pc.row_len;
    uint64_t key = map_key_f64(load_f64(In1, i));
    uint lo = 0u;
    uint hi = n_a;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint64_t k = map_key_f64(load_f64(In0, mid));
        bool move_lo = (pc.side == 0u) ? (k < key) : (k <= key);
        if (move_lo) lo = mid + 1u;
        else hi = mid;
    }
    Out.Store(i * 4u, lo);
}

[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void rank_assign_f64(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.rows * pc.row_len;
    uint idx = tid.x;
    if (idx >= total) return;
    uint row = idx / pc.row_len;
    uint pos = idx % pc.row_len;
    uint valid = pc.n;
    if (pos >= valid) return;
    uint base = row * pc.row_len;
    uint64_t key = load_u64(In0, base + pos);
    if (pc.omit_nan != 0u && key == 0xFFF8000000000000ULL) return;
    uint lo = 0u;
    uint hi = valid;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (load_u64(In0, base + mid) < key) lo = mid + 1u;
        else hi = mid;
    }
    uint first = lo;
    lo = 0u;
    hi = valid;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (load_u64(In0, base + mid) <= key) lo = mid + 1u;
        else hi = mid;
    }
    uint last_excl = lo;
    double rank;
    if (pc.method == 0u) {
        rank = (double(first + 1u) + double(last_excl)) * 0.5lf;
    } else if (pc.method == 1u) {
        rank = double(first + 1u);
    } else if (pc.method == 2u) {
        rank = double(last_excl);
    } else if (pc.method == 3u) {
        rank = double(pos + 1u);
    } else {
        rank = double(asint(load_u32(In2, base + pos)));
    }
    uint orig = load_u32(In1, base + pos);
    store_f64(Out, base + orig, rank);
}

static int _find_hist_bin_f64(double x, uint nb) {
    if (isnan(x)) return -1;
    double first_edge = load_f64(In2, 0u);
    double last_edge = load_f64(In2, nb);
    if (x < first_edge || x > last_edge) return -1;
    uint lo = 0u;
    uint hi = nb + 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (load_f64(In2, mid) <= x) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return -1;
    uint bin = lo - 1u;
    if (bin >= nb) bin = nb - 1u;
    return int(bin);
}

// Unweighted float64 edge histogram: In0 values [n], In2 float64 edges [row_len+1], Out int32 bins [row_len].
[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void histogram_edges_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int bin = _find_hist_bin_f64(load_f64(In0, i), pc.row_len);
    if (bin >= 0) {
        Out.InterlockedAdd(uint(bin) * 4u, 1u);
    }
}

// Maps each float64 element to int32 bin id in [0, row_len), or -1 for out-of-range/NaN.
[shader("compute")]
[numthreads(RANK_WG, 1, 1)]
void histogram_bin_ids_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int bin = _find_hist_bin_f64(load_f64(In0, i), pc.row_len);
    Out.Store(i * 4u, asuint(bin));
}

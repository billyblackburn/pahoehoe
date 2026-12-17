// shaders/arrow/profile.slang
// Single-pass GPU numeric profiling (Chan's parallel Welford mean/M2, min/max,
// sum, valid/NaN/Inf/zero/neg counts) + shared-memory GPU histogram.
// Wave-size portable (256-thread shared-memory tree reduction).

struct ProfilePush {
    uint n;
    uint has_v;
    uint num_bins;
    uint _pad;
};

[[vk::push_constant]] ConstantBuffer<ProfilePush> pc;

// Per-workgroup partial stats (64 bytes, 8-byte aligned, zero padding)
struct GroupStats {
    double sum;
    double mean;
    double m2;
    double min_val;
    double max_val;
    uint valid_count;
    uint finite_count;
    uint nan_count;
    uint inf_count;
    uint zero_count;
    uint neg_count;
};

bool bit_valid(StructuredBuffer<uint> bitmap, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bitmap[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

bool is_nan_d(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t exp_bits = (bits >> 52u) & uint64_t(0x7FFULL);
    uint64_t mant = bits & uint64_t(0x000FFFFFFFFFFFFFULL);
    return (exp_bits == uint64_t(0x7FFULL)) && (mant != uint64_t(0ULL));
}

bool is_inf_d(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t exp_bits = (bits >> 52u) & uint64_t(0x7FFULL);
    uint64_t mant = bits & uint64_t(0x000FFFFFFFFFFFFFULL);
    return (exp_bits == uint64_t(0x7FFULL)) && (mant == uint64_t(0ULL));
}

GroupStats empty_stats() {
    GroupStats s;
    s.sum = 0.0;
    s.mean = 0.0;
    s.m2 = 0.0;
    s.min_val = 0.0;
    s.max_val = 0.0;
    s.valid_count = 0u;
    s.finite_count = 0u;
    s.nan_count = 0u;
    s.inf_count = 0u;
    s.zero_count = 0u;
    s.neg_count = 0u;
    return s;
}

GroupStats make_leaf(double x) {
    GroupStats s = empty_stats();
    s.valid_count = 1u;
    if (is_nan_d(x)) {
        s.nan_count = 1u;
        return s;
    }
    if (is_inf_d(x)) {
        s.inf_count = 1u;
        s.min_val = x;
        s.max_val = x;
        s.sum = x;
        if (x < 0.0) s.neg_count = 1u;
        return s;
    }
    s.finite_count = 1u;
    s.sum = x;
    s.mean = x;
    s.m2 = 0.0;
    s.min_val = x;
    s.max_val = x;
    if (x == 0.0) s.zero_count = 1u;
    if (x < 0.0) s.neg_count = 1u;
    return s;
}

GroupStats merge_stats(GroupStats a, GroupStats b) {
    if (a.valid_count == 0u) return b;
    if (b.valid_count == 0u) return a;

    GroupStats out = empty_stats();
    out.valid_count = a.valid_count + b.valid_count;
    out.nan_count = a.nan_count + b.nan_count;
    out.inf_count = a.inf_count + b.inf_count;
    out.zero_count = a.zero_count + b.zero_count;
    out.neg_count = a.neg_count + b.neg_count;

    uint non_nan_a = a.valid_count - a.nan_count;
    uint non_nan_b = b.valid_count - b.nan_count;
    if (non_nan_a == 0u) {
        out.min_val = b.min_val;
        out.max_val = b.max_val;
        out.sum = b.sum;
    } else if (non_nan_b == 0u) {
        out.min_val = a.min_val;
        out.max_val = a.max_val;
        out.sum = a.sum;
    } else {
        out.min_val = (a.min_val < b.min_val) ? a.min_val : b.min_val;
        out.max_val = (a.max_val > b.max_val) ? a.max_val : b.max_val;
        out.sum = a.sum + b.sum;
    }

    // Chan's parallel Welford merge over finite values
    uint fa = a.finite_count;
    uint fb = b.finite_count;
    out.finite_count = fa + fb;
    if (fa == 0u) {
        out.mean = b.mean;
        out.m2 = b.m2;
    } else if (fb == 0u) {
        out.mean = a.mean;
        out.m2 = a.m2;
    } else {
        double da = double(fa);
        double db = double(fb);
        double n_ab = da + db;
        double delta = b.mean - a.mean;
        out.mean = a.mean + delta * (db / n_ab);
        out.m2 = a.m2 + b.m2 + delta * delta * (da * db / n_ab);
    }
    return out;
}

groupshared GroupStats gs_stats[256];

void finish_group(uint lid, uint wg_id, GroupStats leaf, RWStructuredBuffer<GroupStats> out_buf) {
    gs_stats[lid] = leaf;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gs_stats[lid] = merge_stats(gs_stats[lid], gs_stats[lid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        out_buf[wg_id] = gs_stats[0];
    }
}

[[vk::binding(0, 0)]] StructuredBuffer<float> in_f32;
[[vk::binding(0, 0)]] StructuredBuffer<double> in_f64;
[[vk::binding(0, 0)]] StructuredBuffer<int> in_i32;
[[vk::binding(0, 0)]] StructuredBuffer<int64_t> in_i64;
[[vk::binding(0, 0)]] StructuredBuffer<uint> in_u32;
[[vk::binding(1, 0)]] StructuredBuffer<uint> in_val;
[[vk::binding(2, 0)]] RWStructuredBuffer<GroupStats> out_stats;

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_stats_f32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    GroupStats leaf = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? make_leaf(double(in_f32[idx])) : empty_stats();
    finish_group(ltid.x, gid.x, leaf, out_stats);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_stats_f64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    GroupStats leaf = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? make_leaf(in_f64[idx]) : empty_stats();
    finish_group(ltid.x, gid.x, leaf, out_stats);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_stats_i32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    GroupStats leaf = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? make_leaf(double(in_i32[idx])) : empty_stats();
    finish_group(ltid.x, gid.x, leaf, out_stats);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_stats_i64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    GroupStats leaf = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? make_leaf(double(in_i64[idx])) : empty_stats();
    finish_group(ltid.x, gid.x, leaf, out_stats);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_stats_u32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    GroupStats leaf = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? make_leaf(double(in_u32[idx])) : empty_stats();
    finish_group(ltid.x, gid.x, leaf, out_stats);
}

// ===========================================================================
// Shared-memory GPU histogram (bindings: 0=x, 1=val, 2=bounds[2]={lo, hi}, 3=hist[num_bins])
// ===========================================================================
[[vk::binding(2, 0)]] StructuredBuffer<double> hist_bounds;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> out_hist;

groupshared uint gs_hist[256];

void run_hist_val(uint lid, uint has_elem, double x) {
    uint nb = min(pc.num_bins, 256u);
    if (lid < nb) gs_hist[lid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (has_elem != 0u && !is_nan_d(x) && !is_inf_d(x)) {
        double lo = hist_bounds[0];
        double hi = hist_bounds[1];
        double span = hi - lo;
        uint bin = 0u;
        if (span > 0.0) {
            double t = (x - lo) / span;
            if (t <= 0.0) bin = 0u;
            else if (t >= 1.0) bin = nb - 1u;
            else bin = min(nb - 1u, uint(t * double(nb)));
        }
        InterlockedAdd(gs_hist[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid < nb && gs_hist[lid] > 0u) {
        InterlockedAdd(out_hist[lid], gs_hist[lid]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_hist_f32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    uint ok = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? 1u : 0u;
    double x = (ok != 0u) ? double(in_f32[idx]) : 0.0;
    run_hist_val(ltid.x, ok, x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_hist_f64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    uint ok = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? 1u : 0u;
    double x = (ok != 0u) ? in_f64[idx] : 0.0;
    run_hist_val(ltid.x, ok, x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_hist_i32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    uint ok = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? 1u : 0u;
    double x = (ok != 0u) ? double(in_i32[idx]) : 0.0;
    run_hist_val(ltid.x, ok, x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_hist_i64(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    uint ok = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? 1u : 0u;
    double x = (ok != 0u) ? double(in_i64[idx]) : 0.0;
    run_hist_val(ltid.x, ok, x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void profile_hist_u32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = gid.x * 256u + ltid.x;
    uint ok = (idx < pc.n && bit_valid(in_val, pc.has_v, idx)) ? 1u : 0u;
    double x = (ok != 0u) ? double(in_u32[idx]) : 0.0;
    run_hist_val(ltid.x, ok, x);
}

// array/sort_ops_f64.slang — Capability-gated float64 auxiliary kernels for quantiles.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> In0;
[[vk::binding(1, 0)]] StructuredBuffer<uint> In1;
[[vk::binding(2, 0)]] StructuredBuffer<uint> In2;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> Out;

struct QuantilePC64 {
    uint rows;
    uint row_len;
    uint method;
    uint nan_aware;
    uint out_offset;
    uint pad0;
    double q;
};

[[vk::push_constant]]
ConstantBuffer<QuantilePC64> pc;

static const uint OPS_WG = 256u;

static bool _q64_is_nan_bits(uint64_t u) {
    return (u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

// Compute quantile along rows: In0 sorted float64 values [rows, row_len],
// Out float64 with each row written at pc.out_offset + row.
// When pc.nan_aware != 0, trailing canonical NaNs in each sorted row are excluded.
[shader("compute")]
[numthreads(OPS_WG, 1, 1)]
void quantile_rows_f64(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= pc.rows) return;
    uint base = row * pc.row_len;
    uint n = pc.row_len;
    if (pc.nan_aware != 0u) {
        while (n > 0u) {
            uint64_t bits = bit_cast<uint64_t>(In0[base + n - 1u]);
            if (_q64_is_nan_bits(bits)) n -= 1u;
            else break;
        }
    }
    if (n == 0u) {
        Out[pc.out_offset + row] = bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
        return;
    }
    if (pc.nan_aware == 0u && _q64_is_nan_bits(bit_cast<uint64_t>(In0[base + n - 1u]))) {
        Out[pc.out_offset + row] = bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
        return;
    }
    double nf = double(n);
    double q = pc.q;
    uint method = pc.method;
    double lo_f = 0.0;
    double hi_f = 0.0;
    double gamma = 0.0;
    bool discrete = false;
    double idx_f = 0.0;

    if (method == 0u || method == 5u) {
        double qq = (method == 5u) ? 0.5 : q;
        double vp = (nf - 1.0) * qq;
        if (vp < 0.0) { lo_f = 0.0; hi_f = 0.0; }
        else if (vp >= nf - 1.0) { lo_f = nf - 1.0; hi_f = nf - 1.0; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0; gamma = vp - lo_f; }
    } else if (method == 1u) {
        discrete = true;
        idx_f = floor((nf - 1.0) * q);
    } else if (method == 2u) {
        discrete = true;
        idx_f = ceil((nf - 1.0) * q);
    } else if (method == 3u) {
        double b = (nf - 1.0) * q;
        double fl = floor(b);
        double ce = ceil(b);
        double vp = 0.5 * (fl + ce);
        if (vp < 0.0) { lo_f = 0.0; hi_f = 0.0; }
        else if (vp >= nf - 1.0) { lo_f = nf - 1.0; hi_f = nf - 1.0; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0; gamma = (fl == ce) ? 0.0 : 0.5; }
    } else if (method == 4u) {
        double vp = (nf - 1.0) * q;
        double base_idx = floor(vp);
        double frac_idx = vp - base_idx;
        double near_idx;
        if (frac_idx < 0.5) near_idx = base_idx;
        else if (frac_idx > 0.5) near_idx = base_idx + 1.0;
        else near_idx = ((uint(base_idx) & 1u) == 0u) ? base_idx : base_idx + 1.0;
        discrete = true;
        idx_f = near_idx;
    } else if (method == 6u) {
        double v = nf * q - 1.0;
        double fl = floor(v);
        double frac = v - fl;
        discrete = true;
        idx_f = (frac == 0.0) ? fl : fl + 1.0;
    } else if (method == 7u) {
        double vp = nf * q - 1.0;
        if (vp < 0.0) { lo_f = 0.0; hi_f = 0.0; }
        else if (vp >= nf - 1.0) { lo_f = nf - 1.0; hi_f = nf - 1.0; }
        else {
            lo_f = floor(vp); hi_f = lo_f + 1.0;
            double frac_v = vp - lo_f;
            gamma = (frac_v == 0.0) ? 0.5 : 1.0;
        }
    } else if (method == 8u) {
        double v = nf * q - 1.5;
        double fl = floor(v);
        double frac = v - fl;
        int fi = int(fl);
        bool odd = ((fi < 0 ? -fi : fi) & 1) == 1;
        discrete = true;
        idx_f = (frac == 0.0 && odd) ? fl : fl + 1.0;
    } else {
        double vp;
        if (method == 9u) vp = nf * q - 1.0;
        else if (method == 10u) vp = nf * q - 0.5;
        else if (method == 11u) vp = (nf + 1.0) * q - 1.0;
        else if (method == 12u) vp = nf * q + (1.0 + q) / 3.0 - 1.0;
        else vp = nf * q + (3.0 + 2.0 * q) / 8.0 - 1.0;
        if (vp < 0.0) { lo_f = 0.0; hi_f = 0.0; }
        else if (vp >= nf - 1.0) { lo_f = nf - 1.0; hi_f = nf - 1.0; }
        else { lo_f = floor(vp); hi_f = lo_f + 1.0; gamma = vp - lo_f; }
    }

    uint lo;
    uint hi;
    if (discrete) {
        if (idx_f < 0.0) idx_f = 0.0;
        if (idx_f >= nf) idx_f = nf - 1.0;
        lo = uint(idx_f);
        hi = lo;
    } else {
        if (lo_f < 0.0) lo_f = 0.0;
        if (lo_f >= nf) lo_f = nf - 1.0;
        if (hi_f < 0.0) hi_f = 0.0;
        if (hi_f >= nf) hi_f = nf - 1.0;
        lo = uint(lo_f);
        hi = uint(hi_f);
    }
    double x0 = In0[base + lo];
    double x1 = In0[base + hi];
    double val;
    if (method == 5u) {
        val = (lo == hi || gamma == 0.0) ? x0 : (0.5 * (x0 + x1));
    } else {
        val = x0 + (x1 - x0) * gamma;
    }
    Out[pc.out_offset + row] = val;
}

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
    double vp = pc.q * double(n - 1u);
    uint lo = uint(floor(vp));
    if (lo >= n) lo = n - 1u;
    uint hi = (lo + 1u < n) ? (lo + 1u) : lo;
    double frac = vp - double(lo);
    double x0 = In0[base + lo];
    double x1 = In0[base + hi];
    double val;
    if (pc.method == 0u) {
        val = x0 + (x1 - x0) * frac;
    } else if (pc.method == 1u) {
        val = x0;
    } else if (pc.method == 2u) {
        val = x1;
    } else if (pc.method == 3u) {
        val = 0.5lf * (x0 + x1);
    } else if (pc.method == 5u) {
        // NumPy median(): a[n/2] when odd (frac==0), 0.5*(x0+x1) when even.
        val = (frac == 0.0lf) ? x0 : (0.5lf * (x0 + x1));
    } else {
        // NumPy's nearest method rounds half-way cases to the nearest even index.
        double base_idx = floor(vp);
        double frac_idx = vp - base_idx;
        uint near_idx;
        if (frac_idx < 0.5lf) {
            near_idx = uint(base_idx);
        } else if (frac_idx > 0.5lf) {
            near_idx = uint(base_idx + 1.0lf);
        } else {
            near_idx = ((uint(base_idx) & 1u) == 0u) ? uint(base_idx) : uint(base_idx + 1u);
        }
        if (near_idx >= n) near_idx = n - 1u;
        val = In0[base + near_idx];
    }
    Out[pc.out_offset + row] = val;
}

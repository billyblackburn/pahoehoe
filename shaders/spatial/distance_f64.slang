// shaders/spatial/distance_f64.slang — Capability-gated float64 32x32 register-tiled
// pairwise distance and squareform kernels. Uses pure IEEE-754 double ops only
// (never 64-bit SPIR-V transcendentals that crash Mesa RADV ACO).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] RWByteAddressBuffer Out0;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out1;

struct DistPC {
    uint M;
    uint N;
    uint D;
    uint flags;
    float p;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<DistPC> pc;

static double load_f64(ByteAddressBuffer b, uint idx) {
    uint2 u = b.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}

static void store_f64(RWByteAddressBuffer b, uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

static const uint BM64 = 32u;
static const uint BN64 = 32u;
static const uint BK64 = 8u;

groupshared double tileX64[BK64][33]; // +1 padding eliminates bank conflicts
groupshared double tileY64[BK64][33];

interface IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b);
    static double2 finalize(double2 acc);
}

struct MetricEuclidean64 : IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b) {
        double dx = a - b.x;
        double dy = a - b.y;
        return double2(fma(dx, dx, acc.x), fma(dy, dy, acc.y));
    }
    static double2 finalize(double2 acc) {
        return double2(sqrt(max(acc.x, 0.0lf)), sqrt(max(acc.y, 0.0lf)));
    }
}

struct MetricSqEuclidean64 : IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b) {
        double dx = a - b.x;
        double dy = a - b.y;
        return double2(fma(dx, dx, acc.x), fma(dy, dy, acc.y));
    }
    static double2 finalize(double2 acc) {
        return double2(max(acc.x, 0.0lf), max(acc.y, 0.0lf));
    }
}

struct MetricCityblock64 : IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b) {
        return double2(acc.x + abs(a - b.x), acc.y + abs(a - b.y));
    }
    static double2 finalize(double2 acc) {
        return acc;
    }
}

struct MetricChebyshev64 : IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b) {
        return double2(max(acc.x, abs(a - b.x)), max(acc.y, abs(a - b.y)));
    }
    static double2 finalize(double2 acc) {
        return acc;
    }
}

struct MetricDot64 : IDistMetric64 {
    static double2 step(double2 acc, double a, double2 b) {
        return double2(fma(a, b.x, acc.x), fma(a, b.y, acc.y));
    }
    static double2 finalize(double2 acc) {
        return acc;
    }
}

void run_cdist_f64<Metric : IDistMetric64>(uint3 gid, uint3 lid) {
    uint M = pc.M;
    uint N = pc.N;
    uint D = pc.D;

    uint block_row = gid.y * BM64;
    uint block_col = gid.x * BN64;

    double2 c0 = double2(0.0lf, 0.0lf);
    double2 c1 = double2(0.0lf, 0.0lf);
    double2 c2 = double2(0.0lf, 0.0lf);
    double2 c3 = double2(0.0lf, 0.0lf);

    // 16x8 = 128 threads cooperatively load 32x8 tiles (2 elements each per matrix).
    uint t_id = lid.y * 16u + lid.x;
    uint k_l = t_id & 7u;
    uint m_l0 = t_id >> 3u;
    uint m_l1 = m_l0 + 16u;

    uint r_base = lid.y * 4u;
    uint c_base = lid.x * 2u;

    uint num_tiles = (D + BK64 - 1u) / BK64;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_idx = t * BK64 + k_l;

        uint rx0 = block_row + m_l0;
        uint rx1 = block_row + m_l1;
        tileX64[k_l][m_l0] = (k_idx < D && rx0 < M) ? load_f64(In0, rx0 * D + k_idx) : 0.0lf;
        tileX64[k_l][m_l1] = (k_idx < D && rx1 < M) ? load_f64(In0, rx1 * D + k_idx) : 0.0lf;

        uint ry0 = block_col + m_l0;
        uint ry1 = block_col + m_l1;
        tileY64[k_l][m_l0] = (k_idx < D && ry0 < N) ? load_f64(In1, ry0 * D + k_idx) : 0.0lf;
        tileY64[k_l][m_l1] = (k_idx < D && ry1 < N) ? load_f64(In1, ry1 * D + k_idx) : 0.0lf;

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < BK64; ++k) {
            double x0 = tileX64[k][r_base + 0u];
            double x1 = tileX64[k][r_base + 1u];
            double x2 = tileX64[k][r_base + 2u];
            double x3 = tileX64[k][r_base + 3u];
            double2 y0 = double2(tileY64[k][c_base + 0u], tileY64[k][c_base + 1u]);
            c0 = Metric::step(c0, x0, y0);
            c1 = Metric::step(c1, x1, y0);
            c2 = Metric::step(c2, x2, y0);
            c3 = Metric::step(c3, x3, y0);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    double2 rows[4] = {
        Metric::finalize(c0),
        Metric::finalize(c1),
        Metric::finalize(c2),
        Metric::finalize(c3)
    };

    uint r0 = block_row + r_base;
    uint col0 = block_col + c_base;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint row = r0 + i;
        if (row < M) {
            uint base = row * N + col0;
            if (col0 + 0u < N) store_f64(Out0, base + 0u, rows[i].x);
            if (col0 + 1u < N) store_f64(Out0, base + 1u, rows[i].y);
        }
    }
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_euclidean_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f64<MetricEuclidean64>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_sqeuclidean_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f64<MetricSqEuclidean64>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_cityblock_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f64<MetricCityblock64>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_chebyshev_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f64<MetricChebyshev64>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_dot_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f64<MetricDot64>(gid, lid);
}

[shader("compute")] [numthreads(16, 16, 1)]
void squareform_to_vec_f64(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    uint N = pc.M;
    if (row >= N || col >= N || row >= col) return;
    uint k = row * N - ((row * (row + 1u)) >> 1u) + (col - row - 1u);
    store_f64(Out0, k, load_f64(In0, row * N + col));
}

[shader("compute")] [numthreads(16, 16, 1)]
void squareform_to_mat_f64(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    uint N = pc.M;
    if (row >= N || col >= N) return;
    if (row == col) {
        store_f64(Out0, row * N + row, 0.0lf);
        return;
    }
    if (row < col) {
        uint k = row * N - ((row * (row + 1u)) >> 1u) + (col - row - 1u);
        double v = load_f64(In0, k);
        store_f64(Out0, row * N + col, v);
        store_f64(Out0, col * N + row, v);
    }
}

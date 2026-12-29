// shaders/spatial/distance.slang — Register-tiled pairwise distance, squareform,
// fused nearest-centroid (VQ / KMeans E-step), and atomic KMeans M-step kernels (float32).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] RWByteAddressBuffer Out0;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out1;

struct DistPC {
    uint M;      // rows of X (or n_samples / matrix size N for squareform)
    uint N;      // rows of Y (or n_centroids K)
    uint D;      // feature dimension
    uint flags;  // nearest_centroid: 0=sqeuclidean, 1=euclidean (sqrt)
    float p;     // minkowski p
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<DistPC> pc;

static float load_f32(ByteAddressBuffer b, uint idx) {
    return asfloat(b.Load(idx * 4u));
}

static void store_f32(RWByteAddressBuffer b, uint idx, float v) {
    b.Store(idx * 4u, asuint(v));
}

static uint load_u32(ByteAddressBuffer b, uint idx) {
    return b.Load(idx * 4u);
}

static void store_u32(RWByteAddressBuffer b, uint idx, uint v) {
    b.Store(idx * 4u, v);
}

// ---------------------------------------------------------------------------
// 64x64 register-tiled pairwise distance (16x8 = 128 threads, 8x4 micro-tile)
// ---------------------------------------------------------------------------

static const uint BM = 64u;
static const uint BN = 64u;
static const uint BK = 16u;

groupshared float4 tileX[BK][17]; // [k][row_vec4], +1 padding eliminates bank conflicts
groupshared float4 tileY[BK][17]; // [k][col_vec4]

interface IDistMetric {
    static float4 step(float4 acc, float4 a, float4 b, float p);
    static float4 finalize(float4 acc, float p);
}

struct MetricEuclidean : IDistMetric {
    static float4 step(float4 acc, float4 a, float4 b, float p) {
        float4 d = a - b;
        return fma(d, d, acc);
    }
    static float4 finalize(float4 acc, float p) {
        return sqrt(max(acc, float4(0.0f)));
    }
}

struct MetricSqEuclidean : IDistMetric {
    static float4 step(float4 acc, float4 a, float4 b, float p) {
        float4 d = a - b;
        return fma(d, d, acc);
    }
    static float4 finalize(float4 acc, float p) {
        return max(acc, float4(0.0f));
    }
}

struct MetricCityblock : IDistMetric {
    static float4 step(float4 acc, float4 a, float4 b, float p) {
        return acc + abs(a - b);
    }
    static float4 finalize(float4 acc, float p) {
        return acc;
    }
}

struct MetricChebyshev : IDistMetric {
    static float4 step(float4 acc, float4 a, float4 b, float p) {
        return max(acc, abs(a - b));
    }
    static float4 finalize(float4 acc, float p) {
        return acc;
    }
}

struct MetricMinkowski : IDistMetric {
    static float _pow_pos(float x, float p) {
        return (x > 0.0f) ? pow(x, p) : 0.0f;
    }
    static float4 step(float4 acc, float4 a, float4 b, float p) {
        float4 ad = abs(a - b);
        return acc + float4(_pow_pos(ad.x, p), _pow_pos(ad.y, p), _pow_pos(ad.z, p), _pow_pos(ad.w, p));
    }
    static float4 finalize(float4 acc, float p) {
        float inv_p = 1.0f / p;
        return float4(_pow_pos(acc.x, inv_p), _pow_pos(acc.y, inv_p), _pow_pos(acc.z, inv_p), _pow_pos(acc.w, inv_p));
    }
}

void run_cdist_f32<Metric : IDistMetric>(uint3 gid, uint3 lid) {
    uint M = pc.M;
    uint N = pc.N;
    uint D = pc.D;
    float p = pc.p;

    uint block_row = gid.y * BM;
    uint block_col = gid.x * BN;

    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);
    float4 c4 = float4(0.0f);
    float4 c5 = float4(0.0f);
    float4 c6 = float4(0.0f);
    float4 c7 = float4(0.0f);

    uint r_base = lid.y * 8u;
    uint col_base = lid.x * 4u;
    uint vec0 = lid.y * 2u;
    uint vec1 = vec0 + 1u;

    uint num_tiles = (D + BK - 1u) / BK;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_off = t * BK;
        uint k_idx = k_off + lid.x;

        // Load 64x16 tile of X (rows block_row + lid.y*8 + 0..7, col k_idx)
        uint rx0 = block_row + r_base;
        if (k_idx < D && rx0 + 7u < M) {
            uint px = rx0 * D + k_idx;
            tileX[lid.x][vec0] = float4(load_f32(In0, px), load_f32(In0, px + D), load_f32(In0, px + 2u * D), load_f32(In0, px + 3u * D));
            tileX[lid.x][vec1] = float4(load_f32(In0, px + 4u * D), load_f32(In0, px + 5u * D), load_f32(In0, px + 6u * D), load_f32(In0, px + 7u * D));
        } else {
            tileX[lid.x][vec0] = float4(
                (k_idx < D && rx0 + 0u < M) ? load_f32(In0, (rx0 + 0u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 1u < M) ? load_f32(In0, (rx0 + 1u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 2u < M) ? load_f32(In0, (rx0 + 2u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 3u < M) ? load_f32(In0, (rx0 + 3u) * D + k_idx) : 0.0f
            );
            tileX[lid.x][vec1] = float4(
                (k_idx < D && rx0 + 4u < M) ? load_f32(In0, (rx0 + 4u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 5u < M) ? load_f32(In0, (rx0 + 5u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 6u < M) ? load_f32(In0, (rx0 + 6u) * D + k_idx) : 0.0f,
                (k_idx < D && rx0 + 7u < M) ? load_f32(In0, (rx0 + 7u) * D + k_idx) : 0.0f
            );
        }

        // Load 64x16 tile of Y (rows block_col + lid.y*8 + 0..7, col k_idx)
        uint ry0 = block_col + r_base;
        if (k_idx < D && ry0 + 7u < N) {
            uint py = ry0 * D + k_idx;
            tileY[lid.x][vec0] = float4(load_f32(In1, py), load_f32(In1, py + D), load_f32(In1, py + 2u * D), load_f32(In1, py + 3u * D));
            tileY[lid.x][vec1] = float4(load_f32(In1, py + 4u * D), load_f32(In1, py + 5u * D), load_f32(In1, py + 6u * D), load_f32(In1, py + 7u * D));
        } else {
            tileY[lid.x][vec0] = float4(
                (k_idx < D && ry0 + 0u < N) ? load_f32(In1, (ry0 + 0u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 1u < N) ? load_f32(In1, (ry0 + 1u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 2u < N) ? load_f32(In1, (ry0 + 2u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 3u < N) ? load_f32(In1, (ry0 + 3u) * D + k_idx) : 0.0f
            );
            tileY[lid.x][vec1] = float4(
                (k_idx < D && ry0 + 4u < N) ? load_f32(In1, (ry0 + 4u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 5u < N) ? load_f32(In1, (ry0 + 5u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 6u < N) ? load_f32(In1, (ry0 + 6u) * D + k_idx) : 0.0f,
                (k_idx < D && ry0 + 7u < N) ? load_f32(In1, (ry0 + 7u) * D + k_idx) : 0.0f
            );
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < BK; ++k) {
            float4 x0 = tileX[k][vec0];
            float4 x1 = tileX[k][vec1];
            float4 y0 = tileY[k][lid.x];
            c0 = Metric::step(c0, float4(x0.x), y0, p);
            c1 = Metric::step(c1, float4(x0.y), y0, p);
            c2 = Metric::step(c2, float4(x0.z), y0, p);
            c3 = Metric::step(c3, float4(x0.w), y0, p);
            c4 = Metric::step(c4, float4(x1.x), y0, p);
            c5 = Metric::step(c5, float4(x1.y), y0, p);
            c6 = Metric::step(c6, float4(x1.z), y0, p);
            c7 = Metric::step(c7, float4(x1.w), y0, p);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    float4 rows[8] = {
        Metric::finalize(c0, p),
        Metric::finalize(c1, p),
        Metric::finalize(c2, p),
        Metric::finalize(c3, p),
        Metric::finalize(c4, p),
        Metric::finalize(c5, p),
        Metric::finalize(c6, p),
        Metric::finalize(c7, p)
    };

    uint r0 = block_row + r_base;
    uint col0 = block_col + col_base;
    if (r0 + 7u < M && col0 + 3u < N) {
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            uint dst = (r0 + i) * N + col0;
            store_f32(Out0, dst + 0u, rows[i].x);
            store_f32(Out0, dst + 1u, rows[i].y);
            store_f32(Out0, dst + 2u, rows[i].z);
            store_f32(Out0, dst + 3u, rows[i].w);
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            uint row = r0 + i;
            if (row < M) {
                uint base = row * N + col0;
                if (col0 + 0u < N) store_f32(Out0, base + 0u, rows[i].x);
                if (col0 + 1u < N) store_f32(Out0, base + 1u, rows[i].y);
                if (col0 + 2u < N) store_f32(Out0, base + 2u, rows[i].z);
                if (col0 + 3u < N) store_f32(Out0, base + 3u, rows[i].w);
            }
        }
    }
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_euclidean_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f32<MetricEuclidean>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_sqeuclidean_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f32<MetricSqEuclidean>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_cityblock_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f32<MetricCityblock>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_chebyshev_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f32<MetricChebyshev>(gid, lid);
}

[shader("compute")] [numthreads(16, 8, 1)]
void cdist_minkowski_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_cdist_f32<MetricMinkowski>(gid, lid);
}

// ---------------------------------------------------------------------------
// Haversine (D == 2: lat, lon in radians)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(16, 16, 1)]
void cdist_haversine_f32(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    if (row >= pc.M || col >= pc.N) return;
    float2 a = asfloat(In0.Load2(row * 8u));
    float2 b = asfloat(In1.Load2(col * 8u));
    float s1 = sin(0.5f * (b.x - a.x));
    float s2 = sin(0.5f * (b.y - a.y));
    float h = clamp(s1 * s1 + cos(a.x) * cos(b.x) * s2 * s2, 0.0f, 1.0f);
    // 2*asin(sqrt(h)) evaluated as 2*atan2(sqrt(h), sqrt(1-h)) for better float32 accuracy on Intel ANV.
    store_f32(Out0, row * pc.N + col, 2.0f * atan2(sqrt(h), sqrt(max(1.0f - h, 0.0f))));
}

// ---------------------------------------------------------------------------
// Squareform pack/unpack (pc.M = matrix size N)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(16, 16, 1)]
void squareform_to_vec_f32(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    uint N = pc.M;
    if (row >= N || col >= N || row >= col) return;
    uint k = row * N - ((row * (row + 1u)) >> 1u) + (col - row - 1u);
    store_f32(Out0, k, load_f32(In0, row * N + col));
}

[shader("compute")] [numthreads(16, 16, 1)]
void squareform_to_mat_f32(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    uint N = pc.M;
    if (row >= N || col >= N) return;
    if (row == col) {
        store_f32(Out0, row * N + row, 0.0f);
        return;
    }
    if (row < col) {
        uint k = row * N - ((row * (row + 1u)) >> 1u) + (col - row - 1u);
        float v = load_f32(In0, k);
        store_f32(Out0, row * N + col, v);
        store_f32(Out0, col * N + row, v);
    }
}

// ---------------------------------------------------------------------------
// Fused nearest centroid (VQ / KMeans E-step — zero M x K allocation)
// ---------------------------------------------------------------------------

groupshared float s_C[16][17];

[shader("compute")] [numthreads(256, 1, 1)]
void nearest_centroid_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint M = pc.M;
    uint K = pc.N;
    uint D = pc.D;
    uint i = gid.x * 256u + lid.x;
    bool valid = (i < M);

    float best_dist = asfloat(0x7F800000u); // +inf
    int best_idx = 0;

    uint cc = lid.x >> 4u; // 0..15
    uint dd = lid.x & 15u; // 0..15

    if (D == 0u) {
        if (valid) {
            store_u32(Out0, i, 0u);
            store_f32(Out1, i, 0.0f);
        }
        return;
    }

    for (uint c_base = 0u; c_base < K; c_base += 16u) {
        float acc[16];
        [unroll]
        for (uint cl = 0u; cl < 16u; ++cl) acc[cl] = 0.0f;

        for (uint d_base = 0u; d_base < D; d_base += 16u) {
            uint c_idx = c_base + cc;
            uint d_idx = d_base + dd;
            s_C[cc][dd] = (c_idx < K && d_idx < D) ? load_f32(In1, c_idx * D + d_idx) : 0.0f;
            GroupMemoryBarrierWithGroupSync();

            if (valid) {
                uint d_lim = min(16u, D - d_base);
                uint x_base = i * D + d_base;
                for (uint dl = 0u; dl < d_lim; ++dl) {
                    float xv = load_f32(In0, x_base + dl);
                    [unroll]
                    for (uint cl = 0u; cl < 16u; ++cl) {
                        float diff = xv - s_C[cl][dl];
                        acc[cl] = fma(diff, diff, acc[cl]);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (valid) {
            uint c_lim = min(16u, K - c_base);
            for (uint cl = 0u; cl < c_lim; ++cl) {
                if (acc[cl] < best_dist) {
                    best_dist = acc[cl];
                    best_idx = int(c_base + cl);
                }
            }
        }
    }

    if (valid) {
        store_u32(Out0, i, asuint(best_idx));
        float d_out = max(best_dist, 0.0f);
        store_f32(Out1, i, (pc.flags != 0u) ? sqrt(d_out) : d_out);
    }
}

// ---------------------------------------------------------------------------
// KMeans M-step: atomic accumulate + finalize
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void kmeans_accum_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = pc.M * pc.D;
    if (idx >= total) return;
    uint i = idx / pc.D;
    uint d = idx % pc.D;
    int lbl = asint(load_u32(In1, i));
    if (lbl < 0 || uint(lbl) >= pc.N) return;
    if (d == 0u) {
        Out1.InterlockedAdd(uint(lbl) * 4u, 1u);
    }
    float xv = load_f32(In0, idx);
    uint off = (uint(lbl) * pc.D + d) * 4u;
    uint old = Out0.Load(off);
    while (true) {
        uint next = asuint(asfloat(old) + xv);
        uint prev;
        Out0.InterlockedCompareExchange(off, old, next, prev);
        if (prev == old) break;
        old = prev;
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void kmeans_finalize_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = pc.N * pc.D;
    if (idx >= total) return;
    uint c = idx / pc.D;
    uint cnt = load_u32(In1, c);
    float v = (cnt > 0u) ? (load_f32(In0, idx) / float(cnt)) : asfloat(Out1.Load(idx * 4u));
    store_f32(Out0, idx, v);
}

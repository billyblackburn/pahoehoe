// array/linalg_f64.slang — Capability-gated float64 32x32 register-tiled batched GEMM.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 48-byte push constants (matches array/linalg.slang).

[[vk::binding(0, 0)]] StructuredBuffer<double> A;
[[vk::binding(1, 0)]] StructuredBuffer<double> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> C;

struct LinalgPC {
    uint d0;       // Batch
    uint d1;       // M
    uint d2;       // N
    uint d3;       // K
    uint4 out_shape;
    uint4 in_strides;
};

[[vk::push_constant]]
ConstantBuffer<LinalgPC> pc;

static const uint BM = 32u;
static const uint BN = 32u;
static const uint BK = 8u;

groupshared double tileA[BK][33]; // [k][row], +1 padding eliminates bank conflicts
groupshared double tileB[BK][33]; // [k][col]

[shader("compute")]
[numthreads(16, 8, 1)]
void matmul_batched_f64(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID
) {
    uint batch = gid.z;
    uint M = pc.d1;
    uint N = pc.d2;
    uint K = pc.d3;
    if (batch >= pc.d0) return;

    uint block_row = gid.y * BM;
    uint block_col = gid.x * BN;
    uint a_base = batch * M * K;
    uint b_base = batch * K * N;

    double2 c0 = double2(0.0lf, 0.0lf);
    double2 c1 = double2(0.0lf, 0.0lf);
    double2 c2 = double2(0.0lf, 0.0lf);
    double2 c3 = double2(0.0lf, 0.0lf);

    uint t_id = lid.y * 16u + lid.x;
    uint k_l = t_id & 7u;
    uint m_l0 = t_id >> 3u;
    uint m_l1 = m_l0 + 16u;

    uint r_base = lid.y * 4u;
    uint c_base = lid.x * 2u;

    uint num_tiles = (K + BK - 1u) / BK;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_off = t * BK;

        uint k_a = k_off + k_l;
        uint ra0 = block_row + m_l0;
        uint ra1 = block_row + m_l1;
        tileA[k_l][m_l0] = (k_a < K && ra0 < M) ? A[a_base + ra0 * K + k_a] : 0.0lf;
        tileA[k_l][m_l1] = (k_a < K && ra1 < M) ? A[a_base + ra1 * K + k_a] : 0.0lf;

        uint k_b = k_off + (t_id >> 4u);
        uint cb0 = t_id & 15u;
        uint cb1 = cb0 + 16u;
        uint kb_loc = t_id >> 4u;
        tileB[kb_loc][cb0] = (k_b < K && block_col + cb0 < N) ? B[b_base + k_b * N + block_col + cb0] : 0.0lf;
        tileB[kb_loc][cb1] = (k_b < K && block_col + cb1 < N) ? B[b_base + k_b * N + block_col + cb1] : 0.0lf;

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < BK; ++k) {
            double a0 = tileA[k][r_base + 0u];
            double a1 = tileA[k][r_base + 1u];
            double a2 = tileA[k][r_base + 2u];
            double a3 = tileA[k][r_base + 3u];
            double2 b0 = double2(tileB[k][c_base + 0u], tileB[k][c_base + 1u]);
            c0 = double2(fma(a0, b0.x, c0.x), fma(a0, b0.y, c0.y));
            c1 = double2(fma(a1, b0.x, c1.x), fma(a1, b0.y, c1.y));
            c2 = double2(fma(a2, b0.x, c2.x), fma(a2, b0.y, c2.y));
            c3 = double2(fma(a3, b0.x, c3.x), fma(a3, b0.y, c3.y));
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint c_base_out = batch * M * N;
    uint r0 = block_row + r_base;
    uint col0 = block_col + c_base;
    double2 rows[4] = { c0, c1, c2, c3 };
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint row = r0 + i;
        if (row < M) {
            uint p = c_base_out + row * N + col0;
            if (col0 + 0u < N) C[p + 0u] = rows[i].x;
            if (col0 + 1u < N) C[p + 1u] = rows[i].y;
        }
    }
}

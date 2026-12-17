// array/linalg.slang — Register-blocked 64x64 (4x4 micro-tile) batched GEMM and 4D transpose in Slang.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 48-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<float> A;
[[vk::binding(1, 0)]] StructuredBuffer<float> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> C;

struct LinalgPC {
    uint d0;       // matmul: Batch | transpose: n
    uint d1;       // matmul: M     | transpose: ndim
    uint d2;       // matmul: N     | transpose: unused
    uint d3;       // matmul: K     | transpose: unused
    uint4 out_shape;
    uint4 in_strides;
};

[[vk::push_constant]]
ConstantBuffer<LinalgPC> pc;

// 64x64 output tile per 16x16 workgroup -> each thread computes a 4x4 register micro-tile.
// +1 LDS stride padding avoids 32-way shared-memory bank conflicts.
static const uint BM = 64u;
static const uint BN = 64u;
static const uint BK = 16u;

groupshared float tileA[BK][BM + 1u];
groupshared float tileB[BK][BN + 1u];

[shader("compute")]
[numthreads(16, 16, 1)]
void matmul_batched(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID
) {
    uint batch = gid.z;
    uint M = pc.d1;
    uint N = pc.d2;
    uint K = pc.d3;
    if (batch >= pc.d0) return;

    uint tid = lid.y * 16u + lid.x; // 0..255
    uint block_row = gid.y * BM;
    uint block_col = gid.x * BN;
    uint a_base = batch * M * K;
    uint b_base = batch * K * N;

    // Explicit float4 VGPR accumulators (avoids Function-scope array spills at -O0)
    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);

    uint a_local_k = tid & 15u;          // 0..15 (coalesced along K)
    uint a_local_r0 = tid >> 4u;         // 0..15 (+ 0,16,32,48)
    uint b_local_c = tid & 63u;          // 0..63 (coalesced along N)
    uint b_local_k0 = tid >> 6u;         // 0..3  (+ 0,4,8,12)

    uint r_tile = lid.y * 4u;
    uint c_tile = lid.x * 4u;

    uint num_tiles = (K + BK - 1u) / BK;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_off = t * BK;

        // Cooperative coalesced load of 64x16 A tile (transposed into LDS)
        [unroll]
        for (uint s = 0u; s < 4u; ++s) {
            uint r_loc = a_local_r0 + s * 16u;
            uint r_glob = block_row + r_loc;
            uint k_glob = k_off + a_local_k;
            tileA[a_local_k][r_loc] = (r_glob < M && k_glob < K) ? A[a_base + r_glob * K + k_glob] : 0.0f;
        }

        // Cooperative coalesced load of 16x64 B tile
        [unroll]
        for (uint s = 0u; s < 4u; ++s) {
            uint k_loc = b_local_k0 + s * 4u;
            uint k_glob = k_off + k_loc;
            uint c_glob = block_col + b_local_c;
            tileB[k_loc][b_local_c] = (k_glob < K && c_glob < N) ? B[b_base + k_glob * N + c_glob] : 0.0f;
        }

        GroupMemoryBarrierWithGroupSync();

        // 4x4 outer-product FMA in explicit float4 VGPRs
        [unroll]
        for (uint k = 0u; k < BK; ++k) {
            float4 b_vec = float4(
                tileB[k][c_tile + 0u],
                tileB[k][c_tile + 1u],
                tileB[k][c_tile + 2u],
                tileB[k][c_tile + 3u]
            );
            c0 = fma(float4(tileA[k][r_tile + 0u]), b_vec, c0);
            c1 = fma(float4(tileA[k][r_tile + 1u]), b_vec, c1);
            c2 = fma(float4(tileA[k][r_tile + 2u]), b_vec, c2);
            c3 = fma(float4(tileA[k][r_tile + 3u]), b_vec, c3);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint c_base = batch * M * N;
    uint r0 = block_row + r_tile;
    uint col0 = block_col + c_tile;

    if (r0 + 0u < M) {
        if (col0 + 0u < N) C[c_base + (r0 + 0u) * N + col0 + 0u] = c0.x;
        if (col0 + 1u < N) C[c_base + (r0 + 0u) * N + col0 + 1u] = c0.y;
        if (col0 + 2u < N) C[c_base + (r0 + 0u) * N + col0 + 2u] = c0.z;
        if (col0 + 3u < N) C[c_base + (r0 + 0u) * N + col0 + 3u] = c0.w;
    }
    if (r0 + 1u < M) {
        if (col0 + 0u < N) C[c_base + (r0 + 1u) * N + col0 + 0u] = c1.x;
        if (col0 + 1u < N) C[c_base + (r0 + 1u) * N + col0 + 1u] = c1.y;
        if (col0 + 2u < N) C[c_base + (r0 + 1u) * N + col0 + 2u] = c1.z;
        if (col0 + 3u < N) C[c_base + (r0 + 1u) * N + col0 + 3u] = c1.w;
    }
    if (r0 + 2u < M) {
        if (col0 + 0u < N) C[c_base + (r0 + 2u) * N + col0 + 0u] = c2.x;
        if (col0 + 1u < N) C[c_base + (r0 + 2u) * N + col0 + 1u] = c2.y;
        if (col0 + 2u < N) C[c_base + (r0 + 2u) * N + col0 + 2u] = c2.z;
        if (col0 + 3u < N) C[c_base + (r0 + 2u) * N + col0 + 3u] = c2.w;
    }
    if (r0 + 3u < M) {
        if (col0 + 0u < N) C[c_base + (r0 + 3u) * N + col0 + 0u] = c3.x;
        if (col0 + 1u < N) C[c_base + (r0 + 3u) * N + col0 + 1u] = c3.y;
        if (col0 + 2u < N) C[c_base + (r0 + 3u) * N + col0 + 2u] = c3.z;
        if (col0 + 3u < N) C[c_base + (r0 + 3u) * N + col0 + 3u] = c3.w;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.d0) return;

    uint rem = i;
    uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
    uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
    uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
    uint c0 = rem;

    uint ia = c0 * pc.in_strides.x + c1 * pc.in_strides.y + c2 * pc.in_strides.z + c3 * pc.in_strides.w;
    C[i] = A[ia];
}

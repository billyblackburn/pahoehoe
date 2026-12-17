// array/linalg.slang — 128-thread 64x64 (8x4 float4-LDS) batched GEMM and 4D transpose in Slang.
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

// 64x64 output tile per 16x8 (128-thread) workgroup -> each thread computes an 8x4 register micro-tile.
// All LDS loads/stores are 128-bit float4 with +1 padding to eliminate bank conflicts.
static const uint BM = 64u;
static const uint BN = 64u;
static const uint BK = 16u;

groupshared float4 tileA[BK][17]; // [k][row_vec4], 16 float4s = 64 rows
groupshared float4 tileB[BK][17]; // [k][col_vec4], 16 float4s = 64 cols

[shader("compute")]
[numthreads(16, 8, 1)]
void matmul_batched(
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

    // 8x4 register accumulator (8 float4 VGPRs = 32 floats per thread)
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
    uint a_vec0 = lid.y * 2u;
    uint a_vec1 = a_vec0 + 1u;

    uint num_tiles = (K + BK - 1u) / BK;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_off = t * BK;

        // Load 64x16 A tile (lid.x = k_loc, lid.y*8 + 0..7 = rows) -> 2 float4 LDS writes
        uint k_a = k_off + lid.x;
        uint rg0 = block_row + r_base;
        if (k_a < K && rg0 + 7u < M) {
            uint p = a_base + rg0 * K + k_a;
            tileA[lid.x][a_vec0] = float4(A[p], A[p + K], A[p + 2u * K], A[p + 3u * K]);
            tileA[lid.x][a_vec1] = float4(A[p + 4u * K], A[p + 5u * K], A[p + 6u * K], A[p + 7u * K]);
        } else {
            tileA[lid.x][a_vec0] = float4(
                (k_a < K && rg0 + 0u < M) ? A[a_base + (rg0 + 0u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 1u < M) ? A[a_base + (rg0 + 1u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 2u < M) ? A[a_base + (rg0 + 2u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 3u < M) ? A[a_base + (rg0 + 3u) * K + k_a] : 0.0f
            );
            tileA[lid.x][a_vec1] = float4(
                (k_a < K && rg0 + 4u < M) ? A[a_base + (rg0 + 4u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 5u < M) ? A[a_base + (rg0 + 5u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 6u < M) ? A[a_base + (rg0 + 6u) * K + k_a] : 0.0f,
                (k_a < K && rg0 + 7u < M) ? A[a_base + (rg0 + 7u) * K + k_a] : 0.0f
            );
        }

        // Load 16x64 B tile (lid.y + {0,8} = k_loc, lid.x*4 + 0..3 = cols) -> 2 float4 LDS writes
        uint cg0 = block_col + col_base;
        [unroll]
        for (uint s = 0u; s < 2u; ++s) {
            uint k_loc = lid.y + s * 8u;
            uint k_b = k_off + k_loc;
            if (k_b < K && cg0 + 3u < N) {
                uint p = b_base + k_b * N + cg0;
                tileB[k_loc][lid.x] = float4(B[p], B[p + 1u], B[p + 2u], B[p + 3u]);
            } else {
                tileB[k_loc][lid.x] = float4(
                    (k_b < K && cg0 + 0u < N) ? B[b_base + k_b * N + cg0 + 0u] : 0.0f,
                    (k_b < K && cg0 + 1u < N) ? B[b_base + k_b * N + cg0 + 1u] : 0.0f,
                    (k_b < K && cg0 + 2u < N) ? B[b_base + k_b * N + cg0 + 2u] : 0.0f,
                    (k_b < K && cg0 + 3u < N) ? B[b_base + k_b * N + cg0 + 3u] : 0.0f
                );
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // 3 float4 LDS reads -> 32 FMAs per k step
        [unroll]
        for (uint k = 0u; k < BK; ++k) {
            float4 a0 = tileA[k][a_vec0];
            float4 a1 = tileA[k][a_vec1];
            float4 b0 = tileB[k][lid.x];
            c0 = fma(float4(a0.x), b0, c0);
            c1 = fma(float4(a0.y), b0, c1);
            c2 = fma(float4(a0.z), b0, c2);
            c3 = fma(float4(a0.w), b0, c3);
            c4 = fma(float4(a1.x), b0, c4);
            c5 = fma(float4(a1.y), b0, c5);
            c6 = fma(float4(a1.z), b0, c6);
            c7 = fma(float4(a1.w), b0, c7);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint c_base = batch * M * N;
    uint r0 = block_row + r_base;
    uint col0 = block_col + col_base;

    float4 rows[8] = { c0, c1, c2, c3, c4, c5, c6, c7 };
    if (r0 + 7u < M && col0 + 3u < N) {
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            uint p = c_base + (r0 + i) * N + col0;
            C[p + 0u] = rows[i].x;
            C[p + 1u] = rows[i].y;
            C[p + 2u] = rows[i].z;
            C[p + 3u] = rows[i].w;
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            uint row = r0 + i;
            if (row < M) {
                if (col0 + 0u < N) C[c_base + row * N + col0 + 0u] = rows[i].x;
                if (col0 + 1u < N) C[c_base + row * N + col0 + 1u] = rows[i].y;
                if (col0 + 2u < N) C[c_base + row * N + col0 + 2u] = rows[i].z;
                if (col0 + 3u < N) C[c_base + row * N + col0 + 3u] = rows[i].w;
            }
        }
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

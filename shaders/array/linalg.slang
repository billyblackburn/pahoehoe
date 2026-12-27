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

groupshared float tileA[BK][68];  // [k][row], 16-byte aligned rows, +4 padding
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

    uint tid = lid.y * 16u + lid.x;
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

    uint num_tiles = (K + BK - 1u) / BK;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_off = t * BK;

        // Coalesced 4-wide load of 64x16 A tile along K -> transposed into tileA[k][row]
        [unroll]
        for (uint s = 0u; s < 2u; ++s) {
            uint idx4 = tid + s * 128u;
            uint ar = idx4 >> 2u;
            uint ak = (idx4 & 3u) * 4u;
            uint rg = block_row + ar;
            uint kg = k_off + ak;
            float4 av = float4(0.0f);
            if (rg < M && kg + 3u < K) {
                uint p = a_base + rg * K + kg;
                av = float4(A[p + 0u], A[p + 1u], A[p + 2u], A[p + 3u]);
            } else if (rg < M) {
                if (kg + 0u < K) av.x = A[a_base + rg * K + kg + 0u];
                if (kg + 1u < K) av.y = A[a_base + rg * K + kg + 1u];
                if (kg + 2u < K) av.z = A[a_base + rg * K + kg + 2u];
                if (kg + 3u < K) av.w = A[a_base + rg * K + kg + 3u];
            }
            tileA[ak + 0u][ar] = av.x;
            tileA[ak + 1u][ar] = av.y;
            tileA[ak + 2u][ar] = av.z;
            tileA[ak + 3u][ar] = av.w;
        }

        // Coalesced 4-wide load of 16x64 B tile along N -> tileB[k][col_vec4]
        [unroll]
        for (uint s = 0u; s < 2u; ++s) {
            uint idx4 = tid + s * 128u;
            uint bk = idx4 >> 4u;
            uint bc = idx4 & 15u;
            uint kg = k_off + bk;
            uint cg = block_col + bc * 4u;
            if (kg < K && cg + 3u < N) {
                uint p = b_base + kg * N + cg;
                tileB[bk][bc] = float4(B[p + 0u], B[p + 1u], B[p + 2u], B[p + 3u]);
            } else {
                tileB[bk][bc] = float4(
                    (kg < K && cg + 0u < N) ? B[b_base + kg * N + cg + 0u] : 0.0f,
                    (kg < K && cg + 1u < N) ? B[b_base + kg * N + cg + 1u] : 0.0f,
                    (kg < K && cg + 2u < N) ? B[b_base + kg * N + cg + 2u] : 0.0f,
                    (kg < K && cg + 3u < N) ? B[b_base + kg * N + cg + 3u] : 0.0f
                );
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < BK; ++k) {
            float4 b0 = tileB[k][lid.x];
            c0 = fma(float4(tileA[k][r_base + 0u]), b0, c0);
            c1 = fma(float4(tileA[k][r_base + 1u]), b0, c1);
            c2 = fma(float4(tileA[k][r_base + 2u]), b0, c2);
            c3 = fma(float4(tileA[k][r_base + 3u]), b0, c3);
            c4 = fma(float4(tileA[k][r_base + 4u]), b0, c4);
            c5 = fma(float4(tileA[k][r_base + 5u]), b0, c5);
            c6 = fma(float4(tileA[k][r_base + 6u]), b0, c6);
            c7 = fma(float4(tileA[k][r_base + 7u]), b0, c7);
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

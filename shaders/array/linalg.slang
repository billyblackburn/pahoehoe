// array/linalg.slang — Batched 16x16 tiled GEMM and 4D strided transpose in Slang.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + push constants.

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

static const uint TILE = 16u;
groupshared float tileA[TILE][TILE];
groupshared float tileB[TILE][TILE];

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

    uint row = gid.y * TILE + lid.y;
    uint col = gid.x * TILE + lid.x;
    uint a_base = batch * M * K;
    uint b_base = batch * K * N;
    float acc = 0.0f;

    uint num_tiles = (K + TILE - 1u) / TILE;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;
        tileA[lid.y][lid.x] = (row < M && a_col < K) ? A[a_base + row * K + a_col] : 0.0f;
        tileB[lid.y][lid.x] = (b_row < K && col < N) ? B[b_base + b_row * N + col] : 0.0f;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < TILE; ++k) {
            acc += tileA[lid.y][k] * tileB[k][lid.x];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (row < M && col < N) {
        C[batch * M * N + row * N + col] = acc;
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

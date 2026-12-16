// ops/matmul.slang — 16x16 shared-memory tiled GEMM (C = A @ B) in Slang.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + push constants (M, N, K).

[[vk::binding(0, 0)]] StructuredBuffer<float> A;
[[vk::binding(1, 0)]] StructuredBuffer<float> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> C;

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

[[vk::push_constant]]
ConstantBuffer<GemmParams> pc;

static const uint TILE = 16u;
groupshared float tileA[TILE][TILE];
groupshared float tileB[TILE][TILE];

[shader("compute")]
[numthreads(16, 16, 1)]
void matmul_tiled(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID,
    uint3 tid : SV_DispatchThreadID
) {
    uint row = gid.y * TILE + lid.y;
    uint col = gid.x * TILE + lid.x;
    float acc = 0.0f;

    uint num_tiles = (pc.K + TILE - 1u) / TILE;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint a_col = t * TILE + lid.x;
        uint b_row = t * TILE + lid.y;
        tileA[lid.y][lid.x] = (row < pc.M && a_col < pc.K) ? A[row * pc.K + a_col] : 0.0f;
        tileB[lid.y][lid.x] = (b_row < pc.K && col < pc.N) ? B[b_row * pc.N + col] : 0.0f;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < TILE; ++k) {
            acc += tileA[lid.y][k] * tileB[k][lid.x];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (row < pc.M && col < pc.N) {
        C[row * pc.N + col] = acc;
    }
}

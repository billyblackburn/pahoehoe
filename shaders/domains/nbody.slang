// domains/nbody.slang — Shared-memory tiled O(N^2) gravitational N-Body integrator in Slang.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 16-byte push constants.
// pos_in/pos_out: float4(x, y, z, mass)   vel_in/vel_out: float4(vx, vy, vz, 0)

[[vk::binding(0, 0)]] StructuredBuffer<float4> pos_in;
[[vk::binding(1, 0)]] StructuredBuffer<float4> vel_in;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> pos_out;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> vel_out;

struct NBodyPC {
    uint n;
    float dt;
    float eps2;
    float G;
};

[[vk::push_constant]]
ConstantBuffer<NBodyPC> pc;

static const uint TILE = 256u;
groupshared float4 tile_pos[TILE];

[shader("compute")]
[numthreads(256, 1, 1)]
void nbody_step(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID, uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint N = pc.n;
    float4 my_pos = (i < N) ? pos_in[i] : float4(0.0f);
    float4 my_vel = (i < N) ? vel_in[i] : float4(0.0f);

    float3 acc = float3(0.0f);
    uint num_tiles = (N + TILE - 1u) / TILE;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint j_idx = t * TILE + lid.x;
        tile_pos[lid.x] = (j_idx < N) ? pos_in[j_idx] : float4(0.0f);
        GroupMemoryBarrierWithGroupSync();

        uint tile_end = min(TILE, N - t * TILE);
        for (uint k = 0u; k < tile_end; ++k) {
            float4 pj = tile_pos[k];
            float3 r = pj.xyz - my_pos.xyz;
            float dist2 = dot(r, r) + pc.eps2;
            float inv_dist = rsqrt(dist2);
            float inv_dist3 = inv_dist * inv_dist * inv_dist;
            acc += r * (pj.w * inv_dist3);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (i < N) {
        float3 v_new = my_vel.xyz + acc * (pc.G * pc.dt);
        float3 p_new = my_pos.xyz + v_new * pc.dt;
        vel_out[i] = float4(v_new, 0.0f);
        pos_out[i] = float4(p_new, my_pos.w);
    }
}

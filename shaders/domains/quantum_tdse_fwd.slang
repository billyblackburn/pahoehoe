// domains/quantum_tdse_fwd.slang — Forward symplectic leapfrog step for 2D Schrödinger TDSE.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 16-byte push constants.

import quantum_tdse_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> self_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> other_in;
[[vk::binding(2, 0)]] StructuredBuffer<float> pot_v;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> self_out;

struct TdsePC {
    uint width;
    uint height;
    float dt;
    float sgn; // +1.0 for real update, -1.0 for imag update
};

[[vk::push_constant]]
ConstantBuffer<TdsePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void tdse_step_fwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    // Reflecting Dirichlet-zero box walls (quantum particle in a 2D box)
    uint ic = y * W + x;
    float oc = other_in[ic];
    float ol = (x > 0u)      ? other_in[y * W + (x - 1u)] : 0.0f;
    float or_ = (x + 1u < W) ? other_in[y * W + (x + 1u)] : 0.0f;
    float ou = (y > 0u)      ? other_in[(y - 1u) * W + x] : 0.0f;
    float od = (y + 1u < H)  ? other_in[(y + 1u) * W + x] : 0.0f;

    self_out[ic] = tdse_leapfrog_stencil(self_in[ic], oc, ol, or_, ou, od, pot_v[ic], pc.dt, pc.sgn);
}

// domains/quantum_tdse_bwd.slang — Reverse-mode adjoint for 2D TDSE via Slang bwd_diff().
// Backpropagates dL/d(self_out) into dL/d(self_in), dL/d(other_in), AND accumulates dL/dV(x,y)!
// Strict pahoehoe binding ABI: set 0, bindings 0..6 + 16-byte push constants.

import quantum_tdse_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> self_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> other_in;
[[vk::binding(2, 0)]] StructuredBuffer<float> pot_v;
[[vk::binding(3, 0)]] StructuredBuffer<float> grad_self_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> grad_self_in_bits;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> grad_other_in_bits;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> grad_pot_v_bits;

struct TdsePC {
    uint width;
    uint height;
    float dt;
    float sgn;
};

[[vk::push_constant]]
ConstantBuffer<TdsePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void tdse_step_bwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint ic = y * W + x;
    bool has_l = (x > 0u);
    bool has_r = (x + 1u < W);
    bool has_u = (y > 0u);
    bool has_d = (y + 1u < H);

    uint il = has_l ? (y * W + (x - 1u)) : 0u;
    uint ir = has_r ? (y * W + (x + 1u)) : 0u;
    uint iu = has_u ? ((y - 1u) * W + x) : 0u;
    uint id = has_d ? ((y + 1u) * W + x) : 0u;

    var dp_self = diffPair(self_in[ic]);
    var dp_oc   = diffPair(other_in[ic]);
    var dp_ol   = diffPair(has_l ? other_in[il] : 0.0f);
    var dp_or   = diffPair(has_r ? other_in[ir] : 0.0f);
    var dp_ou   = diffPair(has_u ? other_in[iu] : 0.0f);
    var dp_od   = diffPair(has_d ? other_in[id] : 0.0f);
    var dp_v    = diffPair(pot_v[ic]);

    bwd_diff(tdse_leapfrog_stencil)(
        dp_self, dp_oc, dp_ol, dp_or, dp_ou, dp_od, dp_v, pc.dt, pc.sgn, grad_self_out[ic]
    );

    atomic_add_f32(grad_self_in_bits, ic, dp_self.d);
    atomic_add_f32(grad_other_in_bits, ic, dp_oc.d);
    if (has_l) atomic_add_f32(grad_other_in_bits, il, dp_ol.d);
    if (has_r) atomic_add_f32(grad_other_in_bits, ir, dp_or.d);
    if (has_u) atomic_add_f32(grad_other_in_bits, iu, dp_ou.d);
    if (has_d) atomic_add_f32(grad_other_in_bits, id, dp_od.d);
    atomic_add_f32(grad_pot_v_bits, ic, dp_v.d);
}

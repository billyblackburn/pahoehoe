// domains/quantum_tdse_loss.slang — Differentiable probability-density MSE gradient & zeroing.
// Strict pahoehoe binding ABI: set 0, bindings 0..4 + 12-byte push constants.

import quantum_tdse_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> psi_r;
[[vk::binding(1, 0)]] StructuredBuffer<float> psi_i;
[[vk::binding(2, 0)]] StructuredBuffer<float> target_prob;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> grad_r;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> grad_i;

struct LossPC {
    uint n;
    float scale;
    float pad;
};

[[vk::push_constant]]
ConstantBuffer<LossPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void tdse_prob_mse_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    var dp_r = diffPair(psi_r[i]);
    var dp_i = diffPair(psi_i[i]);
    bwd_diff(prob_mse_cell)(dp_r, dp_i, target_prob[i], pc.scale);
    grad_r[i] = dp_r.d;
    grad_i[i] = dp_i.d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void tdse_zero_pair(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    grad_r[i] = 0.0f;
    grad_i[i] = 0.0f;
}

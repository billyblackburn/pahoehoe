// autodiff/mlp_diff.slang — First-class Slang [Differentiable] reverse-mode AD.
// Computes per-element forward loss L = 0.5 * (Silu(w * x + b) - target)^2
// AND exact analytical gradients (dL/dx, dL/dw, dL/db) in a single Vulkan shader
// using Slang's built-in bwd_diff() — zero manual derivative code.

import activations;

[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> target_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> loss_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dx_buf;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dw_buf;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> db_buf;

struct DiffParams {
    uint n;
};

[[vk::push_constant]]
ConstantBuffer<DiffParams> pc;

[Differentiable]
float unit_loss(float x, float w, float b, no_diff float target) {
    float y = Silu.apply(w * x + b);
    float err = y - target;
    return 0.5f * err * err;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void silu_mse_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;

    float x = x_buf[i];
    float w = w_buf[i];
    float b = b_buf[i];
    float target = target_buf[i];

    loss_buf[i] = unit_loss(x, w, b, target);

    DifferentialPair<float> dp_x = diffPair(x);
    DifferentialPair<float> dp_w = diffPair(w);
    DifferentialPair<float> dp_b = diffPair(b);
    bwd_diff(unit_loss)(dp_x, dp_w, dp_b, target, 1.0f);

    dx_buf[i] = dp_x.d;
    dw_buf[i] = dp_w.d;
    db_buf[i] = dp_b.d;
}

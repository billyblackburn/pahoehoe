// domains/diff_pde_loss.slang — MSE loss gradient + zeroing helper for inverse PDE optimization.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<float> pred;
[[vk::binding(1, 0)]] StructuredBuffer<float> target;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grad_pred;

struct LossPC {
    uint n;
    float inv_n;
    float reg;
    float pad;
};

[[vk::push_constant]]
ConstantBuffer<LossPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void mse_grad(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        grad_pred[i] = 2.0f * (pred[i] - target[i]) * pc.inv_n;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void zero_buf(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        grad_pred[i] = 0.0f;
    }
}

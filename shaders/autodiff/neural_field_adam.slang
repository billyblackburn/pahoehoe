// autodiff/neural_field_adam.slang — GPU Adam optimizer update + grad zeroing.

[[vk::binding(0, 0)]] RWStructuredBuffer<float> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> grad_u32;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> m_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> v_buf;

struct AdamPC {
    uint n_params;
    float lr;
    float beta1_corr;
    float beta2_corr;
};

[[vk::push_constant]]
ConstantBuffer<AdamPC> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void adam_step(uint3 tid : SV_DispatchThreadID) {
    uint k = tid.x;
    if (k >= pc.n_params) return;

    float g = asfloat(grad_u32[k]);
    float m = 0.9f * m_buf[k] + 0.1f * g;
    float v = 0.999f * v_buf[k] + 0.001f * g * g;
    m_buf[k] = m;
    v_buf[k] = v;

    float m_hat = m / max(pc.beta1_corr, 1e-7f);
    float v_hat = v / max(pc.beta2_corr, 1e-7f);
    params[k] -= pc.lr * m_hat / (sqrt(v_hat) + 1e-8f);
    grad_u32[k] = 0u;
}

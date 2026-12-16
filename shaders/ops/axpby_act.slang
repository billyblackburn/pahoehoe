// ops/axpby_act.slang — Generic fused y = act(alpha * a + beta * b) in Slang.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + push constants.

import activations;

[[vk::binding(0, 0)]] StructuredBuffer<float> a_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

struct Params {
    uint n;
    float alpha;
    float beta;
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

void run_axpby<Act : IActivation>(uint idx) {
    if (idx >= pc.n) return;
    float z = pc.alpha * a_buf[idx] + pc.beta * b_buf[idx];
    out_buf[idx] = Act.apply(z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void axpby_relu(uint3 tid : SV_DispatchThreadID) {
    run_axpby<Relu>(tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void axpby_silu(uint3 tid : SV_DispatchThreadID) {
    run_axpby<Silu>(tid.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void axpby_gelu(uint3 tid : SV_DispatchThreadID) {
    run_axpby<Gelu>(tid.x);
}

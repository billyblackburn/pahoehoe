// autodiff/neural_field_bwd.slang — Forward MSE + Slang bwd_diff() gradient pass.

import neural_field_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> params_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> target_rgb;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> grad_u32;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> loss_u32;

struct TrainPC {
    uint width;
    uint height;
};

[[vk::push_constant]]
ConstantBuffer<TrainPC> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void neural_field_bwd(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.width * pc.height;
    uint idx = tid.x;
    if (idx >= total) return;

    uint px = idx % pc.width;
    uint py = idx / pc.width;
    float x = (float(px) + 0.5f) / float(pc.width) * 2.0f - 1.0f;
    float y = (float(py) + 0.5f) / float(pc.height) * 2.0f - 1.0f;
    float3 tgt = float3(target_rgb[idx * 3u], target_rgb[idx * 3u + 1u], target_rgb[idx * 3u + 2u]);

    MLPParams w;
    for (uint k = 0u; k < N_PARAMS; ++k) {
        w.p[k] = params_in[k];
    }

    float inv_n = 1.0f / float(total);
    float l = pixel_mse(w, x, y, tgt) * inv_n;
    atomic_add_f32(loss_u32, 0u, l);

    DifferentialPair<MLPParams> dp_w = diffPair(w);
    bwd_diff(pixel_mse)(dp_w, x, y, tgt, inv_n);

    for (uint k = 0u; k < N_PARAMS; ++k) {
        atomic_add_f32(grad_u32, k, dp_w.d.p[k]);
    }
}

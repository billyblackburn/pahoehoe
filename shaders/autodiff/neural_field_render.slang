// autodiff/neural_field_render.slang — Render trained 2D neural field to packed RGBA8.

import neural_field_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> out_rgba;

struct RenderPC {
    uint width;
    uint height;
};

[[vk::push_constant]]
ConstantBuffer<RenderPC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void neural_field_render(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float x = (float(tid.x) + 0.5f) / float(pc.width) * 2.0f - 1.0f;
    float y = (float(tid.y) + 0.5f) / float(pc.height) * 2.0f - 1.0f;

    MLPParams w;
    for (uint k = 0u; k < N_PARAMS; ++k) {
        w.p[k] = params[k];
    }
    float3 rgb = eval_mlp(w, x, y);
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    out_rgba[tid.y * pc.width + tid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

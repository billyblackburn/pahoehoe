[[vk::binding(0, 0)]] StructuredBuffer<float> feat;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba;
struct P { uint n; float edge_gain; float blur_mix; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void pack_rgba_feat(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float b = clamp(feat[i], 0.0f, 1.0f);
    float e = clamp(feat[pc.n + i] * pc.edge_gain, 0.0f, 1.0f);
    float r = clamp(b * pc.blur_mix + e * 0.95f, 0.0f, 1.0f);
    float g = clamp(b * (pc.blur_mix * 0.85f) + e * 0.55f, 0.0f, 1.0f);
    float bl = clamp(b * (0.25f + 0.65f * pc.blur_mix) + e * 0.15f, 0.0f, 1.0f);
    uint ur = uint(r * 255.0f + 0.5f);
    uint ug = uint(g * 255.0f + 0.5f);
    uint ub = uint(bl * 255.0f + 0.5f);
    rgba[i] = ur | (ug << 8u) | (ub << 16u) | (0xFFu << 24u);
}

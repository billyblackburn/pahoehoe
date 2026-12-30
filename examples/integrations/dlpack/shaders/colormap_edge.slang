[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba;
struct P { uint w; uint h; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(8, 8, 1)]
void colormap_edge(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.w || tid.y >= pc.h) return;
    uint w = pc.w;
    uint h = pc.h;
    uint x = tid.x;
    uint y = tid.y;
    uint idx = y * w + x;
    float v = clamp(field[idx], 0.0f, 1.0f);

    uint xm = (x > 0u) ? (x - 1u) : 0u;
    uint xp = (x + 1u < w) ? (x + 1u) : (w - 1u);
    uint ym = (y > 0u) ? (y - 1u) : 0u;
    uint yp = (y + 1u < h) ? (y + 1u) : (h - 1u);
    float gx = field[y * w + xp] - field[y * w + xm];
    float gy = field[yp * w + x] - field[ym * w + x];
    float edge = clamp(sqrt(gx * gx + gy * gy) * 3.5f, 0.0f, 1.0f);

    // Pahoehoe lava / obsidian-to-ember palette with bright gradient ridges.
    float r = clamp(v * 1.45f + edge * 0.45f, 0.0f, 1.0f);
    float g = clamp(pow(v, 1.8f) * 1.05f + edge * 0.35f, 0.0f, 1.0f);
    float b = clamp(0.14f + 0.32f * (1.0f - v) + pow(v, 3.0f) * 0.55f + edge * 0.25f, 0.0f, 1.0f);

    uint ur = uint(floor(r * 255.0f + 0.5f));
    uint ug = uint(floor(g * 255.0f + 0.5f));
    uint ub = uint(floor(b * 255.0f + 0.5f));
    rgba[idx] = ur | (ug << 8u) | (ub << 16u) | (0xFFu << 24u);
}

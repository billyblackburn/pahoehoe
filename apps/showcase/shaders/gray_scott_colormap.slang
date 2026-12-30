[[vk::binding(0, 0)]] StructuredBuffer<float2> state;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba_out;

struct CmapPC {
    uint width;
    uint height;
    uint mode;
    float gain;
};
[[vk::push_constant]] ConstantBuffer<CmapPC> pc;

float3 ramp5(float t, float3 c0, float3 c1, float3 c2, float3 c3, float3 c4) {
    float x = saturate(t) * 4.0f;
    if (x < 1.0f) return lerp(c0, c1, x);
    if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
    if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
    return lerp(c3, c4, x - 3.0f);
}

float3 map_color(float t, uint mode) {
    if (mode == 0u) {
        return ramp5(t, float3(0.267f, 0.005f, 0.329f), float3(0.229f, 0.322f, 0.545f),
                        float3(0.128f, 0.567f, 0.551f), float3(0.369f, 0.788f, 0.382f),
                        float3(0.993f, 0.906f, 0.144f));
    }
    if (mode == 1u) {
        return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.316f, 0.071f, 0.485f),
                        float3(0.716f, 0.215f, 0.475f), float3(0.987f, 0.535f, 0.382f),
                        float3(0.987f, 0.991f, 0.749f));
    }
    if (mode == 2u) {
        return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.345f, 0.062f, 0.430f),
                        float3(0.735f, 0.216f, 0.330f), float3(0.978f, 0.557f, 0.035f),
                        float3(0.988f, 1.000f, 0.644f));
    }
    if (mode == 3u) {
        return ramp5(t, float3(0.004f, 0.016f, 0.090f), float3(0.016f, 0.153f, 0.402f),
                        float3(0.036f, 0.443f, 0.690f), float3(0.278f, 0.769f, 0.851f),
                        float3(0.953f, 0.996f, 1.000f));
    }
    return ramp5(t, float3(0.000f, 0.000f, 0.000f), float3(0.270f, 0.030f, 0.020f),
                    float3(0.650f, 0.160f, 0.020f), float3(0.960f, 0.500f, 0.060f),
                    float3(1.000f, 0.930f, 0.620f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colormap_pass(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;
    uint i = y * pc.width + x;
    float ndv = saturate(pow(max(state[i].y * pc.gain, 0.0f), 0.78f));
    float3 c = map_color(ndv, pc.mode);
    uint r8 = uint(saturate(c.x) * 255.0f + 0.5f);
    uint g8 = uint(saturate(c.y) * 255.0f + 0.5f);
    uint b8 = uint(saturate(c.z) * 255.0f + 0.5f);
    rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}

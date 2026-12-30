[[vk::binding(0, 0)]] Texture2D<float4> tex;
[[vk::binding(1, 0)]] SamplerState samp;
[[vk::binding(2, 0)]] RWTexture2D<float4> outTex;

struct FilterPC {
    uint W;
    uint H;
    float time;
    float strength;
};
[[vk::push_constant]] ConstantBuffer<FilterPC> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.W || tid.y >= pc.H) return;
    float2 uv = (float2(float(tid.x), float(tid.y)) + 0.5f) / float2(float(pc.W), float(pc.H));
    float2 c = uv - 0.5f;
    float r = length(c);
    float ang = pc.strength * exp(-r * 3.5f) * sin(pc.time + r * 18.0f);
    float cs = cos(ang);
    float sn = sin(ang);
    float2 warped = float2(c.x * cs - c.y * sn, c.x * sn + c.y * cs) + 0.5f;
    float2 rip = 0.006f * float2(sin(uv.y * 28.0f + pc.time * 2.0f), cos(uv.x * 24.0f - pc.time * 1.6f));
    float2 suv = clamp(warped + rip, float2(0.0f, 0.0f), float2(1.0f, 1.0f));
    float4 col = tex.SampleLevel(samp, suv, 0);
    float vig = saturate(1.0f - 0.35f * dot(c, c));
    outTex[tid.xy] = float4(col.rgb * vig, 1.0f);
}

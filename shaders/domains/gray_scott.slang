// domains/gray_scott.slang — Generic 2D Reaction-Diffusion solver via Slang interfaces.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 (float2 U,V packed) + 24-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<float2> state_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> state_out;

struct GrayScottPC {
    uint width;
    uint height;
    float Du;
    float Dv;
    float feed;
    float kill;
};

[[vk::push_constant]]
ConstantBuffer<GrayScottPC> pc;

interface IReactionLaw {
    static float2 react(float2 uv, float feed, float kill);
}

// Standard Gray-Scott autocatalytic reaction: U + 2V -> 3V
struct GrayScottLaw : IReactionLaw {
    static float2 react(float2 uv, float feed, float kill) {
        float uvv = uv.x * uv.y * uv.y;
        float du = -uvv + feed * (1.0f - uv.x);
        float dv =  uvv - (feed + kill) * uv.y;
        return float2(du, dv);
    }
}

void run_rd<Law : IReactionLaw>(uint3 tid) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint xm = (x + W - 1u) % W;
    uint xp = (x + 1u) % W;
    uint ym = (y + H - 1u) % H;
    uint yp = (y + 1u) % H;

    float2 c  = state_in[y  * W + x];
    // Isotropic 9-point Laplacian (eliminates 4-neighbor grid anisotropy)
    float2 lap =
        0.20f * (state_in[y * W + xm] + state_in[y * W + xp] + state_in[ym * W + x] + state_in[yp * W + x]) +
        0.05f * (state_in[ym * W + xm] + state_in[ym * W + xp] + state_in[yp * W + xm] + state_in[yp * W + xp]) -
        c;

    float2 rxn = Law::react(c, pc.feed, pc.kill);
    float2 nxt = c + float2(pc.Du * lap.x + rxn.x, pc.Dv * lap.y + rxn.y);
    state_out[y * W + x] = clamp(nxt, float2(0.0f), float2(1.0f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void gray_scott_step(uint3 tid : SV_DispatchThreadID) {
    run_rd<GrayScottLaw>(tid);
}

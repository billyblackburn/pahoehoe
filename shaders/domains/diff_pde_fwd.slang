// domains/diff_pde_fwd.slang — Forward rollout step for the nonlinear 2D diffusion-cooling PDE.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 16-byte push constants.

import diff_pde_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> u_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> u_out;

struct PdePC {
    uint width;
    uint height;
    float alpha;
    float gamma;
};

[[vk::push_constant]]
ConstantBuffer<PdePC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void pde_step_fwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint W = pc.width;
    uint H = pc.height;
    uint xl = (x > 0u) ? (x - 1u) : 0u;
    uint xr = (x + 1u < W) ? (x + 1u) : (W - 1u);
    uint yu = (y > 0u) ? (y - 1u) : 0u;
    uint yd = (y + 1u < H) ? (y + 1u) : (H - 1u);

    float c = u_in[y * W + x];
    float l = u_in[y * W + xl];
    float r = u_in[y * W + xr];
    float u = u_in[yu * W + x];
    float d = u_in[yd * W + x];

    u_out[y * W + x] = pde_step_stencil(c, l, r, u, d, pc.alpha, pc.gamma);
}

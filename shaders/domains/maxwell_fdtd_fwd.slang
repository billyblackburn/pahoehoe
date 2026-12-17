// domains/maxwell_fdtd_fwd.slang — Forward Yee-grid H and E updates for 2D TMz Maxwell FDTD.
// Strict pahoehoe binding ABI: set 0, bindings 0..5 + 32-byte push constants.

import maxwell_fdtd_core;

[[vk::binding(0, 0)]] StructuredBuffer<float> ez_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> hx_in;
[[vk::binding(2, 0)]] StructuredBuffer<float> hy_in;
[[vk::binding(3, 0)]] StructuredBuffer<float> eps_in;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> out0; // H-step: hx_out | E-step: ez_out
[[vk::binding(5, 0)]] RWStructuredBuffer<float> out1; // H-step: hy_out | E-step: unused

struct FdtdPC {
    uint width;
    uint height;
    uint pad;
    uint src_x;
    uint src_y;
    float dt;
    float src_amp;
    float src_sigma2;
};

[[vk::push_constant]]
ConstantBuffer<FdtdPC> pc;

[shader("compute")]
[numthreads(16, 16, 1)]
void fdtd_h_fwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint ic = y * W + x;
    float ez_c = ez_in[ic];
    float ez_r = (x + 1u < W) ? ez_in[y * W + (x + 1u)] : 0.0f;
    float ez_d = (y + 1u < H) ? ez_in[(y + 1u) * W + x] : 0.0f;
    float damp = boundary_damp(x, y, W, H, pc.pad);

    float2 h_new = fdtd_h_stencil(hx_in[ic], hy_in[ic], ez_c, ez_r, ez_d, pc.dt, damp);
    out0[ic] = h_new.x;
    out1[ic] = h_new.y;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void fdtd_e_fwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint ic = y * W + x;
    float hx_c = hx_in[ic];
    float hx_u = (y > 0u) ? hx_in[(y - 1u) * W + x] : 0.0f;
    float hy_c = hy_in[ic];
    float hy_l = (x > 0u) ? hy_in[y * W + (x - 1u)] : 0.0f;
    float damp = boundary_damp(x, y, W, H, pc.pad);

    float jz = 0.0f;
    if (pc.src_amp != 0.0f && x == pc.src_x) {
        float dy = float(y) - float(pc.src_y);
        jz = pc.src_amp * exp(-(dy * dy) / pc.src_sigma2);
    }

    out0[ic] = fdtd_e_stencil(ez_in[ic], hx_c, hx_u, hy_c, hy_l, eps_in[ic], pc.dt, damp, jz);
}

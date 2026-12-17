// domains/maxwell_fdtd_bwd.slang — Reverse-mode adjoint for 2D Maxwell FDTD via Slang bwd_diff().
// Strict pahoehoe binding ABI: set 0, bindings 0..7 + 32-byte push constants.

import maxwell_fdtd_core;

// Shared binding layout across both adjoint kernels (set 0, bindings 0..7):
//   fdtd_e_bwd: 0=ez_in, 1=hx_in, 2=hy_in, 3=eps_in, 4=grad_ez_out, 5=grad_ez_in, 6=grad_hx_in, 7=grad_hy_in?
//   Note: we also need grad_eps_bits! Since max bindings is 8 (0..7), we split E-bwd cleanly:
//     - fdtd_e_bwd_fields: propagates grad_ez_out -> (grad_ez_in, grad_hx_in, grad_hy_in) + grad_eps_bits
//       by passing hx/hy/eps in 0..2? Wait: E-stencil needs (ez_in, hx_in, hy_in, eps_in) only for d/deps
//       (ez_in isn't even needed for the derivative of ez + (dt/eps)*curl_h!).
//       Look: d(ez')/d(ez) = damp, d(ez')/d(hx,hy) = +-damp*dt/eps, d(ez')/d(eps) = -damp*dt*curl_h/eps^2.
//       ez_in is NOT needed in the adjoint at all! That fits cleanly in 7 bindings (0..6)!!

[[vk::binding(0, 0)]] StructuredBuffer<float> hx_in;           // E-bwd: hx_in  | H-bwd: grad_hx_out
[[vk::binding(1, 0)]] StructuredBuffer<float> hy_in;           // E-bwd: hy_in  | H-bwd: grad_hy_out
[[vk::binding(2, 0)]] StructuredBuffer<float> eps_in;          // E-bwd: eps_in | H-bwd: unused
[[vk::binding(3, 0)]] StructuredBuffer<float> grad_ez_out;     // E-bwd: g_ez_o | H-bwd: unused
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> out_bits0;      // E-bwd: g_ez_i | H-bwd: g_ez_in (accum)
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> out_bits1;      // E-bwd: g_hx_i | H-bwd: g_hx_in
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> out_bits2;      // E-bwd: g_hy_i | H-bwd: g_hy_in
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> grad_eps_bits;  // E-bwd: g_eps  | H-bwd: unused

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
void fdtd_e_bwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint ic = y * W + x;
    bool has_u = (y > 0u);
    bool has_l = (x > 0u);
    uint iu = has_u ? ((y - 1u) * W + x) : 0u;
    uint il = has_l ? (y * W + (x - 1u)) : 0u;

    var dp_ez   = diffPair(0.0f);
    var dp_hx_c = diffPair(hx_in[ic]);
    var dp_hx_u = diffPair(has_u ? hx_in[iu] : 0.0f);
    var dp_hy_c = diffPair(hy_in[ic]);
    var dp_hy_l = diffPair(has_l ? hy_in[il] : 0.0f);
    var dp_eps  = diffPair(eps_in[ic]);

    float damp = boundary_damp(x, y, W, H, pc.pad);
    bwd_diff(fdtd_e_stencil)(dp_ez, dp_hx_c, dp_hx_u, dp_hy_c, dp_hy_l, dp_eps, pc.dt, damp, 0.0f, grad_ez_out[ic]);

    atomic_add_f32(out_bits0, ic, dp_ez.d);
    atomic_add_f32(out_bits1, ic, dp_hx_c.d);
    if (has_u) atomic_add_f32(out_bits1, iu, dp_hx_u.d);
    atomic_add_f32(out_bits2, ic, dp_hy_c.d);
    if (has_l) atomic_add_f32(out_bits2, il, dp_hy_l.d);
    atomic_add_f32(grad_eps_bits, ic, dp_eps.d);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void fdtd_h_bwd(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    uint W = pc.width;
    uint H = pc.height;
    if (x >= W || y >= H) return;

    uint ic = y * W + x;
    bool has_r = (x + 1u < W);
    bool has_d = (y + 1u < H);
    uint ir = has_r ? (y * W + (x + 1u)) : 0u;
    uint id = has_d ? ((y + 1u) * W + x) : 0u;

    var dp_hx   = diffPair(0.0f);
    var dp_hy   = diffPair(0.0f);
    var dp_ez_c = diffPair(0.0f);
    var dp_ez_r = diffPair(0.0f);
    var dp_ez_d = diffPair(0.0f);

    float damp = boundary_damp(x, y, W, H, pc.pad);
    float2 g_h_out = float2(hx_in[ic], hy_in[ic]); // bindings 0,1 hold grad_hx_out, grad_hy_out
    bwd_diff(fdtd_h_stencil)(dp_hx, dp_hy, dp_ez_c, dp_ez_r, dp_ez_d, pc.dt, damp, g_h_out);

    atomic_add_f32(out_bits1, ic, dp_hx.d);
    atomic_add_f32(out_bits2, ic, dp_hy.d);
    atomic_add_f32(out_bits0, ic, dp_ez_c.d);
    if (has_r) atomic_add_f32(out_bits0, ir, dp_ez_r.d);
    if (has_d) atomic_add_f32(out_bits0, id, dp_ez_d.d);
}

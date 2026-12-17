// domains/maxwell_fdtd_core.slang — [Differentiable] 2D TMz Maxwell FDTD Yee-grid stencils.
// Normalized units (c = mu0 = eps0 = dx = dy = 1, dt = 0.5 < 1/sqrt(2) CFL bound):
//   Hx' = damp * (Hx - dt * (Ez[y+1,x] - Ez[y,x]))
//   Hy' = damp * (Hy + dt * (Ez[y,x+1] - Ez[y,x]))
//   Ez' = damp * (Ez + (dt / eps) * ((Hy[y,x] - Hy[y,x-1]) - (Hx[y,x] - Hx[y-1,x]))) + Jz
module maxwell_fdtd_core;

public void atomic_add_f32(RWStructuredBuffer<uint> buf, uint idx, float val) {
    if (val == 0.0f) return;
    uint expected = buf[idx];
    for (int iter = 0; iter < 64; ++iter) {
        uint desired = asuint(asfloat(expected) + val);
        uint prev;
        InterlockedCompareExchange(buf[idx], expected, desired, prev);
        if (prev == expected) break;
        expected = prev;
    }
}

// Smooth absorbing sponge near box walls (prevents boundary reflections).
public float boundary_damp(uint x, uint y, uint W, uint H, uint pad) {
    uint dx = min(x, W - 1u - x);
    uint dy = min(y, H - 1u - y);
    uint d = min(dx, dy);
    if (d >= pad) return 1.0f;
    float s = float(pad - d) / float(pad);
    return 1.0f - 0.14f * s * s;
}

[Differentiable]
public float2 fdtd_h_stencil(
    float hx,
    float hy,
    float ez_c,
    float ez_r,
    float ez_d,
    no_diff float dt,
    no_diff float damp
) {
    float hx_new = damp * (hx - dt * (ez_d - ez_c));
    float hy_new = damp * (hy + dt * (ez_r - ez_c));
    return float2(hx_new, hy_new);
}

[Differentiable]
public float fdtd_e_stencil(
    float ez,
    float hx_c,
    float hx_u,
    float hy_c,
    float hy_l,
    float eps,
    no_diff float dt,
    no_diff float damp,
    no_diff float jz
) {
    float curl_h = (hy_c - hy_l) - (hx_c - hx_u);
    return damp * (ez + (dt / eps) * curl_h) + jz;
}

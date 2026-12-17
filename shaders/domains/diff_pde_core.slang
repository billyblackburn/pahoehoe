// domains/diff_pde_core.slang — Reusable [Differentiable] nonlinear 2D diffusion-cooling PDE stencil.
module diff_pde_core;

// Portable Vulkan 1.2 float atomic add via CAS loop (no VK_EXT_shader_atomic_float required).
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

// One explicit step of a nonlinear 2D diffusion + cubic radiative-cooling PDE:
//   u_{t+1} = u_t + alpha * (l + r + u + d - 4*c) - gamma * c^3
// Because of the nonlinear -gamma * c^3 term, this PDE cannot be inverted with a linear FFT.
// Slang's [Differentiable] + bwd_diff() generates the exact reverse-mode adjoint automatically.
[Differentiable]
public float pde_step_stencil(
    float c,
    float l,
    float r,
    float u,
    float d,
    no_diff float alpha,
    no_diff float gamma
) {
    float lap = (l + r + u + d) - 4.0f * c;
    return c + alpha * lap - gamma * c * c * c;
}

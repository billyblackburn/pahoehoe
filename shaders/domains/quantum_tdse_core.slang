// domains/quantum_tdse_core.slang — Reusable [Differentiable] 2D Time-Dependent Schrödinger stencil.
// Symplectic leapfrog split of:  i d(psi)/dt = (-0.5 * laplacian + V(x,y)) * psi
//   Real half-step:  psi_r' = psi_r - dt * (0.5 * lap(psi_i) - V * psi_i)
//   Imag half-step:  psi_i' = psi_i + dt * (0.5 * lap(psi_r') - V * psi_r')
module quantum_tdse_core;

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

// Generic symplectic TDSE stencil (sign = -1.0 for real update, +1.0 for imag update).
// Differentiable wrt BOTH the wavefunction (self & 4 neighbors) AND the potential V(x,y).
[Differentiable]
public float tdse_leapfrog_stencil(
    float self_val,
    float other_c,
    float other_l,
    float other_r,
    float other_u,
    float other_d,
    float pot_v,
    no_diff float dt,
    no_diff float sgn
) {
    float lap = (other_l + other_r + other_u + other_d) - 4.0f * other_c;
    // H * other = -0.5 * lap + V * other
    // Real: psi_r' = psi_r + dt * (-0.5 * lap(psi_i) + V * psi_i)  -> sgn = +1.0
    // Imag: psi_i' = psi_i - dt * (-0.5 * lap(psi_r) + V * psi_r)  -> sgn = -1.0
    float h_other = -0.5f * lap + pot_v * other_c;
    return self_val + sgn * dt * h_other;
}

// Probability density |psi|^2 = psi_r^2 + psi_i^2 and MSE wrt target density.
[Differentiable]
public float prob_mse_cell(float pr, float pi, no_diff float target_prob) {
    float prob = pr * pr + pi * pi;
    float err = prob - target_prob;
    return err * err;
}

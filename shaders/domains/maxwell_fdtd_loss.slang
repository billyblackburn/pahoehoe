// domains/maxwell_fdtd_loss.slang — Optical port intensity gradient, masking, and buffer zeroing.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<float> ez;
[[vk::binding(1, 0)]] StructuredBuffer<float> mask;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out0;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> out1;

struct FdtdLossPC {
    uint n;
    float weight;   // e.g. -2.0 / M for maximizing weighted intensity sum(mask * ez^2)
    float eps_min;
    float eps_max;
};

[[vk::push_constant]]
ConstantBuffer<FdtdLossPC> pc;

// Accumulates dL/d(ez) = weight * mask * ez into out0 (used over time-averaging window).
[shader("compute")]
[numthreads(256, 1, 1)]
void fdtd_intensity_grad_add(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        out0[i] += pc.weight * mask[i] * ez[i];
    }
}

// Masks grad_eps to the design region (zero outside) and clamps eps to [eps_min, eps_max].
[shader("compute")]
[numthreads(256, 1, 1)]
void fdtd_mask_grad(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        out0[i] = out0[i] * mask[i];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fdtd_clamp_eps(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        if (mask[i] > 0.5f) {
            out0[i] = clamp(out0[i], pc.eps_min, pc.eps_max);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fdtd_zero_two(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        out0[i] = 0.0f;
        out1[i] = 0.0f;
    }
}

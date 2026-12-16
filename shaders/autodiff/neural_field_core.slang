// autodiff/neural_field_core.slang — Reusable [Differentiable] 2D Neural Field MLP module.
// Architecture: 10 Fourier features -> 16 (SiLU) -> 16 (SiLU) -> 3 (Sigmoid RGB) = 499 params.

module neural_field_core;

import activations;

public static const uint IN_DIM = 10u;
public static const uint H1 = 16u;
public static const uint H2 = 16u;
public static const uint OUT_DIM = 3u;
public static const uint N_PARAMS = 499u;

static const uint OFF_W1 = 0u;    // 10 * 16 = 160
static const uint OFF_B1 = 160u;  // 16
static const uint OFF_W2 = 176u;  // 16 * 16 = 256
static const uint OFF_B2 = 432u;  // 16
static const uint OFF_W3 = 448u;  // 16 * 3 = 48
static const uint OFF_B3 = 496u;  // 3

public struct MLPParams : IDifferentiable {
    public float p[N_PARAMS];
};

[Differentiable]
float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

[Differentiable]
public float3 eval_mlp(MLPParams w, no_diff float x, no_diff float y) {
    const float PI = 3.14159265f;
    float feat[IN_DIM];
    feat[0] = x;
    feat[1] = y;
    feat[2] = sin(PI * x);
    feat[3] = cos(PI * x);
    feat[4] = sin(PI * y);
    feat[5] = cos(PI * y);
    feat[6] = sin(2.0f * PI * x);
    feat[7] = cos(2.0f * PI * x);
    feat[8] = sin(2.0f * PI * y);
    feat[9] = cos(2.0f * PI * y);

    float h1[H1];
    [ForceUnroll]
    for (uint j = 0u; j < H1; ++j) {
        float acc = w.p[OFF_B1 + j];
        [ForceUnroll]
        for (uint i = 0u; i < IN_DIM; ++i) {
            acc += feat[i] * w.p[OFF_W1 + i * H1 + j];
        }
        h1[j] = Silu.apply(acc);
    }

    float h2[H2];
    [ForceUnroll]
    for (uint j = 0u; j < H2; ++j) {
        float acc = w.p[OFF_B2 + j];
        [ForceUnroll]
        for (uint i = 0u; i < H1; ++i) {
            acc += h1[i] * w.p[OFF_W2 + i * H2 + j];
        }
        h2[j] = Silu.apply(acc);
    }

    float3 rgb;
    [ForceUnroll]
    for (uint c = 0u; c < OUT_DIM; ++c) {
        float acc = w.p[OFF_B3 + c];
        [ForceUnroll]
        for (uint i = 0u; i < H2; ++i) {
            acc += h2[i] * w.p[OFF_W3 + i * OUT_DIM + c];
        }
        rgb[c] = sigmoid_f(acc);
    }
    return rgb;
}

[Differentiable]
public float pixel_mse(MLPParams w, no_diff float x, no_diff float y, no_diff float3 target) {
    float3 pred = eval_mlp(w, x, y);
    float3 diff = pred - target;
    return dot(diff, diff) / 3.0f;
}

public void atomic_add_f32(RWStructuredBuffer<uint> buf, uint idx, float delta) {
    if (delta == 0.0f) return;
    uint expected = buf[idx];
    while (true) {
        uint desired = asuint(asfloat(expected) + delta);
        uint original;
        InterlockedCompareExchange(buf[idx], expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}

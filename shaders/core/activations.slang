// core/activations.slang — Reusable Slang interface + generic activations.
// Replaces Python AST/string-template shader generation with compile-time
// type-checked generics and first-class [Differentiable] support.

module activations;

public interface IActivation {
    [Differentiable]
    static float apply(float x);
}

public struct Relu : IActivation {
    [Differentiable]
    public static float apply(float x) {
        return x > 0.0f ? x : 0.0f;
    }
}

public struct Silu : IActivation {
    [Differentiable]
    public static float apply(float x) {
        float s = 1.0f / (1.0f + exp(-x));
        return x * s;
    }
}

public struct Gelu : IActivation {
    [Differentiable]
    public static float apply(float x) {
        // Hendrycks & Gimpel tanh approximation
        const float c = 0.7978845608f; // sqrt(2 / pi)
        float inner = c * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanh(inner));
    }
}

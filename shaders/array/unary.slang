// array/unary.slang — Vectorized (float4 / Load4-Store4) elementwise unary ops & generators.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 12-byte push constants.
// Grid: ceil(n / 1024) workgroups of 256 threads (4 elements per thread).

[[vk::binding(0, 0)]] ByteAddressBuffer X;
[[vk::binding(1, 0)]] RWByteAddressBuffer Y;

struct UnaryPC {
    uint n;
    float p0;
    float p1;
};

[[vk::push_constant]]
ConstantBuffer<UnaryPC> pc;

interface IUnaryOp {
    static float apply(float x, uint idx, float p0, float p1);
}

struct Neg : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return -x; } }
struct Abs : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return abs(x); } }
struct Exp : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return exp(x); } }
struct Log : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return log(x); } }
struct Sqrt : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return (isnan(x) || x < 0.0f) ? asfloat(0x7FC00000u) : ((x == 0.0f) ? x : sqrt(x)); } }
struct Sin : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return sin(x); } }
struct Cos : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return cos(x); } }
struct Tanh : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return tanh(x); } }
struct Square : IUnaryOp  { static float apply(float x, uint i, float p0, float p1) { return x * x; } }
struct Recip : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return 1.0f / x; } }
struct Relu : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return max(x, 0.0f); } }
struct Sigmoid : IUnaryOp { static float apply(float x, uint i, float p0, float p1) { return 1.0f / (1.0f + exp(-x)); } }
struct Silu : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return x / (1.0f + exp(-x)); } }
struct Gelu : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanh(c));
    }
}
struct Clip : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return clamp(x, p0, p1); } }
struct Fill : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return p0; } }
struct Arange : IUnaryOp  { static float apply(float x, uint i, float p0, float p1) { return p0 + float(i) * p1; } }
struct Floor : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return floor(x); } }
struct Ceil : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return ceil(x); } }
struct Trunc : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return trunc(x); } }
struct Round : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return round(x); } }
struct Sign : IUnaryOp {
    // Explicit NaN propagation: Slang's built-in sign(NaN) returns -1.0f.
    // Integer bit construction guarantees +0.0 for +-0; the float ternary folds to
    // FSign on Intel ANV, which preserves -0.0 for zero inputs (Array API expects +0).
    static float apply(float x, uint i, float p0, float p1) {
        uint bits = asuint(x);
        uint mag = bits & 0x7FFFFFFFu;
        uint sign = bits & 0x80000000u;
        bool is_zero = (mag == 0u);
        bool is_nan = (mag > 0x7F800000u);
        uint out_bits = is_nan ? bits : (is_zero ? 0u : (sign | 0x3F800000u));
        return asfloat(out_bits);
    }
}
struct Exp2 : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return exp2(x); } }
struct Expm1 : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x)) return x;
        if (abs(x) < 0.5f) {
            return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x * (1.0f / 720.0f + x * (1.0f / 5040.0f + x * (1.0f / 40320.0f))))))));
        }
        return exp(x) - 1.0f;
    }
}
struct Log2 : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return log2(x); } }
struct Log10 : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return log10(x); } }
struct Log1p : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x) || x < -1.0f) return asfloat(0x7FC00000u);
        if (x == -1.0f) return asfloat(0xFF800000u);
        if (isinf(x)) return x;
        float u = 1.0f + x;
        if (u == 1.0f) return x;
        return log(u) * (x / (u - 1.0f));
    }
}
struct Cbrt : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x) || isinf(x) || x == 0.0f) return x;
        float ax = abs(x);
        float y = exp2(log2(ax) * (1.0f / 3.0f));
        y = y - (y * y * y - ax) / (3.0f * y * y);
        return asfloat((asuint(y) & 0x7FFFFFFFu) | (asuint(x) & 0x80000000u));
    }
}
struct Tan : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return tan(x); } }
struct Sinh : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return sinh(x); } }
struct Cosh : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return cosh(x); } }
// asin/acos via atan2 + sqrt avoids Intel ANV's low-accuracy Asin/Acos approximations (~4e-4 rel near +-1).
struct Asin : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (x == 0.0f) return x;
        float t = (1.0f - x) * (1.0f + x);
        float d = (t < 0.0f) ? asfloat(0x7FC00000u) : sqrt(t);
        return atan2(x, d);
    }
}
struct Acos : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        float t = (1.0f - x) * (1.0f + x);
        float d = (t < 0.0f) ? asfloat(0x7FC00000u) : sqrt(t);
        return atan2(d, x);
    }
}
struct Atan : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return atan(x); } }
struct Asinh : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return asinh(x); } }
struct Acosh : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return acosh(x); } }
struct Atanh : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return atanh(x); } }

void run_unary<Op : IUnaryOp>(uint tid_x) {
    uint base = tid_x * 4u;
    if (base + 3u < pc.n) {
        uint4 xb = X.Load4(base * 4u);
        float4 x = asfloat(xb);
        float4 y = float4(
            Op::apply(x.x, base + 0u, pc.p0, pc.p1),
            Op::apply(x.y, base + 1u, pc.p0, pc.p1),
            Op::apply(x.z, base + 2u, pc.p0, pc.p1),
            Op::apply(x.w, base + 3u, pc.p0, pc.p1)
        );
        Y.Store4(base * 4u, asuint(y));
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + k;
        if (i < pc.n) {
            float xi = asfloat(X.Load(i * 4u));
            Y.Store(i * 4u, asuint(Op::apply(xi, i, pc.p0, pc.p1)));
        }
    }
}

// Generators skip reading X altogether (halves memory traffic when X aliases Y).
void run_gen<Op : IUnaryOp>(uint tid_x) {
    uint base = tid_x * 4u;
    if (base + 3u < pc.n) {
        float4 y = float4(
            Op::apply(0.0f, base + 0u, pc.p0, pc.p1),
            Op::apply(0.0f, base + 1u, pc.p0, pc.p1),
            Op::apply(0.0f, base + 2u, pc.p0, pc.p1),
            Op::apply(0.0f, base + 3u, pc.p0, pc.p1)
        );
        Y.Store4(base * 4u, asuint(y));
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + k;
        if (i < pc.n) {
            Y.Store(i * 4u, asuint(Op::apply(0.0f, i, pc.p0, pc.p1)));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)] void unary_neg(uint3 tid : SV_DispatchThreadID)     { run_unary<Neg>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_abs(uint3 tid : SV_DispatchThreadID)     { run_unary<Abs>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_exp(uint3 tid : SV_DispatchThreadID)     { run_unary<Exp>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_log(uint3 tid : SV_DispatchThreadID)     { run_unary<Log>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sqrt(uint3 tid : SV_DispatchThreadID)    { run_unary<Sqrt>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sin(uint3 tid : SV_DispatchThreadID)     { run_unary<Sin>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_cos(uint3 tid : SV_DispatchThreadID)     { run_unary<Cos>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_tanh(uint3 tid : SV_DispatchThreadID)    { run_unary<Tanh>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_square(uint3 tid : SV_DispatchThreadID)  { run_unary<Square>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_recip(uint3 tid : SV_DispatchThreadID)   { run_unary<Recip>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_relu(uint3 tid : SV_DispatchThreadID)    { run_unary<Relu>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sigmoid(uint3 tid : SV_DispatchThreadID) { run_unary<Sigmoid>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_silu(uint3 tid : SV_DispatchThreadID)    { run_unary<Silu>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_gelu(uint3 tid : SV_DispatchThreadID)    { run_unary<Gelu>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_clip(uint3 tid : SV_DispatchThreadID)    { run_unary<Clip>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_fill(uint3 tid : SV_DispatchThreadID)    { run_gen<Fill>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_arange(uint3 tid : SV_DispatchThreadID)  { run_gen<Arange>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_floor(uint3 tid : SV_DispatchThreadID)   { run_unary<Floor>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_ceil(uint3 tid : SV_DispatchThreadID)    { run_unary<Ceil>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_trunc(uint3 tid : SV_DispatchThreadID)   { run_unary<Trunc>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_round(uint3 tid : SV_DispatchThreadID)   { run_unary<Round>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sign(uint3 tid : SV_DispatchThreadID)    { run_unary<Sign>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_exp2(uint3 tid : SV_DispatchThreadID)    { run_unary<Exp2>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_expm1(uint3 tid : SV_DispatchThreadID)   { run_unary<Expm1>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_log2(uint3 tid : SV_DispatchThreadID)    { run_unary<Log2>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_log10(uint3 tid : SV_DispatchThreadID)   { run_unary<Log10>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_log1p(uint3 tid : SV_DispatchThreadID)   { run_unary<Log1p>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_cbrt(uint3 tid : SV_DispatchThreadID)    { run_unary<Cbrt>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_tan(uint3 tid : SV_DispatchThreadID)     { run_unary<Tan>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sinh(uint3 tid : SV_DispatchThreadID)    { run_unary<Sinh>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_cosh(uint3 tid : SV_DispatchThreadID)    { run_unary<Cosh>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_asin(uint3 tid : SV_DispatchThreadID)    { run_unary<Asin>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_acos(uint3 tid : SV_DispatchThreadID)    { run_unary<Acos>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_atan(uint3 tid : SV_DispatchThreadID)    { run_unary<Atan>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_asinh(uint3 tid : SV_DispatchThreadID)   { run_unary<Asinh>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_acosh(uint3 tid : SV_DispatchThreadID)   { run_unary<Acosh>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_atanh(uint3 tid : SV_DispatchThreadID)   { run_unary<Atanh>(tid.x); }

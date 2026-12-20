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
struct Sqrt : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return sqrt(x); } }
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

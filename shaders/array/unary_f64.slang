// array/unary_f64.slang — Capability-gated float64 elementwise arithmetic and generators.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 32-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<double> Y;

struct UnaryPC64 {
    uint n;
    uint op;
    uint pad0;
    uint pad1;
    double p0;
    double p1;
};

[[vk::push_constant]]
ConstantBuffer<UnaryPC64> pc;

static double _u64_qnan() {
    return bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
}

// NumPy rint: round to nearest integer, ties to even (portable across backends).
static double _rint_even(double x) {
    if (isnan(x) || isinf(x) || x == 0.0lf) return x;
    double r = floor(x);
    double frac = x - r;
    if (frac > 0.5lf) {
        r = r + 1.0lf;
    } else if (frac == 0.5lf) {
        double half = r * 0.5lf;
        if (half != floor(half)) r = r + 1.0lf;
    }
    if (r == 0.0lf && x < 0.0lf) r = -0.0lf;
    return r;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void unary_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    double x = X[i];
    double r = 0.0lf;
    uint op = pc.op;
    if (op == 0u) r = -x;
    else if (op == 1u) r = abs(x);
    else if (op == 2u) r = sqrt(x);
    else if (op == 3u) r = floor(x);
    else if (op == 4u) r = ceil(x);
    else if (op == 5u) r = trunc(x);
    else if (op == 6u) r = _rint_even(x);
    else if (op == 7u) {
        if (isnan(x)) r = x;
        else if (x > 0.0lf) r = 1.0lf;
        else if (x < 0.0lf) r = -1.0lf;
        else r = 0.0lf;
    }
    else if (op == 8u) r = x * x;
    else if (op == 9u) r = 1.0lf / x;
    else if (op == 10u) r = isnan(x) ? x : max(x, 0.0lf);
    else if (op == 11u) r = isnan(x) ? x : min(max(x, pc.p0), pc.p1);
    else if (op == 12u) r = pc.p0;
    else if (op == 13u) r = pc.p0 + double(i) * pc.p1;
    else r = _u64_qnan();
    Y[i] = r;
}

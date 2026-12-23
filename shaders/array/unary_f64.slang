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

// Pure IEEE-754 double exp(x) using Cody-Waite range reduction + Horner polynomial.
// Avoids 64-bit SPIR-V ExtInst exp2/exp intrinsics that crash Mesa RADV ACO.
static double _f64_exp(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x > 709.78271289338397lf) return bit_cast<double>(uint64_t(0x7FF0000000000000ULL));
    if (x < -745.13321910194122lf) return 0.0lf;
    if (x == 0.0lf) return 1.0lf;

    const double INV_LN2 = 1.44269504088896340736lf;
    const double LN2_HI  = 0.69314718036912381649lf;
    const double LN2_LO  = 1.90821492927058770002e-10lf;

    double kf = _rint_even(x * INV_LN2);
    int k = int(kf);
    double r = (x - kf * LN2_HI) - kf * LN2_LO;

    double p = 1.0lf / 6227020800.0lf;
    p = p * r + 1.0lf / 479001600.0lf;
    p = p * r + 1.0lf / 39916800.0lf;
    p = p * r + 1.0lf / 3628800.0lf;
    p = p * r + 1.0lf / 362880.0lf;
    p = p * r + 1.0lf / 40320.0lf;
    p = p * r + 1.0lf / 5040.0lf;
    p = p * r + 1.0lf / 720.0lf;
    p = p * r + 1.0lf / 120.0lf;
    p = p * r + 1.0lf / 24.0lf;
    p = p * r + 1.0lf / 6.0lf;
    p = p * r + 0.5lf;
    p = p * r + 1.0lf;
    p = p * r + 1.0lf;

    if (k < -1022) {
        int k1 = k + 512;
        double s0 = bit_cast<double>(uint64_t(511) << 52u); // 2^-512
        double s1 = bit_cast<double>(uint64_t(k1 + 1023) << 52u);
        return (p * s1) * s0;
    }
    double scale = bit_cast<double>(uint64_t(k + 1023) << 52u);
    return p * scale;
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
    else if (op == 14u) r = _f64_exp(x);
    else r = _u64_qnan();
    Y[i] = r;
}

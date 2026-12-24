// shaders/random/philox_f64.slang — Capability-gated 53-bit Philox4x32-10 RNG (float64).
// Uses pure IEEE-754 double log + Marsaglia polar method (zero 64-bit SPIR-V transcendentals).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 48-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] RWByteAddressBuffer Out0;

struct RngPC64 {
    uint n;
    uint key0;
    uint key1;
    uint ctr_lo;
    uint ctr_hi;
    uint flags;
    double p0;
    double p1;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<RngPC64> pc;

static void mulhilo32(uint a, uint b, out uint hi, out uint lo) {
    uint a0 = a & 0xFFFFu;
    uint a1 = a >> 16u;
    uint b0 = b & 0xFFFFu;
    uint b1 = b >> 16u;
    uint p0 = a0 * b0;
    uint p1 = a0 * b1;
    uint p2 = a1 * b0;
    uint p3 = a1 * b1;
    uint mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    lo = (p0 & 0xFFFFu) | (mid << 16u);
    hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
}

static uint4 philox4x32_10(uint4 ctr, uint2 key) {
    static const uint M0 = 0xD2511F53u;
    static const uint M1 = 0xCD9E8D57u;
    static const uint W0 = 0x9E3779B9u;
    static const uint W1 = 0xBB67AE85u;
    [unroll]
    for (uint r = 0u; r < 10u; ++r) {
        uint hi0, lo0, hi1, lo1;
        mulhilo32(M0, ctr.x, hi0, lo0);
        mulhilo32(M1, ctr.z, hi1, lo1);
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

static void add64(uint lo, uint hi, uint inc, out uint out_lo, out uint out_hi) {
    out_lo = lo + inc;
    out_hi = hi + ((out_lo < lo) ? 1u : 0u);
}

static double u64_to_f64_01(uint w0, uint w1) {
    uint64_t u53 = (uint64_t(w0) << 21u) | (uint64_t(w1) >> 11u);
    return double(u53) * (1.0lf / 9007199254740992.0lf);
}

static void store_f64(RWByteAddressBuffer b, uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

static double _f64_log(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t exp_bits = (bits >> 52u) & 0x7FFULL;
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    if (exp_bits == 0ULL && frac == 0ULL) return -1e300lf;
    int e = int(exp_bits) - 1023;
    double m = bit_cast<double>(frac | 0x3FF0000000000000ULL);
    if (m > 1.41421356237309504880lf) {
        m *= 0.5lf;
        e += 1;
    }
    double t = (m - 1.0lf) / (m + 1.0lf);
    double s = t * t;
    double p = 1.0lf / 23.0lf;
    p = p * s + 1.0lf / 21.0lf;
    p = p * s + 1.0lf / 19.0lf;
    p = p * s + 1.0lf / 17.0lf;
    p = p * s + 1.0lf / 15.0lf;
    p = p * s + 1.0lf / 13.0lf;
    p = p * s + 1.0lf / 11.0lf;
    p = p * s + 1.0lf / 9.0lf;
    p = p * s + 1.0lf / 7.0lf;
    p = p * s + 1.0lf / 5.0lf;
    p = p * s + 1.0lf / 3.0lf;
    p = p * s + 1.0lf;
    double ln_m = 2.0lf * t * p;
    const double LN2_HI = 0.69314718036912381649lf;
    const double LN2_LO = 1.90821492927058770002e-10lf;
    double ef = double(e);
    return ef * LN2_HI + (ln_m + ef * LN2_LO);
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_uniform_f64(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 2u;
    if (base >= pc.n) return;
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, tid.x, clo, chi);
    uint4 r = philox4x32_10(uint4(clo, chi, 0u, 0u), uint2(pc.key0, pc.key1));
    double span = pc.p1 - pc.p0;
    double u0 = u64_to_f64_01(r.x, r.y);
    double u1 = u64_to_f64_01(r.z, r.w);
    store_f64(Out0, base, pc.p0 + span * u0);
    if (base + 1u < pc.n) {
        store_f64(Out0, base + 1u, pc.p0 + span * u1);
    }
}

// Marsaglia polar method (pure double log + sqrt, zero sin/cos).
[shader("compute")] [numthreads(256, 1, 1)]
void rng_normal_f64(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 2u;
    if (base >= pc.n) return;
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, tid.x, clo, chi);
    uint2 key = uint2(pc.key0, pc.key1);
    double z0 = 0.0lf;
    double z1 = 0.0lf;
    for (uint it = 0u; it < 256u; ++it) {
        uint4 r = philox4x32_10(uint4(clo, chi, it, 0u), key);
        double u = 2.0lf * u64_to_f64_01(r.x, r.y) - 1.0lf;
        double v = 2.0lf * u64_to_f64_01(r.z, r.w) - 1.0lf;
        double s = u * u + v * v;
        if (s > 0.0lf && s < 1.0lf) {
            double mul = sqrt(-2.0lf * _f64_log(s) / s);
            z0 = u * mul;
            z1 = v * mul;
            break;
        }
    }
    store_f64(Out0, base, pc.p0 + pc.p1 * z0);
    if (base + 1u < pc.n) {
        store_f64(Out0, base + 1u, pc.p0 + pc.p1 * z1);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_exponential_f64(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 2u;
    if (base >= pc.n) return;
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, tid.x, clo, chi);
    uint4 r = philox4x32_10(uint4(clo, chi, 0u, 0u), uint2(pc.key0, pc.key1));
    double u0 = u64_to_f64_01(r.x, r.y);
    double u1 = u64_to_f64_01(r.z, r.w);
    store_f64(Out0, base, -pc.p0 * _f64_log(1.0lf - u0));
    if (base + 1u < pc.n) {
        store_f64(Out0, base + 1u, -pc.p0 * _f64_log(1.0lf - u1));
    }
}

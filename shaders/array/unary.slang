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

static const float U_PI = 3.14159265358979323846f;
static const float U_PIO2 = 1.57079632679489661923f;
static const float U_PIO4 = 0.78539816339744830962f;
static const float U_LN2 = 0.69314718055994530942f;
static const float U_LN2_HI = 0.693145751953125f;
static const float U_LN2_LO = 1.4286068203094172e-6f;

// 2/pi in 256-bit fixed point (k = 0 -> LSW, k = 7 -> MSW) for float32 Payne-Hanek.
uint u_ph_lsb_word(uint k) {
    if (k == 0u) return 0xDEBBC561u;
    if (k == 1u) return 0xFE5163ABu;
    if (k == 2u) return 0x3C439041u;
    if (k == 3u) return 0xDB629599u;
    if (k == 4u) return 0xF534DDC0u;
    if (k == 5u) return 0xFC2757D1u;
    if (k == 6u) return 0x4E441529u;
    if (k == 7u) return 0xA2F9836Eu;
    return 0u;
}

float2 u_sincos_eval(float r, uint q) {
    float r2 = r * r;
    float sv = r * (1.0f + r2 * (-1.66666671586e-1f + r2 * (8.33333376795e-3f + r2 * (-1.98412698413e-4f + r2 * 2.75573192240e-6f))));
    float cv = 1.0f + r2 * (-0.5f + r2 * (4.16666679084e-2f + r2 * (-1.38888892252e-3f + r2 * (2.48015876423e-5f + r2 * (-2.75573142975e-7f)))));
    q &= 3u;
    if (q == 0u) return float2(sv, cv);
    if (q == 1u) return float2(cv, -sv);
    if (q == 2u) return float2(-sv, -cv);
    return float2(-cv, sv);
}

float2 u_sincos_payne_hanek(float ax) {
    uint u = asuint(ax);
    uint m = (u & 0x007FFFFFu) | 0x00800000u;
    int e = int((u >> 23u) & 0xFFu) - 150;
    uint o = uint(207 - e);
    uint k = o >> 5u;
    uint bs = o & 31u;
    uint w0 = u_ph_lsb_word(k);
    uint w1 = u_ph_lsb_word(k + 1u);
    uint w2 = u_ph_lsb_word(k + 2u);
    uint T_lo;
    uint T_hi;
    if (bs == 0u) {
        T_lo = w0;
        T_hi = w1;
    } else {
        uint inv = 32u - bs;
        T_lo = (w0 >> bs) | (w1 << inv);
        T_hi = (w1 >> bs) | (w2 << inv);
    }
    uint m0 = m & 0xFFFFu;
    uint m1 = m >> 16u;
    uint t0 = T_lo & 0xFFFFu;
    uint t1 = T_lo >> 16u;
    uint p00 = m0 * t0;
    uint p01 = m0 * t1;
    uint p10 = m1 * t0;
    uint p11 = m1 * t1;
    uint mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    uint lo = (p00 & 0xFFFFu) | (mid << 16u);
    uint hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    uint hi_sum = hi + m * T_hi;
    uint S = (lo >> 23u) | (hi_sum << 9u);
    uint q = (S >> 26u) & 3u;
    int fi = int(S & 0x03FFFFFFu);
    if (fi >= 0x02000000) {
        fi -= 0x04000000;
        q = (q + 1u) & 3u;
    }
    float r = float(fi) * 2.3406689919625023e-08f;
    return u_sincos_eval(r, q);
}

// Accurate float32 sin/cos via 3-part Cody-Waite (|x|<=1e4) and 256-bit Payne-Hanek (|x|>1e4).
float2 u_sincos(float x) {
    if (isnan(x) || isinf(x)) {
        float qnan = asfloat(0x7FC00000u);
        return float2(qnan, qnan);
    }
    if (abs(x) > 64.0f) {
        float2 sc = u_sincos_payne_hanek(abs(x));
        if (x < 0.0f) sc.x = -sc.x;
        return sc;
    }
    float q = round(x * (2.0f / U_PI));
    // Exact 8-bit mantissa splits: q*p1, q*p2, q*p3 are bit-exact even without hardware FMA.
    // Keep the reduction chain precise so optimizing drivers cannot reassociate it.
    const float PIO2_1 = 1.5703125f;
    const float PIO2_2 = 0.0004825592041015625f;
    const float PIO2_3 = 1.2665987014770508e-06f;
    const float PIO2_4 = 9.920935184482005e-10f;
    precise float r = (((x - q * PIO2_1) - q * PIO2_2) - q * PIO2_3) - q * PIO2_4;
    return u_sincos_eval(r, uint(int(q) & 3));
}

// Accurate float32 exp via FMA Cody-Waite reduction + degree-7 Taylor + split 2^k scaling.
float u_exp_f32(float x) {
    if (isnan(x)) return x;
    if (x >= 88.72283935546875f) return asfloat(0x7F800000u);
    if (x <= -104.0f) return 0.0f;
    float kf = round(x * 1.4426950408889634f);
    int k = int(kf);
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286068207092285e-6f;
    float r = fma(-kf, LN2_LO, fma(-kf, LN2_HI, x));
    float p = 1.0f / 5040.0f;
    p = fma(p, r, 1.0f / 720.0f);
    p = fma(p, r, 1.0f / 120.0f);
    p = fma(p, r, 1.0f / 24.0f);
    p = fma(p, r, 1.0f / 6.0f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    if (k <= -125) {
        // Pure-integer subnormal bit construction prevents driver FTZ flushing in [-104, -87.3].
        uint pu = asuint(p);
        int pe = int((pu >> 23u) & 0xFFu) - 127;
        int eff_e = pe + k;
        if (eff_e < -126) {
            if (eff_e < -150) return 0.0f;
            uint mant = (pu & 0x007FFFFFu) | 0x00800000u;
            int shift = -126 - eff_e;
            if (shift >= 25) return 0.0f;
            uint half_bit = 1u << uint(shift - 1);
            return asfloat((mant + half_bit) >> uint(shift));
        }
    }
    int k1 = clamp(k, -126, 127);
    int k2 = k - k1;
    return p * asfloat(uint(k1 + 127) << 23u) * asfloat(uint(k2 + 127) << 23u);
}

// Accurate float32 natural log via integer subnormal normalization, exponent/mantissa
// reduction to [sqrt(0.5), sqrt(2)], and atanh-series polynomial with split ln(2).
float u_log_f32(float x) {
    uint bits = asuint(x);
    uint mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return x;
    if (mag == 0u) return asfloat(0xFF800000u);
    if ((bits & 0x80000000u) != 0u) return asfloat(0x7FC00000u);
    if (mag == 0x7F800000u) return x;
    int e;
    uint mbits;
    if ((mag & 0x7F800000u) == 0u) {
        uint m = mag;
        e = -126;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            e -= 1;
        }
        mbits = (m & 0x007FFFFFu) | 0x3F800000u;
    } else {
        e = int((mag >> 23u) & 0xFFu) - 127;
        mbits = (mag & 0x007FFFFFu) | 0x3F800000u;
    }
    float m = asfloat(mbits);
    if (m > 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 1.0f / 17.0f;
    p = fma(p, t2, 1.0f / 15.0f);
    p = fma(p, t2, 1.0f / 13.0f);
    p = fma(p, t2, 1.0f / 11.0f);
    p = fma(p, t2, 1.0f / 9.0f);
    p = fma(p, t2, 1.0f / 7.0f);
    p = fma(p, t2, 1.0f / 5.0f);
    p = fma(p, t2, 1.0f / 3.0f);
    p = fma(p, t2, 1.0f);
    float poly = 2.0f * t * p;
    float ef = float(e);
    return fma(ef, U_LN2_HI, poly + ef * U_LN2_LO);
}

float u_log1p_f32(float x) {
    if (isnan(x) || x < -1.0f) return asfloat(0x7FC00000u);
    if (x == -1.0f) return asfloat(0xFF800000u);
    if (isinf(x)) return x;
    if (x == 0.0f) return x;
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    // For large x, 1+x rounds to x and x/(u-1) hits reciprocal `/` underflow on RADV.
    if (x > 1.0e6f) return u_log_f32(x);
    return u_log_f32(u) * (x / (u - 1.0f));
}

float u_atan_poly(float t) {
    float t2 = t * t;
    float p = -1.0f / 19.0f;
    p = fma(p, t2, 1.0f / 17.0f);
    p = fma(p, t2, -1.0f / 15.0f);
    p = fma(p, t2, 1.0f / 13.0f);
    p = fma(p, t2, -1.0f / 11.0f);
    p = fma(p, t2, 1.0f / 9.0f);
    p = fma(p, t2, -1.0f / 7.0f);
    p = fma(p, t2, 1.0f / 5.0f);
    p = fma(p, t2, -1.0f / 3.0f);
    p = fma(p, t2, 1.0f);
    return t * p;
}

// Accurate float32 atan via range reduction to |t| <= tan(pi/8) + degree-19 odd polynomial.
float u_atan_f32(float x) {
    if (isnan(x)) return x;
    uint bits = asuint(x);
    float ax = abs(x);
    float r;
    if (ax <= 0.41421356237309503f) {
        r = u_atan_poly(ax);
    } else if (ax <= 2.414213562373095f) {
        r = U_PIO4 + u_atan_poly((ax - 1.0f) / (ax + 1.0f));
    } else {
        r = U_PIO2 - u_atan_poly(1.0f / ax);
    }
    if (ax == 0.0f) return x;
    return ((bits & 0x80000000u) != 0u) ? -r : r;
}

struct Neg : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return -x; } }
struct Abs : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return abs(x); } }
struct Exp : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return u_exp_f32(x); } }
struct Log : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return u_log_f32(x); } }
struct Sqrt : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        uint bits = asuint(x);
        uint mag = bits & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) return x;
        if (mag == 0u) return x;
        if ((bits & 0x80000000u) != 0u) return asfloat(0x7FC00000u);
        if ((mag & 0x7F800000u) == 0u) {
            // Normalize positive subnormal purely in integer ops so FTZ drivers compute exact sqrt.
            uint m = mag;
            int e = -126;
            while ((m & 0x00800000u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            float odd_factor = 1.0f;
            if ((e & 1) != 0) {
                e -= 1;
                odd_factor = 1.4142135623730951f;
            }
            float norm = asfloat((m & 0x007FFFFFu) | 0x3F800000u);
            float scale = asfloat(uint((e >> 1) + 127) << 23u);
            return sqrt(norm) * odd_factor * scale;
        }
        return sqrt(x);
    }
}
struct Sin : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return (x == 0.0f) ? x : u_sincos(x).x; } }
struct Cos : IUnaryOp     { static float apply(float x, uint i, float p0, float p1) { return (x == 0.0f) ? 1.0f : u_sincos(x).y; } }
struct Tanh : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x) || x == 0.0f) return x;
        float ax = abs(x);
        if (ax >= 9.02f) return (x < 0.0f) ? -1.0f : 1.0f;
        if (ax < 0.25f) {
            float x2 = x * x;
            return x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (-17.0f / 315.0f + x2 * (62.0f / 2835.0f)))));
        }
        float e = u_exp_f32(2.0f * ax) - 1.0f;
        float r = e / (e + 2.0f);
        return (x < 0.0f) ? -r : r;
    }
}
struct Square : IUnaryOp  { static float apply(float x, uint i, float p0, float p1) { return x * x; } }
struct Recip : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return 1.0f / x; } }
struct Relu : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return max(x, 0.0f); } }
struct Sigmoid : IUnaryOp { static float apply(float x, uint i, float p0, float p1) { return 1.0f / (1.0f + u_exp_f32(-x)); } }
struct Silu : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return x / (1.0f + u_exp_f32(-x)); } }
struct Gelu : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + Tanh::apply(c, i, p0, p1));
    }
}
struct Clip : IUnaryOp {
    // Explicit NaN propagation: SPIR-V FClamp / clamp(NaN, lo, hi) drops NaN.
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x)) return x;
        if (isnan(p0)) return p0;
        if (isnan(p1)) return p1;
        float y = x < p0 ? p0 : x;
        return y > p1 ? p1 : y;
    }
}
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
        return u_exp_f32(x) - 1.0f;
    }
}
struct Log2 : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return u_log_f32(x) * 1.4426950408889634f; } }
struct Log10 : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return u_log_f32(x) * 0.4342944819032518f; } }
struct Log1p : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        return u_log1p_f32(x);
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
struct Tan : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (x == 0.0f) return x;
        float2 sc = u_sincos(x);
        float q = sc.x / sc.y;
        if (!isfinite(q) || sc.y == 0.0f) return q;
        return fma(fma(-q, sc.y, sc.x), 1.0f / sc.y, q);
    }
}
struct Sinh : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x) || isinf(x) || x == 0.0f) return x;
        float ax = abs(x);
        if (ax < 0.5f) {
            float x2 = x * x;
            return x * (1.0f + x2 * ((1.0f / 6.0f) + x2 * ((1.0f / 120.0f) + x2 * ((1.0f / 5040.0f) + x2 * (1.0f / 362880.0f)))));
        }
        float r;
        if (ax > 88.0f) {
            r = u_exp_f32(ax - U_LN2);
        } else {
            float e = u_exp_f32(ax);
            r = 0.5f * (e - 1.0f / e);
        }
        return (x < 0.0f) ? -r : r;
    }
}
struct Cosh : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x)) return x;
        float ax = abs(x);
        if (isinf(ax)) return ax;
        if (ax > 88.0f) return u_exp_f32(ax - U_LN2);
        float e = u_exp_f32(ax);
        return 0.5f * (e + 1.0f / e);
    }
}
// asin/acos via the same accurate atan + sqrt; avoids driver Asin/Acos/Atan2 builtins.
struct Asin : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (x == 0.0f) return x;
        float t = (1.0f - x) * (1.0f + x);
        float d = (t < 0.0f) ? asfloat(0x7FC00000u) : sqrt(t);
        float r = u_atan_f32(abs(x) / d);
        return (x < 0.0f) ? -r : r;
    }
}
struct Acos : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        float t = (1.0f - x) * (1.0f + x);
        float d = (t < 0.0f) ? asfloat(0x7FC00000u) : sqrt(t);
        if (x > 0.0f) return u_atan_f32(d / x);
        if (x == 0.0f) return U_PIO2;
        return U_PI - u_atan_f32(d / (-x));
    }
}
struct Atan : IUnaryOp    { static float apply(float x, uint i, float p0, float p1) { return u_atan_f32(x); } }
struct Asinh : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        // Avoid builtin asinh overflow for large |x| (e.g. asinh(3e38) -> inf on Mesa).
        if (isnan(x) || isinf(x) || x == 0.0f) return x;
        float ax = abs(x);
        float r;
        if (ax > 1.0e8f) {
            r = u_log_f32(ax) + 0.6931471805599453f;
        } else {
            float ax2 = ax * ax;
            r = u_log1p_f32(ax + ax2 / (1.0f + sqrt(1.0f + ax2)));
        }
        return (x < 0.0f) ? -r : r;
    }
}
static float u_acosh_f32(float x) {
    if (isnan(x)) return x;
    if (x < 1.0f) return asfloat(0x7FC00000u);
    if (x == 1.0f) return 0.0f;
    if (isinf(x)) return x;
    if (x > 1.0e8f) return u_log_f32(x) + 0.6931471805599453f;
    float t = x - 1.0f;
    return u_log1p_f32(t + sqrt(t * (t + 2.0f)));
}
struct Acosh : IUnaryOp   { static float apply(float x, uint i, float p0, float p1) { return u_acosh_f32(x); } }
struct Atanh : IUnaryOp {
    static float apply(float x, uint i, float p0, float p1) {
        if (isnan(x) || x == 0.0f) return x;
        float ax = abs(x);
        if (ax > 1.0f) return asfloat(0x7FC00000u);
        if (ax == 1.0f) return asfloat(0x7F800000u | (asuint(x) & 0x80000000u));
        float r;
        if (ax < 0.125f) {
            float x2 = ax * ax;
            r = ax * (1.0f + x2 * ((1.0f / 3.0f) + x2 * ((1.0f / 5.0f) + x2 * ((1.0f / 7.0f) + x2 * (1.0f / 9.0f)))));
        } else {
            r = 0.5f * u_log1p_f32((2.0f * ax) / (1.0f - ax));
        }
        return (x < 0.0f) ? -r : r;
    }
}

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

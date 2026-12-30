// array/complex_ops.slang — complex64 (float2) arithmetic, predicates, shape, and reduction ops.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;

struct ComplexPC {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    float f0;
    float f1;
    int k0;
    int k1;
    uint4 v0;
    uint4 v1;
    int4 v2;
};

[[vk::push_constant]]
ConstantBuffer<ComplexPC> pc;

float2 load_c64(ByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load2(idx * 8u));
}

void store_c64(uint idx, float2 v) {
    Y.Store2(idx * 8u, asuint(v));
}

float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

float2 cdiv(float2 a, float2 b) {
    float abx = abs(b.x);
    float aby = abs(b.y);
    if (abx == 0.0f && aby == 0.0f) {
        return float2(a.x / 0.0f, a.y / 0.0f);
    }
    if (abx >= aby) {
        float r = b.y / b.x;
        float d = b.x + b.y * r;
        return float2((a.x + a.y * r) / d, (a.y - a.x * r) / d);
    }
    float r = b.x / b.y;
    float d = b.y + b.x * r;
    return float2((a.x * r + a.y) / d, (a.y * r - a.x) / d);
}

float c_hypot(float a, float b) {
    float x = abs(a);
    float y = abs(b);
    if (isinf(x) || isinf(y)) return asfloat(0x7F800000u);
    if (isnan(x) || isnan(y)) return asfloat(0x7FC00000u);
    float hi = max(x, y);
    float lo = min(x, y);
    if (hi == 0.0f) return 0.0f;
    float r = lo / hi;
    return hi * sqrt(1.0f + r * r);
}

float c_copysign(float a, float b) {
    return asfloat((asuint(a) & 0x7FFFFFFFu) | (asuint(b) & 0x80000000u));
}

float c_zero_sign_xor(float a, float b) {
    return asfloat((asuint(a) ^ asuint(b)) & 0x80000000u);
}

static const float C_PI = 3.14159265358979323846f;
static const float C_PI_2 = 1.57079632679489661923f;
static const float C_PI_4 = 0.78539816339744830962f;
static const float C_3PI_4 = 2.35619449019234492885f;
static const float C_LN2 = 0.69314718055994530942f;
static const float C_INV_LN2 = 1.44269504088896340736f;
static const float C_INV_LN10 = 0.43429448190325182765f;

float c_atan2(float y, float x) {
    // GLSL atan(+-0, +-0) is undefined / +-3pi/4 on some drivers; handle IEEE signed zeros explicitly.
    if (y == 0.0f) {
        bool x_neg = (asuint(x) & 0x80000000u) != 0u;
        return x_neg ? c_copysign(C_PI, y) : y;
    }
    return atan2(y, x);
}

// 2/pi in 256-bit fixed point (MSB word first), enough for exact float32 Payne-Hanek reduction.
uint c_ph_lsb_word(uint k) {
    // k = 0 -> least-significant 32 bits, k = 7 -> most-significant.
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

// Payne-Hanek reduction of a positive finite normal float32 x (caller uses |x| > 1e4).
// Avoids float64/uint64 so complex64 kernels stay runnable on devices without shaderFloat64/Int64.
float2 c_sincos_payne_hanek(float ax) {
    uint u = asuint(ax);
    uint m = (u & 0x007FFFFFu) | 0x00800000u;
    int e = int((u >> 23u) & 0xFFu) - 150;
    uint o = uint(207 - e);
    uint k = o >> 5u;
    uint bs = o & 31u;
    uint w0 = c_ph_lsb_word(k);
    uint w1 = c_ph_lsb_word(k + 1u);
    uint w2 = c_ph_lsb_word(k + 2u);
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
    // Bits 23..54 of m * T give quadrant mod 4 + 26 fractional bits.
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
    // r = fi / 2^26 * (pi/2), |r| <= pi/4.
    float r = float(fi) * 2.3406689919625023e-08f;
    float r2 = r * r;
    float sv = r * (1.0f + r2 * (-1.66666671586e-1f + r2 * (8.33333376795e-3f + r2 * (-1.98412698413e-4f + r2 * 2.75573192240e-6f))));
    float cv = 1.0f + r2 * (-0.5f + r2 * (4.16666679084e-2f + r2 * (-1.38888892252e-3f + r2 * (2.48015876423e-5f + r2 * (-2.75573142975e-7f)))));
    if (q == 0u) return float2(sv, cv);
    if (q == 1u) return float2(cv, -sv);
    if (q == 2u) return float2(-sv, -cv);
    return float2(-cv, sv);
}

// Accurate float32 sin/cos pair via Cody-Waite reduction + minimax polynomials.
// Driver sin/cos approximations (~3e-5 abs error on Intel ANV 25.2.8) get amplified
// by cancellation in complex tan/tanh near poles; large args use Payne-Hanek.
float2 c_sincos(float x) {
    if (x == 0.0f) return float2(x, 1.0f);
    if (isnan(x) || isinf(x)) {
        float qnan = asfloat(0x7FC00000u);
        return float2(qnan, qnan);
    }
    if (abs(x) > 1.0e4f) {
        float2 sc = c_sincos_payne_hanek(abs(x));
        if (x < 0.0f) sc.x = -sc.x;
        return sc;
    }
    float q = round(x * (2.0f / C_PI));
    const float PIO2_HI = 1.57079625129699707031f;
    const float PIO2_LO = 7.54978941586159635335e-08f;
    float r = (x - q * PIO2_HI) - q * PIO2_LO;
    float r2 = r * r;
    float sv = r * (1.0f + r2 * (-1.66666671586e-1f + r2 * (8.33333376795e-3f + r2 * (-1.98412698413e-4f + r2 * 2.75573192240e-6f))));
    float cv = 1.0f + r2 * (-0.5f + r2 * (4.16666679084e-2f + r2 * (-1.38888892252e-3f + r2 * (2.48015876423e-5f + r2 * (-2.75573142975e-7f)))));
    int qi = int(q) & 3;
    if (qi == 0) return float2(sv, cv);
    if (qi == 1) return float2(cv, -sv);
    if (qi == 2) return float2(-sv, -cv);
    return float2(-cv, sv);
}

// Accurate asin via atan2(x, sqrt((1-x)(1+x))) (Intel ANV Asin is ~4e-4 rel near +-1).
float c_asin(float x) {
    if (x == 0.0f) return x;
    float t = (1.0f - x) * (1.0f + x);
    float d = (t < 0.0f) ? asfloat(0x7FC00000u) : sqrt(t);
    return atan2(x, d);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_fill(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, float2(pc.f0, pc.f1));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_neg(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, -load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_square(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        store_c64(i, cmul(v, v));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_recip(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        if (v.x == 0.0f && v.y == 0.0f) {
            float qnan = asfloat(0x7FC00000u);
            store_c64(i, float2(qnan, qnan));
            return;
        }
        store_c64(i, cdiv(float2(1.0f, 0.0f), v));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_exp(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    float2 v = load_c64(A, i);
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (y == 0.0f) {
        store_c64(i, isnan(x) ? float2(qnan, y) : float2(exp(x), y));
        return;
    }
    if (isinf(x)) {
        if (x < 0.0f) {
            if (isinf(y) || isnan(y)) {
                store_c64(i, float2(0.0f, 0.0f));
            } else {
                float2 sc = c_sincos(y);
                store_c64(i, float2(c_copysign(0.0f, sc.y), c_copysign(0.0f, sc.x)));
            }
        } else {
            if (isinf(y) || isnan(y)) {
                store_c64(i, float2(pinf, qnan));
            } else {
                float2 sc = c_sincos(y);
                store_c64(i, float2(c_copysign(pinf, sc.y), c_copysign(pinf, sc.x)));
            }
        }
        return;
    }
    if (isnan(x) || isinf(y) || isnan(y)) {
        store_c64(i, float2(qnan, qnan));
        return;
    }
    float e = exp(x);
    float2 sc = c_sincos(y);
    store_c64(i, float2(e * sc.y, e * sc.x));
}

float2 c64_exp_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (y == 0.0f) {
        return isnan(x) ? float2(qnan, y) : float2(exp(x), y);
    }
    if (isinf(x)) {
        if (x < 0.0f) {
            if (isinf(y) || isnan(y)) return float2(0.0f, 0.0f);
            float2 sc = c_sincos(y);
            return float2(c_copysign(0.0f, sc.y), c_copysign(0.0f, sc.x));
        }
        if (isinf(y) || isnan(y)) return float2(pinf, qnan);
        float2 sc = c_sincos(y);
        return float2(c_copysign(pinf, sc.y), c_copysign(pinf, sc.x));
    }
    if (isnan(x) || isinf(y) || isnan(y)) {
        return float2(qnan, qnan);
    }
    float e = exp(x);
    float2 sc = c_sincos(y);
    return float2(e * sc.y, e * sc.x);
}

float2 c64_log_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (isinf(y)) return float2(pinf, qnan);
        return float2(qnan, qnan);
    }
    if (isnan(y)) {
        if (isinf(x)) return float2(pinf, qnan);
        return float2(qnan, qnan);
    }
    if (isinf(x) || isinf(y)) {
        float im;
        if (isinf(x) && isinf(y)) {
            im = (x > 0.0f) ? c_copysign(C_PI_4, y) : c_copysign(C_3PI_4, y);
        } else if (isinf(x)) {
            im = (x > 0.0f) ? c_copysign(0.0f, y) : c_copysign(C_PI, y);
        } else {
            im = c_copysign(C_PI_2, y);
        }
        return float2(pinf, im);
    }
    float ax = abs(x);
    float ay = abs(y);
    float hi = max(ax, ay);
    float lo = min(ax, ay);
    float re;
    if (hi == 0.0f) {
        re = -pinf;
    } else if (hi > 1e30f) {
        // Avoid RADV/Intel lo * rcp(hi) FTZ underflow and compiler reassociation of
        // scaled divisions by normalizing hi/lo mantissas + exponents explicitly.
        uint hi_bits = asuint(hi);
        int e_hi = int((hi_bits >> 23u) & 0xFFu) - 127;
        float m_hi = asfloat((hi_bits & 0x007FFFFFu) | 0x3F800000u);
        float term = 0.0f;
        if (lo > 0.0f) {
            uint lo_bits = asuint(lo);
            int e_lo = int((lo_bits >> 23u) & 0xFFu) - 127;
            int delta = e_lo - e_hi;
            if (delta >= -30) {
                float m_lo = asfloat((lo_bits & 0x007FFFFFu) | 0x3F800000u);
                float ratio = m_lo / m_hi;
                float scale = asfloat(uint(127 + delta) << 23u);
                float r = ratio * scale;
                term = 0.5f * log(1.0f + r * r);
            }
        }
        re = log(m_hi) + float(e_hi) * C_LN2 + term;
    } else {
        float r = lo / hi;
        re = log(hi) + 0.5f * log(1.0f + r * r);
    }
    return float2(re, c_atan2(y, x));
}

float2 c64_sqrt_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (isinf(y)) {
        return float2(pinf, c_copysign(pinf, y));
    }
    if (isinf(x)) {
        if (x < 0.0f) {
            if (isnan(y)) return float2(qnan, pinf);
            return float2(0.0f, c_copysign(pinf, y));
        }
        if (isnan(y)) return float2(pinf, qnan);
        return float2(pinf, c_copysign(0.0f, y));
    }
    if (isnan(x) || isnan(y)) {
        return float2(qnan, qnan);
    }
    float ax = abs(x);
    float ay = abs(y);
    float w;
    if (ax == 0.0f && ay == 0.0f) {
        return float2(0.0f, c_copysign(0.0f, y));
    }
    float sx = ax;
    float sy = ay;
    float scale_out = 1.0f;
    if (max(ax, ay) > 1e30f) {
        // Avoid RADV a * rcp(b) FTZ underflow when max(|x|, |y|) > ~8.5e37.
        float s = 1.0f / 16777216.0f;
        sx *= s;
        sy *= s;
        scale_out = 4096.0f;
    }
    if (sx >= sy) {
        float r = sy / sx;
        w = sqrt(sx) * sqrt(0.5f * (1.0f + sqrt(1.0f + r * r))) * scale_out;
    } else {
        float r = sx / sy;
        w = sqrt(sy) * sqrt(0.5f * (r + sqrt(1.0f + r * r))) * scale_out;
    }
    if (x >= 0.0f) {
        return float2(w, y / (2.0f * w));
    }
    return float2(ay / (2.0f * w), c_copysign(w, y));
}

float2 c64_sinh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (x == 0.0f) {
        if (isinf(y) || isnan(y)) return float2(x, qnan);
        return float2(x, c_sincos(y).x);
    }
    if (y == 0.0f) {
        if (isnan(x)) return float2(qnan, y);
        return float2(sinh(x), y);
    }
    if (isinf(x)) {
        if (isinf(y) || isnan(y)) return float2(c_copysign(pinf, x), qnan);
        float2 sc = c_sincos(y);
        return float2(c_copysign(pinf, x * sc.y), c_copysign(pinf, sc.x));
    }
    if (isnan(x) || isinf(y) || isnan(y)) {
        return float2(qnan, qnan);
    }
    // Avoid inf * 0 = NaN for large finite |x| when |y| is finite.
    float ax = abs(x);
    float2 sc = c_sincos(y);
    if (ax > 88.0f) {
        float s = exp(ax - C_LN2);
        return float2(c_copysign(1.0f, x) * sc.y * s, sc.x * s);
    }
    return float2(sinh(x) * sc.y, cosh(x) * sc.x);
}

float2 c64_cosh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (y == 0.0f) {
        if (isnan(x)) return float2(qnan, y);
        return float2(cosh(x), c_zero_sign_xor(x, y));
    }
    if (x == 0.0f) {
        if (isinf(y) || isnan(y)) return float2(qnan, 0.0f);
        float2 sc = c_sincos(y);
        return float2(sc.y, c_zero_sign_xor(x, sc.x));
    }
    if (isinf(x)) {
        if (isinf(y) || isnan(y)) return float2(pinf, qnan);
        float2 sc = c_sincos(y);
        return float2(c_copysign(pinf, sc.y), c_copysign(pinf, x * sc.x));
    }
    if (isnan(x) || isinf(y) || isnan(y)) {
        return float2(qnan, qnan);
    }
    float ax = abs(x);
    float2 sc = c_sincos(y);
    if (ax > 88.0f) {
        float s = exp(ax - C_LN2);
        return float2(sc.y * s, c_copysign(1.0f, x) * sc.x * s);
    }
    return float2(cosh(x) * sc.y, sinh(x) * sc.x);
}

float c_sin2_signed(float2 sc) {
    // sin(2y) = 2 sin(y) cos(y); preserve IEEE signed zero when either factor is zero.
    float s2 = 2.0f * sc.x * sc.y;
    return (s2 == 0.0f) ? asfloat((asuint(sc.x) ^ asuint(sc.y)) & 0x80000000u) : s2;
}

float2 c64_tanh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (y == 0.0f) return float2(qnan, y);
        return float2(qnan, qnan);
    }
    if (isinf(x)) {
        if (isinf(y) || isnan(y)) return float2(c_copysign(1.0f, x), c_copysign(0.0f, 1.0f));
        float2 sc = c_sincos(y);
        return float2(c_copysign(1.0f, x), c_copysign(0.0f, c_sin2_signed(sc)));
    }
    if (isinf(y) || isnan(y)) {
        if (x == 0.0f) return float2(x, qnan);
        return float2(qnan, qnan);
    }
    if (y == 0.0f) {
        return float2(tanh(x), y);
    }
    float ax = abs(x);
    if (ax >= 10.0f) {
        float e = exp(-2.0f * ax);
        float2 sy = c_sincos(y);
        return float2(c_copysign(1.0f, x), 2.0f * e * c_sin2_signed(sy));
    }
    // sin(2y)/cos(2y) via double-angle so huge finite y cannot overflow 2*y.
    float2 sy = c_sincos(y);
    float s2 = c_sin2_signed(sy);
    float c2 = sy.y * sy.y - sy.x * sy.x;
    float d = cosh(2.0f * x) + c2;
    float sx2 = (x == 0.0f) ? x : sinh(2.0f * x);
    return float2(sx2 / d, s2 / d);
}

float c64_log1p_real(float x) {
    if (isnan(x) || x < -1.0f) return asfloat(0x7FC00000u);
    if (x == -1.0f) return asfloat(0xFF800000u);
    if (isinf(x)) return x;
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

float c64_expm1_real(float x) {
    if (isnan(x)) return x;
    if (abs(x) < 0.5f) {
        return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x * (1.0f / 720.0f + x * (1.0f / 5040.0f + x * (1.0f / 40320.0f))))))));
    }
    return exp(x) - 1.0f;
}

float2 c64_log1p_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (isinf(y)) return float2(pinf, qnan);
        return float2(qnan, qnan);
    }
    if (isnan(y)) {
        if (isinf(x)) return float2(pinf, qnan);
        return float2(qnan, qnan);
    }
    if (isinf(y)) {
        if (isinf(x)) {
            float im = (x > 0.0f) ? c_copysign(C_PI_4, y) : c_copysign(C_3PI_4, y);
            return float2(pinf, im);
        }
        return float2(pinf, c_copysign(C_PI_2, y));
    }
    if (isinf(x)) {
        if (x > 0.0f) return float2(pinf, c_copysign(0.0f, y));
        return float2(pinf, c_copysign(C_PI, y));
    }
    if (abs(x) < 1e10f && abs(y) < 1e10f && x >= -0.5f) {
        float t = 2.0f * x + x * x + y * y;
        return float2(0.5f * c64_log1p_real(t), c_atan2(y, 1.0f + x));
    }
    return c64_log_val(float2(1.0f + x, y));
}

float2 c64_expm1_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (y == 0.0f) {
        if (isnan(x)) return float2(qnan, 0.0f);
        if (isinf(x)) return (x > 0.0f) ? float2(pinf, 0.0f) : float2(-1.0f, y);
        if (x == 0.0f) return float2(0.0f, 0.0f);
        return float2(c64_expm1_real(x), c_copysign(0.0f, y));
    }
    if (isnan(x)) return float2(qnan, qnan);
    if (isnan(y)) {
        if (isinf(x)) return (x > 0.0f) ? float2(pinf, qnan) : float2(-1.0f, 0.0f);
        return float2(qnan, qnan);
    }
    if (isinf(y)) {
        if (isinf(x)) return (x > 0.0f) ? float2(pinf, qnan) : float2(-1.0f, 0.0f);
        return float2(qnan, qnan);
    }
    if (isinf(x)) {
        if (x < 0.0f) return float2(-1.0f, c_copysign(0.0f, c_sincos(y).x));
        float2 sc = c_sincos(y);
        return float2(c_copysign(pinf, sc.y), c_copysign(pinf, sc.x));
    }
    float ex = exp(x);
    float em1 = c64_expm1_real(x);
    float2 sc = c_sincos(y);
    float sh = c_sincos(0.5f * y).x;
    return float2(em1 * sc.y - 2.0f * sh * sh, ex * sc.x);
}

float2 c64_asinh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float ninf = asfloat(0xFF800000u);
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (y == 0.0f) return float2(qnan, y);
        if (isinf(y)) return float2((y > 0.0f) ? pinf : ninf, qnan);
        return float2(qnan, qnan);
    }
    if (isnan(y)) {
        if (isinf(x)) return float2(x, qnan);
        return float2(qnan, qnan);
    }
    if (isinf(y)) {
        if (isinf(x)) {
            return float2(x, (y > 0.0f) ? C_PI_4 : -C_PI_4);
        }
        return float2(c_copysign(pinf, x), (y > 0.0f) ? C_PI_2 : -C_PI_2);
    }
    if (isinf(x)) {
        return float2(x, c_copysign(0.0f, y));
    }
    if (x == 0.0f) {
        if (y == 0.0f) return float2(x, y);
        float ay = abs(y);
        if (ay <= 1.0f) return float2(x, c_asin(y));
        return float2(c_copysign(acosh(ay), x), c_copysign(C_PI_2, y));
    }
    if (y == 0.0f) return float2(asinh(x), y);
    bool neg = x < 0.0f;
    float2 u = neg ? -v : v;
    float2 r;
    float hi = max(abs(u.x), abs(u.y));
    if (hi > 1e16f) {
        // asinh(z) ~ +-log(2z): avoid z*z overflow and u + sqrt(z^2+1) cancellation.
        float2 L = c64_log_val(u);
        r = float2(L.x + C_LN2, L.y);
    } else {
        // log(z + sqrt(z^2+1)) = log1p(z + z^2 / (sqrt(z^2+1) + 1)).
        float2 z2 = cmul(u, u);
        float2 sq = c64_sqrt_val(z2 + float2(1.0f, 0.0f));
        float2 t = u + cdiv(z2, sq + float2(1.0f, 0.0f));
        r = c64_log1p_val(t);
    }
    return neg ? -r : r;
}

float2 c64_acosh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (isinf(y)) return float2(pinf, qnan);
        return float2(qnan, qnan);
    }
    if (isnan(y)) {
        if (isinf(x)) return float2(pinf, qnan);
        if (x == 0.0f) return float2(qnan, C_PI_2);
        return float2(qnan, qnan);
    }
    if (isinf(y)) {
        if (isinf(x)) {
            float im = (y > 0.0f) ? ((x > 0.0f) ? C_PI_4 : C_3PI_4)
                                  : ((x > 0.0f) ? -C_PI_4 : -C_3PI_4);
            return float2(pinf, im);
        }
        return float2(pinf, (y > 0.0f) ? C_PI_2 : -C_PI_2);
    }
    if (isinf(x)) {
        if (x > 0.0f) return float2(pinf, c_copysign(0.0f, y));
        return float2(pinf, c_copysign(C_PI, y));
    }
    if (y == 0.0f) {
        if (x >= 1.0f) return float2(acosh(x), y);
        if (x <= -1.0f) return float2(acosh(-x), c_copysign(C_PI, y));
        return float2(0.0f, c_copysign(acos(x), y));
    }
    float2 d = v - float2(1.0f, 0.0f);
    float2 w = cmul(c64_sqrt_val(d), c64_sqrt_val(v + float2(1.0f, 0.0f)));
    if (max(abs(x), abs(y)) > 1e16f) {
        // acosh(z) ~ log(2z): avoid v + w overflow on very large magnitudes.
        float2 L = c64_log_val(v);
        return float2(L.x + C_LN2, L.y);
    }
    return c64_log1p_val(d + w);
}

float2 c64_atanh_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float qnan = asfloat(0x7FC00000u);
    if (isnan(x)) {
        if (isinf(y)) return float2(0.0f, (y > 0.0f) ? C_PI_2 : -C_PI_2);
        return float2(qnan, qnan);
    }
    if (isnan(y)) {
        if (x == 0.0f) return float2(x, qnan);
        if (isinf(x)) return float2(c_copysign(0.0f, x), qnan);
        return float2(qnan, qnan);
    }
    if (isinf(y)) {
        return float2(c_copysign(0.0f, x), c_copysign(C_PI_2, y));
    }
    if (isinf(x)) {
        return float2(c_copysign(0.0f, x), c_copysign(C_PI_2, y));
    }
    if (x == 0.0f) return float2(x, atan(y));
    if (y == 0.0f) {
        if (x == 1.0f) return float2(asfloat(0x7F800000u), y);
        if (x == -1.0f) return float2(asfloat(0xFF800000u), y);
    }
    return 0.5f * (c64_log1p_val(v) - c64_log1p_val(-v));
}

float2 c64_atan_val(float2 v) {
    if (isnan(v.y) && isinf(v.x)) {
        return float2((v.x > 0.0f) ? C_PI_2 : -C_PI_2, 0.0f);
    }
    if (v.y == 0.0f) return float2(atan(v.x), v.y);
    if (v.x == 0.0f && abs(v.y) <= 1.0f) return float2(c_copysign(0.0f, v.x), atanh(v.y));
    float2 w = c64_atanh_val(float2(-v.y, v.x));
    return float2(w.y, -w.x);
}

float2 c64_asin_val(float2 v) {
    float x = v.x;
    float y = v.y;
    float qnan = asfloat(0x7FC00000u);
    if (isnan(y) && isinf(x)) return float2(qnan, x);
    if (y == 0.0f) {
        if (isnan(x)) return float2(qnan, qnan);
        float ax = abs(x);
        if (ax <= 1.0f) return float2(c_asin(x), y);
        return float2(c_copysign(C_PI_2, x), c_copysign(acosh(ax), y));
    }
    float2 w = c64_asinh_val(float2(-y, x));
    return float2(w.y, -w.x);
}

float2 c64_acos_val(float2 v) {
    if (isnan(v.y) && isinf(v.x)) return float2(asfloat(0x7FC00000u), asfloat(0xFF800000u));
    float2 w = c64_asin_val(v);
    return float2(C_PI_2 - w.x, -w.y);
}

float2 c64_pow_val(float2 a, float2 b) {
    // Array API / C99 branch cut: exp(b * log(a)), with zero/unit exponent handling.
    float qnan = asfloat(0x7FC00000u);
    if (b.x == 0.0f && b.y == 0.0f) return float2(1.0f, 0.0f);
    if (b.x == 1.0f && b.y == 0.0f) return a;
    if (a.x == 0.0f && a.y == 0.0f) {
        if (b.x > 0.0f) return float2(0.0f, 0.0f);
        return float2(qnan, qnan);
    }
    return c64_exp_val(cmul(b, c64_log_val(a)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_exp2(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    float2 v = load_c64(A, i);
    if (v.y == 0.0f && !isnan(v.x)) {
        store_c64(i, float2(exp2(v.x), v.y));
        return;
    }
    store_c64(i, c64_exp_val(float2(v.x * C_LN2, v.y * C_LN2)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_log(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_log_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_log2(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_log_val(load_c64(A, i)) * C_INV_LN2);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_log10(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_log_val(load_c64(A, i)) * C_INV_LN10);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_sqrt(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_sqrt_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_sinh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_sinh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_cosh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_cosh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tanh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_tanh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_log1p(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_log1p_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_expm1(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_expm1_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_asinh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_asinh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_acosh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_acosh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_atanh(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_atanh_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_atan(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_atan_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_asin(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_asin_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_acos(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, c64_acos_val(load_c64(A, i)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_sin(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    // csin(z) = -i * csinh(i * z) = (Im(csinh(-y, x)), -Re(csinh(-y, x)))
    float2 v = load_c64(A, i);
    float2 s = c64_sinh_val(float2(-v.y, v.x));
    store_c64(i, float2(s.y, -s.x));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_cos(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    // ccos(z) = ccosh(i * z) = ccosh(-y, x)
    float2 v = load_c64(A, i);
    store_c64(i, c64_cosh_val(float2(-v.y, v.x)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tan(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    // ctan(z) = -i * ctanh(i * z) = (Im(ctanh(-y, x)), -Re(ctanh(-y, x)))
    float2 v = load_c64(A, i);
    float2 t = c64_tanh_val(float2(-v.y, v.x));
    store_c64(i, float2(t.y, -t.x));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_real(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) Y.Store(i * 4u, asuint(load_c64(A, i).x));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_imag(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) Y.Store(i * 4u, asuint(load_c64(A, i).y));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_conj(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        store_c64(i, float2(v.x, -v.y));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_abs(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        Y.Store(i * 4u, asuint(c_hypot(v.x, v.y)));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_angle(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        Y.Store(i * 4u, asuint(atan2(v.y, v.x)));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_real_to_c64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float x = asfloat(A.Load(i * 4u));
        store_c64(i, float2(x, 0.0f));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_from_parts(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float re = asfloat(A.Load(i * 4u));
        float im = asfloat(B.Load(i * 4u));
        store_c64(i, float2(re, im));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_binary(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    float2 s = float2(pc.f0, pc.f1);
    float2 a = s;
    float2 b = s;
    if (pc.p3 == 1u) {
        a = load_c64(A, i);
    } else if (pc.p3 == 2u) {
        b = load_c64(B, i);
    } else {
        uint ia = i;
        uint ib = i;
        if (pc.p2 != 0u) {
            uint rem = i;
            uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
            uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
            uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
            uint c0 = rem;
            ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
            ib = c0 * uint(pc.v2.x) + c1 * uint(pc.v2.y) + c2 * uint(pc.v2.z) + c3 * uint(pc.v2.w);
        }
        a = load_c64(A, ia);
        b = load_c64(B, ib);
    }

    if (pc.p1 == 4u) {
        Y.Store(i * 4u, (a.x == b.x && a.y == b.y) ? 1u : 0u);
        return;
    }
    if (pc.p1 == 5u) {
        Y.Store(i * 4u, (a.x != b.x || a.y != b.y) ? 1u : 0u);
        return;
    }

    float2 r = float2(0.0f, 0.0f);
    if (pc.p1 == 0u) r = a + b;
    else if (pc.p1 == 1u) r = a - b;
    else if (pc.p1 == 2u) r = cmul(a, b);
    else if (pc.p1 == 3u) r = cdiv(a, b);
    else r = c64_pow_val(a, b);
    store_c64(i, r);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_slice_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    int ia = (int(pc.p1) + int(c0) * pc.v2.x) * int(pc.v1.x)
           + (int(pc.p2) + int(c1) * pc.v2.y) * int(pc.v1.y)
           + (int(pc.p3) + int(c2) * pc.v2.z) * int(pc.v1.z)
           + (pc.k0 + int(c3) * pc.v2.w) * int(pc.v1.w);
    store_c64(i, load_c64(A, uint(ia)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_roll_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = (c0 + uint(pc.v2.x)) % pc.v0.x;
    uint s1 = (c1 + uint(pc.v2.y)) % pc.v0.y;
    uint s2 = (c2 + uint(pc.v2.z)) % pc.v0.z;
    uint s3 = (c3 + uint(pc.v2.w)) % pc.v0.w;
    uint ia = s0 * pc.v1.x + s1 * pc.v1.y + s2 * pc.v1.z + s3 * pc.v1.w;
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_concat_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1 * pc.p3;
    if (i >= total) return;
    uint inner = pc.p3;
    uint src_axis = pc.p1;
    uint dst_axis = pc.p2;
    uint dst_off = uint(pc.k0);
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint ax_idx = tmp % src_axis;
    uint out_idx = tmp / src_axis;
    uint dst_i = ((out_idx * dst_axis) + (dst_off + ax_idx)) * inner + in_idx;
    store_c64(dst_i, load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tri(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint mn = pc.p1 * pc.p2;
    uint rem = i % mn;
    uint r = rem / pc.p2;
    uint c = rem % pc.p2;
    bool keep = (pc.p3 == 0u) ? (int(c) <= int(r) + pc.k0) : (int(c) >= int(r) + pc.k0);
    store_c64(i, keep ? load_c64(A, i) : float2(0.0f, 0.0f));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tile_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = c0 % pc.v1.x;
    uint s1 = c1 % pc.v1.y;
    uint s2 = c2 % pc.v1.z;
    uint s3 = c3 % pc.v1.w;
    uint ia = s0 * uint(pc.v2.x) + s1 * uint(pc.v2.y) + s2 * uint(pc.v2.z) + s3 * uint(pc.v2.w);
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_repeat_axis(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint src_axis = pc.p1;
    uint reps = pc.p2;
    uint inner = pc.p3;
    uint dst_axis = src_axis * reps;
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint dst_ax = tmp % dst_axis;
    uint out_idx = tmp / dst_axis;
    uint src_ax = dst_ax / reps;
    store_c64(i, load_c64(A, (out_idx * src_axis + src_ax) * inner + in_idx));
}

static const uint WG = 256u;
groupshared float2 smem_c64[WG];

[shader("compute")] [numthreads(256, 1, 1)]
void c64_reduce_sum(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.p0 * pc.p2;
    if (out_idx >= total_out) return;
    uint o = out_idx / pc.p2;
    uint j = out_idx % pc.p2;
    uint base = o * pc.p1 * pc.p2 + j;

    float2 acc = float2(0.0f, 0.0f);
    for (uint r = lid.x; r < pc.p1; r += WG) {
        acc += load_c64(A, base + r * pc.p2);
    }
    smem_c64[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            smem_c64[lid.x] += smem_c64[lid.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid.x == 0u) {
        float2 tot = smem_c64[0];
        if (pc.p3 != 0u) tot /= float(pc.p1);
        store_c64(out_idx, tot);
    }
}

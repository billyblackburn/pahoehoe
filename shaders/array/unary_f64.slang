// array/unary_f64.slang — Capability-gated float64 elementwise arithmetic, math, and generators.
// Pure IEEE-754 double polynomials avoid 64-bit SPIR-V transcendentals that crash Mesa RADV ACO.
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

static const double U_PI       = 3.14159265358979323846lf;
static const double U_PI_OVER_2 = 1.57079632679489661923lf;
static const double U_PI_OVER_4 = 0.78539816339744830962lf;
static const double U_INV_LN2  = 1.44269504088896340736lf;
static const double U_LN2      = 0.69314718055994530942lf;
static const double U_INV_LN10 = 0.43429448190325182765lf;

static double _u64_qnan() {
    return bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
}

static double _u64_inf(bool neg) {
    return bit_cast<double>((neg ? 0x8000000000000000ULL : 0ULL) | 0x7FF0000000000000ULL);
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
static double _f64_exp(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x > 709.78271289338397lf) return _u64_inf(false);
    if (x < -745.13321910194122lf) return 0.0lf;
    if (x == 0.0lf) return 1.0lf;

    const double LN2_HI = 0.69314718036912381649lf;
    const double LN2_LO = 1.90821492927058770002e-10lf;

    double kf = _rint_even(x * U_INV_LN2);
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

// Pure IEEE-754 double log(x): exponent/mantissa split + atanh series on [sqrt(1/2), sqrt(2)].
static double _f64_log(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t exp_bits = (bits >> 52u) & 0x7FFULL;
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    bool neg = (bits >> 63u) != 0ULL;
    if (exp_bits == 0x7FFULL) {
        if (frac != 0ULL || neg) return _u64_qnan();
        return _u64_inf(false);
    }
    if (exp_bits == 0ULL && frac == 0ULL) return _u64_inf(true); // +0 and -0
    if (neg) return _u64_qnan();
    int e = int(exp_bits) - 1023;
    double m;
    if (exp_bits == 0ULL) {
        // Normalize subnormals with pure bit shifts (portable on FTZ backends);
        // avoid comparisons/multiplies on subnormal inputs that FTZ would flush.
        int k = 51;
        while (k > 0 && (frac & (1ULL << uint(k))) == 0ULL) k -= 1;
        uint64_t mbits = (frac << uint(52 - k)) & 0x000FFFFFFFFFFFFFULL;
        m = bit_cast<double>((uint64_t(1023) << 52u) | mbits);
        e = k - 1074;
    } else {
        uint64_t mbits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
        m = bit_cast<double>(mbits);
    }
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

static double _f64_log1p(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x < -1.0lf) return _u64_qnan();
    if (x == -1.0lf) return _u64_inf(true);
    if (isinf(x)) return x;
    if (x == 0.0lf) return x;
    double u = 1.0lf + x;
    if (u == 1.0lf) return x;
    return _f64_log(u) * (x / (u - 1.0lf));
}

static double _f64_expm1(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return (x > 0.0lf) ? x : -1.0lf;
    if (x == 0.0lf) return x;
    if (abs(x) < 0.5lf) {
        double p = 1.0lf / 1307674368000.0lf; // 1/15!
        p = p * x + 1.0lf / 87178291200.0lf;
        p = p * x + 1.0lf / 6227020800.0lf;
        p = p * x + 1.0lf / 479001600.0lf;
        p = p * x + 1.0lf / 39916800.0lf;
        p = p * x + 1.0lf / 3628800.0lf;
        p = p * x + 1.0lf / 362880.0lf;
        p = p * x + 1.0lf / 40320.0lf;
        p = p * x + 1.0lf / 5040.0lf;
        p = p * x + 1.0lf / 720.0lf;
        p = p * x + 1.0lf / 120.0lf;
        p = p * x + 1.0lf / 24.0lf;
        p = p * x + 1.0lf / 6.0lf;
        p = p * x + 0.5lf;
        p = p * x + 1.0lf;
        return x * p;
    }
    return _f64_exp(x) - 1.0lf;
}

static double _f64_exp2(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x > 1024.0lf) return _u64_inf(false);
    if (x < -1075.0lf) return 0.0lf;
    return _f64_exp(x * U_LN2);
}

// 40-word (1280-bit) table of 2/pi covering full IEEE-754 float64 range up to DBL_MAX.
static const uint _PH_F64_TWO_OVER_PI[40] = {
    0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u,
    0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
    0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu,
    0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
    0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u,
    0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
    0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u,
    0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
    0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u,
    0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u, 0x9AF4361Du,
};

static uint64_t _ph64_get_u64(uint acc[10], int lo_bit) {
    int limb = lo_bit >> 5;
    int sh = lo_bit & 31;
    uint l0 = (limb >= 0 && limb < 10) ? acc[limb] : 0u;
    uint l1 = (limb + 1 >= 0 && limb + 1 < 10) ? acc[limb + 1] : 0u;
    if (sh == 0) {
        return uint64_t(l0) | (uint64_t(l1) << 32u);
    }
    uint l2 = (limb + 2 >= 0 && limb + 2 < 10) ? acc[limb + 2] : 0u;
    uint w0 = (l0 >> uint(sh)) | (l1 << uint(32 - sh));
    uint w1 = (l1 >> uint(sh)) | (l2 << uint(32 - sh));
    return uint64_t(w0) | (uint64_t(w1) << 32u);
}

// Exact 3-part Cody-Waite for |x| <= 16384; 10-limb Payne-Hanek for larger arguments.
static void _f64_reduce_pio2(double x, out double r, out int quad) {
    double ax = abs(x);
    if (ax <= 16384.0lf) {
        const double CW_A = 1.5707963109016418lf;
        const double CW_B = 1.5893254712295857e-08lf;
        const double CW_C = 6.123233995736766e-17lf;
        double qd = _rint_even(x * 0.63661977236758134308lf);
        precise double t1 = x - qd * CW_A;
        precise double t2 = t1 - qd * CW_B;
        r = t2 - qd * CW_C;
        quad = int(qd) & 3;
        return;
    }

    bool neg = x < 0.0lf;
    uint64_t bits = bit_cast<uint64_t>(ax);
    int exp_bits = int((bits >> 52u) & 0x7FFULL);
    uint64_t mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
    int e = exp_bits - 1075;
    int k0 = (e >= 2) ? ((e - 2) / 32) : 0;
    uint64_t m_hi = mant >> 32u;
    uint64_t m_lo = mant & 0xFFFFFFFFULL;

    uint acc[10];
    for (int i = 0; i < 10; ++i) acc[i] = 0u;
    for (int j = 0; j < 7; ++j) {
        uint w = _PH_F64_TWO_OVER_PI[k0 + j];
        uint64_t p_lo = m_lo * uint64_t(w);
        uint64_t p_hi = m_hi * uint64_t(w);
        int b = 6 - j;
        uint64_t c = uint64_t(acc[b]) + (p_lo & 0xFFFFFFFFULL);
        acc[b] = uint(c & 0xFFFFFFFFULL);
        uint64_t carry = c >> 32u;
        c = uint64_t(acc[b + 1]) + (p_lo >> 32u) + (p_hi & 0xFFFFFFFFULL) + carry;
        acc[b + 1] = uint(c & 0xFFFFFFFFULL);
        carry = c >> 32u;
        c = uint64_t(acc[b + 2]) + (p_hi >> 32u) + carry;
        acc[b + 2] = uint(c & 0xFFFFFFFFULL);
        carry = c >> 32u;
        int idx = b + 3;
        while (carry != 0ULL && idx < 10) {
            c = uint64_t(acc[idx]) + carry;
            acc[idx] = uint(c & 0xFFFFFFFFULL);
            carry = c >> 32u;
            idx += 1;
        }
    }

    int B = 32 * (k0 + 7) + 2 - e;
    int q_limb = (B - 2) >> 5;
    int q_sh = (B - 2) & 31;
    int q = (q_sh <= 30)
        ? int((acc[q_limb] >> uint(q_sh)) & 3u)
        : int(((acc[q_limb] >> 31u) | ((acc[q_limb + 1] & 1u) << 1u)) & 3u);

    uint64_t hi64 = _ph64_get_u64(acc, B - 66);
    uint64_t lo64 = _ph64_get_u64(acc, B - 130);
    bool fneg = (hi64 >> 63u) != 0ULL;
    if (fneg) {
        q = (q + 1) & 3;
        lo64 = (~lo64) + 1ULL;
        hi64 = (~hi64) + ((lo64 == 0ULL) ? 1ULL : 0ULL);
    }

    double c3 = double(uint(hi64 >> 32u)) * bit_cast<double>(uint64_t(1023 - 32) << 52u);
    double c2 = double(uint(hi64 & 0xFFFFFFFFULL)) * bit_cast<double>(uint64_t(1023 - 64) << 52u);
    double c1 = double(uint(lo64 >> 32u)) * bit_cast<double>(uint64_t(1023 - 96) << 52u);
    double c0 = double(uint(lo64 & 0xFFFFFFFFULL)) * bit_cast<double>(uint64_t(1023 - 128) << 52u);
    precise double s0 = c3 + c2;
    precise double t0 = (c3 - s0) + c2;
    precise double s1 = c1 + c0;
    precise double t1 = (c1 - s1) + c0;
    precise double s = s0 + s1;
    precise double t = (s0 - s) + s1 + (t0 + t1);
    if (fneg) {
        s = -s;
        t = -t;
    }

    const double PIO2_HI = 1.5707963267948966lf;
    const double PIO2_LO = 6.123233995736766e-17lf;
    r = s * PIO2_HI + (s * PIO2_LO + t * PIO2_HI);
    if (neg) {
        q = (-q) & 3;
        r = -r;
    }
    quad = q;
}

// Cody-Waite / Payne-Hanek reduction mod pi/2 + degree-21 sine / degree-18 cosine Taylor polynomials.
static void _f64_sincos(double x, out double s, out double c) {
    if (isnan(x)) {
        s = _u64_qnan();
        c = _u64_qnan();
        return;
    }
    if (isinf(x)) {
        s = _u64_qnan();
        c = _u64_qnan();
        return;
    }
    if (x == 0.0lf) {
        s = x;
        c = 1.0lf;
        return;
    }
    double r;
    int quad;
    _f64_reduce_pio2(x, r, quad);
    double r2 = r * r;

    double sp = 1.0lf / 51090942171709440000.0lf; // 1/21!
    sp = sp * r2 - 1.0lf / 121645100408832000.0lf; // 1/19!
    sp = sp * r2 + 1.0lf / 355687428096000.0lf;
    sp = sp * r2 - 1.0lf / 1307674368000.0lf;
    sp = sp * r2 + 1.0lf / 6227020800.0lf;
    sp = sp * r2 - 1.0lf / 39916800.0lf;
    sp = sp * r2 + 1.0lf / 362880.0lf;
    sp = sp * r2 - 1.0lf / 5040.0lf;
    sp = sp * r2 + 1.0lf / 120.0lf;
    sp = sp * r2 - 1.0lf / 6.0lf;
    double sr = r + r * (r2 * sp);

    double cp = -1.0lf / 6402373705728000.0lf; // -1/18!
    cp = cp * r2 + 1.0lf / 20922789888000.0lf;
    cp = cp * r2 - 1.0lf / 87178291200.0lf;
    cp = cp * r2 + 1.0lf / 479001600.0lf;
    cp = cp * r2 - 1.0lf / 3628800.0lf;
    cp = cp * r2 + 1.0lf / 40320.0lf;
    cp = cp * r2 - 1.0lf / 720.0lf;
    cp = cp * r2 + 1.0lf / 24.0lf;
    cp = cp * r2 - 0.5lf;
    double cr = 1.0lf + r2 * cp;

    if (quad == 0) {
        s = sr;
        c = cr;
    } else if (quad == 1) {
        s = cr;
        c = -sr;
    } else if (quad == 2) {
        s = -sr;
        c = -cr;
    } else {
        s = -cr;
        c = sr;
    }
}

static double _f64_atan_poly(double t) {
    double s = t * t;
    double p = 1.0lf / 41.0lf;
    p = p * s - 1.0lf / 39.0lf;
    p = p * s + 1.0lf / 37.0lf;
    p = p * s - 1.0lf / 35.0lf;
    p = p * s + 1.0lf / 33.0lf;
    p = p * s - 1.0lf / 31.0lf;
    p = p * s + 1.0lf / 29.0lf;
    p = p * s - 1.0lf / 27.0lf;
    p = p * s + 1.0lf / 25.0lf;
    p = p * s - 1.0lf / 23.0lf;
    p = p * s + 1.0lf / 21.0lf;
    p = p * s - 1.0lf / 19.0lf;
    p = p * s + 1.0lf / 17.0lf;
    p = p * s - 1.0lf / 15.0lf;
    p = p * s + 1.0lf / 13.0lf;
    p = p * s - 1.0lf / 11.0lf;
    p = p * s + 1.0lf / 9.0lf;
    p = p * s - 1.0lf / 7.0lf;
    p = p * s + 1.0lf / 5.0lf;
    p = p * s - 1.0lf / 3.0lf;
    p = p * s + 1.0lf;
    return t * p;
}

static double _f64_atan_unit(double ax) {
    const double TAN_PI_8 = 0.41421356237309504880lf;
    if (ax > TAN_PI_8) {
        return U_PI_OVER_4 + _f64_atan_poly((ax - 1.0lf) / (ax + 1.0lf));
    }
    return _f64_atan_poly(ax);
}

static double _f64_atan(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return (x > 0.0lf) ? U_PI_OVER_2 : -U_PI_OVER_2;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r = (ax > 1.0lf) ? (U_PI_OVER_2 - _f64_atan_unit(1.0lf / ax)) : _f64_atan_unit(ax);
    return (x < 0.0lf) ? -r : r;
}

static double _f64_asin(double x) {
    if (isnan(x) || x > 1.0lf || x < -1.0lf) return _u64_qnan();
    if (x == 1.0lf) return U_PI_OVER_2;
    if (x == -1.0lf) return -U_PI_OVER_2;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r;
    if (ax <= 0.5lf) {
        r = _f64_atan(ax / sqrt(1.0lf - ax * ax));
    } else {
        double t = sqrt((1.0lf - ax) / (1.0lf + ax));
        r = U_PI_OVER_2 - 2.0lf * _f64_atan(t);
    }
    return (x < 0.0lf) ? -r : r;
}

static double _f64_acos(double x) {
    if (isnan(x) || x > 1.0lf || x < -1.0lf) return _u64_qnan();
    if (x == 1.0lf) return 0.0lf;
    if (x == -1.0lf) return U_PI;
    double ax = abs(x);
    if (ax <= 0.5lf) return U_PI_OVER_2 - _f64_asin(x);
    if (x > 0.0lf) {
        double t = sqrt((1.0lf - x) / (1.0lf + x));
        return 2.0lf * _f64_atan(t);
    }
    double t = sqrt((1.0lf + x) / (1.0lf - x));
    return U_PI - 2.0lf * _f64_atan(t);
}

static double _f64_sinh(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return x;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r;
    if (ax < 0.5lf) {
        double x2 = ax * ax;
        double p = 1.0lf / 6227020800.0lf; // 1/13!
        p = p * x2 + 1.0lf / 39916800.0lf;
        p = p * x2 + 1.0lf / 362880.0lf;
        p = p * x2 + 1.0lf / 5040.0lf;
        p = p * x2 + 1.0lf / 120.0lf;
        p = p * x2 + 1.0lf / 6.0lf;
        p = p * x2 + 1.0lf;
        r = ax * p;
    } else {
        double e = _f64_exp(ax);
        if (isinf(e)) r = _f64_exp(ax - U_LN2);
        else r = 0.5lf * (e - 1.0lf / e);
    }
    return (x < 0.0lf) ? -r : r;
}

static double _f64_cosh(double x) {
    if (isnan(x)) return _u64_qnan();
    double ax = abs(x);
    if (isinf(ax)) return _u64_inf(false);
    double x2 = ax * ax;
    if (ax < 0.5lf) {
        double p = 1.0lf / 87178291200.0lf; // 1/14!
        p = p * x2 + 1.0lf / 479001600.0lf;
        p = p * x2 + 1.0lf / 3628800.0lf;
        p = p * x2 + 1.0lf / 40320.0lf;
        p = p * x2 + 1.0lf / 720.0lf;
        p = p * x2 + 1.0lf / 24.0lf;
        p = p * x2 + 0.5lf;
        return 1.0lf + x2 * p;
    }
    double e = _f64_exp(ax);
    if (isinf(e)) {
        double half = _f64_exp(ax - U_LN2);
        return half;
    }
    return 0.5lf * (e + 1.0lf / e);
}

static double _f64_tanh(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return (x > 0.0lf) ? 1.0lf : -1.0lf;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r;
    if (ax > 20.0lf) {
        r = 1.0lf;
    } else {
        double e = _f64_expm1(2.0lf * ax);
        r = e / (e + 2.0lf);
    }
    return (x < 0.0lf) ? -r : r;
}

static double _f64_asinh(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return x;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r;
    if (ax > 1.0e150lf) {
        r = U_LN2 + _f64_log(ax);
    } else {
        double ax2 = ax * ax;
        r = _f64_log1p(ax + ax2 / (1.0lf + sqrt(1.0lf + ax2)));
    }
    return (x < 0.0lf) ? -r : r;
}

static double _f64_acosh(double x) {
    if (isnan(x) || x < 1.0lf) return _u64_qnan();
    if (isinf(x)) return x;
    if (x == 1.0lf) return 0.0lf;
    if (x > 1.0e150lf) return U_LN2 + _f64_log(x);
    double d = x - 1.0lf;
    return _f64_log1p(d + sqrt(d * (d + 2.0lf)));
}

static double _f64_atanh(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x == 1.0lf) return _u64_inf(false);
    if (x == -1.0lf) return _u64_inf(true);
    if (abs(x) > 1.0lf) return _u64_qnan();
    if (x == 0.0lf) return x;
    return 0.5lf * (_f64_log1p(x) - _f64_log1p(-x));
}

static double _f64_cbrt(double x) {
    if (isnan(x) || isinf(x) || x == 0.0lf) return x;
    uint64_t bits = bit_cast<uint64_t>(x);
    bool neg = (bits >> 63u) != 0ULL;
    uint64_t exp_bits = (bits >> 52u) & 0x7FFULL;
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    int e;
    double m;
    if (exp_bits == 0ULL) {
        int k = 51;
        while (k > 0 && (frac & (1ULL << uint(k))) == 0ULL) k -= 1;
        uint64_t mbits = (frac << uint(52 - k)) & 0x000FFFFFFFFFFFFFULL;
        m = bit_cast<double>((uint64_t(1023) << 52u) | mbits);
        e = k - 1074;
    } else {
        m = bit_cast<double>((uint64_t(1023) << 52u) | frac);
        e = int(exp_bits) - 1023;
    }
    int q = e / 3;
    int rem = e - 3 * q;
    if (rem < 0) {
        rem += 3;
        q -= 1;
    }
    double m_adj = (rem == 0) ? m : ((rem == 1) ? (m * 2.0lf) : (m * 4.0lf));
    double y = (m_adj < 3.0lf) ? (0.71lf + 0.30lf * m_adj) : (1.14lf + 0.11lf * m_adj);
    for (int iter = 0; iter < 4; ++iter) {
        double y3 = y * y * y;
        y = y * (y3 + 2.0lf * m_adj) / (2.0lf * y3 + m_adj);
    }
    double r = y * bit_cast<double>(uint64_t(q + 1023) << 52u);
    return neg ? -r : r;
}

static double _f64_sigmoid(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x >= 0.0lf) {
        double e = _f64_exp(-x);
        return 1.0lf / (1.0lf + e);
    }
    double e = _f64_exp(x);
    return e / (1.0lf + e);
}

static double _f64_silu(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return (x > 0.0lf) ? x : 0.0lf;
    return x * _f64_sigmoid(x);
}

static double _f64_gelu(double x) {
    if (isnan(x)) return _u64_qnan();
    if (isinf(x)) return (x > 0.0lf) ? x : 0.0lf;
    const double SQRT_2_OVER_PI = 0.79788456080286535588lf;
    double c = SQRT_2_OVER_PI * (x + 0.044715lf * x * x * x);
    return 0.5lf * x * (1.0lf + _f64_tanh(c));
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
    else if (op == 2u) {
        if (isnan(x) || x < 0.0lf) r = _u64_qnan();
        else if (x == 0.0lf) r = x;
        else r = sqrt(x);
    }
    else if (op == 3u) r = floor(x);
    else if (op == 4u) r = ceil(x);
    else if (op == 5u) r = trunc(x);
    else if (op == 6u) r = _rint_even(x);
    else if (op == 7u) {
        // Integer bit construction guarantees +0.0 for +-0 (float branch folds to FSign on Intel ANV).
        uint64_t bits = bit_cast<uint64_t>(x);
        uint64_t mag = bits & 0x7FFFFFFFFFFFFFFFULL;
        uint64_t sign = bits & 0x8000000000000000ULL;
        if (mag > 0x7FF0000000000000ULL) r = x;
        else if (mag == 0ULL) r = bit_cast<double>(uint64_t(0));
        else r = bit_cast<double>(sign | 0x3FF0000000000000ULL);
    }
    else if (op == 8u) r = x * x;
    else if (op == 9u) {
        uint64_t bits = bit_cast<uint64_t>(x);
        if (isnan(x)) r = x;
        else if (isinf(x)) r = bit_cast<double>(bits & 0x8000000000000000ULL);
        else r = 1.0lf / x;
    }
    else if (op == 10u) r = isnan(x) ? x : max(x, 0.0lf);
    else if (op == 11u) {
        if (isnan(x)) r = x;
        else if (isnan(pc.p0)) r = pc.p0;
        else if (isnan(pc.p1)) r = pc.p1;
        else {
            double y = (x < pc.p0) ? pc.p0 : x;
            r = (y > pc.p1) ? pc.p1 : y;
        }
    }
    else if (op == 12u) r = pc.p0;
    else if (op == 13u) r = pc.p0 + double(i) * pc.p1;
    else if (op == 14u) r = _f64_exp(x);
    else if (op == 15u) r = _f64_exp2(x);
    else if (op == 16u) r = _f64_expm1(x);
    else if (op == 17u) r = _f64_log(x);
    else if (op == 18u) r = _f64_log(x) * U_INV_LN2;
    else if (op == 19u) r = _f64_log(x) * U_INV_LN10;
    else if (op == 20u) r = _f64_log1p(x);
    else if (op == 21u) {
        double s, c;
        _f64_sincos(x, s, c);
        r = s;
    }
    else if (op == 22u) {
        double s, c;
        _f64_sincos(x, s, c);
        r = c;
    }
    else if (op == 23u) {
        double s, c;
        _f64_sincos(x, s, c);
        r = s / c;
    }
    else if (op == 24u) r = _f64_sinh(x);
    else if (op == 25u) r = _f64_cosh(x);
    else if (op == 26u) r = _f64_tanh(x);
    else if (op == 27u) r = _f64_asin(x);
    else if (op == 28u) r = _f64_acos(x);
    else if (op == 29u) r = _f64_atan(x);
    else if (op == 30u) r = _f64_asinh(x);
    else if (op == 31u) r = _f64_acosh(x);
    else if (op == 32u) r = _f64_atanh(x);
    else if (op == 33u) r = _f64_cbrt(x);
    else if (op == 34u) r = _f64_sigmoid(x);
    else if (op == 35u) r = _f64_silu(x);
    else if (op == 36u) r = _f64_gelu(x);
    else r = _u64_qnan();
    Y[i] = r;
}

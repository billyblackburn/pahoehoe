// array/binary_f64.slang — Capability-gated float64 4D-broadcast arithmetic, comparisons,
// math, and logical ops. Uses raw byte addresses so bool outputs are 4-byte slots and
// float64 outputs are 8-byte doubles.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.
// Op codes match typed_binary.slang:
//   0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 max, 6 min,
//   7 eq, 8 lt, 9 le, 10 gt, 11 ge, 12 ne,
//   13 floor_divide, 14 remainder, 15 fmod, 17 hypot, 18 copysign,
//   19 fmax, 20 fmin, 22 nextafter,
//   23 logical_and, 24 logical_or, 25 logical_xor.

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;

struct BinPC64 {
    uint n;
    uint op;
    uint ndim;
    uint scalar_mode;
    uint scalar_lo;
    uint scalar_hi;
    uint pad0;
    uint pad1;
    uint4 out_shape;
    uint4 a_strides;
    uint4 b_strides;
};

[[vk::push_constant]]
ConstantBuffer<BinPC64> pc;

static double _qnan64() {
    return bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
}

static double _inf64(uint sign) {
    return bit_cast<double>((uint64_t(sign) << 63u) | uint64_t(0x7FF0000000000000ULL));
}

double load_f64(ByteAddressBuffer b, uint idx) {
    uint2 u = b.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}

void store_f64(RWByteAddressBuffer b, uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

static double _signed_zero64(bool neg) {
    return bit_cast<double>(neg ? 0x8000000000000000ULL : 0ULL);
}

static double f64_floor_div(double a, double b) {
    if (isnan(a) || isnan(b) || (isinf(a) && isinf(b)) || (a == 0.0lf && b == 0.0lf)) {
        return _qnan64();
    }
    uint64_t au = bit_cast<uint64_t>(a);
    uint64_t bu = bit_cast<uint64_t>(b);
    bool neg = ((au ^ bu) & 0x8000000000000000ULL) != 0ULL;
    if (isinf(b)) return _signed_zero64(neg);
    if (isinf(a) || b == 0.0lf) {
        return bit_cast<double>((neg ? 0x8000000000000000ULL : 0ULL) | 0x7FF0000000000000ULL);
    }
    if (a == 0.0lf) return _signed_zero64(neg);
    double q = floor(a / b);
    if (q == 0.0lf) return _signed_zero64(neg);
    return q;
}

double f64_remainder(double a, double b) {
    if (isnan(a) || isnan(b) || b == 0.0lf || isinf(a)) return _qnan64();
    if (isinf(b)) {
        if (a == 0.0lf) return _signed_zero64((bit_cast<uint64_t>(b) & 0x8000000000000000ULL) != 0ULL);
        bool opposite = ((bit_cast<uint64_t>(a) ^ bit_cast<uint64_t>(b)) & 0x8000000000000000ULL) != 0ULL;
        return opposite ? b : a;
    }
    if (a == 0.0lf) return _signed_zero64((bit_cast<uint64_t>(b) & 0x8000000000000000ULL) != 0ULL);
    double r = fmod(a, b);
    if (r == 0.0lf) return _signed_zero64((bit_cast<uint64_t>(b) & 0x8000000000000000ULL) != 0ULL);
    if ((r < 0.0lf) != (b < 0.0lf)) r += b;
    return r;
}

double f64_fmod(double a, double b) {
    if (isnan(a) || isnan(b) || b == 0.0lf || isinf(a)) return _qnan64();
    return fmod(a, b);
}

static double f64_div(double a, double b) {
    double r = a / b;
    if (r == 0.0lf) {
        uint64_t abits = bit_cast<uint64_t>(a);
        uint64_t bbits = bit_cast<uint64_t>(b);
        uint64_t rbits = bit_cast<uint64_t>(r) & 0x7FFFFFFFFFFFFFFFULL;
        if (((abits ^ bbits) & 0x8000000000000000ULL) != 0ULL) {
            rbits |= 0x8000000000000000ULL;
        }
        r = bit_cast<double>(rbits);
    }
    return r;
}

double f64_hypot(double a, double b) {
    double x = abs(a);
    double y = abs(b);
    if (isinf(x) || isinf(y)) return _inf64(0u);
    if (isnan(x) || isnan(y)) return _qnan64();
    double hi = max(x, y);
    double lo = min(x, y);
    if (hi == 0.0lf) return 0.0lf;
    double r = lo / hi;
    return hi * sqrt(1.0lf + r * r);
}

double f64_copysign(double a, double b) {
    uint64_t abits = bit_cast<uint64_t>(a);
    uint64_t bbits = bit_cast<uint64_t>(b);
    return bit_cast<double>((abits & 0x7FFFFFFFFFFFFFFFULL) | (bbits & 0x8000000000000000ULL));
}

static double _rint_even64(double x) {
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

// Pure IEEE-754 double exp(x) and log(x) avoiding SPIR-V 64-bit transcendentals.
static double f64_exp(double x) {
    if (isnan(x)) return _qnan64();
    if (x > 709.78271289338397lf) return _inf64(0u);
    if (x < -745.13321910194122lf) return 0.0lf;
    if (x == 0.0lf) return 1.0lf;

    const double INV_LN2 = 1.44269504088896340736lf;
    const double LN2_HI  = 0.69314718036912381649lf;
    const double LN2_LO  = 1.90821492927058770002e-10lf;

    double kf = _rint_even64(x * INV_LN2);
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
        double s0 = bit_cast<double>(uint64_t(511) << 52u);
        double s1 = bit_cast<double>(uint64_t(k1 + 1023) << 52u);
        return (p * s1) * s0;
    }
    double scale = bit_cast<double>(uint64_t(k + 1023) << 52u);
    return p * scale;
}

static double f64_log(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t exp_bits = (bits >> 52u) & 0x7FFULL;
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    bool neg = (bits >> 63u) != 0ULL;
    if (exp_bits == 0x7FFULL) {
        if (frac != 0ULL || neg) return _qnan64();
        return _inf64(0u);
    }
    if (exp_bits == 0ULL && frac == 0ULL) return _inf64(1u); // +0 and -0
    if (neg) return _qnan64();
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

static double f64_log1p(double x) {
    if (isnan(x)) return _qnan64();
    if (x < -1.0lf) return _qnan64();
    if (x == -1.0lf) return _inf64(1u);
    if (isinf(x)) return x;
    if (x == 0.0lf) return x;
    double u = 1.0lf + x;
    if (u == 1.0lf) return x;
    return f64_log(u) * (x / (u - 1.0lf));
}

static double f64_atan_poly(double t) {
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

static double f64_atan_unit(double ax) {
    const double TAN_PI_8 = 0.41421356237309504880lf;
    if (ax > TAN_PI_8) {
        return 0.78539816339744830962lf + f64_atan_poly((ax - 1.0lf) / (ax + 1.0lf));
    }
    return f64_atan_poly(ax);
}

static double f64_atan(double x) {
    if (isnan(x)) return _qnan64();
    if (isinf(x)) return (x > 0.0lf) ? 1.57079632679489661923lf : -1.57079632679489661923lf;
    if (x == 0.0lf) return x;
    double ax = abs(x);
    double r = (ax > 1.0lf) ? (1.57079632679489661923lf - f64_atan_unit(1.0lf / ax)) : f64_atan_unit(ax);
    return (x < 0.0lf) ? -r : r;
}

static double f64_pow(double a, double b) {
    if (b == 0.0lf) return 1.0lf;
    if (a == 1.0lf) return 1.0lf;
    if (isnan(a) || isnan(b)) return _qnan64();

    bool b_is_int = (floor(b) == b) && isfinite(b);
    bool b_is_odd = b_is_int && (floor(b * 0.5lf) * 2.0lf != b);
    uint64_t abits = bit_cast<uint64_t>(a);
    bool a_neg_zero = (abits == 0x8000000000000000ULL);

    if (a == 0.0lf) {
        if (b < 0.0lf) return (a_neg_zero && b_is_odd) ? _inf64(1u) : _inf64(0u);
        return (a_neg_zero && b_is_odd) ? -0.0lf : 0.0lf;
    }
    if (isinf(b)) {
        double abs_a = abs(a);
        if (abs_a == 1.0lf) return 1.0lf;
        bool gt1 = abs_a > 1.0lf;
        return (gt1 == (b > 0.0lf)) ? _inf64(0u) : 0.0lf;
    }
    if (isinf(a)) {
        if (a > 0.0lf) return (b > 0.0lf) ? _inf64(0u) : 0.0lf;
        if (b > 0.0lf) return b_is_odd ? _inf64(1u) : _inf64(0u);
        return b_is_odd ? -0.0lf : 0.0lf;
    }
    if (a < 0.0lf) {
        if (!b_is_int) return _qnan64();
        double mag = f64_exp(b * f64_log(-a));
        return b_is_odd ? -mag : mag;
    }
    return f64_exp(b * f64_log(a));
}

static double f64_atan2(double y, double x) {
    const double PI = 3.14159265358979323846lf;
    const double PI_OVER_2 = 1.57079632679489661923lf;
    const double PI_OVER_4 = 0.78539816339744830962lf;
    if (isnan(y) || isnan(x)) return _qnan64();
    bool sy = (bit_cast<uint64_t>(y) >> 63u) != 0ULL;
    bool sx = (bit_cast<uint64_t>(x) >> 63u) != 0ULL;
    if (isinf(y)) {
        double a;
        if (isinf(x)) a = sx ? (3.0lf * PI_OVER_4) : PI_OVER_4;
        else a = PI_OVER_2;
        return sy ? -a : a;
    }
    if (isinf(x)) {
        if (!sx) return sy ? -0.0lf : 0.0lf;
        return sy ? -PI : PI;
    }
    if (y == 0.0lf) {
        if (!sx) return sy ? -0.0lf : 0.0lf;
        return sy ? -PI : PI;
    }
    if (x == 0.0lf) return sy ? -PI_OVER_2 : PI_OVER_2;
    double ax = abs(x);
    double ay = abs(y);
    double a = (ay > ax) ? (PI_OVER_2 - f64_atan(ax / ay)) : f64_atan(ay / ax);
    if (!sx) return sy ? -a : a;
    return sy ? -(PI - a) : (PI - a);
}

static double f64_logaddexp(double a, double b) {
    if (isnan(a) || isnan(b)) return _qnan64();
    double hi = max(a, b);
    double lo = min(a, b);
    if (isinf(hi)) return hi;
    return hi + f64_log1p(f64_exp(lo - hi));
}

double f64_nextafter(double x, double y) {
    if (isnan(x) || isnan(y)) return _qnan64();
    if (x == y) return y;
    uint64_t ybits = bit_cast<uint64_t>(y);
    if (x == 0.0lf) {
        return bit_cast<double>((ybits & 0x8000000000000000ULL) | 1ULL);
    }
    uint64_t ux = bit_cast<uint64_t>(x);
    bool away = (x < y) == (x > 0.0lf);
    return bit_cast<double>(away ? (ux + 1ULL) : (ux - 1ULL));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;

    double a = 0.0lf;
    double b = 0.0lf;
    double scalar = bit_cast<double>(uint64_t(pc.scalar_lo) | (uint64_t(pc.scalar_hi) << 32u));
    if (pc.scalar_mode == 1u) {
        a = load_f64(A, i);
        b = scalar;
    } else if (pc.scalar_mode == 2u) {
        a = scalar;
        b = load_f64(B, i);
    } else {
        uint ia = i;
        uint ib = i;
        if (pc.ndim != 0u) {
            uint rem = i;
            uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
            uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
            uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
            uint c0 = rem;
            ia = c0 * pc.a_strides.x + c1 * pc.a_strides.y + c2 * pc.a_strides.z + c3 * pc.a_strides.w;
            ib = c0 * pc.b_strides.x + c1 * pc.b_strides.y + c2 * pc.b_strides.z + c3 * pc.b_strides.w;
        }
        a = load_f64(A, ia);
        b = load_f64(B, ib);
    }

    uint op = pc.op;
    if (op >= 23u && op <= 25u) {
        bool ta = (a != 0.0lf);
        bool tb = (b != 0.0lf);
        bool res = false;
        if (op == 23u) res = ta && tb;
        else if (op == 24u) res = ta || tb;
        else res = (ta != tb);
        Y.Store(i * 4u, res ? 1u : 0u);
        return;
    }
    if (op >= 7u && op <= 12u) {
        bool cond = false;
        if (op == 7u) cond = (a == b);
        else if (op == 8u) cond = (a < b);
        else if (op == 9u) cond = (a <= b);
        else if (op == 10u) cond = (a > b);
        else if (op == 11u) cond = (a >= b);
        else cond = (a != b);
        Y.Store(i * 4u, cond ? 1u : 0u);
        return;
    }

    double r = _qnan64();
    if (op == 0u) r = a + b;
    else if (op == 1u) r = a - b;
    else if (op == 2u) r = a * b;
    else if (op == 3u) r = f64_div(a, b);
    else if (op == 4u) r = f64_pow(a, b);
    else if (op == 5u) r = (isnan(a) || isnan(b)) ? _qnan64() : max(a, b);
    else if (op == 6u) r = (isnan(a) || isnan(b)) ? _qnan64() : min(a, b);
    else if (op == 13u) r = f64_floor_div(a, b);
    else if (op == 14u) r = f64_remainder(a, b);
    else if (op == 15u) r = f64_fmod(a, b);
    else if (op == 16u) r = f64_atan2(a, b);
    else if (op == 17u) r = f64_hypot(a, b);
    else if (op == 18u) r = f64_copysign(a, b);
    else if (op == 19u) r = isnan(a) ? b : (isnan(b) ? a : max(a, b));
    else if (op == 20u) r = isnan(a) ? b : (isnan(b) ? a : min(a, b));
    else if (op == 21u) r = f64_logaddexp(a, b);
    else if (op == 22u) r = f64_nextafter(a, b);
    store_f64(Y, i, r);
}

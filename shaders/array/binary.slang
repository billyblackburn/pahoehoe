// array/binary.slang — Vectorized (float4 / Load4-Store4) generic elementwise binary ops.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 64-byte push constants.
// Grid: ceil(n / 1024) workgroups of 256 threads (4 elements per thread).

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;

struct BinaryPC {
    uint n;
    uint ndim;          // 0 = fast contiguous matching-shape path; 1..4 = 4D broadcast
    uint scalar_mode;   // 0 = A op B, 1 = A op scalar, 2 = scalar op A
    float scalar;
    uint4 out_shape;
    uint4 a_strides;
    uint4 b_strides;
};

[[vk::push_constant]]
ConstantBuffer<BinaryPC> pc;

// Robust IEEE-754 float32 division. Mesa/RADV lowers `/` to a * rcp(b), which
// flushes 1/b to 0/inf when |b| > ~8.5e37 (e.g. 1e38 / 1e38 == 0) or subnormal.
// Normalize both operands from integer bits, divide 24-bit significands where
// 1/fb is always normal, refine with FMA, and repack (including subnormals).
float f_div_ieee(float a, float b) {
    uint ua = asuint(a);
    uint ub = asuint(b);
    uint sign = (ua ^ ub) & 0x80000000u;
    uint mag_a = ua & 0x7FFFFFFFu;
    uint mag_b = ub & 0x7FFFFFFFu;

    if (mag_a > 0x7F800000u || mag_b > 0x7F800000u) return asfloat(0x7FC00000u);
    if (mag_a == 0x7F800000u) {
        return (mag_b == 0x7F800000u) ? asfloat(0x7FC00000u) : asfloat(sign | 0x7F800000u);
    }
    if (mag_b == 0x7F800000u) return asfloat(sign);
    if (mag_b == 0u) {
        return (mag_a == 0u) ? asfloat(0x7FC00000u) : asfloat(sign | 0x7F800000u);
    }
    if (mag_a == 0u) return asfloat(sign);

    int ea;
    int eb;
    uint ma;
    uint mb;
    if (mag_a < 0x00800000u) {
        uint shift = 0u;
        uint m = mag_a;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            shift++;
        }
        ea = -126 - int(shift);
        ma = m;
    } else {
        ea = int(mag_a >> 23u) - 127;
        ma = (mag_a & 0x007FFFFFu) | 0x00800000u;
    }
    if (mag_b < 0x00800000u) {
        uint shift = 0u;
        uint m = mag_b;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            shift++;
        }
        eb = -126 - int(shift);
        mb = m;
    } else {
        eb = int(mag_b >> 23u) - 127;
        mb = (mag_b & 0x007FFFFFu) | 0x00800000u;
    }

    float fa = float(ma);
    float fb = float(mb);
    float q = fa / fb;
    float r = fma(-q, fb, fa);
    q = fma(r, 1.0f / fb, q);

    int e = ea - eb;
    if (q < 1.0f) {
        q = q * 2.0f;
        e -= 1;
    }
    if (q >= 2.0f) {
        q = 1.0f;
        e += 1;
    }

    uint frac = asuint(q) & 0x007FFFFFu;
    int be = e + 127;
    if (be >= 255) return asfloat(sign | 0x7F800000u);
    if (be >= 1) return asfloat(sign | (uint(be) << 23u) | frac);

    int shift = 1 - be;
    if (shift > 24) return asfloat(sign);
    uint m24 = 0x00800000u | frac;
    uint sh = uint(shift);
    uint half = 1u << (sh - 1u);
    uint mask = (1u << sh) - 1u;
    uint low = m24 & mask;
    uint res = m24 >> sh;
    if (low > half || (low == half && ((res & 1u) != 0u))) res += 1u;
    return asfloat(sign | res);
}

float f_hypot(float a, float b) {
    float x = abs(a);
    float y = abs(b);
    if (isinf(x) || isinf(y)) return asfloat(0x7F800000u);
    if (isnan(x) || isnan(y)) return asfloat(0x7FC00000u);
    float hi = max(x, y);
    float lo = min(x, y);
    if (hi == 0.0f) return 0.0f;
    float r = f_div_ieee(lo, hi);
    return hi * sqrt(1.0f + r * r);
}

float f_copysign(float a, float b) {
    return asfloat((asuint(a) & 0x7FFFFFFFu) | (asuint(b) & 0x80000000u));
}

float f_atan_poly_f32(float t) {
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

float f_atan_f32(float x) {
    if (isnan(x)) return x;
    uint bits = asuint(x);
    float ax = abs(x);
    float r;
    if (ax <= 0.41421356237309503f) {
        r = f_atan_poly_f32(ax);
    } else if (ax <= 2.414213562373095f) {
        r = 0.78539816339744830962f + f_atan_poly_f32(f_div_ieee(ax - 1.0f, ax + 1.0f));
    } else {
        r = 1.57079632679489661923f - f_atan_poly_f32(f_div_ieee(1.0f, ax));
    }
    if (ax == 0.0f) return x;
    return ((bits & 0x80000000u) != 0u) ? -r : r;
}

float f_atan2(float y, float x) {
    if (isnan(y) || isnan(x)) return asfloat(0x7FC00000u);
    uint xb = asuint(x);
    uint yb = asuint(y);
    uint x_mag = xb & 0x7FFFFFFFu;
    uint y_mag = yb & 0x7FFFFFFFu;
    bool x_neg = (xb & 0x80000000u) != 0u;
    if (y_mag == 0u) return x_neg ? f_copysign(3.14159265358979323846f, y) : y;
    if (isinf(y) && isinf(x)) {
        return f_copysign(x_neg ? 2.35619449019234492885f : 0.78539816339744830962f, y);
    }
    if (isinf(y)) return f_copysign(1.57079632679489661923f, y);
    if (isinf(x)) return x_neg ? f_copysign(3.14159265358979323846f, y) : f_copysign(0.0f, y);
    if (x_mag == 0u) return f_copysign(1.57079632679489661923f, y);
    float ratio;
    if (y_mag < 0x00800000u || x_mag < 0x00800000u) {
        // Normalize subnormals via integer bit shifts so FTZ drivers do not treat them as zero.
        int ey = 0;
        int ex = 0;
        float ay = abs(y);
        float ax = abs(x);
        if (y_mag < 0x00800000u) {
            uint m = y_mag;
            ey = -126;
            while ((m & 0x00800000u) == 0u) { m <<= 1u; ey -= 1; }
            ay = asfloat((m & 0x007FFFFFu) | 0x3F800000u);
        }
        if (x_mag < 0x00800000u) {
            uint m = x_mag;
            ex = -126;
            while ((m & 0x00800000u) == 0u) { m <<= 1u; ex -= 1; }
            ax = asfloat((m & 0x007FFFFFu) | 0x3F800000u);
        }
        int de = ey - ex;
        if (de > 127) ratio = asfloat(0x7F800000u);
        else if (de < -126) ratio = 0.0f;
        else ratio = f_div_ieee(ay, ax) * asfloat(uint(de + 127) << 23u);
    } else {
        ratio = f_div_ieee(abs(y), abs(x));
    }
    float a = f_atan_f32(ratio);
    if (!x_neg) return f_copysign(a, y);
    return f_copysign(3.14159265358979323846f - a, y);
}

float f_log_f32(float x) {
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
    float t = f_div_ieee(m - 1.0f, m + 1.0f);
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
    return fma(float(e), 0.693145751953125f, 2.0f * t * p + float(e) * 1.4286068203094172e-6f);
}

float f_logaddexp(float a, float b) {
    if (isnan(a) || isnan(b)) return asfloat(0x7FC00000u);
    float hi = max(a, b);
    float lo = min(a, b);
    if (hi == lo && isinf(hi)) return hi;
    float e = exp(lo - hi);
    float u = 1.0f + e;
    return hi + ((u == 1.0f) ? e : f_log_f32(u) * f_div_ieee(e, u - 1.0f));
}

float f_signed_zero_f32(float x) {
    return asfloat(asuint(x) & 0x80000000u);
}

float f_floor_div(float a, float b) {
    if (isnan(a) || isnan(b) || (isinf(a) && isinf(b)) || (a == 0.0f && b == 0.0f)) {
        return asfloat(0x7FC00000u);
    }
    bool neg = ((asuint(a) ^ asuint(b)) & 0x80000000u) != 0u;
    if (isinf(b)) return asfloat(neg ? 0x80000000u : 0x00000000u);
    if (isinf(a) || b == 0.0f) return asfloat((neg ? 0x80000000u : 0x00000000u) | 0x7F800000u);
    if (a == 0.0f) return asfloat(neg ? 0x80000000u : 0x00000000u);
    if (abs(a) < abs(b)) {
        return neg ? -1.0f : 0.0f;
    }
    float q = floor(f_div_ieee(a, b));
    float r = fma(-q, b, a);
    bool dec = (b > 0.0f) ? (r < 0.0f) : (r > 0.0f);
    bool inc = (b > 0.0f) ? (r >= b) : (r <= b);
    float q2 = q + (dec ? -1.0f : 0.0f) + (inc ? 1.0f : 0.0f);
    if (q2 == 0.0f) return asfloat(neg ? 0x80000000u : 0x00000000u);
    return q2;
}

// Accurate float32 remainder/fmod via exponent-aligned binary reduction.
// Single-quotient fma(-q, b, a) breaks when quotient ULP > 1 (e.g. 3e38 % 1e30).
// Returns |a| mod |b| for finite nonzero a, b with |a| >= |b|.
float f_mod_core(float a, float b) {
    uint ua = asuint(a) & 0x7FFFFFFFu;
    uint ub = asuint(b) & 0x7FFFFFFFu;
    int ea;
    int eb;
    float mx;
    float my;
    if (ua < 0x00800000u) {
        uint sh = 0u;
        uint m = ua;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            sh++;
        }
        ea = -126 - int(sh);
        mx = asfloat((m & 0x007FFFFFu) | 0x3F800000u);
    } else {
        ea = int(ua >> 23u) - 127;
        mx = asfloat((ua & 0x007FFFFFu) | 0x3F800000u);
    }
    if (ub < 0x00800000u) {
        uint sh = 0u;
        uint m = ub;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            sh++;
        }
        eb = -126 - int(sh);
        my = asfloat((m & 0x007FFFFFu) | 0x3F800000u);
    } else {
        eb = int(ub >> 23u) - 127;
        my = asfloat((ub & 0x007FFFFFu) | 0x3F800000u);
    }
    int n = ea - eb;
    if (n < 0) return 0.0f;
    float r = mx;
    for (int i = 0; i < n; ++i) {
        if (r >= my) r = r - my;
        r = r + r;
    }
    if (r >= my) r = r - my;
    if (eb < -126) {
        float s1 = asfloat(uint(eb + 151) << 23u);
        float s2 = asfloat(uint(103) << 23u);
        return (r * s1) * s2;
    }
    float s = asfloat(uint(eb + 127) << 23u);
    return r * s;
}

float f_remainder(float a, float b) {
    if (isnan(a) || isnan(b) || b == 0.0f || isinf(a)) return asfloat(0x7FC00000u);
    if (isinf(b)) {
        if (a == 0.0f) return f_signed_zero_f32(b);
        bool opposite = ((asuint(a) ^ asuint(b)) & 0x80000000u) != 0u;
        return opposite ? b : a;
    }
    if (a == 0.0f) return f_signed_zero_f32(b);
    float r;
    if (abs(a) < abs(b)) {
        r = a;
    } else {
        r = asfloat(asuint(f_mod_core(a, b)) | (asuint(a) & 0x80000000u));
    }
    if (r == 0.0f) return f_signed_zero_f32(b);
    bool opposite = ((asuint(r) ^ asuint(b)) & 0x80000000u) != 0u;
    if (opposite) r = r + b;
    return r;
}

float f_fmod(float a, float b) {
    if (isnan(a) || isnan(b) || b == 0.0f || isinf(a)) return asfloat(0x7FC00000u);
    if (isinf(b) || a == 0.0f) return a;
    if (abs(a) < abs(b)) return a;
    float r = asfloat(asuint(f_mod_core(a, b)) | (asuint(a) & 0x80000000u));
    if (r == 0.0f) return f_signed_zero_f32(a);
    return r;
}

float f_nextafter(float x, float y) {
    if (isnan(x) || isnan(y)) return asfloat(0x7FC00000u);
    if (x == y) return y;
    if (x == 0.0f) return asfloat((y < 0.0f) ? 0x80000001u : 0x00000001u);
    uint ux = asuint(x);
    bool inc = (x < y) == (x > 0.0f);
    return asfloat(inc ? (ux + 1u) : (ux - 1u));
}

// HLSL/Slang pow() is undefined for negative bases; match C/IEEE powf: negative
// bases with integer exponents are valid (odd -> negative, even -> positive).
float f_pow(float a, float b) {
    if (b == 0.0f) return 1.0f;
    if (a == 1.0f) return 1.0f;
    if (b == 1.0f) return a;
    if (b == -1.0f) return f_div_ieee(1.0f, a);
    if (b == 2.0f) return a * a;
    if (b == -2.0f) return f_div_ieee(1.0f, a * a);
    if (isnan(a) || isnan(b)) return asfloat(0x7FC00000u);
    bool b_is_int = (floor(b) == b) && isfinite(b);
    bool b_is_odd = b_is_int && (floor(b * 0.5f) * 2.0f != b);
    bool a_neg_zero = (asuint(a) == 0x80000000u);
    if (a == 0.0f) {
        if (b < 0.0f) return (a_neg_zero && b_is_odd) ? asfloat(0xFF800000u) : asfloat(0x7F800000u);
        return (a_neg_zero && b_is_odd) ? -0.0f : 0.0f;
    }
    if (isinf(b)) {
        float abs_a = abs(a);
        if (abs_a == 1.0f) return 1.0f;
        bool gt1 = abs_a > 1.0f;
        return (gt1 == (b > 0.0f)) ? asfloat(0x7F800000u) : 0.0f;
    }
    if (isinf(a)) {
        if (a > 0.0f) return (b > 0.0f) ? asfloat(0x7F800000u) : 0.0f;
        if (b > 0.0f) return b_is_odd ? asfloat(0xFF800000u) : asfloat(0x7F800000u);
        return b_is_odd ? -0.0f : 0.0f;
    }
    if (a < 0.0f) {
        if (!b_is_int) return asfloat(0x7FC00000u);
        float mag = pow(-a, b);
        return b_is_odd ? -mag : mag;
    }
    if (b == 0.5f) return sqrt(a);
    if (b == -0.5f) return f_div_ieee(1.0f, sqrt(a));
    return pow(a, b);
}

interface IBinaryOp {
    static float apply(float a, float b);
}

struct Add : IBinaryOp { static float apply(float a, float b) { return a + b; } }
struct Sub : IBinaryOp { static float apply(float a, float b) { return a - b; } }
struct Mul : IBinaryOp { static float apply(float a, float b) { return a * b; } }
struct Div : IBinaryOp { static float apply(float a, float b) { return f_div_ieee(a, b); } }
struct Pow : IBinaryOp { static float apply(float a, float b) { return f_pow(a, b); } }
struct Max : IBinaryOp { static float apply(float a, float b) { return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : max(a, b); } }
struct Min : IBinaryOp { static float apply(float a, float b) { return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : min(a, b); } }
struct Atan2 : IBinaryOp     { static float apply(float a, float b) { return f_atan2(a, b); } }
struct Hypot : IBinaryOp     { static float apply(float a, float b) { return f_hypot(a, b); } }
struct Copysign : IBinaryOp  { static float apply(float a, float b) { return f_copysign(a, b); } }
struct Fmax : IBinaryOp      { static float apply(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : max(a, b)); } }
struct Fmin : IBinaryOp      { static float apply(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : min(a, b)); } }
struct LogAddExp : IBinaryOp { static float apply(float a, float b) { return f_logaddexp(a, b); } }
struct FloorDiv : IBinaryOp  { static float apply(float a, float b) { return f_floor_div(a, b); } }
struct Remainder : IBinaryOp { static float apply(float a, float b) { return f_remainder(a, b); } }
struct Fmod : IBinaryOp      { static float apply(float a, float b) { return f_fmod(a, b); } }
struct NextAfter : IBinaryOp { static float apply(float a, float b) { return f_nextafter(a, b); } }
struct Eq  : IBinaryOp { static float apply(float a, float b) { return (a == b) ? 1.0f : 0.0f; } }
struct Lt  : IBinaryOp { static float apply(float a, float b) { return (a <  b) ? 1.0f : 0.0f; } }
struct Le  : IBinaryOp { static float apply(float a, float b) { return (a <= b) ? 1.0f : 0.0f; } }
struct Gt  : IBinaryOp { static float apply(float a, float b) { return (a >  b) ? 1.0f : 0.0f; } }
struct Ge  : IBinaryOp { static float apply(float a, float b) { return (a >= b) ? 1.0f : 0.0f; } }

void run_binary<Op : IBinaryOp>(uint tid_x) {
    uint base = tid_x * 4u;
    if (base >= pc.n) return;

    if (pc.scalar_mode == 1u) {
        if (base + 3u < pc.n) {
            float4 a = asfloat(A.Load4(base * 4u));
            float4 y = float4(
                Op::apply(a.x, pc.scalar),
                Op::apply(a.y, pc.scalar),
                Op::apply(a.z, pc.scalar),
                Op::apply(a.w, pc.scalar)
            );
            Y.Store4(base * 4u, asuint(y));
            return;
        }
        for (uint k = 0u; k < 4u; ++k) {
            uint i = base + k;
            if (i < pc.n) {
                Y.Store(i * 4u, asuint(Op::apply(asfloat(A.Load(i * 4u)), pc.scalar)));
            }
        }
        return;
    }

    if (pc.scalar_mode == 2u) {
        if (base + 3u < pc.n) {
            float4 a = asfloat(A.Load4(base * 4u));
            float4 y = float4(
                Op::apply(pc.scalar, a.x),
                Op::apply(pc.scalar, a.y),
                Op::apply(pc.scalar, a.z),
                Op::apply(pc.scalar, a.w)
            );
            Y.Store4(base * 4u, asuint(y));
            return;
        }
        for (uint k = 0u; k < 4u; ++k) {
            uint i = base + k;
            if (i < pc.n) {
                Y.Store(i * 4u, asuint(Op::apply(pc.scalar, asfloat(A.Load(i * 4u)))));
            }
        }
        return;
    }

    if (pc.ndim == 0u) {
        if (base + 3u < pc.n) {
            float4 a = asfloat(A.Load4(base * 4u));
            float4 b = asfloat(B.Load4(base * 4u));
            float4 y = float4(
                Op::apply(a.x, b.x),
                Op::apply(a.y, b.y),
                Op::apply(a.z, b.z),
                Op::apply(a.w, b.w)
            );
            Y.Store4(base * 4u, asuint(y));
            return;
        }
        for (uint k = 0u; k < 4u; ++k) {
            uint i = base + k;
            if (i < pc.n) {
                Y.Store(i * 4u, asuint(Op::apply(asfloat(A.Load(i * 4u)), asfloat(B.Load(i * 4u)))));
            }
        }
        return;
    }

    // 4D broadcast index unraveling
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + k;
        if (i >= pc.n) return;
        uint rem = i;
        uint c3 = rem % pc.out_shape.w; rem /= pc.out_shape.w;
        uint c2 = rem % pc.out_shape.z; rem /= pc.out_shape.z;
        uint c1 = rem % pc.out_shape.y; rem /= pc.out_shape.y;
        uint c0 = rem;

        uint ia = c0 * pc.a_strides.x + c1 * pc.a_strides.y + c2 * pc.a_strides.z + c3 * pc.a_strides.w;
        uint ib = c0 * pc.b_strides.x + c1 * pc.b_strides.y + c2 * pc.b_strides.z + c3 * pc.b_strides.w;
        Y.Store(i * 4u, asuint(Op::apply(asfloat(A.Load(ia * 4u)), asfloat(B.Load(ib * 4u)))));
    }
}

[shader("compute")] [numthreads(256, 1, 1)] void binary_add(uint3 tid : SV_DispatchThreadID) { run_binary<Add>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_sub(uint3 tid : SV_DispatchThreadID) { run_binary<Sub>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_mul(uint3 tid : SV_DispatchThreadID) { run_binary<Mul>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_div(uint3 tid : SV_DispatchThreadID) { run_binary<Div>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_pow(uint3 tid : SV_DispatchThreadID) { run_binary<Pow>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_max(uint3 tid : SV_DispatchThreadID) { run_binary<Max>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_min(uint3 tid : SV_DispatchThreadID) { run_binary<Min>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_eq(uint3 tid : SV_DispatchThreadID)  { run_binary<Eq>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_lt(uint3 tid : SV_DispatchThreadID)  { run_binary<Lt>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_le(uint3 tid : SV_DispatchThreadID)  { run_binary<Le>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_gt(uint3 tid : SV_DispatchThreadID)  { run_binary<Gt>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_ge(uint3 tid : SV_DispatchThreadID)        { run_binary<Ge>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_atan2(uint3 tid : SV_DispatchThreadID)     { run_binary<Atan2>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_hypot(uint3 tid : SV_DispatchThreadID)     { run_binary<Hypot>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_copysign(uint3 tid : SV_DispatchThreadID)  { run_binary<Copysign>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_fmax(uint3 tid : SV_DispatchThreadID)      { run_binary<Fmax>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_fmin(uint3 tid : SV_DispatchThreadID)      { run_binary<Fmin>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_logaddexp(uint3 tid : SV_DispatchThreadID) { run_binary<LogAddExp>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_floor_div(uint3 tid : SV_DispatchThreadID) { run_binary<FloorDiv>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_remainder(uint3 tid : SV_DispatchThreadID) { run_binary<Remainder>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_fmod(uint3 tid : SV_DispatchThreadID)      { run_binary<Fmod>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void binary_nextafter(uint3 tid : SV_DispatchThreadID) { run_binary<NextAfter>(tid.x); }

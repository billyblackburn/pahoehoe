// array/typed_binary.slang — Typed 4D-broadcast elementwise arithmetic, comparisons,
// math, logical, and bitwise binary ops.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as 0/1 in a 32-bit slot).
// Op codes:
//   0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 max, 6 min,
//   7 eq, 8 lt, 9 le, 10 gt, 11 ge, 12 ne,
//   13 floor_divide, 14 remainder, 15 fmod, 16 atan2, 17 hypot, 18 copysign,
//   19 fmax, 20 fmin, 21 logaddexp, 22 nextafter,
//   23 logical_and, 24 logical_or, 25 logical_xor,
//   26 bitwise_and, 27 bitwise_or, 28 bitwise_xor, 29 left_shift, 30 right_shift.

[[vk::binding(0, 0)]] StructuredBuffer<uint> A;
[[vk::binding(1, 0)]] StructuredBuffer<uint> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> Y;

struct BinPC {
    uint n;
    uint op;
    uint ndim;
    uint scalar_mode;
    uint dt;
    uint scalar_bits;
    uint pad0;
    uint pad1;
    uint4 out_shape;
    uint4 a_strides;
    uint4 b_strides;
};

[[vk::push_constant]]
ConstantBuffer<BinPC> pc;

// Robust IEEE-754 float32 division (avoids RADV a * rcp(b) underflow for |b| > ~8.5e37).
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

float f_logaddexp(float a, float b) {
    if (isnan(a) || isnan(b)) return asfloat(0x7FC00000u);
    float hi = max(a, b);
    float lo = min(a, b);
    if (hi == lo && isinf(hi)) return hi;
    float e = exp(lo - hi);
    float u = 1.0f + e;
    return hi + ((u == 1.0f) ? e : log(u) * f_div_ieee(e, u - 1.0f));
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

// HLSL/Slang pow() is undefined for negative bases; match C/IEEE powf semantics.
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

int i_floor_div(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return (-2147483647 - 1);
    // Derive remainder from truncating division (a - q*b): Slang % lowers to
    // OpSMod on some backends and OpSRem on others (observed NVIDIA GB10 vs RADV).
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
    return q;
}

int i_remainder(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

int i_fmod(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int q = a / b;
    return a - q * b;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_binary(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;

    uint abits = pc.scalar_bits;
    uint bbits = pc.scalar_bits;
    if (pc.scalar_mode == 1u) {
        abits = A[i];
    } else if (pc.scalar_mode == 2u) {
        bbits = B[i];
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
        abits = A[ia];
        bbits = B[ib];
    }

    // Logical ops (23..25): return 0/1 bool for any input dtype (NaN is truthy).
    if (pc.op >= 23u && pc.op <= 25u) {
        bool ta = (pc.dt == 0u) ? ((abits & 0x7FFFFFFFu) != 0u) : (asint(abits) != 0);
        bool tb = (pc.dt == 0u) ? ((bbits & 0x7FFFFFFFu) != 0u) : (asint(bbits) != 0);
        bool res = false;
        if (pc.op == 23u) res = ta && tb;
        else if (pc.op == 24u) res = ta || tb;
        else res = (ta != tb);
        Y[i] = res ? 1u : 0u;
        return;
    }

    // Comparisons (7..12): return 0/1 bool.
    if (pc.op >= 7u && pc.op <= 12u) {
        bool cond = false;
        if (pc.dt == 0u) {
            float a = asfloat(abits);
            float b = asfloat(bbits);
            if (pc.op == 7u) cond = (a == b);
            else if (pc.op == 8u) cond = (a < b);
            else if (pc.op == 9u) cond = (a <= b);
            else if (pc.op == 10u) cond = (a > b);
            else if (pc.op == 11u) cond = (a >= b);
            else cond = !(a == b);
        } else {
            int a = asint(abits);
            int b = asint(bbits);
            if (pc.op == 7u) cond = (a == b);
            else if (pc.op == 8u) cond = (a < b);
            else if (pc.op == 9u) cond = (a <= b);
            else if (pc.op == 10u) cond = (a > b);
            else if (pc.op == 11u) cond = (a >= b);
            else cond = !(a == b);
        }
        Y[i] = cond ? 1u : 0u;
        return;
    }

    // Bitwise ops (26..30): int32 or bool (masked to 0/1).
    if (pc.op >= 26u && pc.op <= 30u) {
        int a = asint(abits);
        int b = asint(bbits);
        int r = 0;
        if (pc.op == 26u) r = a & b;
        else if (pc.op == 27u) r = a | b;
        else if (pc.op == 28u) r = a ^ b;
        else if (pc.op == 29u) r = (b < 0 || b >= 32) ? 0 : (a << b);
        else r = (b < 0 || b >= 32) ? ((a < 0) ? -1 : 0) : (a >> b);
        if (pc.dt == 2u) {
            Y[i] = (r != 0) ? 1u : 0u;
        } else {
            Y[i] = asuint(r);
        }
        return;
    }

    if (pc.dt == 0u) {
        float a = asfloat(abits);
        float b = asfloat(bbits);
        float r = 0.0f;
        if (pc.op == 0u) r = a + b;
        else if (pc.op == 1u) r = a - b;
        else if (pc.op == 2u) r = a * b;
        else if (pc.op == 3u) r = f_div_ieee(a, b);
        else if (pc.op == 4u) r = f_pow(a, b);
        else if (pc.op == 5u) r = (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : max(a, b);
        else if (pc.op == 6u) r = (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : min(a, b);
        else if (pc.op == 13u) r = f_floor_div(a, b);
        else if (pc.op == 14u) r = f_remainder(a, b);
        else if (pc.op == 15u) r = f_fmod(a, b);
        else if (pc.op == 16u) r = f_atan2(a, b);
        else if (pc.op == 17u) r = f_hypot(a, b);
        else if (pc.op == 18u) r = f_copysign(a, b);
        else if (pc.op == 19u) r = isnan(a) ? b : (isnan(b) ? a : max(a, b));
        else if (pc.op == 20u) r = isnan(a) ? b : (isnan(b) ? a : min(a, b));
        else if (pc.op == 21u) r = f_logaddexp(a, b);
        else r = f_nextafter(a, b);
        Y[i] = asuint(r);
    } else if (pc.dt == 1u) {
        int a = asint(abits);
        int b = asint(bbits);
        int r = 0;
        if (pc.op == 0u) r = a + b;
        else if (pc.op == 1u) r = a - b;
        else if (pc.op == 2u) r = a * b;
        else if (pc.op == 3u) r = (b != 0) ? (a / b) : 0;
        else if (pc.op == 4u) {
            // Binary exponentiation: O(log e) and handles exponents > 32
            int p = 1;
            int base_v = a;
            uint e = (b > 0) ? uint(b) : 0u;
            while (e != 0u) {
                if ((e & 1u) != 0u) p *= base_v;
                e >>= 1u;
                if (e != 0u) base_v *= base_v;
            }
            r = p;
        } else if (pc.op == 5u || pc.op == 19u) r = max(a, b);
        else if (pc.op == 6u || pc.op == 20u) r = min(a, b);
        else if (pc.op == 13u) r = i_floor_div(a, b);
        else if (pc.op == 14u) r = i_remainder(a, b);
        else if (pc.op == 15u) r = i_fmod(a, b);
        else r = 0;
        Y[i] = asuint(r);
    } else {
        int a = (asint(abits) != 0) ? 1 : 0;
        int b = (asint(bbits) != 0) ? 1 : 0;
        int r = 0;
        if (pc.op == 0u) r = a + b;
        else if (pc.op == 1u) r = a - b;
        else if (pc.op == 2u) r = a * b;
        else if (pc.op == 3u || pc.op == 13u) r = (b != 0) ? (a / b) : 0;
        else if (pc.op == 4u) r = a * b;
        else if (pc.op == 5u || pc.op == 19u) r = max(a, b);
        else if (pc.op == 6u || pc.op == 20u) r = min(a, b);
        else if (pc.op == 14u || pc.op == 15u) r = (b != 0) ? (a - (a / b) * b) : 0;
        else r = 0;
        Y[i] = asuint((r != 0) ? 1 : 0);
    }
}

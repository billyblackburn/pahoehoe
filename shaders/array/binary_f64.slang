// array/binary_f64.slang — Capability-gated float64 4D-broadcast arithmetic, comparisons,
// math, and logical ops. Uses raw byte addresses so bool outputs are 4-byte slots and
// float64 outputs are 8-byte doubles.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.
// Op codes match typed_binary.slang:
//   0 add, 1 sub, 2 mul, 3 div, 5 max, 6 min,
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

double f64_remainder(double a, double b) {
    if (isnan(a) || isnan(b) || b == 0.0lf || isinf(a)) return _qnan64();
    double r = fmod(a, b);
    if (r != 0.0lf && ((r < 0.0lf) != (b < 0.0lf))) r += b;
    return r;
}

double f64_fmod(double a, double b) {
    if (isnan(a) || isnan(b) || b == 0.0lf || isinf(a)) return _qnan64();
    return fmod(a, b);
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
    else if (op == 3u) r = a / b;
    else if (op == 5u) r = (isnan(a) || isnan(b)) ? _qnan64() : max(a, b);
    else if (op == 6u) r = (isnan(a) || isnan(b)) ? _qnan64() : min(a, b);
    else if (op == 13u) r = floor(a / b);
    else if (op == 14u) r = f64_remainder(a, b);
    else if (op == 15u) r = f64_fmod(a, b);
    else if (op == 17u) r = f64_hypot(a, b);
    else if (op == 18u) r = f64_copysign(a, b);
    else if (op == 19u) r = isnan(a) ? b : (isnan(b) ? a : max(a, b));
    else if (op == 20u) r = isnan(a) ? b : (isnan(b) ? a : min(a, b));
    else if (op == 22u) r = f64_nextafter(a, b);
    store_f64(Y, i, r);
}

// array/typed_binary.slang — Typed 4D-broadcast elementwise arithmetic and comparisons.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as 0/1 in a 32-bit slot).
// Op codes: 0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 max, 6 min, 7 eq, 8 lt, 9 le, 10 gt, 11 ge.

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

float a_f(uint u, uint dt) {
    return (dt == 0u) ? asfloat(u) : float(asint(u));
}

int a_i(uint u, uint dt) {
    return (dt == 0u) ? int(asfloat(u)) : asint(u);
}

uint f_bits(float v, uint dt) {
    if (dt == 0u) return asuint(v);
    if (dt == 1u) return asuint(int(v));
    return (v != 0.0f) ? 1u : 0u;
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

    if (pc.op >= 7u) {
        bool cond = false;
        if (pc.dt == 0u) {
            float a = asfloat(abits);
            float b = asfloat(bbits);
            if (pc.op == 7u) cond = (a == b);
            else if (pc.op == 8u) cond = (a < b);
            else if (pc.op == 9u) cond = (a <= b);
            else if (pc.op == 10u) cond = (a > b);
            else if (pc.op == 11u) cond = (a >= b);
            else cond = (a != b);
        } else {
            int a = asint(abits);
            int b = asint(bbits);
            if (pc.op == 7u) cond = (a == b);
            else if (pc.op == 8u) cond = (a < b);
            else if (pc.op == 9u) cond = (a <= b);
            else if (pc.op == 10u) cond = (a > b);
            else if (pc.op == 11u) cond = (a >= b);
            else cond = (a != b);
        }
        Y[i] = cond ? 1u : 0u;
        return;
    }

    if (pc.dt == 0u) {
        float a = asfloat(abits);
        float b = asfloat(bbits);
        float r = 0.0f;
        if (pc.op == 0u) r = a + b;
        else if (pc.op == 1u) r = a - b;
        else if (pc.op == 2u) r = a * b;
        else if (pc.op == 3u) r = a / b;
        else if (pc.op == 4u) r = pow(a, b);
        else if (pc.op == 5u) r = max(a, b);
        else r = min(a, b);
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
            int p = 1;
            int e = b;
            for (int k = 0; k < 32; ++k) {
                if (e <= 0) break;
                p *= a;
                e -= 1;
            }
            r = p;
        } else if (pc.op == 5u) r = max(a, b);
        else r = min(a, b);
        Y[i] = asuint(r);
    } else {
        int a = (asint(abits) != 0) ? 1 : 0;
        int b = (asint(bbits) != 0) ? 1 : 0;
        int r = 0;
        if (pc.op == 0u) r = a + b;
        else if (pc.op == 1u) r = a - b;
        else if (pc.op == 2u) r = a * b;
        else if (pc.op == 3u) r = (b != 0) ? (a / b) : 0;
        else if (pc.op == 4u) r = a * b;
        else if (pc.op == 5u) r = max(a, b);
        else r = min(a, b);
        Y[i] = asuint((r != 0) ? 1 : 0);
    }
}

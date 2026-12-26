// array/complex128_ops.slang — Capability-gated complex128 elementwise binary arithmetic.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double2> A;
[[vk::binding(1, 0)]] StructuredBuffer<double2> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<double2> Y;

struct C128PC {
    uint p0;      // n
    uint p1;      // op: 0 add, 1 sub, 2 mul, 3 div
    uint p2;      // scalar_mode: 0 array/array, 1 A op scalar, 2 scalar op B
    uint p3;      // broadcast flag (1 = use stride metadata, 0 = contiguous same-shape)
    double d0;    // scalar real
    double d1;    // scalar imag
    uint4 v0;     // out_shape
    uint4 v1;     // a_strides
    uint4 v2;     // b_strides
};

[[vk::push_constant]]
ConstantBuffer<C128PC> pc;

double2 cmul64(double2 a, double2 b) {
    return double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

double2 cdiv64(double2 a, double2 b) {
    double abx = abs(b.x);
    double aby = abs(b.y);
    if (abx == 0.0lf && aby == 0.0lf) {
        return double2(a.x / 0.0lf, a.y / 0.0lf);
    }
    if (abx >= aby) {
        double r = b.y / b.x;
        double d = b.x + b.y * r;
        return double2((a.x + a.y * r) / d, (a.y - a.x * r) / d);
    }
    double r = b.x / b.y;
    double d = b.y + b.x * r;
    return double2((a.x * r + a.y) / d, (a.y * r - a.x) / d);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_binary(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    double2 s = double2(pc.d0, pc.d1);
    double2 a;
    double2 b;
    if (pc.p2 == 1u) {
        a = A[i];
        b = s;
    } else if (pc.p2 == 2u) {
        a = s;
        b = B[i];
    } else {
        uint ia = i;
        uint ib = i;
        if (pc.p3 != 0u) {
            uint rem = i;
            uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
            uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
            uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
            uint c0 = rem;
            ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
            ib = c0 * pc.v2.x + c1 * pc.v2.y + c2 * pc.v2.z + c3 * pc.v2.w;
        }
        a = A[ia];
        b = B[ib];
    }
    double2 r;
    if (pc.p1 == 0u) r = a + b;
    else if (pc.p1 == 1u) r = a - b;
    else if (pc.p1 == 2u) r = cmul64(a, b);
    else r = cdiv64(a, b);
    Y[i] = r;
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_neg(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) Y[i] = -A[i];
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_square(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        double2 v = A[i];
        Y[i] = cmul64(v, v);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_recip(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        double2 v = A[i];
        if (v.x == 0.0lf && v.y == 0.0lf) {
            double qnan = asdouble(0u, 0x7FF80000u);
            Y[i] = double2(qnan, qnan);
            return;
        }
        Y[i] = cdiv64(double2(1.0lf, 0.0lf), v);
    }
}

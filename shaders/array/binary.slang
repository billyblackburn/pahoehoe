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

interface IBinaryOp {
    static float apply(float a, float b);
}

struct Add : IBinaryOp { static float apply(float a, float b) { return a + b; } }
struct Sub : IBinaryOp { static float apply(float a, float b) { return a - b; } }
struct Mul : IBinaryOp { static float apply(float a, float b) { return a * b; } }
struct Div : IBinaryOp { static float apply(float a, float b) { return a / b; } }
struct Pow : IBinaryOp { static float apply(float a, float b) { return pow(a, b); } }
struct Max : IBinaryOp { static float apply(float a, float b) { return max(a, b); } }
struct Min : IBinaryOp { static float apply(float a, float b) { return min(a, b); } }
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
[shader("compute")] [numthreads(256, 1, 1)] void binary_ge(uint3 tid : SV_DispatchThreadID)  { run_binary<Ge>(tid.x); }

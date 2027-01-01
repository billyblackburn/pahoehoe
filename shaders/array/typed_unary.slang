// array/typed_unary.slang — Vectorized (uint4 / Load4-Store4) typed unary predicates,
// bitwise invert, integer sign, and nan_to_num over 32-bit slots (0=f32, 1=i32, 2=bool).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 20-byte push constants.
// Grid: ceil(n / 1024) workgroups of 256 threads (4 elements per thread).

[[vk::binding(0, 0)]] ByteAddressBuffer X;
[[vk::binding(1, 0)]] RWByteAddressBuffer Y;

struct TypedUnaryPC {
    uint n;
    uint dt;
    float p0;
    float p1;
    float p2;
};

[[vk::push_constant]]
ConstantBuffer<TypedUnaryPC> pc;

interface ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2);
}

struct IsNan : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        return (dt == 0u && isnan(asfloat(u))) ? 1u : 0u;
    }
}

struct IsInf : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        return (dt == 0u && isinf(asfloat(u))) ? 1u : 0u;
    }
}

struct IsFinite : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        return (dt == 0u) ? (isfinite(asfloat(u)) ? 1u : 0u) : 1u;
    }
}

struct SignBit : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        if (dt == 0u) return (u >> 31u) & 1u;
        return (dt == 1u && asint(u) < 0) ? 1u : 0u;
    }
}

struct LogicalNot : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        // For NaN: magnitude bits are non-zero -> returns 0u (False), matching NumPy.
        return (dt == 0u) ? (((u & 0x7FFFFFFFu) == 0u) ? 1u : 0u) : ((asint(u) == 0) ? 1u : 0u);
    }
}

struct BitwiseInvert : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        // Bool must invert 0 <-> 1 (not bitwise ~1u = 0xFFFFFFFE).
        return (dt == 2u) ? ((asint(u) == 0) ? 1u : 0u) : (~u);
    }
}

struct SignI32 : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        int v = asint(u);
        return asuint((v > 0) ? 1 : ((v < 0) ? -1 : 0));
    }
}

struct NanToNum : ITypedUnaryOp {
    static uint apply(uint u, uint dt, float p0, float p1, float p2) {
        float x = asfloat(u);
        if (isnan(x)) return asuint(p0);
        if (isinf(x)) return asuint((x > 0.0f) ? p1 : p2);
        return u;
    }
}

void run_typed_unary<Op : ITypedUnaryOp>(uint tid_x) {
    uint base = tid_x * 4u;
    if (base + 3u < pc.n) {
        uint4 x = X.Load4(base * 4u);
        uint4 y = uint4(
            Op::apply(x.x, pc.dt, pc.p0, pc.p1, pc.p2),
            Op::apply(x.y, pc.dt, pc.p0, pc.p1, pc.p2),
            Op::apply(x.z, pc.dt, pc.p0, pc.p1, pc.p2),
            Op::apply(x.w, pc.dt, pc.p0, pc.p1, pc.p2)
        );
        Y.Store4(base * 4u, y);
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + k;
        if (i < pc.n) {
            uint u = X.Load(i * 4u);
            Y.Store(i * 4u, Op::apply(u, pc.dt, pc.p0, pc.p1, pc.p2));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)] void unary_isnan(uint3 tid : SV_DispatchThreadID)          { run_typed_unary<IsNan>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_isinf(uint3 tid : SV_DispatchThreadID)          { run_typed_unary<IsInf>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_isfinite(uint3 tid : SV_DispatchThreadID)       { run_typed_unary<IsFinite>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_signbit(uint3 tid : SV_DispatchThreadID)        { run_typed_unary<SignBit>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_logical_not(uint3 tid : SV_DispatchThreadID)    { run_typed_unary<LogicalNot>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_bitwise_invert(uint3 tid : SV_DispatchThreadID) { run_typed_unary<BitwiseInvert>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_sign_i32(uint3 tid : SV_DispatchThreadID)       { run_typed_unary<SignI32>(tid.x); }
[shader("compute")] [numthreads(256, 1, 1)] void unary_nan_to_num(uint3 tid : SV_DispatchThreadID)     { run_typed_unary<NanToNum>(tid.x); }

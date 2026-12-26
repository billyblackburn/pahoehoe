// array/cast_f64.slang — Capability-gated casts between float32/int32/bool and float64.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as uint32 0/1), 3 = float64.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 16-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer X;
[[vk::binding(1, 0)]] RWByteAddressBuffer Y;

struct CastPC64 {
    uint n;
    uint src_dt;
    uint dst_dt;
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<CastPC64> pc;

double load_as_f64(ByteAddressBuffer b, uint idx, uint dt) {
    if (dt == 3u) {
        uint2 u = b.Load2(idx * 8u);
        uint64_t bits = uint64_t(u.x) | (uint64_t(u.y) << 32u);
        return bit_cast<double>(bits);
    }
    uint u = b.Load(idx * 4u);
    if (dt == 0u) return double(asfloat(u));
    if (dt == 1u) return double(asint(u));
    return (u != 0u) ? 1.0lf : 0.0lf;
}

void store_from_f64(RWByteAddressBuffer b, uint idx, double v, uint dt) {
    if (dt == 3u) {
        uint64_t bits = bit_cast<uint64_t>(v);
        b.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
    } else if (dt == 0u) {
        b.Store(idx * 4u, asuint(float(v)));
    } else if (dt == 1u) {
        b.Store(idx * 4u, asuint(int(v)));
    } else {
        b.Store(idx * 4u, (v != 0.0lf) ? 1u : 0u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_cast(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (pc.src_dt == pc.dst_dt) {
        store_from_f64(Y, i, load_as_f64(X, i, pc.src_dt), pc.dst_dt);
        return;
    }
    store_from_f64(Y, i, load_as_f64(X, i, pc.src_dt), pc.dst_dt);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void c64_to_c128(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float2 v = asfloat(X.Load2(i * 8u));
    uint64_t re_bits = bit_cast<uint64_t>(double(v.x));
    uint64_t im_bits = bit_cast<uint64_t>(double(v.y));
    Y.Store4(i * 16u, uint4(uint(re_bits), uint(re_bits >> 32u), uint(im_bits), uint(im_bits >> 32u)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_to_u32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    double v = load_as_f64(X, i, 3u);
    Y.Store(i * 4u, uint(v));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void u32_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint u = X.Load(i * 4u);
    store_from_f64(Y, i, double(u), 3u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_to_i64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int64_t v = int64_t(load_as_f64(X, i, 3u));
    uint64_t bits = uint64_t(v);
    Y.Store2(i * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void f64_to_u64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint64_t bits = uint64_t(load_as_f64(X, i, 3u));
    Y.Store2(i * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void i64_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint2 u = X.Load2(i * 8u);
    int64_t v = int64_t(uint64_t(u.x) | (uint64_t(u.y) << 32u));
    store_from_f64(Y, i, double(v), 3u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void u64_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint2 u = X.Load2(i * 8u);
    uint64_t v = uint64_t(u.x) | (uint64_t(u.y) << 32u);
    store_from_f64(Y, i, double(v), 3u);
}

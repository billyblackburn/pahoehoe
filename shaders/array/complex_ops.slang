// array/complex_ops.slang — complex64 (float2) arithmetic, predicates, shape, and reduction ops.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 80-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer Y;

struct ComplexPC {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    float f0;
    float f1;
    int k0;
    int k1;
    uint4 v0;
    uint4 v1;
    int4 v2;
};

[[vk::push_constant]]
ConstantBuffer<ComplexPC> pc;

float2 load_c64(ByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load2(idx * 8u));
}

void store_c64(uint idx, float2 v) {
    Y.Store2(idx * 8u, asuint(v));
}

float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

float2 cdiv(float2 a, float2 b) {
    float abx = abs(b.x);
    float aby = abs(b.y);
    if (abx == 0.0f && aby == 0.0f) {
        return float2(a.x / 0.0f, a.y / 0.0f);
    }
    if (abx >= aby) {
        float r = b.y / b.x;
        float d = b.x + b.y * r;
        return float2((a.x + a.y * r) / d, (a.y - a.x * r) / d);
    }
    float r = b.x / b.y;
    float d = b.y + b.x * r;
    return float2((a.x * r + a.y) / d, (a.y * r - a.x) / d);
}

float c_hypot(float a, float b) {
    float x = abs(a);
    float y = abs(b);
    if (isinf(x) || isinf(y)) return asfloat(0x7F800000u);
    if (isnan(x) || isnan(y)) return asfloat(0x7FC00000u);
    float hi = max(x, y);
    float lo = min(x, y);
    if (hi == 0.0f) return 0.0f;
    float r = lo / hi;
    return hi * sqrt(1.0f + r * r);
}

float c_copysign(float a, float b) {
    return asfloat((asuint(a) & 0x7FFFFFFFu) | (asuint(b) & 0x80000000u));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_fill(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, float2(pc.f0, pc.f1));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_neg(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) store_c64(i, -load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_square(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        store_c64(i, cmul(v, v));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_recip(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        if (v.x == 0.0f && v.y == 0.0f) {
            float qnan = asfloat(0x7FC00000u);
            store_c64(i, float2(qnan, qnan));
            return;
        }
        store_c64(i, cdiv(float2(1.0f, 0.0f), v));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_exp(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    float2 v = load_c64(A, i);
    float x = v.x;
    float y = v.y;
    float pinf = asfloat(0x7F800000u);
    float qnan = asfloat(0x7FC00000u);
    if (y == 0.0f) {
        store_c64(i, isnan(x) ? float2(qnan, y) : float2(exp(x), y));
        return;
    }
    if (isinf(x)) {
        if (x < 0.0f) {
            if (isinf(y) || isnan(y)) {
                store_c64(i, float2(0.0f, 0.0f));
            } else {
                store_c64(i, float2(c_copysign(0.0f, cos(y)), c_copysign(0.0f, sin(y))));
            }
        } else {
            if (isinf(y) || isnan(y)) {
                store_c64(i, float2(pinf, qnan));
            } else {
                store_c64(i, float2(c_copysign(pinf, cos(y)), c_copysign(pinf, sin(y))));
            }
        }
        return;
    }
    if (isnan(x) || isinf(y) || isnan(y)) {
        store_c64(i, float2(qnan, qnan));
        return;
    }
    float e = exp(x);
    store_c64(i, float2(e * cos(y), e * sin(y)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_real(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) Y.Store(i * 4u, asuint(load_c64(A, i).x));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_imag(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) Y.Store(i * 4u, asuint(load_c64(A, i).y));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_conj(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        store_c64(i, float2(v.x, -v.y));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_abs(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        Y.Store(i * 4u, asuint(c_hypot(v.x, v.y)));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_angle(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float2 v = load_c64(A, i);
        Y.Store(i * 4u, asuint(atan2(v.y, v.x)));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_real_to_c64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float x = asfloat(A.Load(i * 4u));
        store_c64(i, float2(x, 0.0f));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_from_parts(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.p0) {
        float re = asfloat(A.Load(i * 4u));
        float im = asfloat(B.Load(i * 4u));
        store_c64(i, float2(re, im));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_binary(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;

    float2 s = float2(pc.f0, pc.f1);
    float2 a = s;
    float2 b = s;
    if (pc.p3 == 1u) {
        a = load_c64(A, i);
    } else if (pc.p3 == 2u) {
        b = load_c64(B, i);
    } else {
        uint ia = i;
        uint ib = i;
        if (pc.p2 != 0u) {
            uint rem = i;
            uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
            uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
            uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
            uint c0 = rem;
            ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
            ib = c0 * uint(pc.v2.x) + c1 * uint(pc.v2.y) + c2 * uint(pc.v2.z) + c3 * uint(pc.v2.w);
        }
        a = load_c64(A, ia);
        b = load_c64(B, ib);
    }

    if (pc.p1 == 4u) {
        Y.Store(i * 4u, (a.x == b.x && a.y == b.y) ? 1u : 0u);
        return;
    }
    if (pc.p1 == 5u) {
        Y.Store(i * 4u, (a.x != b.x || a.y != b.y) ? 1u : 0u);
        return;
    }

    float2 r = float2(0.0f, 0.0f);
    if (pc.p1 == 0u) r = a + b;
    else if (pc.p1 == 1u) r = a - b;
    else if (pc.p1 == 2u) r = cmul(a, b);
    else r = cdiv(a, b);
    store_c64(i, r);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_transpose_nd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint ia = c0 * pc.v1.x + c1 * pc.v1.y + c2 * pc.v1.z + c3 * pc.v1.w;
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_slice_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    int ia = (int(pc.p1) + int(c0) * pc.v2.x) * int(pc.v1.x)
           + (int(pc.p2) + int(c1) * pc.v2.y) * int(pc.v1.y)
           + (int(pc.p3) + int(c2) * pc.v2.z) * int(pc.v1.z)
           + (pc.k0 + int(c3) * pc.v2.w) * int(pc.v1.w);
    store_c64(i, load_c64(A, uint(ia)));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_roll_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = (c0 + uint(pc.v2.x)) % pc.v0.x;
    uint s1 = (c1 + uint(pc.v2.y)) % pc.v0.y;
    uint s2 = (c2 + uint(pc.v2.z)) % pc.v0.z;
    uint s3 = (c3 + uint(pc.v2.w)) % pc.v0.w;
    uint ia = s0 * pc.v1.x + s1 * pc.v1.y + s2 * pc.v1.z + s3 * pc.v1.w;
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_concat_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint total = pc.p0 * pc.p1 * pc.p3;
    if (i >= total) return;
    uint inner = pc.p3;
    uint src_axis = pc.p1;
    uint dst_axis = pc.p2;
    uint dst_off = uint(pc.k0);
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint ax_idx = tmp % src_axis;
    uint out_idx = tmp / src_axis;
    uint dst_i = ((out_idx * dst_axis) + (dst_off + ax_idx)) * inner + in_idx;
    store_c64(dst_i, load_c64(A, i));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tri(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint mn = pc.p1 * pc.p2;
    uint rem = i % mn;
    uint r = rem / pc.p2;
    uint c = rem % pc.p2;
    bool keep = (pc.p3 == 0u) ? (int(c) <= int(r) + pc.k0) : (int(c) >= int(r) + pc.k0);
    store_c64(i, keep ? load_c64(A, i) : float2(0.0f, 0.0f));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_tile_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint rem = i;
    uint c3 = rem % pc.v0.w; rem /= pc.v0.w;
    uint c2 = rem % pc.v0.z; rem /= pc.v0.z;
    uint c1 = rem % pc.v0.y; rem /= pc.v0.y;
    uint c0 = rem;
    uint s0 = c0 % pc.v1.x;
    uint s1 = c1 % pc.v1.y;
    uint s2 = c2 % pc.v1.z;
    uint s3 = c3 % pc.v1.w;
    uint ia = s0 * uint(pc.v2.x) + s1 * uint(pc.v2.y) + s2 * uint(pc.v2.z) + s3 * uint(pc.v2.w);
    store_c64(i, load_c64(A, ia));
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_repeat_axis(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    uint src_axis = pc.p1;
    uint reps = pc.p2;
    uint inner = pc.p3;
    uint dst_axis = src_axis * reps;
    uint in_idx = i % inner;
    uint tmp = i / inner;
    uint dst_ax = tmp % dst_axis;
    uint out_idx = tmp / dst_axis;
    uint src_ax = dst_ax / reps;
    store_c64(i, load_c64(A, (out_idx * src_axis + src_ax) * inner + in_idx));
}

static const uint WG = 256u;
groupshared float2 smem_c64[WG];

[shader("compute")] [numthreads(256, 1, 1)]
void c64_reduce_sum(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.p0 * pc.p2;
    if (out_idx >= total_out) return;
    uint o = out_idx / pc.p2;
    uint j = out_idx % pc.p2;
    uint base = o * pc.p1 * pc.p2 + j;

    float2 acc = float2(0.0f, 0.0f);
    for (uint r = lid.x; r < pc.p1; r += WG) {
        acc += load_c64(A, base + r * pc.p2);
    }
    smem_c64[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            smem_c64[lid.x] += smem_c64[lid.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid.x == 0u) {
        float2 tot = smem_c64[0];
        if (pc.p3 != 0u) tot /= float(pc.p1);
        store_c64(out_idx, tot);
    }
}

// array/reduce.slang — Subgroup-accelerated axis/full reductions via Slang Wave intrinsics.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 16-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Y;

struct ReducePC {
    uint outer;
    uint reduce_len;
    uint inner;
    uint divide_by_len;  // 1 for mean, 0 otherwise
};

[[vk::push_constant]]
ConstantBuffer<ReducePC> pc;

interface IReduceOp {
    static float identity();
    static float combine(float a, float b);
    static float wave_reduce(float v);
}

struct ReduceSum : IReduceOp {
    static float identity() { return 0.0f; }
    static float combine(float a, float b) { return a + b; }
    static float wave_reduce(float v) { return WaveActiveSum(v); }
}

struct ReduceMax : IReduceOp {
    static float identity() { return asfloat(0xFF800000u); }
    static float combine(float a, float b) {
        return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : max(a, b);
    }
    static float wave_reduce(float v) {
        return WaveActiveAnyTrue(isnan(v)) ? asfloat(0x7FC00000u) : WaveActiveMax(v);
    }
}

struct ReduceMin : IReduceOp {
    static float identity() { return asfloat(0x7F800000u); }
    static float combine(float a, float b) {
        return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : min(a, b);
    }
    static float wave_reduce(float v) {
        return WaveActiveAnyTrue(isnan(v)) ? asfloat(0x7FC00000u) : WaveActiveMin(v);
    }
}

static const uint WG = 256u;
// Sized for one slot per workgroup thread so any Vulkan subgroup size works,
// including Lavapipe on aarch64 where WaveGetLaneCount() can be 4.
groupshared float smem[WG];
groupshared uint smem_idx[WG];

void run_reduce<Op : IReduceOp>(uint3 gid, uint3 lid) {
    uint out_idx = gid.x;
    uint total_out = pc.outer * pc.inner;
    if (out_idx >= total_out) return;

    uint o = out_idx / pc.inner;
    uint i = out_idx % pc.inner;
    uint base = o * pc.reduce_len * pc.inner + i;

    float acc = Op::identity();
    if (pc.inner == 1u && (base & 3u) == 0u) {
        uint vec_n = pc.reduce_len >> 2u;
        uint base_bytes = base * 4u;
        for (uint v = lid.x; v < vec_n; v += WG) {
            float4 x4 = asfloat(X.Load4(base_bytes + v * 16u));
            float p0 = Op::combine(x4.x, x4.y);
            float p1 = Op::combine(x4.z, x4.w);
            acc = Op::combine(acc, Op::combine(p0, p1));
        }
        uint tail_start = vec_n << 2u;
        for (uint r = tail_start + lid.x; r < pc.reduce_len; r += WG) {
            acc = Op::combine(acc, asfloat(X.Load((base + r) * 4u)));
        }
    } else {
        for (uint r = lid.x; r < pc.reduce_len; r += WG) {
            acc = Op::combine(acc, asfloat(X.Load((base + r * pc.inner) * 4u)));
        }
    }

    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid.x / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;

    float wval = Op::wave_reduce(acc);
    if (lane == 0u) {
        smem[wave_id] = wval;
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave_id == 0u) {
        float v = Op::identity();
        for (uint w = lane; w < num_waves; w += wave_size) {
            v = Op::combine(v, smem[w]);
        }
        float total = Op::wave_reduce(v);
        if (lane == 0u) {
            Y[out_idx] = (pc.divide_by_len != 0u) ? (total / float(pc.reduce_len)) : total;
        }
    }
}

// Neumaier-compensated per-thread summation keeps float32 sum/mean error near NumPy's
// pairwise CPU result even on large inputs; finite-only compensation preserves inf/NaN semantics.
void sum_add(inout float s, inout float c, float x) {
    if (!isfinite(x) || !isfinite(s)) {
        s = s + x;
        c = 0.0f;
        return;
    }
    float t = s + x;
    if (abs(s) >= abs(x)) c += (s - t) + x;
    else c += (x - t) + s;
    s = t;
}

void run_reduce_sum(uint3 gid, uint3 lid) {
    uint out_idx = gid.x;
    uint total_out = pc.outer * pc.inner;
    if (out_idx >= total_out) return;

    uint o = out_idx / pc.inner;
    uint i = out_idx % pc.inner;
    uint base = o * pc.reduce_len * pc.inner + i;

    float s = 0.0f;
    float c = 0.0f;
    if (pc.inner == 1u && (base & 3u) == 0u) {
        uint vec_n = pc.reduce_len >> 2u;
        uint base_bytes = base * 4u;
        for (uint v = lid.x; v < vec_n; v += WG) {
            float4 x4 = asfloat(X.Load4(base_bytes + v * 16u));
            sum_add(s, c, x4.x);
            sum_add(s, c, x4.y);
            sum_add(s, c, x4.z);
            sum_add(s, c, x4.w);
        }
        uint tail_start = vec_n << 2u;
        for (uint r = tail_start + lid.x; r < pc.reduce_len; r += WG) {
            sum_add(s, c, asfloat(X.Load((base + r) * 4u)));
        }
    } else {
        for (uint r = lid.x; r < pc.reduce_len; r += WG) {
            sum_add(s, c, asfloat(X.Load((base + r * pc.inner) * 4u)));
        }
    }

    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid.x / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;

    float wval = WaveActiveSum(s + c);
    if (lane == 0u) smem[wave_id] = wval;
    GroupMemoryBarrierWithGroupSync();

    if (wave_id == 0u) {
        float v = 0.0f;
        for (uint w = lane; w < num_waves; w += wave_size) {
            v += smem[w];
        }
        float total = WaveActiveSum(v);
        if (lane == 0u) {
            Y[out_idx] = (pc.divide_by_len != 0u) ? (total / float(pc.reduce_len)) : total;
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void reduce_sum(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_reduce_sum(gid, lid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void reduce_max(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_reduce<ReduceMax>(gid, lid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void reduce_min(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    run_reduce<ReduceMin>(gid, lid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void reduce_argmax(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.outer * pc.inner;
    if (out_idx >= total_out) return;

    uint o = out_idx / pc.inner;
    uint i = out_idx % pc.inner;
    uint base = o * pc.reduce_len * pc.inner + i;

    float best_v = asfloat(0xFF800000u);
    uint best_i = 0u;
    for (uint r = lid.x; r < pc.reduce_len; r += WG) {
        float v = asfloat(X.Load((base + r * pc.inner) * 4u));
        if (v > best_v) {
            best_v = v;
            best_i = r;
        }
    }

    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid.x / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;

    float wmax = WaveActiveMax(best_v);
    uint cand = (best_v == wmax) ? best_i : 0xFFFFFFFFu;
    uint widx = WaveActiveMin(cand);
    if (lane == 0u) {
        smem[wave_id] = wmax;
        smem_idx[wave_id] = widx;
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave_id == 0u) {
        float v = asfloat(0xFF800000u);
        uint idx = 0xFFFFFFFFu;
        for (uint w = lane; w < num_waves; w += wave_size) {
            float sv = smem[w];
            uint si = smem_idx[w];
            if (sv > v || (sv == v && si < idx)) {
                v = sv;
                idx = si;
            }
        }
        float gmax = WaveActiveMax(v);
        uint gcand = (v == gmax) ? idx : 0xFFFFFFFFu;
        uint gidx = WaveActiveMin(gcand);
        if (lane == 0u) {
            Y[out_idx] = float(gidx);
        }
    }
}

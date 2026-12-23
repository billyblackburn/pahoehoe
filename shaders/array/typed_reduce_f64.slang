// array/typed_reduce_f64.slang — Capability-gated float64 reductions.
// Ops: 0 sum, 1 prod, 2 max, 3 min, 4 all, 5 any, 6 argmax, 7 argmin.
// One full 256-thread workgroup per output element (wave-size portable barrier tree).
// Output is written via byte addresses: float64 for numeric reductions, uint32 for
// bool/arg reductions. Strict ABI: set 0, bindings 0..1 + 32-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> X;
[[vk::binding(1, 0)]] RWByteAddressBuffer Y;

struct ReducePC64 {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op;
    uint divide_by_len;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<ReducePC64> pc;

static const uint WG = 256u;
groupshared double smem_f[WG];
groupshared uint smem_u[WG];
groupshared uint smem_idx[WG];

static double _r64_qnan() {
    return bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
}

static double _r64_inf(uint sign) {
    return bit_cast<double>((uint64_t(sign) << 63u) | uint64_t(0x7FF0000000000000ULL));
}

void store_r64(uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    Y.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}

double reduce_identity(uint op) {
    if (op == 0u) return 0.0lf;
    if (op == 1u) return 1.0lf;
    if (op == 2u) return _r64_inf(1u);
    return _r64_inf(0u);
}

double reduce_combine(double a, double b, uint op) {
    if (op == 0u) return a + b;
    if (op == 1u) return a * b;
    if (op == 2u) return (isnan(a) || isnan(b)) ? _r64_qnan() : max(a, b);
    return (isnan(a) || isnan(b)) ? _r64_qnan() : min(a, b);
}

bool argext_better64(double v, uint idx, double best_v, uint best_idx, bool is_min) {
    if (idx == 0xFFFFFFFFu) return false;
    if (best_idx == 0xFFFFFFFFu) return true;
    bool vn = isnan(v);
    bool bn = isnan(best_v);
    if (vn && bn) return idx < best_idx;
    if (vn) return true;
    if (bn) return false;
    if (v != best_v) return is_min ? (v < best_v) : (v > best_v);
    return idx < best_idx;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_reduce_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.outer * pc.inner;
    if (out_idx >= total_out) return;

    uint o = out_idx / pc.inner;
    uint j = out_idx % pc.inner;
    uint base = o * pc.reduce_len * pc.inner + j;
    uint l = lid.x;

    if (pc.op == 4u || pc.op == 5u) {
        uint truth = (pc.op == 4u) ? 1u : 0u;
        for (uint r = l; r < pc.reduce_len; r += WG) {
            bool b = (X[base + r * pc.inner] != 0.0lf);
            uint t = b ? 1u : 0u;
            if (pc.op == 4u) truth = truth & t;
            else truth = truth | t;
        }
        smem_u[l] = truth;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                if (pc.op == 4u) smem_u[l] = smem_u[l] & smem_u[l + stride];
                else smem_u[l] = smem_u[l] | smem_u[l + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            uint val = (smem_u[0] != 0u) ? 1u : 0u;
            Y.Store(out_idx * 4u, val);
        }
        return;
    }

    if (pc.op == 6u || pc.op == 7u) {
        bool is_min = (pc.op == 7u);
        double best_v = 0.0lf;
        uint best_idx = 0xFFFFFFFFu;
        for (uint r = l; r < pc.reduce_len; r += WG) {
            double v = X[base + r * pc.inner];
            if (argext_better64(v, r, best_v, best_idx, is_min)) {
                best_v = v;
                best_idx = r;
            }
        }
        smem_f[l] = best_v;
        smem_idx[l] = best_idx;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                if (argext_better64(smem_f[l + stride], smem_idx[l + stride], smem_f[l], smem_idx[l], is_min)) {
                    smem_f[l] = smem_f[l + stride];
                    smem_idx[l] = smem_idx[l + stride];
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            Y.Store(out_idx * 4u, smem_idx[0]);
        }
        return;
    }

    double acc = reduce_identity(pc.op);
    for (uint r = l; r < pc.reduce_len; r += WG) {
        acc = reduce_combine(acc, X[base + r * pc.inner], pc.op);
    }
    smem_f[l] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
        if (l < stride) {
            smem_f[l] = reduce_combine(smem_f[l], smem_f[l + stride], pc.op);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (l == 0u) {
        double total = smem_f[0];
        if (pc.divide_by_len != 0u) total = total / double(pc.reduce_len);
        store_r64(out_idx, total);
    }
}

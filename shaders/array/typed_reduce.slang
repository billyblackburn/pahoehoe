// array/typed_reduce.slang — Typed reductions over raw 32-bit slots (float32/int32/bool).
// Ops: 0 sum, 1 prod, 2 max, 3 min, 4 all, 5 any, 6 argmax, 7 argmin.
// DType codes: 0 = float32, 1 = int32, 2 = bool (stored as 0/1 in a 32-bit slot).
// One full 256-thread workgroup per output element (barrier tree is wave-size portable).

[[vk::binding(0, 0)]] StructuredBuffer<uint> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Y;

struct ReducePC {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op;
    uint in_dt;
    uint out_dt;
    uint divide_by_len;
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<ReducePC> pc;

static const uint WG = 256u;
groupshared float smem_f[WG];
groupshared int smem_i[WG];
groupshared uint smem_bits[WG];
groupshared uint smem_idx[WG];

float f_identity(uint op) {
    if (op == 0u) return 0.0f;
    if (op == 1u) return 1.0f;
    if (op == 2u) return asfloat(0xFF800000u);
    return asfloat(0x7F800000u);
}

float f_combine(float a, float b, uint op) {
    if (op == 0u) return a + b;
    if (op == 1u) return a * b;
    if (op == 2u) return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : max(a, b);
    return (isnan(a) || isnan(b)) ? asfloat(0x7FC00000u) : min(a, b);
}

int i_identity(uint op) {
    if (op == 0u) return 0;
    if (op == 1u) return 1;
    if (op == 2u) return -2147483647 - 1;
    return 2147483647;
}

int i_combine(int a, int b, uint op) {
    if (op == 0u) return a + b;
    if (op == 1u) return a * b;
    if (op == 2u) return max(a, b);
    return min(a, b);
}

uint f_bits(float v, uint dt) {
    if (dt == 0u) return asuint(v);
    return asuint(int(v));
}

uint i_bits(int v, uint dt) {
    if (dt == 0u) return asuint(float(v));
    if (dt == 1u) return asuint(v);
    return (v != 0) ? 1u : 0u;
}

uint bool_bits(bool b) {
    return b ? 1u : 0u;
}

bool argext_better(uint vb, uint ib, uint vb2, uint ib2, uint dt, bool is_min) {
    if (ib == 0xFFFFFFFFu) return false;
    if (ib2 == 0xFFFFFFFFu) return true;
    if (dt == 0u) {
        float a = asfloat(vb);
        float b = asfloat(vb2);
        bool na = isnan(a);
        bool nb = isnan(b);
        if (na && nb) return ib < ib2;
        if (na) return true;
        if (nb) return false;
        if (a != b) return is_min ? (a < b) : (a > b);
        return ib < ib2;
    }
    int a = asint(vb);
    int b = asint(vb2);
    if (a != b) return is_min ? (a < b) : (a > b);
    return ib < ib2;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void typed_reduce(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint out_idx = gid.x;
    uint total_out = pc.outer * pc.inner;
    if (out_idx >= total_out) return;

    uint o = out_idx / pc.inner;
    uint i = out_idx % pc.inner;
    uint base = o * pc.reduce_len * pc.inner + i;
    uint l = lid.x;

    if (pc.op == 4u || pc.op == 5u) {
        int truth = (pc.op == 4u) ? 1 : 0;
        for (uint r = l; r < pc.reduce_len; r += WG) {
            uint u = X[base + r * pc.inner];
            bool b = (pc.in_dt == 0u) ? ((u & 0x7FFFFFFFu) != 0u) : (asint(u) != 0);
            int t = b ? 1 : 0;
            if (pc.op == 4u) truth = truth & t;
            else truth = truth | t;
        }
        smem_i[l] = truth;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                if (pc.op == 4u) smem_i[l] = smem_i[l] & smem_i[l + stride];
                else smem_i[l] = smem_i[l] | smem_i[l + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            Y[out_idx] = bool_bits(smem_i[0] != 0);
        }
        return;
    }

    if (pc.op == 6u || pc.op == 7u) {
        bool is_min = (pc.op == 7u);
        uint best_bits = 0u;
        uint best_idx = 0xFFFFFFFFu;
        for (uint r = l; r < pc.reduce_len; r += WG) {
            uint u = X[base + r * pc.inner];
            if (argext_better(u, r, best_bits, best_idx, pc.in_dt, is_min)) {
                best_bits = u;
                best_idx = r;
            }
        }
        smem_bits[l] = best_bits;
        smem_idx[l] = best_idx;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                if (argext_better(smem_bits[l + stride], smem_idx[l + stride], smem_bits[l], smem_idx[l], pc.in_dt, is_min)) {
                    smem_bits[l] = smem_bits[l + stride];
                    smem_idx[l] = smem_idx[l + stride];
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            Y[out_idx] = smem_idx[0];
        }
        return;
    }

    if (pc.in_dt == 0u) {
        float acc = f_identity(pc.op);
        for (uint r = l; r < pc.reduce_len; r += WG) {
            float v = asfloat(X[base + r * pc.inner]);
            acc = f_combine(acc, v, pc.op);
        }
        smem_f[l] = acc;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                smem_f[l] = f_combine(smem_f[l], smem_f[l + stride], pc.op);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            float total = smem_f[0];
            if (pc.divide_by_len != 0u) {
                total = total / float(pc.reduce_len);
            }
            Y[out_idx] = f_bits(total, pc.out_dt);
        }
    } else {
        int acc = i_identity(pc.op);
        for (uint r = l; r < pc.reduce_len; r += WG) {
            uint u = X[base + r * pc.inner];
            int v = asint(u);
            acc = i_combine(acc, v, pc.op);
        }
        smem_i[l] = acc;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = WG / 2u; stride > 0u; stride >>= 1u) {
            if (l < stride) {
                smem_i[l] = i_combine(smem_i[l], smem_i[l + stride], pc.op);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (l == 0u) {
            int total = smem_i[0];
            if (pc.divide_by_len != 0u) {
                Y[out_idx] = f_bits(float(total) / float(pc.reduce_len), pc.out_dt);
            } else {
                Y[out_idx] = i_bits(total, pc.out_dt);
            }
        }
    }
}

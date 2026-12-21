// array/ml.slang — Subgroup-accelerated Softmax, RMSNorm, LayerNorm, and Tiled Online-Softmax Fused Attention.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + push constants.
// Portable across wave32 (NVIDIA Blackwell/Ampere, AMD RDNA2/3 wave32), wave64 (AMD
// RDNA2/CDNA), and small subgroups (Lavapipe wave8 on x86_64 / wave4 on aarch64).
// Shared reduction slots are sized per workgroup thread so any subgroup size works.

[[vk::binding(0, 0)]] StructuredBuffer<float> In0;  // X (or Q)
[[vk::binding(1, 0)]] StructuredBuffer<float> In1;  // Weight (or K)
[[vk::binding(2, 0)]] StructuredBuffer<float> In2;  // Bias (or V)
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Out;

struct MlPC {
    uint rows;      // softmax/norm: rows | attn: BH
    uint cols;      // softmax/norm: D    | attn: N (query len)
    uint aux0;      // softmax: log_mode  | attn: M (key/val len)
    uint aux1;      // attn: D (head dim, <= 128)
    float f0;       // norm: eps          | attn: scale (1/sqrt(D))
    uint aux2;      // attn: causal (0/1)
};

[[vk::push_constant]]
ConstantBuffer<MlPC> pc;

static const uint WG = 256u;
static const float LOG2E = 1.4426950408889634f;
groupshared float smem[WG];
groupshared float smem2[WG];
groupshared float smem_out;
groupshared float smem_out2;

void wg_reduce_sum2(float val0, float val1, uint lid, out float out0, out float out1) {
    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;
    float w0 = WaveActiveSum(val0);
    float w1 = WaveActiveSum(val1);
    if (lane == 0u) {
        smem[wave_id] = w0;
        smem2[wave_id] = w1;
    }
    GroupMemoryBarrierWithGroupSync();
    if (wave_id == 0u) {
        float v0 = 0.0f;
        float v1 = 0.0f;
        for (uint k = lane; k < num_waves; k += wave_size) {
            v0 += smem[k];
            v1 += smem2[k];
        }
        float tot0 = WaveActiveSum(v0);
        float tot1 = WaveActiveSum(v1);
        if (lane == 0u) {
            smem_out = tot0;
            smem_out2 = tot1;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    out0 = smem_out;
    out1 = smem_out2;
}

float wg_reduce_sum(float val, uint lid) {
    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;
    float w = WaveActiveSum(val);
    if (lane == 0u) smem[wave_id] = w;
    GroupMemoryBarrierWithGroupSync();
    if (wave_id == 0u) {
        float v = 0.0f;
        for (uint k = lane; k < num_waves; k += wave_size) {
            v += smem[k];
        }
        float tot = WaveActiveSum(v);
        if (lane == 0u) smem_out = tot;
    }
    GroupMemoryBarrierWithGroupSync();
    return smem_out;
}

float wg_reduce_max(float val, uint lid) {
    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid / wave_size;
    uint num_waves = (WG + wave_size - 1u) / wave_size;
    float w = WaveActiveMax(val);
    if (lane == 0u) smem[wave_id] = w;
    GroupMemoryBarrierWithGroupSync();
    if (wave_id == 0u) {
        float v = -3.402823466e+38f;
        for (uint k = lane; k < num_waves; k += wave_size) {
            v = max(v, smem[k]);
        }
        float tot = WaveActiveMax(v);
        if (lane == 0u) smem_out = tot;
    }
    GroupMemoryBarrierWithGroupSync();
    return smem_out;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_last(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    // Fast path for D <= 1024: cache row elements in registers (1 VRAM read, 1 exp per element)
    if (D <= 1024u) {
        float vals[4];
        float local_max = -3.402823466e+38f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * WG;
            if (j < D) {
                float v = In0[base + j];
                vals[k] = v;
                local_max = max(local_max, v);
            }
        }
        float row_max = wg_reduce_max(local_max, lid.x);
        float row_max_l2 = row_max * LOG2E;

        float local_sum = 0.0f;
        if (pc.aux0 != 0u) {
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * WG;
                if (j < D) {
                    float d = vals[k] - row_max;
                    vals[k] = d;
                    local_sum += exp2(d * LOG2E);
                }
            }
            float log_sum = log(wg_reduce_sum(local_sum, lid.x));
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * WG;
                if (j < D) Out[base + j] = vals[k] - log_sum;
            }
        } else {
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * WG;
                if (j < D) {
                    float e = exp2(fma(vals[k], LOG2E, -row_max_l2));
                    vals[k] = e;
                    local_sum += e;
                }
            }
            float inv_sum = 1.0f / wg_reduce_sum(local_sum, lid.x);
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * WG;
                if (j < D) Out[base + j] = vals[k] * inv_sum;
            }
        }
        return;
    }

    float local_max = -3.402823466e+38f;
    for (uint j = lid.x; j < D; j += WG) {
        local_max = max(local_max, In0[base + j]);
    }
    float row_max = wg_reduce_max(local_max, lid.x);
    float row_max_l2 = row_max * LOG2E;

    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        local_sum += exp2(fma(In0[base + j], LOG2E, -row_max_l2));
    }
    float row_sum = wg_reduce_sum(local_sum, lid.x);

    if (pc.aux0 != 0u) {
        float log_sum = log(row_sum);
        for (uint j = lid.x; j < D; j += WG) {
            Out[base + j] = (In0[base + j] - row_max) - log_sum;
        }
    } else {
        float inv_sum = 1.0f / row_sum;
        for (uint j = lid.x; j < D; j += WG) {
            Out[base + j] = exp2(fma(In0[base + j], LOG2E, -row_max_l2)) * inv_sum;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_last(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    if (D <= 1024u) {
        float vals[4];
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * WG;
            if (j < D) {
                float v = In0[base + j];
                vals[k] = v;
                local_sq += v * v;
            }
        }
        float inv_rms = rsqrt(wg_reduce_sum(local_sq, lid.x) / float(D) + pc.f0);
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * WG;
            if (j < D) Out[base + j] = vals[k] * inv_rms * In1[j];
        }
        return;
    }

    float local_sq = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        float v = In0[base + j];
        local_sq += v * v;
    }
    float mean_sq = wg_reduce_sum(local_sq, lid.x) / float(D);
    float inv_rms = rsqrt(mean_sq + pc.f0);

    for (uint j = lid.x; j < D; j += WG) {
        Out[base + j] = In0[base + j] * inv_rms * In1[j];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void layernorm_last(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    if (D <= 1024u) {
        float vals[4];
        float local_sum = 0.0f;
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * WG;
            if (j < D) {
                float v = In0[base + j];
                vals[k] = v;
                local_sum += v;
                local_sq += v * v;
            }
        }
        float tot_sum, tot_sq;
        wg_reduce_sum2(local_sum, local_sq, lid.x, tot_sum, tot_sq);
        float mean = tot_sum / float(D);
        float var = max(tot_sq / float(D) - mean * mean, 0.0f);
        float inv_std = rsqrt(var + pc.f0);
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * WG;
            if (j < D) Out[base + j] = (vals[k] - mean) * inv_std * In1[j] + In2[j];
        }
        return;
    }

    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        local_sum += In0[base + j];
    }
    float mean = wg_reduce_sum(local_sum, lid.x) / float(D);
    GroupMemoryBarrierWithGroupSync();

    float local_var = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        float d = In0[base + j] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrt(wg_reduce_sum(local_var, lid.x) / float(D) + pc.f0);

    for (uint j = lid.x; j < D; j += WG) {
        Out[base + j] = (In0[base + j] - mean) * inv_std * In1[j] + In2[j];
    }
}

// FlashAttention-style tiled online-softmax scaled dot-product attention.
// Zero N x M attention matrix materialized in VRAM. Supports head_dim D <= 128.
//
// Each workgroup processes BQ=4 queries cooperatively over BK=16 K/V tiles in groupshared memory:
// - 4 sub-rows of 32 threads (1 warp on NVIDIA Blackwell/Ampere & AMD wave32; 2 sub-rows per wave64)
// - Each thread holds up to 4 head-dim elements (128 / 32 = 4) in registers
// - Cooperative K/V tile load -> 4x less VRAM traffic for K & V
// - Zero workgroup barriers inside the inner K/V loop when wave_size >= 32!
// Dispatch grid: ((N + 3) / 4, BH, 1) with [numthreads(128, 1, 1)].
static const uint ATTN_BQ = 4u;
static const uint ATTN_BK = 16u;
static const uint ATTN_SUB = 32u;   // 32 lanes per query
static const uint ATTN_STRIDE = 128u;
groupshared float tileK[ATTN_BK * ATTN_STRIDE];
groupshared float tileV[ATTN_BK * ATTN_STRIDE];
// Fallback scratch only used if a device has wave_size < 32 (e.g. Lavapipe or Intel SIMD8/16)
groupshared float dot_scratch[128];

float sub32_reduce_sum(float val, uint sub_id, uint sub_lane, uint tid_lin) {
    uint ws = WaveGetLaneCount();
    if (ws == 32u) {
        return WaveActiveSum(val);
    }
    if (ws == 64u) {
        // Zero-barrier 32-lane butterfly shuffle within each half of a wave64 (AMD RDNA2/CDNA).
        uint lane = WaveGetLaneIndex();
        val += WaveReadLaneAt(val, lane ^ 16u);
        val += WaveReadLaneAt(val, lane ^ 8u);
        val += WaveReadLaneAt(val, lane ^ 4u);
        val += WaveReadLaneAt(val, lane ^ 2u);
        val += WaveReadLaneAt(val, lane ^ 1u);
        return val;
    }
    // Portable fallback for wave8/16 (Lavapipe / Intel SIMD8/16):
    dot_scratch[tid_lin] = val;
    GroupMemoryBarrierWithGroupSync();
    uint base = sub_id * ATTN_SUB;
    if (sub_lane < 16u) dot_scratch[base + sub_lane] += dot_scratch[base + sub_lane + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (sub_lane < 8u) dot_scratch[base + sub_lane] += dot_scratch[base + sub_lane + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (sub_lane < 4u) dot_scratch[base + sub_lane] += dot_scratch[base + sub_lane + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (sub_lane < 2u) dot_scratch[base + sub_lane] += dot_scratch[base + sub_lane + 2u];
    GroupMemoryBarrierWithGroupSync();
    float res = dot_scratch[base] + dot_scratch[base + 1u];
    GroupMemoryBarrierWithGroupSync();
    return res;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fused_attention(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint sub_id = tid / ATTN_SUB;       // 0..3 (which query in this workgroup)
    uint sub_lane = tid % ATTN_SUB;     // 0..31 (which head-dim lane)
    uint q_idx = gid.x * ATTN_BQ + sub_id;
    uint bh = gid.y;
    uint N = pc.cols;
    uint M = pc.aux0;
    uint D = pc.aux1;
    if (bh >= pc.rows) return;

    bool active_q = (q_idx < N);
    uint q_base = (bh * N + min(q_idx, N - 1u)) * D;
    uint kv_bh_base = bh * M * D;

    // Load up to 4 query elements per lane into registers (covers D <= 128)
    float q0 = (active_q && (sub_lane + 0u  < D)) ? In0[q_base + sub_lane + 0u]  : 0.0f;
    float q1 = (active_q && (sub_lane + 32u < D)) ? In0[q_base + sub_lane + 32u] : 0.0f;
    float q2 = (active_q && (sub_lane + 64u < D)) ? In0[q_base + sub_lane + 64u] : 0.0f;
    float q3 = (active_q && (sub_lane + 96u < D)) ? In0[q_base + sub_lane + 96u] : 0.0f;

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // Max key needed by ANY query in this workgroup
    uint q_group_max = min(N - 1u, gid.x * ATTN_BQ + ATTN_BQ - 1u);
    uint wg_k_limit = (pc.aux2 != 0u) ? min(M, q_group_max + 1u) : M;
    uint my_k_limit = (pc.aux2 != 0u) ? min(M, q_idx + 1u) : M;
    static const float LOG2E = 1.4426950408889634f;
    float scale_log2 = pc.f0 * LOG2E;

    if (D <= 64u) {
        // Fast path for head_dim D <= 64: half the inner-loop ALU, hardware exp2
        for (uint k_start = 0u; k_start < wg_k_limit; k_start += ATTN_BK) {
            uint tile_len = min(ATTN_BK, wg_k_limit - k_start);

            for (uint idx = tid; idx < tile_len * D; idx += 128u) {
                uint row = idx / D;
                uint col = idx - row * D;
                uint g_off = kv_bh_base + (k_start + row) * D + col;
                tileK[row * 64u + col] = In1[g_off];
                tileV[row * 64u + col] = In2[g_off];
            }
            GroupMemoryBarrierWithGroupSync();

            for (uint t = 0u; t < tile_len; ++t) {
                uint j = k_start + t;
                uint row_off = t * 64u;
                float prod = 0.0f;
                if (sub_lane < D) prod = q0 * tileK[row_off + sub_lane];
                if (sub_lane + 32u < D) prod = fma(q1, tileK[row_off + sub_lane + 32u], prod);

                float dot_qk = sub32_reduce_sum(prod, sub_id, sub_lane, tid);

                if (active_q && j < my_k_limit) {
                    float score2 = dot_qk * scale_log2;
                    float m_new = max(m_i, score2);
                    float alpha = exp2(m_i - m_new);
                    float p = exp2(score2 - m_new);
                    l_i = fma(l_i, alpha, p);

                    if (sub_lane < D) a0 = fma(p, tileV[row_off + sub_lane], a0 * alpha);
                    if (sub_lane + 32u < D) a1 = fma(p, tileV[row_off + sub_lane + 32u], a1 * alpha);
                    m_i = m_new;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            if (sub_lane < D) Out[q_base + sub_lane] = a0 * inv_l;
            if (sub_lane + 32u < D) Out[q_base + sub_lane + 32u] = a1 * inv_l;
        }
        return;
    }

    for (uint k_start = 0u; k_start < wg_k_limit; k_start += ATTN_BK) {
        uint tile_len = min(ATTN_BK, wg_k_limit - k_start);

        // Cooperatively load BK x D tile of K and V into groupshared memory (coalesced!)
        for (uint idx = tid; idx < tile_len * D; idx += 128u) {
            uint row = idx / D;
            uint col = idx - row * D;
            uint g_off = kv_bh_base + (k_start + row) * D + col;
            tileK[row * ATTN_STRIDE + col] = In1[g_off];
            tileV[row * ATTN_STRIDE + col] = In2[g_off];
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint t = 0u; t < tile_len; ++t) {
            uint j = k_start + t;
            uint row_off = t * ATTN_STRIDE;

            float prod = 0.0f;
            if (sub_lane + 0u  < D) prod = fma(q0, tileK[row_off + sub_lane + 0u],  prod);
            if (sub_lane + 32u < D) prod = fma(q1, tileK[row_off + sub_lane + 32u], prod);
            if (sub_lane + 64u < D) prod = fma(q2, tileK[row_off + sub_lane + 64u], prod);
            if (sub_lane + 96u < D) prod = fma(q3, tileK[row_off + sub_lane + 96u], prod);

            float dot_qk = sub32_reduce_sum(prod, sub_id, sub_lane, tid);

            if (active_q && j < my_k_limit) {
                float score2 = dot_qk * scale_log2;
                float m_new = max(m_i, score2);
                float alpha = exp2(m_i - m_new);
                float p = exp2(score2 - m_new);
                l_i = fma(l_i, alpha, p);

                if (sub_lane + 0u  < D) a0 = fma(p, tileV[row_off + sub_lane + 0u],  a0 * alpha);
                if (sub_lane + 32u < D) a1 = fma(p, tileV[row_off + sub_lane + 32u], a1 * alpha);
                if (sub_lane + 64u < D) a2 = fma(p, tileV[row_off + sub_lane + 64u], a2 * alpha);
                if (sub_lane + 96u < D) a3 = fma(p, tileV[row_off + sub_lane + 96u], a3 * alpha);
                m_i = m_new;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        if (sub_lane + 0u  < D) Out[q_base + sub_lane + 0u]  = a0 * inv_l;
        if (sub_lane + 32u < D) Out[q_base + sub_lane + 32u] = a1 * inv_l;
        if (sub_lane + 64u < D) Out[q_base + sub_lane + 64u] = a2 * inv_l;
        if (sub_lane + 96u < D) Out[q_base + sub_lane + 96u] = a3 * inv_l;
    }
}

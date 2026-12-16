// array/ml.slang — Subgroup-accelerated Softmax, RMSNorm, LayerNorm, and Online-Softmax Fused Attention.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + push constants.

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
groupshared float smem[32];
groupshared float smem_out;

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
    float res = smem_out;
    GroupMemoryBarrierWithGroupSync();
    return res;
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
    float res = smem_out;
    GroupMemoryBarrierWithGroupSync();
    return res;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_last(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    float local_max = -3.402823466e+38f;
    for (uint j = lid.x; j < D; j += WG) {
        local_max = max(local_max, In0[base + j]);
    }
    float row_max = wg_reduce_max(local_max, lid.x);

    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        local_sum += exp(In0[base + j] - row_max);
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
            Out[base + j] = exp(In0[base + j] - row_max) * inv_sum;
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

    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        local_sum += In0[base + j];
    }
    float mean = wg_reduce_sum(local_sum, lid.x) / float(D);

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

// FlashAttention-style single-pass online-softmax scaled dot-product attention.
// Zero N x M attention matrix materialized in VRAM. Supports head_dim D <= 128.
// Dispatch grid: (N, BH, 1) with [numthreads(128, 1, 1)].
static const uint ATTN_WG = 128u;
groupshared float attn_smem[16];
groupshared float attn_smem_out;

float attn_wg_sum(float val, uint lid) {
    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid / wave_size;
    uint num_waves = (ATTN_WG + wave_size - 1u) / wave_size;
    float w = WaveActiveSum(val);
    if (lane == 0u) attn_smem[wave_id] = w;
    GroupMemoryBarrierWithGroupSync();
    if (wave_id == 0u) {
        float v = 0.0f;
        for (uint k = lane; k < num_waves; k += wave_size) {
            v += attn_smem[k];
        }
        float tot = WaveActiveSum(v);
        if (lane == 0u) attn_smem_out = tot;
    }
    GroupMemoryBarrierWithGroupSync();
    float res = attn_smem_out;
    GroupMemoryBarrierWithGroupSync();
    return res;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fused_attention(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint q_idx = gid.x;
    uint bh = gid.y;
    uint N = pc.cols;
    uint M = pc.aux0;
    uint D = pc.aux1;
    if (q_idx >= N || bh >= pc.rows) return;

    uint d = lid.x;
    uint q_base = (bh * N + q_idx) * D;
    uint kv_bh_base = bh * M * D;

    float q_val = (d < D) ? In0[q_base + d] : 0.0f;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    float acc = 0.0f;

    uint k_limit = (pc.aux2 != 0u) ? min(M, q_idx + 1u) : M;

    for (uint j = 0u; j < k_limit; ++j) {
        uint kv_off = kv_bh_base + j * D;
        float k_val = (d < D) ? In1[kv_off + d] : 0.0f;
        float dot_qk = attn_wg_sum(q_val * k_val, d);
        float score = dot_qk * pc.f0;

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;

        float v_val = (d < D) ? In2[kv_off + d] : 0.0f;
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }

    if (d < D) {
        Out[q_base + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    }
}

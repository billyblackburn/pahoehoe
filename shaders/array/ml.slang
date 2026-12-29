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

void wg_reduce_sum2(float val0, float val1, uint lid, uint wg_size, out float out0, out float out1) {
    uint wave_size = WaveGetLaneCount();
    if (wave_size >= wg_size) {
        out0 = WaveActiveSum(val0);
        out1 = WaveActiveSum(val1);
        return;
    }
    uint lane = WaveGetLaneIndex();
    uint wave_id = lid / wave_size;
    uint num_waves = (wg_size + wave_size - 1u) / wave_size;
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

float wg_reduce_sum(float val, uint lid, uint wg_size = WG) {
    uint wave_size = WaveGetLaneCount();
    if (wave_size >= wg_size) return WaveActiveSum(val);
    uint lane = WaveGetLaneIndex();
    uint wave_id = lid / wave_size;
    uint num_waves = (wg_size + wave_size - 1u) / wave_size;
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

float wg_reduce_max(float val, uint lid, uint wg_size = WG) {
    uint wave_size = WaveGetLaneCount();
    if (wave_size >= wg_size) return WaveActiveMax(val);
    uint lane = WaveGetLaneIndex();
    uint wave_id = lid / wave_size;
    uint num_waves = (wg_size + wave_size - 1u) / wave_size;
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

float4 load_f4_in0(uint idx) {
    return float4(In0[idx + 0u], In0[idx + 1u], In0[idx + 2u], In0[idx + 3u]);
}

float4 load_f4_in1(uint idx) {
    return float4(In1[idx + 0u], In1[idx + 1u], In1[idx + 2u], In1[idx + 3u]);
}

float4 load_f4_in2(uint idx) {
    return float4(In2[idx + 0u], In2[idx + 1u], In2[idx + 2u], In2[idx + 3u]);
}

void store_f4_out(uint idx, float4 v) {
    Out[idx + 0u] = v.x;
    Out[idx + 1u] = v.y;
    Out[idx + 2u] = v.z;
    Out[idx + 3u] = v.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void softmax_last_w64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    if ((D & 3u) == 0u && D <= 1024u) {
        uint vlen = D >> 2u;
        float4 vals[4];
        float local_max = -3.402823466e+38f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * 64u;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
            }
        }
        float row_max = wg_reduce_max(local_max, lid.x, 64u);
        float row_max_l2 = row_max * LOG2E;
        float local_sum = 0.0f;
        if (pc.aux0 != 0u) {
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * 64u;
                if (j < vlen) {
                    float4 d = vals[k] - row_max;
                    vals[k] = d;
                    float4 e = exp2(d * LOG2E);
                    local_sum += (e.x + e.y) + (e.z + e.w);
                }
            }
            float log_sum = log(wg_reduce_sum(local_sum, lid.x, 64u));
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * 64u;
                if (j < vlen) store_f4_out(base + j * 4u, vals[k] - log_sum);
            }
        } else {
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * 64u;
                if (j < vlen) {
                    float4 e = exp2(fma(vals[k], float4(LOG2E), float4(-row_max_l2)));
                    vals[k] = e;
                    local_sum += (e.x + e.y) + (e.z + e.w);
                }
            }
            float inv_sum = 1.0f / wg_reduce_sum(local_sum, lid.x, 64u);
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint j = lid.x + k * 64u;
                if (j < vlen) store_f4_out(base + j * 4u, vals[k] * inv_sum);
            }
        }
        return;
    }

    float local_max = -3.402823466e+38f;
    for (uint j = lid.x; j < D; j += 64u) {
        local_max = max(local_max, In0[base + j]);
    }
    float row_max = wg_reduce_max(local_max, lid.x, 64u);
    float row_max_l2 = row_max * LOG2E;
    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += 64u) {
        local_sum += exp2(fma(In0[base + j], LOG2E, -row_max_l2));
    }
    float row_sum = wg_reduce_sum(local_sum, lid.x, 64u);
    if (pc.aux0 != 0u) {
        float log_sum = log(row_sum);
        for (uint j = lid.x; j < D; j += 64u) {
            Out[base + j] = (In0[base + j] - row_max) - log_sum;
        }
    } else {
        float inv_sum = 1.0f / row_sum;
        for (uint j = lid.x; j < D; j += 64u) {
            Out[base + j] = exp2(fma(In0[base + j], LOG2E, -row_max_l2)) * inv_sum;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rmsnorm_last_w64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    if ((D & 3u) == 0u && D <= 1024u) {
        uint vlen = D >> 2u;
        float4 vals[4];
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * 64u;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_sq += dot(v, v);
            }
        }
        float inv_rms = rsqrt(wg_reduce_sum(local_sq, lid.x, 64u) / float(D) + pc.f0);
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * 64u;
            if (j < vlen) {
                uint idx = j * 4u;
                store_f4_out(base + idx, vals[k] * inv_rms * load_f4_in1(idx));
            }
        }
        return;
    }

    float local_sq = 0.0f;
    for (uint j = lid.x; j < D; j += 64u) {
        float v = In0[base + j];
        local_sq += v * v;
    }
    float inv_rms = rsqrt(wg_reduce_sum(local_sq, lid.x, 64u) / float(D) + pc.f0);
    for (uint j = lid.x; j < D; j += 64u) {
        Out[base + j] = In0[base + j] * inv_rms * In1[j];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void layernorm_last_w64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    if ((D & 3u) == 0u && D <= 1024u) {
        uint vlen = D >> 2u;
        float4 vals[4];
        float local_sum = 0.0f;
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * 64u;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_sum += (v.x + v.y) + (v.z + v.w);
                local_sq += dot(v, v);
            }
        }
        float tot_sum, tot_sq;
        wg_reduce_sum2(local_sum, local_sq, lid.x, 64u, tot_sum, tot_sq);
        float mean = tot_sum / float(D);
        float var = max(tot_sq / float(D) - mean * mean, 0.0f);
        float inv_std = rsqrt(var + pc.f0);
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint j = lid.x + k * 64u;
            if (j < vlen) {
                uint idx = j * 4u;
                store_f4_out(base + idx, (vals[k] - mean) * inv_std * load_f4_in1(idx) + load_f4_in2(idx));
            }
        }
        return;
    }

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint j = lid.x; j < D; j += 64u) {
        float v = In0[base + j];
        local_sum += v;
        local_sq += v * v;
    }
    float tot_sum, tot_sq;
    wg_reduce_sum2(local_sum, local_sq, lid.x, 64u, tot_sum, tot_sq);
    float mean = tot_sum / float(D);
    float var = max(tot_sq / float(D) - mean * mean, 0.0f);
    float inv_std = rsqrt(var + pc.f0);
    for (uint j = lid.x; j < D; j += 64u) {
        Out[base + j] = (In0[base + j] - mean) * inv_std * In1[j] + In2[j];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_last(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint r = gid.x;
    if (r >= pc.rows) return;
    uint D = pc.cols;
    uint base = r * D;

    // Fast path for D <= 2048 (multiple of 4): 1 VRAM read, 1 exp per element via float4
    if ((D & 3u) == 0u && D <= 2048u) {
        uint vlen = D >> 2u;
        float4 vals[2];
        float local_max = -3.402823466e+38f;
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint j = lid.x + k * WG;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
            }
        }
        float row_max = wg_reduce_max(local_max, lid.x, WG);
        float row_max_l2 = row_max * LOG2E;
        float local_sum = 0.0f;
        if (pc.aux0 != 0u) {
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint j = lid.x + k * WG;
                if (j < vlen) {
                    float4 d = vals[k] - row_max;
                    vals[k] = d;
                    float4 e = exp2(d * LOG2E);
                    local_sum += (e.x + e.y) + (e.z + e.w);
                }
            }
            float log_sum = log(wg_reduce_sum(local_sum, lid.x, WG));
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint j = lid.x + k * WG;
                if (j < vlen) store_f4_out(base + j * 4u, vals[k] - log_sum);
            }
        } else {
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint j = lid.x + k * WG;
                if (j < vlen) {
                    float4 e = exp2(fma(vals[k], float4(LOG2E), float4(-row_max_l2)));
                    vals[k] = e;
                    local_sum += (e.x + e.y) + (e.z + e.w);
                }
            }
            float inv_sum = 1.0f / wg_reduce_sum(local_sum, lid.x, WG);
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint j = lid.x + k * WG;
                if (j < vlen) store_f4_out(base + j * 4u, vals[k] * inv_sum);
            }
        }
        return;
    }

    // Fast path for odd D <= 1024: cache row elements in registers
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
        float row_max = wg_reduce_max(local_max, lid.x, WG);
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
            float log_sum = log(wg_reduce_sum(local_sum, lid.x, WG));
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
            float inv_sum = 1.0f / wg_reduce_sum(local_sum, lid.x, WG);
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
    float row_max = wg_reduce_max(local_max, lid.x, WG);
    float row_max_l2 = row_max * LOG2E;

    float local_sum = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        local_sum += exp2(fma(In0[base + j], LOG2E, -row_max_l2));
    }
    float row_sum = wg_reduce_sum(local_sum, lid.x, WG);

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

    if ((D & 3u) == 0u && D <= 2048u) {
        uint vlen = D >> 2u;
        float4 vals[2];
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint j = lid.x + k * WG;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_sq += dot(v, v);
            }
        }
        float inv_rms = rsqrt(wg_reduce_sum(local_sq, lid.x, WG) / float(D) + pc.f0);
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint j = lid.x + k * WG;
            if (j < vlen) {
                uint idx = j * 4u;
                store_f4_out(base + idx, vals[k] * inv_rms * load_f4_in1(idx));
            }
        }
        return;
    }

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
        float inv_rms = rsqrt(wg_reduce_sum(local_sq, lid.x, WG) / float(D) + pc.f0);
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
    float mean_sq = wg_reduce_sum(local_sq, lid.x, WG) / float(D);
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

    if ((D & 3u) == 0u && D <= 2048u) {
        uint vlen = D >> 2u;
        float4 vals[2];
        float local_sum = 0.0f;
        float local_sq = 0.0f;
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint j = lid.x + k * WG;
            if (j < vlen) {
                float4 v = load_f4_in0(base + j * 4u);
                vals[k] = v;
                local_sum += (v.x + v.y) + (v.z + v.w);
                local_sq += dot(v, v);
            }
        }
        float tot_sum, tot_sq;
        wg_reduce_sum2(local_sum, local_sq, lid.x, WG, tot_sum, tot_sq);
        float mean = tot_sum / float(D);
        float var = max(tot_sq / float(D) - mean * mean, 0.0f);
        float inv_std = rsqrt(var + pc.f0);
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint j = lid.x + k * WG;
            if (j < vlen) {
                uint idx = j * 4u;
                store_f4_out(base + idx, (vals[k] - mean) * inv_std * load_f4_in1(idx) + load_f4_in2(idx));
            }
        }
        return;
    }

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
        wg_reduce_sum2(local_sum, local_sq, lid.x, WG, tot_sum, tot_sq);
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
    float mean = wg_reduce_sum(local_sum, lid.x, WG) / float(D);
    GroupMemoryBarrierWithGroupSync();

    float local_var = 0.0f;
    for (uint j = lid.x; j < D; j += WG) {
        float d = In0[base + j] - mean;
        local_var += d * d;
    }
    float inv_std = rsqrt(wg_reduce_sum(local_var, lid.x, WG) / float(D) + pc.f0);

    for (uint j = lid.x; j < D; j += WG) {
        Out[base + j] = (In0[base + j] - mean) * inv_std * In1[j] + In2[j];
    }
}

// FlashAttention-style tiled online-softmax scaled dot-product attention.
// Zero N x M attention matrix materialized in VRAM. Supports head_dim D <= 128.
//
// Each workgroup processes BQ=8 queries cooperatively over BK=16 K/V tiles in groupshared memory:
// - 4 sub-warps of 32 threads (1 warp on NVIDIA Blackwell/Ampere & AMD wave32; 2 sub-warps per wave64)
// - Each sub-warp processes 2 queries, reusing every loaded K/V vector across both queries
// - FlashAttention-2 tile-level online softmax rescales accumulators once per BK=16 tile
// - Zero workgroup barriers inside the inner K/V loop when wave_size >= 32!
// Dispatch grid: ((N + 7) / 8, BH, 1) with [numthreads(128, 1, 1)].
static const uint ATTN_BQ = 8u;
static const uint ATTN_BK = 16u;
static const uint ATTN_SUB = 32u;   // 32 lanes per sub-warp
static const uint ATTN_STRIDE = 128u;
groupshared float tileK[ATTN_BK * ATTN_STRIDE];
groupshared float tileV[ATTN_BK * ATTN_STRIDE];
// Fallback scratch only used if a device has wave_size < 32 (e.g. Lavapipe or Intel SIMD8/16)
groupshared float dot_scratch[128];

float sub32_reduce_sum(float val, uint sub_id, uint sub_lane, uint tid_lin) {
    uint ws = WaveGetLaneCount();
    // Mesa ANV 25.2.8 (Intel Arc BMG-G31) miscomputes subgroup reductions in this
    // register-heavy kernel; a push-constant flag (aux2 bit 1, set by pahoe.nn for
    // Intel vendor 0x8086) routes Intel through the shared-memory fallback below.
    bool safe_shared = (pc.aux2 & 2u) != 0u;
    if (!safe_shared && ws == 32u) {
        return WaveActiveSum(val);
    }
    if (!safe_shared && ws == 64u) {
        // Zero-barrier 32-lane butterfly shuffle within each half of a wave64 (AMD RDNA2/CDNA).
        uint lane = WaveGetLaneIndex();
        val += WaveReadLaneAt(val, lane ^ 16u);
        val += WaveReadLaneAt(val, lane ^ 8u);
        val += WaveReadLaneAt(val, lane ^ 4u);
        val += WaveReadLaneAt(val, lane ^ 2u);
        val += WaveReadLaneAt(val, lane ^ 1u);
        return val;
    }
    // Portable fallback for wave8/16 (Lavapipe / Intel SIMD8/16) and Intel safe path:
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

void load_kv_tile(uint tid, uint kv_bh_base, uint k_start, uint tile_len, uint D, uint stride) {
    if (D == 64u) {
        uint total4 = tile_len * 16u;
        for (uint idx4 = tid; idx4 < total4; idx4 += 128u) {
            uint row = idx4 >> 4u;
            uint col = (idx4 & 15u) << 2u;
            uint g_off = kv_bh_base + (k_start + row) * 64u + col;
            uint s_off = row * stride + col;
            tileK[s_off + 0u] = In1[g_off + 0u];
            tileK[s_off + 1u] = In1[g_off + 1u];
            tileK[s_off + 2u] = In1[g_off + 2u];
            tileK[s_off + 3u] = In1[g_off + 3u];
            tileV[s_off + 0u] = In2[g_off + 0u];
            tileV[s_off + 1u] = In2[g_off + 1u];
            tileV[s_off + 2u] = In2[g_off + 2u];
            tileV[s_off + 3u] = In2[g_off + 3u];
        }
    } else if (D == 128u) {
        uint total4 = tile_len * 32u;
        for (uint idx4 = tid; idx4 < total4; idx4 += 128u) {
            uint row = idx4 >> 5u;
            uint col = (idx4 & 31u) << 2u;
            uint g_off = kv_bh_base + (k_start + row) * 128u + col;
            uint s_off = row * stride + col;
            tileK[s_off + 0u] = In1[g_off + 0u];
            tileK[s_off + 1u] = In1[g_off + 1u];
            tileK[s_off + 2u] = In1[g_off + 2u];
            tileK[s_off + 3u] = In1[g_off + 3u];
            tileV[s_off + 0u] = In2[g_off + 0u];
            tileV[s_off + 1u] = In2[g_off + 1u];
            tileV[s_off + 2u] = In2[g_off + 2u];
            tileV[s_off + 3u] = In2[g_off + 3u];
        }
    } else {
        for (uint idx = tid; idx < tile_len * D; idx += 128u) {
            uint row = idx / D;
            uint col = idx - row * D;
            uint g_off = kv_bh_base + (k_start + row) * D + col;
            tileK[row * stride + col] = In1[g_off];
            tileV[row * stride + col] = In2[g_off];
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fused_attention(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint sub_id = tid / ATTN_SUB;       // 0..3 (which pair of queries in this workgroup)
    uint sub_lane = tid % ATTN_SUB;     // 0..31 (which head-dim lane)
    uint q_idx0 = gid.x * ATTN_BQ + sub_id * 2u;
    uint q_idx1 = q_idx0 + 1u;
    uint bh = gid.y;
    uint N = pc.cols;
    uint M = pc.aux0;
    uint D = pc.aux1;
    if (bh >= pc.rows) return;

    bool active0 = (q_idx0 < N);
    bool active1 = (q_idx1 < N);
    uint q_base0 = (bh * N + min(q_idx0, N - 1u)) * D;
    uint q_base1 = (bh * N + min(q_idx1, N - 1u)) * D;
    uint kv_bh_base = bh * M * D;

    uint q_group_max = min(N - 1u, gid.x * ATTN_BQ + ATTN_BQ - 1u);
    bool causal = (pc.aux2 & 1u) != 0u;
    uint wg_k_limit = causal ? min(M, q_group_max + 1u) : M;
    uint my_k_limit0 = causal ? min(M, q_idx0 + 1u) : M;
    uint my_k_limit1 = causal ? min(M, q_idx1 + 1u) : M;
    float scale_log2 = pc.f0 * LOG2E;
    static const float NEG_INF = -3.402823466e+38f;
    static const float MASK_CUTOFF = -3.0e38f;

    if (D <= 64u) {
        // Fast path for head_dim D <= 64: 2 queries/sub-warp, tile-level online softmax
        float q0_0 = (active0 && (sub_lane + 0u  < D)) ? In0[q_base0 + sub_lane + 0u]  : 0.0f;
        float q0_1 = (active0 && (sub_lane + 32u < D)) ? In0[q_base0 + sub_lane + 32u] : 0.0f;
        float q1_0 = (active1 && (sub_lane + 0u  < D)) ? In0[q_base1 + sub_lane + 0u]  : 0.0f;
        float q1_1 = (active1 && (sub_lane + 32u < D)) ? In0[q_base1 + sub_lane + 32u] : 0.0f;

        float m0 = NEG_INF, l0 = 0.0f, a0_0 = 0.0f, a0_1 = 0.0f;
        float m1 = NEG_INF, l1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

        for (uint k_start = 0u; k_start < wg_k_limit; k_start += ATTN_BK) {
            uint tile_len = min(ATTN_BK, wg_k_limit - k_start);
            load_kv_tile(tid, kv_bh_base, k_start, tile_len, D, 64u);
            GroupMemoryBarrierWithGroupSync();

            float scores0[ATTN_BK];
            float scores1[ATTN_BK];
            float mt0 = NEG_INF;
            float mt1 = NEG_INF;

            for (uint t = 0u; t < tile_len; ++t) {
                uint j = k_start + t;
                uint row_off = t * 64u;
                float k0 = (sub_lane < D) ? tileK[row_off + sub_lane] : 0.0f;
                float k1 = (sub_lane + 32u < D) ? tileK[row_off + sub_lane + 32u] : 0.0f;
                float dot0 = sub32_reduce_sum(fma(q0_1, k1, q0_0 * k0), sub_id, sub_lane, tid);
                float dot1 = sub32_reduce_sum(fma(q1_1, k1, q1_0 * k0), sub_id, sub_lane, tid);
                float s0 = (active0 && j < my_k_limit0) ? (dot0 * scale_log2) : NEG_INF;
                float s1 = (active1 && j < my_k_limit1) ? (dot1 * scale_log2) : NEG_INF;
                scores0[t] = s0;
                scores1[t] = s1;
                mt0 = max(mt0, s0);
                mt1 = max(mt1, s1);
            }

            bool upd0 = (active0 && mt0 > MASK_CUTOFF);
            bool upd1 = (active1 && mt1 > MASK_CUTOFF);
            float m_new0 = m0;
            float m_new1 = m1;
            if (upd0) {
                m_new0 = max(m0, mt0);
                float alpha0 = exp2(m0 - m_new0);
                l0 *= alpha0;
                a0_0 *= alpha0;
                a0_1 *= alpha0;
                m0 = m_new0;
            }
            if (upd1) {
                m_new1 = max(m1, mt1);
                float alpha1 = exp2(m1 - m_new1);
                l1 *= alpha1;
                a1_0 *= alpha1;
                a1_1 *= alpha1;
                m1 = m_new1;
            }

            if (upd0 || upd1) {
                for (uint t = 0u; t < tile_len; ++t) {
                    uint j = k_start + t;
                    float p0 = (upd0 && j < my_k_limit0) ? exp2(scores0[t] - m_new0) : 0.0f;
                    float p1 = (upd1 && j < my_k_limit1) ? exp2(scores1[t] - m_new1) : 0.0f;
                    l0 += p0;
                    l1 += p1;
                    uint row_off = t * 64u;
                    if (sub_lane < D) {
                        float v0 = tileV[row_off + sub_lane];
                        a0_0 = fma(p0, v0, a0_0);
                        a1_0 = fma(p1, v0, a1_0);
                    }
                    if (sub_lane + 32u < D) {
                        float v1 = tileV[row_off + sub_lane + 32u];
                        a0_1 = fma(p0, v1, a0_1);
                        a1_1 = fma(p1, v1, a1_1);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (active0) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            if (sub_lane < D) Out[q_base0 + sub_lane] = a0_0 * inv0;
            if (sub_lane + 32u < D) Out[q_base0 + sub_lane + 32u] = a0_1 * inv0;
        }
        if (active1) {
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            if (sub_lane < D) Out[q_base1 + sub_lane] = a1_0 * inv1;
            if (sub_lane + 32u < D) Out[q_base1 + sub_lane + 32u] = a1_1 * inv1;
        }
        return;
    }

    // General path for 64 < D <= 128: 2 queries/sub-warp, tile-level online softmax
    float q0_0 = (active0 && (sub_lane + 0u  < D)) ? In0[q_base0 + sub_lane + 0u]  : 0.0f;
    float q0_1 = (active0 && (sub_lane + 32u < D)) ? In0[q_base0 + sub_lane + 32u] : 0.0f;
    float q0_2 = (active0 && (sub_lane + 64u < D)) ? In0[q_base0 + sub_lane + 64u] : 0.0f;
    float q0_3 = (active0 && (sub_lane + 96u < D)) ? In0[q_base0 + sub_lane + 96u] : 0.0f;
    float q1_0 = (active1 && (sub_lane + 0u  < D)) ? In0[q_base1 + sub_lane + 0u]  : 0.0f;
    float q1_1 = (active1 && (sub_lane + 32u < D)) ? In0[q_base1 + sub_lane + 32u] : 0.0f;
    float q1_2 = (active1 && (sub_lane + 64u < D)) ? In0[q_base1 + sub_lane + 64u] : 0.0f;
    float q1_3 = (active1 && (sub_lane + 96u < D)) ? In0[q_base1 + sub_lane + 96u] : 0.0f;

    float m0 = NEG_INF, l0 = 0.0f, a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float m1 = NEG_INF, l1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    for (uint k_start = 0u; k_start < wg_k_limit; k_start += ATTN_BK) {
        uint tile_len = min(ATTN_BK, wg_k_limit - k_start);
        load_kv_tile(tid, kv_bh_base, k_start, tile_len, D, ATTN_STRIDE);
        GroupMemoryBarrierWithGroupSync();

        float scores0[ATTN_BK];
        float scores1[ATTN_BK];
        float mt0 = NEG_INF;
        float mt1 = NEG_INF;

        for (uint t = 0u; t < tile_len; ++t) {
            uint j = k_start + t;
            uint row_off = t * ATTN_STRIDE;
            float p0_acc = 0.0f;
            float p1_acc = 0.0f;
            if (sub_lane + 0u < D) {
                float kv = tileK[row_off + sub_lane + 0u];
                p0_acc = q0_0 * kv;
                p1_acc = q1_0 * kv;
            }
            if (sub_lane + 32u < D) {
                float kv = tileK[row_off + sub_lane + 32u];
                p0_acc = fma(q0_1, kv, p0_acc);
                p1_acc = fma(q1_1, kv, p1_acc);
            }
            if (sub_lane + 64u < D) {
                float kv = tileK[row_off + sub_lane + 64u];
                p0_acc = fma(q0_2, kv, p0_acc);
                p1_acc = fma(q1_2, kv, p1_acc);
            }
            if (sub_lane + 96u < D) {
                float kv = tileK[row_off + sub_lane + 96u];
                p0_acc = fma(q0_3, kv, p0_acc);
                p1_acc = fma(q1_3, kv, p1_acc);
            }
            float dot0 = sub32_reduce_sum(p0_acc, sub_id, sub_lane, tid);
            float dot1 = sub32_reduce_sum(p1_acc, sub_id, sub_lane, tid);
            float s0 = (active0 && j < my_k_limit0) ? (dot0 * scale_log2) : NEG_INF;
            float s1 = (active1 && j < my_k_limit1) ? (dot1 * scale_log2) : NEG_INF;
            scores0[t] = s0;
            scores1[t] = s1;
            mt0 = max(mt0, s0);
            mt1 = max(mt1, s1);
        }

        bool upd0 = (active0 && mt0 > MASK_CUTOFF);
        bool upd1 = (active1 && mt1 > MASK_CUTOFF);
        float m_new0 = m0;
        float m_new1 = m1;
        if (upd0) {
            m_new0 = max(m0, mt0);
            float alpha0 = exp2(m0 - m_new0);
            l0 *= alpha0;
            a0_0 *= alpha0; a0_1 *= alpha0; a0_2 *= alpha0; a0_3 *= alpha0;
            m0 = m_new0;
        }
        if (upd1) {
            m_new1 = max(m1, mt1);
            float alpha1 = exp2(m1 - m_new1);
            l1 *= alpha1;
            a1_0 *= alpha1; a1_1 *= alpha1; a1_2 *= alpha1; a1_3 *= alpha1;
            m1 = m_new1;
        }

        if (upd0 || upd1) {
            for (uint t = 0u; t < tile_len; ++t) {
                uint j = k_start + t;
                float p0 = (upd0 && j < my_k_limit0) ? exp2(scores0[t] - m_new0) : 0.0f;
                float p1 = (upd1 && j < my_k_limit1) ? exp2(scores1[t] - m_new1) : 0.0f;
                l0 += p0;
                l1 += p1;
                uint row_off = t * ATTN_STRIDE;
                if (sub_lane + 0u < D) {
                    float v = tileV[row_off + sub_lane + 0u];
                    a0_0 = fma(p0, v, a0_0); a1_0 = fma(p1, v, a1_0);
                }
                if (sub_lane + 32u < D) {
                    float v = tileV[row_off + sub_lane + 32u];
                    a0_1 = fma(p0, v, a0_1); a1_1 = fma(p1, v, a1_1);
                }
                if (sub_lane + 64u < D) {
                    float v = tileV[row_off + sub_lane + 64u];
                    a0_2 = fma(p0, v, a0_2); a1_2 = fma(p1, v, a1_2);
                }
                if (sub_lane + 96u < D) {
                    float v = tileV[row_off + sub_lane + 96u];
                    a0_3 = fma(p0, v, a0_3); a1_3 = fma(p1, v, a1_3);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active0) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        if (sub_lane + 0u  < D) Out[q_base0 + sub_lane + 0u]  = a0_0 * inv0;
        if (sub_lane + 32u < D) Out[q_base0 + sub_lane + 32u] = a0_1 * inv0;
        if (sub_lane + 64u < D) Out[q_base0 + sub_lane + 64u] = a0_2 * inv0;
        if (sub_lane + 96u < D) Out[q_base0 + sub_lane + 96u] = a0_3 * inv0;
    }
    if (active1) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if (sub_lane + 0u  < D) Out[q_base1 + sub_lane + 0u]  = a1_0 * inv1;
        if (sub_lane + 32u < D) Out[q_base1 + sub_lane + 32u] = a1_1 * inv1;
        if (sub_lane + 64u < D) Out[q_base1 + sub_lane + 64u] = a1_2 * inv1;
        if (sub_lane + 96u < D) Out[q_base1 + sub_lane + 96u] = a1_3 * inv1;
    }
}

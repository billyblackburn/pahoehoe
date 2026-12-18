// shaders/nn/mini_llama.slang
// Pure Slang forward, backward, and AdamW kernels for training Mini-Llama on Vulkan.
// Wave-size portable (works on Steam Deck RDNA2 wave64 and Mesa Lavapipe wave8).

struct LlamaPush {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    float f0;
    float f1;
    float f2;
    float f3;
};

[[vk::push_constant]] ConstantBuffer<LlamaPush> pc;

// ===========================================================================
// 1. Embedding forward: out[t, d] = weight[tokens[t], d]
//    p0 = N (total tokens B*T), p1 = D
//    Bindings: 0=tokens(int), 1=weight(float), 2=out(float)
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<int> tok_ids;
[[vk::binding(1, 0)]] StructuredBuffer<float> emb_w;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> emb_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void embed_fwd(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = pc.p0 * pc.p1;
    if (idx >= total) return;
    uint t = idx / pc.p1;
    uint d = idx % pc.p1;
    int tok = tok_ids[t];
    emb_out[idx] = emb_w[uint(tok) * pc.p1 + d];
}

// Embedding backward: grad_w[v, d] = sum_{t: tokens[t]==v} grad_out[t, d]
// Parallel over (v, d) — zero float atomics required!
// p0 = N (B*T), p1 = D, p2 = V (vocab size)
// Bindings: 0=tokens(int), 1=grad_out(float), 2=grad_w(float)
[shader("compute")]
[numthreads(256, 1, 1)]
void embed_bwd(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = pc.p2 * pc.p1;
    if (idx >= total) return;
    int v = int(idx / pc.p1);
    uint d = idx % pc.p1;
    float acc = 0.0f;
    for (uint t = 0u; t < pc.p0; ++t) {
        if (tok_ids[t] == v) {
            acc += emb_w[t * pc.p1 + d];
        }
    }
    emb_out[idx] = acc;
}

// ===========================================================================
// 2. RMSNorm forward (saves inv_rms per row for exact backward!)
//    p0 = rows (B*T), p1 = D, f0 = eps
//    Bindings: 0=x, 1=gamma, 2=out, 3=inv_rms[rows]
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<float> rms_x;
[[vk::binding(1, 0)]] StructuredBuffer<float> rms_g;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> rms_out;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> rms_inv;

groupshared float gs_rms[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_fwd(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = ltid.x;
    uint D = pc.p1;
    if (row >= pc.p0) return;

    float sq = 0.0f;
    for (uint d = lid; d < D; d += 256u) {
        float v = rms_x[row * D + d];
        sq += v * v;
    }
    gs_rms[lid] = sq;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] += gs_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = rsqrt(gs_rms[0] / float(D) + pc.f0);
    if (lid == 0u) rms_inv[row] = inv;
    GroupMemoryBarrierWithGroupSync();

    for (uint d = lid; d < D; d += 256u) {
        rms_out[row * D + d] = rms_x[row * D + d] * inv * rms_g[d];
    }
}

// RMSNorm backward dx:
// dx[r, d] = inv * (dy*g - x * (inv^2 / D) * sum_k(dy[r,k] * g[k] * x[r,k]))
// p0 = rows, p1 = D
// Bindings: 0=x, 1=gamma, 2=dy, 3=inv_rms, 4=dx
[[vk::binding(2, 0)]] StructuredBuffer<float> rms_dy;
[[vk::binding(3, 0)]] StructuredBuffer<float> rms_inv_ro;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> rms_dx;

[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_bwd_dx(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = ltid.x;
    uint D = pc.p1;
    if (row >= pc.p0) return;

    float dot_acc = 0.0f;
    for (uint d = lid; d < D; d += 256u) {
        uint idx = row * D + d;
        dot_acc += rms_dy[idx] * rms_g[d] * rms_x[idx];
    }
    gs_rms[lid] = dot_acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] += gs_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = rms_inv_ro[row];
    float coeff = gs_rms[0] * (inv * inv) / float(D);
    for (uint d = lid; d < D; d += 256u) {
        uint idx = row * D + d;
        rms_dx[idx] = inv * (rms_dy[idx] * rms_g[d] - rms_x[idx] * coeff);
    }
}

// RMSNorm backward dgamma: dgamma[d] = sum_r(dy[r, d] * x[r, d] * inv_rms[r])
// p0 = rows, p1 = D
// Bindings: 0=x, 1=dy, 2=inv_rms, 3=dgamma
[[vk::binding(1, 0)]] StructuredBuffer<float> dg_dy;
[[vk::binding(2, 0)]] StructuredBuffer<float> dg_inv;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dg_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_bwd_dg(uint3 tid : SV_DispatchThreadID) {
    uint d = tid.x;
    uint D = pc.p1;
    if (d >= D) return;
    float acc = 0.0f;
    for (uint r = 0u; r < pc.p0; ++r) {
        acc += dg_dy[r * D + d] * rms_x[r * D + d] * dg_inv[r];
    }
    dg_out[d] = acc;
}

// ===========================================================================
// 3. RoPE (Rotary Positional Embedding) forward & backward
//    Layout: [B, H, T, HD] flattened. Pairs (2k, 2k+1) rotated by theta.
//    p0 = B*H, p1 = T, p2 = HD, p3 = is_backward (0=fwd, 1=bwd), f0 = base (10000.0)
//    Bindings: 0=in, 1=out
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<float> rope_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> rope_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void rope_apply(uint3 tid : SV_DispatchThreadID) {
    uint half_hd = pc.p2 / 2u;
    uint total_pairs = pc.p0 * pc.p1 * half_hd;
    uint idx = tid.x;
    if (idx >= total_pairs) return;

    uint k = idx % half_hd;
    uint rem = idx / half_hd;
    uint pos = rem % pc.p1;
    uint bh = rem / pc.p1;

    float freq = pow(pc.f0, -float(2u * k) / float(pc.p2));
    float angle = float(pos) * freq;
    float c = cos(angle);
    float s = (pc.p3 == 0u) ? sin(angle) : -sin(angle);

    uint base = (bh * pc.p1 + pos) * pc.p2 + 2u * k;
    float x0 = rope_in[base];
    float x1 = rope_in[base + 1u];
    rope_out[base] = x0 * c - x1 * s;
    rope_out[base + 1u] = x0 * s + x1 * c;
}

// ===========================================================================
// 4. Differentiable SwiGLU forward & backward using Slang bwd_diff()!
//    y = silu(g) * u
//    p0 = N (total elements)
//    Bindings: 0=g, 1=u, 2=out  (bwd: 0=g, 1=u, 2=dy, 3=dg, 4=du)
// ===========================================================================
[Differentiable]
float swiglu_elem(float g, float u) {
    float sig = 1.0f / (1.0f + exp(-g));
    return (g * sig) * u;
}

[[vk::binding(0, 0)]] StructuredBuffer<float> sw_g;
[[vk::binding(1, 0)]] StructuredBuffer<float> sw_u;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> sw_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void swiglu_fwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    sw_out[i] = swiglu_elem(sw_g[i], sw_u[i]);
}

[[vk::binding(2, 0)]] StructuredBuffer<float> sw_dy;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> sw_dg;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> sw_du;

[shader("compute")]
[numthreads(256, 1, 1)]
void swiglu_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    DifferentialPair<float> dg = diffPair(sw_g[i]);
    DifferentialPair<float> du = diffPair(sw_u[i]);
    bwd_diff(swiglu_elem)(dg, du, sw_dy[i]);
    sw_dg[i] = dg.d;
    sw_du[i] = du.d;
}

// ===========================================================================
// 5. Causal Softmax forward & backward over [BH, T, T] scores
//    p0 = BH, p1 = T, f0 = scale (1/sqrt(HD))
//    Bindings fwd: 0=scores, 1=probs
//    Bindings bwd: 0=probs, 1=dprobs, 2=dscores
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<float> sm_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> sm_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void causal_softmax_fwd(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint row_idx = gid.x; // 0 .. BH*T - 1
    uint lid = ltid.x;
    uint T = pc.p1;
    if (row_idx >= pc.p0 * T) return;
    uint t = row_idx % T;
    uint base = row_idx * T;

    // 1. Row max over j <= t
    float m = -1e30f;
    for (uint j = lid; j <= t; j += 256u) {
        m = max(m, sm_in[base + j] * pc.f0);
    }
    gs_rms[lid] = m;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] = max(gs_rms[lid], gs_rms[lid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float row_max = gs_rms[0];
    GroupMemoryBarrierWithGroupSync();

    // 2. Sum exp over j <= t
    float sum_e = 0.0f;
    for (uint j = lid; j <= t; j += 256u) {
        sum_e += exp(sm_in[base + j] * pc.f0 - row_max);
    }
    gs_rms[lid] = sum_e;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] += gs_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv_sum = 1.0f / gs_rms[0];
    GroupMemoryBarrierWithGroupSync();

    for (uint j = lid; j < T; j += 256u) {
        sm_out[base + j] = (j <= t) ? (exp(sm_in[base + j] * pc.f0 - row_max) * inv_sum) : 0.0f;
    }
}

[[vk::binding(0, 0)]] StructuredBuffer<float> smb_p;
[[vk::binding(1, 0)]] StructuredBuffer<float> smb_dp;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> smb_ds;

[shader("compute")]
[numthreads(256, 1, 1)]
void causal_softmax_bwd(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint row_idx = gid.x;
    uint lid = ltid.x;
    uint T = pc.p1;
    if (row_idx >= pc.p0 * T) return;
    uint t = row_idx % T;
    uint base = row_idx * T;

    float dot_acc = 0.0f;
    for (uint j = lid; j <= t; j += 256u) {
        dot_acc += smb_p[base + j] * smb_dp[base + j];
    }
    gs_rms[lid] = dot_acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] += gs_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float dot_val = gs_rms[0];
    GroupMemoryBarrierWithGroupSync();

    for (uint j = lid; j < T; j += 256u) {
        if (j <= t) {
            smb_ds[base + j] = smb_p[base + j] * (smb_dp[base + j] - dot_val) * pc.f0;
        } else {
            smb_ds[base + j] = 0.0f;
        }
    }
}

// ===========================================================================
// 6. Fused Cross-Entropy Loss + dLogits
//    p0 = N (B*T), p1 = V (vocab size)
//    Bindings: 0=logits[N, V], 1=targets[N](int), 2=losses[N], 3=dlogits[N, V]
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<float> ce_logits;
[[vk::binding(1, 0)]] StructuredBuffer<int> ce_targets;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> ce_losses;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> ce_dlogits;

[shader("compute")]
[numthreads(256, 1, 1)]
void cross_entropy_fwd_bwd(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = ltid.x;
    uint V = pc.p1;
    if (row >= pc.p0) return;
    uint base = row * V;
    int tgt = ce_targets[row];

    float m = -1e30f;
    for (uint v = lid; v < V; v += 256u) {
        m = max(m, ce_logits[base + v]);
    }
    gs_rms[lid] = m;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] = max(gs_rms[lid], gs_rms[lid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float row_max = gs_rms[0];
    GroupMemoryBarrierWithGroupSync();

    float sum_e = 0.0f;
    for (uint v = lid; v < V; v += 256u) {
        sum_e += exp(ce_logits[base + v] - row_max);
    }
    gs_rms[lid] = sum_e;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) gs_rms[lid] += gs_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float log_sum = row_max + log(gs_rms[0]);
    float inv_sum = 1.0f / gs_rms[0];
    float inv_n = 1.0f / float(pc.p0);

    if (lid == 0u) {
        ce_losses[row] = log_sum - ce_logits[base + uint(tgt)];
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint v = lid; v < V; v += 256u) {
        float prob = exp(ce_logits[base + v] - row_max) * inv_sum;
        float ind = (int(v) == tgt) ? 1.0f : 0.0f;
        ce_dlogits[base + v] = (prob - ind) * inv_n;
    }
}

// ===========================================================================
// 7. Fused GPU AdamW parameter update
//    p0 = N, f0 = lr, f1 = beta1, f2 = beta2, f3 = weight_decay
//    Extra scalars passed via params_buf[4]: {eps, bc1, bc2, 0}
//    Bindings: 0=param(rw), 1=grad(ro), 2=m(rw), 3=v(rw), 4=aux(ro)
// ===========================================================================
[[vk::binding(0, 0)]] RWStructuredBuffer<float> ad_p;
[[vk::binding(1, 0)]] StructuredBuffer<float> ad_g;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> ad_m;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> ad_v;
[[vk::binding(4, 0)]] StructuredBuffer<float> ad_aux;

[shader("compute")]
[numthreads(256, 1, 1)]
void adamw_step(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    float p = ad_p[i];
    float g = ad_g[i];
    float m = pc.f1 * ad_m[i] + (1.0f - pc.f1) * g;
    float v = pc.f2 * ad_v[i] + (1.0f - pc.f2) * (g * g);
    ad_m[i] = m;
    ad_v[i] = v;
    float m_hat = m / ad_aux[1];
    float v_hat = v / ad_aux[2];
    float eps = ad_aux[0];
    p -= pc.f0 * (m_hat / (sqrt(v_hat) + eps) + pc.f3 * p);
    ad_p[i] = p;
}

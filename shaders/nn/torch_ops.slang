// shaders/nn/torch_ops.slang — Pure float32 NN kernels for pahoe.nn & pahoe.torch_bridge.
// Zero shaderFloat64/shaderInt64 required; portable across RADV, NVIDIA, and Lavapipe.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 64-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct TorchOpPC {
    uint p0;  // total_out | B
    uint p1;  // C_in | C | N
    uint p2;  // C_out | H_in | D
    uint p3;  // L_in / W_in | num_groups
    uint p4;  // H_out | groups | k_h
    uint p5;  // W_out | k_w
    uint p6;  // stride_h | stride
    uint p7;  // stride_w | ignore_index
    int  p8;  // pad_h | pad
    int  p9;  // pad_w
    uint p10; // dilation_h | dilation | has_bias
    uint p11; // dilation_w | groups | flags
    uint p12; // k_h (conv2d) | H_in (conv2d/pool2d)
    uint p13; // k_w (conv2d) | W_in (conv2d/pool2d)
    float f0; // eps | lr
    float f1; // beta1 | weight_decay
};

[[vk::push_constant]] ConstantBuffer<TorchOpPC> pc;

static const uint NN_WG = 256u;

float ld_f32(ByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4u)); }
int   ld_i32(ByteAddressBuffer b, uint i) { return asint(b.Load(i * 4u)); }
void  st_f32(RWByteAddressBuffer b, uint i, float v) { b.Store(i * 4u, asuint(v)); }

// Batched 1D convolution: In0=(B, C_in, L_in), In1=(C_out, C_in/groups, K), In2=(C_out) bias.
// PC: p0=total, p1=C_in, p2=C_out, p3=L_in, p4=L_out, p5=K, p6=stride, p7=groups,
//     p8=pad, p10=dilation, p11=has_bias
[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void conv1d_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint C_in = pc.p1;
    uint C_out = pc.p2;
    uint L_in = pc.p3;
    uint L_out = pc.p4;
    uint K = pc.p5;
    uint stride = pc.p6;
    uint groups = pc.p7;
    int  pad = pc.p8;
    uint dil = pc.p10;
    bool has_bias = pc.p11 != 0u;

    uint l_o = idx % L_out;
    uint tmp = idx / L_out;
    uint oc = tmp % C_out;
    uint b = tmp / C_out;

    uint cin_per_g = C_in / groups;
    uint cout_per_g = C_out / groups;
    uint g = oc / cout_per_g;
    uint ic_start = g * cin_per_g;

    float acc = has_bias ? ld_f32(In2, oc) : 0.0f;
    uint w_base = oc * cin_per_g * K;
    uint x_batch = b * C_in * L_in;

    for (uint ci = 0u; ci < cin_per_g; ++ci) {
        uint x_ch = x_batch + (ic_start + ci) * L_in;
        uint w_ch = w_base + ci * K;
        for (uint k = 0u; k < K; ++k) {
            int l_i = int(l_o * stride) - pad + int(k * dil);
            if (l_i >= 0 && uint(l_i) < L_in) {
                acc += ld_f32(In0, x_ch + uint(l_i)) * ld_f32(In1, w_ch + k);
            }
        }
    }
    st_f32(Out, idx, acc);
}

// Batched 2D convolution: In0=(B, C_in, H_in, W_in), In1=(C_out, C_in/groups, KH, KW), In2=(C_out) bias.
// PC: p0=total, p1=C_in, p2=C_out, p3=groups, p4=H_out, p5=W_out, p6=stride_h, p7=stride_w,
//     p8=pad_h, p9=pad_w, p10=dil_h, p11=dil_w, p12=H_in, p13=W_in,
//     f0=float(KH), f1=float(KW)  [bit-packed uint in p10/p11? No, pass KH/KW via asuint(f0)/asuint(f1)]
// Wait: use bit-packed KH|KW in p3? No, even cleaner: pack (H_in | W_in<<16) in p12, (KH | KW<<16) in p13,
//       (dil_h | dil_w<<16) in p10, has_bias in p11! Supports up to 65535x65535 images & kernels!
[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void conv2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint C_in = pc.p1;
    uint C_out = pc.p2;
    uint groups = pc.p3;
    uint H_out = pc.p4;
    uint W_out = pc.p5;
    uint sh = pc.p6;
    uint sw = pc.p7;
    int  ph = pc.p8;
    int  pw = pc.p9;
    uint dh = pc.p10 & 0xFFFFu;
    uint dw = (pc.p10 >> 16u) & 0xFFFFu;
    bool has_bias = pc.p11 != 0u;
    uint H_in = pc.p12 & 0xFFFFu;
    uint W_in = (pc.p12 >> 16u) & 0xFFFFu;
    uint KH = pc.p13 & 0xFFFFu;
    uint KW = (pc.p13 >> 16u) & 0xFFFFu;

    uint ow = idx % W_out;
    uint tmp = idx / W_out;
    uint oh = tmp % H_out;
    tmp /= H_out;
    uint oc = tmp % C_out;
    uint b = tmp / C_out;

    uint cin_per_g = C_in / groups;
    uint cout_per_g = C_out / groups;
    uint g = oc / cout_per_g;
    uint ic_start = g * cin_per_g;
    uint HW_in = H_in * W_in;
    uint KHW = KH * KW;

    float acc = has_bias ? ld_f32(In2, oc) : 0.0f;
    uint x_batch = b * C_in * HW_in;
    uint w_base = oc * cin_per_g * KHW;

    for (uint ci = 0u; ci < cin_per_g; ++ci) {
        uint x_ch = x_batch + (ic_start + ci) * HW_in;
        uint w_ch = w_base + ci * KHW;
        for (uint kh = 0u; kh < KH; ++kh) {
            int ih = int(oh * sh) - ph + int(kh * dh);
            if (ih < 0 || uint(ih) >= H_in) continue;
            uint x_row = x_ch + uint(ih) * W_in;
            uint w_row = w_ch + kh * KW;
            for (uint kw = 0u; kw < KW; ++kw) {
                int iw = int(ow * sw) - pw + int(kw * dw);
                if (iw >= 0 && uint(iw) < W_in) {
                    acc += ld_f32(In0, x_row + uint(iw)) * ld_f32(In1, w_row + kw);
                }
            }
        }
    }
    st_f32(Out, idx, acc);
}

// 2D MaxPool / AvgPool: In0=(B, C, H_in, W_in).
// p11: 0=max_pool2d, 1=avg_pool2d (count_include_pad=false), 2=avg_pool2d (count_include_pad=true).
[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void pool2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint C = pc.p1;
    uint H_out = pc.p4;
    uint W_out = pc.p5;
    uint sh = pc.p6;
    uint sw = pc.p7;
    int  ph = pc.p8;
    int  pw = pc.p9;
    uint mode = pc.p11;
    uint H_in = pc.p12 & 0xFFFFu;
    uint W_in = (pc.p12 >> 16u) & 0xFFFFu;
    uint KH = pc.p13 & 0xFFFFu;
    uint KW = (pc.p13 >> 16u) & 0xFFFFu;

    uint ow = idx % W_out;
    uint tmp = idx / W_out;
    uint oh = tmp % H_out;
    tmp /= H_out;
    uint c = tmp % C;
    uint b = tmp / C;

    uint x_ch = (b * C + c) * H_in * W_in;
    if (mode == 0u) {
        bool found = false;
        float best = 0.0f;
        for (uint kh = 0u; kh < KH; ++kh) {
            int ih = int(oh * sh) - ph + int(kh);
            if (ih < 0 || uint(ih) >= H_in) continue;
            for (uint kw = 0u; kw < KW; ++kw) {
                int iw = int(ow * sw) - pw + int(kw);
                if (iw >= 0 && uint(iw) < W_in) {
                    float v = ld_f32(In0, x_ch + uint(ih) * W_in + uint(iw));
                    best = (!found || v > best) ? v : best;
                    found = true;
                }
            }
        }
        st_f32(Out, idx, best);
    } else {
        float acc = 0.0f;
        uint cnt = 0u;
        for (uint kh = 0u; kh < KH; ++kh) {
            int ih = int(oh * sh) - ph + int(kh);
            if (ih < 0 || uint(ih) >= H_in) continue;
            for (uint kw = 0u; kw < KW; ++kw) {
                int iw = int(ow * sw) - pw + int(kw);
                if (iw >= 0 && uint(iw) < W_in) {
                    acc += ld_f32(In0, x_ch + uint(ih) * W_in + uint(iw));
                    cnt += 1u;
                }
            }
        }
        uint denom = (mode == 2u) ? (KH * KW) : max(cnt, 1u);
        st_f32(Out, idx, acc / float(denom));
    }
}

// GroupNorm: In0=(B, C, S), In1=weight (C), In2=bias (C).
// One workgroup (256 threads) per (batch, group). p0=B*G, p1=C, p2=S, p3=G, p11=has_affine, f0=eps.
groupshared float gn_shared[256];

[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void group_norm_f32(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint bg = gid.x;
    uint t = ltid.x;
    if (bg >= pc.p0) return;
    uint C = pc.p1;
    uint S = pc.p2;
    uint G = pc.p3;
    uint C_per_g = C / G;
    uint b = bg / G;
    uint g = bg % G;
    uint c_start = g * C_per_g;
    uint total = C_per_g * S;
    uint base = (b * C + c_start) * S;

    float s = 0.0f;
    for (uint i = t; i < total; i += NN_WG) {
        s += ld_f32(In0, base + i);
    }
    gn_shared[t] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = NN_WG >> 1u; stride > 0u; stride >>= 1u) {
        if (t < stride) gn_shared[t] += gn_shared[t + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    float mean = gn_shared[0] / float(total);
    GroupMemoryBarrierWithGroupSync();

    float vs = 0.0f;
    for (uint i = t; i < total; i += NN_WG) {
        float d = ld_f32(In0, base + i) - mean;
        vs += d * d;
    }
    gn_shared[t] = vs;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = NN_WG >> 1u; stride > 0u; stride >>= 1u) {
        if (t < stride) gn_shared[t] += gn_shared[t + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv_std = rsqrt(gn_shared[0] / float(total) + pc.f0);
    bool affine = pc.p11 != 0u;

    for (uint i = t; i < total; i += NN_WG) {
        uint c = c_start + (i / S);
        float v = (ld_f32(In0, base + i) - mean) * inv_std;
        if (affine) v = v * ld_f32(In1, c) + ld_f32(In2, c);
        st_f32(Out, base + i, v);
    }
}

// Numerically stable row-wise cross-entropy loss.
// In0=(N, C) logits, In1=(N,) int32 targets. p0=N, p1=C, p8=ignore_index.
[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void cross_entropy_f32(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= pc.p0) return;
    int tgt = ld_i32(In1, row);
    if (tgt == pc.p8 || tgt < 0 || uint(tgt) >= pc.p1) {
        st_f32(Out, row, 0.0f);
        return;
    }
    uint C = pc.p1;
    uint base = row * C;
    float mx = ld_f32(In0, base);
    for (uint c = 1u; c < C; ++c) {
        float v = ld_f32(In0, base + c);
        mx = (v > mx) ? v : mx;
    }
    float sum_e = 0.0f;
    for (uint c = 0u; c < C; ++c) {
        sum_e += exp(ld_f32(In0, base + c) - mx);
    }
    float log_prob = (ld_f32(In0, base + uint(tgt)) - mx) - log(sum_e);
    st_f32(Out, row, -log_prob);
}

// Fused AdamW step: In0=grad, In1=exp_avg(RW via copy? No! Put param in Out,
// and read/write moments cleanly via separate binding? Strict ABI has 4 buffers!).
// Binding 0: grad (ro), Binding 1: m (ro), Binding 2: v (ro), Binding 3: param (rw)
// OR two-stage? Actually write a tiny param+state update kernel where:
//   stage 0: compute m_new (In0=grad, In1=m -> Out=m_new)
//   No — even cleaner! One single fused AdamW kernel with In0=param_ro, In1=grad, In2=m_v?
//   With 4 buffers, we can store (m, v) interleaved as float2 in Binding 2 (RW)?
//   No, keeping Binding 3 as RW and 0..2 read-only is cleanest, so use 3 lightweight kernels:
//   adamw_m_v_update writes packed float2(m_new, v_new) OR updates param using (m_in, v_in) in 1 pass!
[shader("compute")]
[numthreads(NN_WG, 1, 1)]
void adamw_param_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.p0) return;
    // In0=grad, In1=m_new, In2=v_new, Out=param (in-place rw)
    // f0=lr, f1=weight_decay, asfloat(p10)=bc1_inv, asfloat(p11)=bc2_sqrt_inv, asfloat(p12)=eps
    float lr = pc.f0;
    float wd = pc.f1;
    float bc1_inv = asfloat(pc.p10);
    float bc2_sqrt_inv = asfloat(pc.p11);
    float eps = asfloat(pc.p12);
    float p = asfloat(Out.Load(i * 4u));
    float m_hat = ld_f32(In1, i) * bc1_inv;
    float sqrt_v_hat = sqrt(ld_f32(In2, i)) * bc2_sqrt_inv;
    p = p * (1.0f - lr * wd) - lr * (m_hat / (sqrt_v_hat + eps));
    st_f32(Out, i, p);
}

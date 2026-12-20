// shaders/nn/gguf_quant.slang
// Slang dequantization and fused quantized linear kernels for zero-dep GGUF loading.
// Supports Q4_0, Q8_0, F16 and BF16 tensors stored in GGML block layouts.
// Strict pahoehoe binding ABI: set 0, bindings contiguous from 0, 16-byte push constants.

struct GGUFPush {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
};

[[vk::push_constant]]
ConstantBuffer<GGUFPush> pc;

// ---------------------------------------------------------------------------
// Raw little-endian byte helpers over ByteAddressBuffer (safe for unaligned
// GGML block sizes such as 18-byte Q4_0 and 34-byte Q8_0 blocks).
// ---------------------------------------------------------------------------

uint load_u8(ByteAddressBuffer buf, uint off) {
    uint word = buf.Load((off >> 2u) * 4u);
    return (word >> ((off & 3u) * 8u)) & 0xFFu;
}

uint load_u16_le(ByteAddressBuffer buf, uint off) {
    return load_u8(buf, off) | (load_u8(buf, off + 1u) << 8u);
}

// IEEE-754 binary16 bits -> IEEE-754 binary32. Handles zeros, subnormals, Inf and NaN.
float half_bits_to_float(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x3FFu;
    uint fbits;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            uint e = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                e -= 1u;
            }
            mant &= 0x3FFu;
            fbits = sign | (e << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13u);
    } else {
        fbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return asfloat(fbits);
}

// ---------------------------------------------------------------------------
// Whole-tensor dequantization -> float32 (bindings: 0=raw bytes, 1=out float)
// Push p0 = number of output elements.
// ---------------------------------------------------------------------------

[[vk::binding(0, 0)]] ByteAddressBuffer dq_raw;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dq_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void dequant_q4_0(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint blk = idx >> 5u;
    uint e = idx & 31u;
    uint base = blk * 18u;  // 2-byte fp16 scale + 16 bytes of nibbles
    float d = half_bits_to_float(load_u16_le(dq_raw, base));
    uint j = e & 15u;
    uint packed = load_u8(dq_raw, base + 2u + j);
    uint nibble = (e < 16u) ? (packed & 0x0Fu) : (packed >> 4u);
    dq_out[idx] = float(int(nibble) - 8) * d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dequant_q8_0(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint blk = idx >> 5u;
    uint e = idx & 31u;
    uint base = blk * 34u;  // 2-byte fp16 scale + 32 signed bytes
    float d = half_bits_to_float(load_u16_le(dq_raw, base));
    int q = int(load_u8(dq_raw, base + 2u + e));
    if (q >= 128) q -= 256;
    dq_out[idx] = float(q) * d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dequant_f16(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    dq_out[idx] = half_bits_to_float(load_u16_le(dq_raw, idx * 2u));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dequant_bf16(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    uint bits = load_u16_le(dq_raw, idx * 2u);
    dq_out[idx] = asfloat(bits << 16u);
}

// ---------------------------------------------------------------------------
// Fused quantized linear: Y[M, N] = X[M, K] @ W[N, K]^T
// W is stored in GGUF logical layout: N output rows, K input columns, with
// GGML blocks contiguous along K within each output row.
// Bindings: 0=X float32, 1=W raw bytes, 2=Y float32
// Push: p0=M, p1=N, p2=K, p3=blocks_per_row (Q4_0/Q8_0; unused for F16).
// ---------------------------------------------------------------------------

[[vk::binding(0, 0)]] StructuredBuffer<float> mm_x;
[[vk::binding(1, 0)]] ByteAddressBuffer mm_w;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> mm_y;

[shader("compute")]
[numthreads(256, 1, 1)]
void matmul_q4_0(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0 * pc.p1) return;
    uint row = idx / pc.p1;
    uint col = idx % pc.p1;
    uint x_base = row * pc.p2;
    uint w_row = col * pc.p3;
    float acc = 0.0f;

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        uint boff = (w_row + kb) * 18u;
        float d = half_bits_to_float(load_u16_le(mm_w, boff));
        uint kbase = x_base + kb * 32u;
        for (uint j = 0u; j < 16u; ++j) {
            uint packed = load_u8(mm_w, boff + 2u + j);
            int qlo = int(packed & 0x0Fu) - 8;
            int qhi = int(packed >> 4u) - 8;
            acc += mm_x[kbase + j] * (float(qlo) * d);
            acc += mm_x[kbase + 16u + j] * (float(qhi) * d);
        }
    }
    mm_y[idx] = acc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void matmul_q8_0(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0 * pc.p1) return;
    uint row = idx / pc.p1;
    uint col = idx % pc.p1;
    uint x_base = row * pc.p2;
    uint w_row = col * pc.p3;
    float acc = 0.0f;

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        uint boff = (w_row + kb) * 34u;
        float d = half_bits_to_float(load_u16_le(mm_w, boff));
        uint kbase = x_base + kb * 32u;
        for (uint j = 0u; j < 32u; ++j) {
            int q = int(load_u8(mm_w, boff + 2u + j));
            if (q >= 128) q -= 256;
            acc += mm_x[kbase + j] * (float(q) * d);
        }
    }
    mm_y[idx] = acc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void matmul_f16(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0 * pc.p1) return;
    uint row = idx / pc.p1;
    uint col = idx % pc.p1;
    uint x_base = row * pc.p2;
    uint w_base = col * pc.p2 * 2u;
    float acc = 0.0f;

    for (uint k = 0u; k < pc.p2; ++k) {
        float w = half_bits_to_float(load_u16_le(mm_w, w_base + k * 2u));
        acc += mm_x[x_base + k] * w;
    }
    mm_y[idx] = acc;
}

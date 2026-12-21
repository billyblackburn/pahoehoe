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
//
// Q4_0/Q8_0 use a 32x64 output tile per 256-thread workgroup with BK=32
// (one GGML quant block per K step). Each workgroup loads X and dequantized W
// tiles into shared memory once with coalesced row-major reads, then each
// thread accumulates a 2x4 register micro-tile (8 outputs). This reuses each
// loaded X value across 64 output columns and each W value across 32 rows.
// Shared memory: 32*33 floats + 64*33 floats = 12672 bytes (under 16 KB).
// ---------------------------------------------------------------------------

[[vk::binding(0, 0)]] StructuredBuffer<float> mm_x;
[[vk::binding(1, 0)]] ByteAddressBuffer mm_w;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> mm_y;

static const uint GGUF_BM = 32u;
static const uint GGUF_BN = 64u;
static const uint GGUF_BK = 32u;
static const uint GGUF_PAD = 33u;  // +1 float padding avoids shared-memory bank conflicts

groupshared float gguf_x_tile[GGUF_BM * GGUF_PAD];
groupshared float gguf_w_tile[GGUF_BN * GGUF_PAD];

[shader("compute")]
[numthreads(256, 1, 1)]
void matmul_q4_0(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint row0 = (tid >> 4u) * 2u;       // two rows per thread: 0,2,...,30
    uint col0 = (tid & 15u) * 4u;       // four columns per thread: 0,4,...,60
    uint block_row = gid.y * GGUF_BM;
    uint block_col = gid.x * GGUF_BN;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        // Coalesced X tile load: 32 rows x 32 contiguous K values.
        uint kbase = kb * GGUF_BK;
        for (uint t = tid; t < GGUF_BM * GGUF_BK; t += 256u) {
            uint r = t >> 5u;
            uint e = t & 31u;
            uint m = block_row + r;
            float v = 0.0f;
            if (m < pc.p0) v = mm_x[m * pc.p2 + kbase + e];
            gguf_x_tile[r * GGUF_PAD + e] = v;
        }

        // Coalesced W block load + dequantization: 64 rows x one GGML block.
        for (uint t = tid; t < GGUF_BN * GGUF_BK; t += 256u) {
            uint r = t >> 5u;
            uint e = t & 31u;
            uint n = block_col + r;
            float v = 0.0f;
            if (n < pc.p1) {
                uint boff = (n * pc.p3 + kb) * 18u;
                float d = half_bits_to_float(load_u16_le(mm_w, boff));
                uint j = e & 15u;
                uint packed = load_u8(mm_w, boff + 2u + j);
                uint nibble = (e < 16u) ? (packed & 0x0Fu) : (packed >> 4u);
                v = float(int(nibble) - 8) * d;
            }
            gguf_w_tile[r * GGUF_PAD + e] = v;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < GGUF_BK; ++k) {
            float x0 = gguf_x_tile[row0 * GGUF_PAD + k];
            float x1 = gguf_x_tile[(row0 + 1u) * GGUF_PAD + k];
            float w0 = gguf_w_tile[(col0 + 0u) * GGUF_PAD + k];
            float w1 = gguf_w_tile[(col0 + 1u) * GGUF_PAD + k];
            float w2 = gguf_w_tile[(col0 + 2u) * GGUF_PAD + k];
            float w3 = gguf_w_tile[(col0 + 3u) * GGUF_PAD + k];
            a00 = fma(x0, w0, a00); a01 = fma(x0, w1, a01);
            a02 = fma(x0, w2, a02); a03 = fma(x0, w3, a03);
            a10 = fma(x1, w0, a10); a11 = fma(x1, w1, a11);
            a12 = fma(x1, w2, a12); a13 = fma(x1, w3, a13);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint m0 = block_row + row0;
    uint m1 = m0 + 1u;
    uint n0 = block_col + col0;
    if (m0 < pc.p0) {
        uint base = m0 * pc.p1 + n0;
        if (n0 + 0u < pc.p1) mm_y[base + 0u] = a00;
        if (n0 + 1u < pc.p1) mm_y[base + 1u] = a01;
        if (n0 + 2u < pc.p1) mm_y[base + 2u] = a02;
        if (n0 + 3u < pc.p1) mm_y[base + 3u] = a03;
    }
    if (m1 < pc.p0) {
        uint base = m1 * pc.p1 + n0;
        if (n0 + 0u < pc.p1) mm_y[base + 0u] = a10;
        if (n0 + 1u < pc.p1) mm_y[base + 1u] = a11;
        if (n0 + 2u < pc.p1) mm_y[base + 2u] = a12;
        if (n0 + 3u < pc.p1) mm_y[base + 3u] = a13;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void matmul_q8_0(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint row0 = (tid >> 4u) * 2u;
    uint col0 = (tid & 15u) * 4u;
    uint block_row = gid.y * GGUF_BM;
    uint block_col = gid.x * GGUF_BN;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        uint kbase = kb * GGUF_BK;
        for (uint t = tid; t < GGUF_BM * GGUF_BK; t += 256u) {
            uint r = t >> 5u;
            uint e = t & 31u;
            uint m = block_row + r;
            float v = 0.0f;
            if (m < pc.p0) v = mm_x[m * pc.p2 + kbase + e];
            gguf_x_tile[r * GGUF_PAD + e] = v;
        }

        for (uint t = tid; t < GGUF_BN * GGUF_BK; t += 256u) {
            uint r = t >> 5u;
            uint e = t & 31u;
            uint n = block_col + r;
            float v = 0.0f;
            if (n < pc.p1) {
                uint boff = (n * pc.p3 + kb) * 34u;
                float d = half_bits_to_float(load_u16_le(mm_w, boff));
                int q = int(load_u8(mm_w, boff + 2u + e));
                if (q >= 128) q -= 256;
                v = float(q) * d;
            }
            gguf_w_tile[r * GGUF_PAD + e] = v;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < GGUF_BK; ++k) {
            float x0 = gguf_x_tile[row0 * GGUF_PAD + k];
            float x1 = gguf_x_tile[(row0 + 1u) * GGUF_PAD + k];
            float w0 = gguf_w_tile[(col0 + 0u) * GGUF_PAD + k];
            float w1 = gguf_w_tile[(col0 + 1u) * GGUF_PAD + k];
            float w2 = gguf_w_tile[(col0 + 2u) * GGUF_PAD + k];
            float w3 = gguf_w_tile[(col0 + 3u) * GGUF_PAD + k];
            a00 = fma(x0, w0, a00); a01 = fma(x0, w1, a01);
            a02 = fma(x0, w2, a02); a03 = fma(x0, w3, a03);
            a10 = fma(x1, w0, a10); a11 = fma(x1, w1, a11);
            a12 = fma(x1, w2, a12); a13 = fma(x1, w3, a13);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint m0 = block_row + row0;
    uint m1 = m0 + 1u;
    uint n0 = block_col + col0;
    if (m0 < pc.p0) {
        uint base = m0 * pc.p1 + n0;
        if (n0 + 0u < pc.p1) mm_y[base + 0u] = a00;
        if (n0 + 1u < pc.p1) mm_y[base + 1u] = a01;
        if (n0 + 2u < pc.p1) mm_y[base + 2u] = a02;
        if (n0 + 3u < pc.p1) mm_y[base + 3u] = a03;
    }
    if (m1 < pc.p0) {
        uint base = m1 * pc.p1 + n0;
        if (n0 + 0u < pc.p1) mm_y[base + 0u] = a10;
        if (n0 + 1u < pc.p1) mm_y[base + 1u] = a11;
        if (n0 + 2u < pc.p1) mm_y[base + 2u] = a12;
        if (n0 + 3u < pc.p1) mm_y[base + 3u] = a13;
    }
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

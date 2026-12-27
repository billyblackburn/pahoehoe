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

// Fast 2-byte-aligned little-endian u16 load. Safe for even GGML offsets
// (18-byte Q4_0, 34-byte Q8_0, and 2-byte F16); Runtime buffers pad to >= 4 bytes.
uint load_u16_aligned(ByteAddressBuffer buf, uint off) {
    uint w = buf.Load(off & ~3u);
    return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xFFFFu);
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
    float d = f16tof32(load_u16_aligned(dq_raw, base));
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
    float d = f16tof32(load_u16_aligned(dq_raw, base));
    int q = int(load_u8(dq_raw, base + 2u + e));
    if (q >= 128) q -= 256;
    dq_out[idx] = float(q) * d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dequant_f16(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    dq_out[idx] = f16tof32(load_u16_aligned(dq_raw, idx * 2u));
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
// Q4_0/Q8_0/F16 use a 32x64 output tile per 128-thread workgroup with BK=32
// (one GGML quant block per K step). Each thread computes a 4x4 register micro-tile
// (16 outputs) from padded [k][m] and [k][n] shared tiles (13,312 bytes total).
// W blocks are loaded via aligned 32-bit word reads (2 threads per block/row)
// and unpacked with hardware f16tof32.
// ---------------------------------------------------------------------------

[[vk::binding(0, 0)]] StructuredBuffer<float> mm_x;
[[vk::binding(1, 0)]] ByteAddressBuffer mm_w;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> mm_y;

static const uint GGUF_BM = 32u;
static const uint GGUF_BN = 64u;
static const uint GGUF_BK = 32u;

groupshared float gguf_x_tile[GGUF_BK][36];
groupshared float gguf_w_tile[GGUF_BK][68];

void load_x_tile_aligned(uint tid, uint block_row, uint kbase) {
    [unroll]
    for (uint s = 0u; s < 2u; ++s) {
        uint idx4 = tid + s * 128u;
        uint r = idx4 >> 3u;
        uint k0 = (idx4 & 7u) * 4u;
        uint m = block_row + r;
        float4 xv = float4(0.0f);
        if (m < pc.p0) {
            uint p = m * pc.p2 + kbase + k0;
            xv = float4(mm_x[p + 0u], mm_x[p + 1u], mm_x[p + 2u], mm_x[p + 3u]);
        }
        gguf_x_tile[k0 + 0u][r] = xv.x;
        gguf_x_tile[k0 + 1u][r] = xv.y;
        gguf_x_tile[k0 + 2u][r] = xv.z;
        gguf_x_tile[k0 + 3u][r] = xv.w;
    }
}

void store_tile_4x4(uint block_row, uint block_col, uint row0, uint col0,
                    float4 c0, float4 c1, float4 c2, float4 c3) {
    uint m0 = block_row + row0;
    uint n0 = block_col + col0;
    float4 rows[4] = { c0, c1, c2, c3 };
    if (m0 + 3u < pc.p0 && n0 + 3u < pc.p1) {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            uint base = (m0 + i) * pc.p1 + n0;
            mm_y[base + 0u] = rows[i].x;
            mm_y[base + 1u] = rows[i].y;
            mm_y[base + 2u] = rows[i].z;
            mm_y[base + 3u] = rows[i].w;
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            uint m = m0 + i;
            if (m < pc.p0) {
                uint base = m * pc.p1 + n0;
                if (n0 + 0u < pc.p1) mm_y[base + 0u] = rows[i].x;
                if (n0 + 1u < pc.p1) mm_y[base + 1u] = rows[i].y;
                if (n0 + 2u < pc.p1) mm_y[base + 2u] = rows[i].z;
                if (n0 + 3u < pc.p1) mm_y[base + 3u] = rows[i].w;
            }
        }
    }
}

void dot_tile_4x4(uint row0, uint col0,
                  inout float4 c0, inout float4 c1, inout float4 c2, inout float4 c3) {
    [unroll]
    for (uint k = 0u; k < GGUF_BK; ++k) {
        float4 xv = float4(
            gguf_x_tile[k][row0 + 0u],
            gguf_x_tile[k][row0 + 1u],
            gguf_x_tile[k][row0 + 2u],
            gguf_x_tile[k][row0 + 3u]
        );
        float4 wv = float4(
            gguf_w_tile[k][col0 + 0u],
            gguf_w_tile[k][col0 + 1u],
            gguf_w_tile[k][col0 + 2u],
            gguf_w_tile[k][col0 + 3u]
        );
        c0 = fma(float4(xv.x), wv, c0);
        c1 = fma(float4(xv.y), wv, c1);
        c2 = fma(float4(xv.z), wv, c2);
        c3 = fma(float4(xv.w), wv, c3);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void matmul_q4_0(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint ly = tid >> 4u;
    uint lx = tid & 15u;
    uint row0 = ly * 4u;
    uint col0 = lx * 4u;
    uint block_row = gid.y * GGUF_BM;
    uint block_col = gid.x * GGUF_BN;

    uint wr = tid >> 1u;
    uint wh = tid & 1u;
    uint wn = block_col + wr;
    uint w_kbase = wh * 8u;

    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        load_x_tile_aligned(tid, block_row, kb * GGUF_BK);

        if (wn < pc.p1) {
            uint boff = (wn * pc.p3 + kb) * 18u;
            float d = f16tof32(load_u16_aligned(mm_w, boff));
            uint pbase = boff + 2u + w_kbase;
            uint u0, u1;
            if ((pbase & 2u) == 0u) {
                u0 = mm_w.Load(pbase);
                u1 = mm_w.Load(pbase + 4u);
            } else {
                uint a = mm_w.Load(pbase - 2u);
                uint b = mm_w.Load(pbase + 2u);
                uint c = mm_w.Load(pbase + 6u);
                u0 = (a >> 16u) | (b << 16u);
                u1 = (b >> 16u) | (c << 16u);
            }
            [unroll]
            for (uint i = 0u; i < 4u; ++i) {
                uint b0 = (u0 >> (i * 8u)) & 0xFFu;
                gguf_w_tile[w_kbase + i][wr] = float(int(b0 & 0x0Fu) - 8) * d;
                gguf_w_tile[16u + w_kbase + i][wr] = float(int(b0 >> 4u) - 8) * d;
            }
            [unroll]
            for (uint i = 0u; i < 4u; ++i) {
                uint b1 = (u1 >> (i * 8u)) & 0xFFu;
                gguf_w_tile[w_kbase + 4u + i][wr] = float(int(b1 & 0x0Fu) - 8) * d;
                gguf_w_tile[16u + w_kbase + 4u + i][wr] = float(int(b1 >> 4u) - 8) * d;
            }
        } else {
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                gguf_w_tile[w_kbase + i][wr] = 0.0f;
                gguf_w_tile[16u + w_kbase + i][wr] = 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        dot_tile_4x4(row0, col0, c0, c1, c2, c3);
        GroupMemoryBarrierWithGroupSync();
    }

    store_tile_4x4(block_row, block_col, row0, col0, c0, c1, c2, c3);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void matmul_q8_0(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint ly = tid >> 4u;
    uint lx = tid & 15u;
    uint row0 = ly * 4u;
    uint col0 = lx * 4u;
    uint block_row = gid.y * GGUF_BM;
    uint block_col = gid.x * GGUF_BN;

    uint wr = tid >> 1u;
    uint wh = tid & 1u;
    uint wn = block_col + wr;
    uint w_kbase = wh * 16u;

    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);

    for (uint kb = 0u; kb < pc.p3; ++kb) {
        load_x_tile_aligned(tid, block_row, kb * GGUF_BK);

        if (wn < pc.p1) {
            uint boff = (wn * pc.p3 + kb) * 34u;
            float d = f16tof32(load_u16_aligned(mm_w, boff));
            uint pbase = boff + 2u + w_kbase;
            if ((pbase & 2u) == 0u) {
                [unroll]
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint w = mm_w.Load(pbase + wi * 4u);
                    uint k0 = w_kbase + wi * 4u;
                    gguf_w_tile[k0 + 0u][wr] = float(int(w << 24u) >> 24) * d;
                    gguf_w_tile[k0 + 1u][wr] = float(int(w << 16u) >> 24) * d;
                    gguf_w_tile[k0 + 2u][wr] = float(int(w << 8u) >> 24) * d;
                    gguf_w_tile[k0 + 3u][wr] = float(int(w) >> 24) * d;
                }
            } else {
                uint prev = mm_w.Load(pbase - 2u) >> 16u;
                [unroll]
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint cur = mm_w.Load(pbase + 2u + wi * 4u);
                    uint w = prev | (cur << 16u);
                    prev = cur >> 16u;
                    uint k0 = w_kbase + wi * 4u;
                    gguf_w_tile[k0 + 0u][wr] = float(int(w << 24u) >> 24) * d;
                    gguf_w_tile[k0 + 1u][wr] = float(int(w << 16u) >> 24) * d;
                    gguf_w_tile[k0 + 2u][wr] = float(int(w << 8u) >> 24) * d;
                    gguf_w_tile[k0 + 3u][wr] = float(int(w) >> 24) * d;
                }
            }
        } else {
            [unroll]
            for (uint i = 0u; i < 16u; ++i) {
                gguf_w_tile[w_kbase + i][wr] = 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        dot_tile_4x4(row0, col0, c0, c1, c2, c3);
        GroupMemoryBarrierWithGroupSync();
    }

    store_tile_4x4(block_row, block_col, row0, col0, c0, c1, c2, c3);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void matmul_f16(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint ly = tid >> 4u;
    uint lx = tid & 15u;
    uint row0 = ly * 4u;
    uint col0 = lx * 4u;
    uint block_row = gid.y * GGUF_BM;
    uint block_col = gid.x * GGUF_BN;

    uint wr = tid >> 1u;
    uint wh = tid & 1u;
    uint wn = block_col + wr;
    uint w_kbase = wh * 16u;

    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);

    for (uint kbase = 0u; kbase < pc.p2; kbase += GGUF_BK) {
        [unroll]
        for (uint s = 0u; s < 2u; ++s) {
            uint idx4 = tid + s * 128u;
            uint r = idx4 >> 3u;
            uint k0 = (idx4 & 7u) * 4u;
            uint m = block_row + r;
            float4 xv = float4(0.0f);
            if (m < pc.p0) {
                uint p = m * pc.p2 + kbase + k0;
                if (kbase + k0 + 3u < pc.p2) {
                    xv = float4(mm_x[p + 0u], mm_x[p + 1u], mm_x[p + 2u], mm_x[p + 3u]);
                } else {
                    if (kbase + k0 + 0u < pc.p2) xv.x = mm_x[p + 0u];
                    if (kbase + k0 + 1u < pc.p2) xv.y = mm_x[p + 1u];
                    if (kbase + k0 + 2u < pc.p2) xv.z = mm_x[p + 2u];
                    if (kbase + k0 + 3u < pc.p2) xv.w = mm_x[p + 3u];
                }
            }
            gguf_x_tile[k0 + 0u][r] = xv.x;
            gguf_x_tile[k0 + 1u][r] = xv.y;
            gguf_x_tile[k0 + 2u][r] = xv.z;
            gguf_x_tile[k0 + 3u][r] = xv.w;
        }

        if (wn < pc.p1 && kbase + w_kbase + 15u < pc.p2) {
            uint boff = (wn * pc.p2 + kbase + w_kbase) * 2u;
            if ((boff & 2u) == 0u) {
                [unroll]
                for (uint i = 0u; i < 8u; ++i) {
                    uint w = mm_w.Load(boff + i * 4u);
                    gguf_w_tile[w_kbase + i * 2u + 0u][wr] = f16tof32(w & 0xFFFFu);
                    gguf_w_tile[w_kbase + i * 2u + 1u][wr] = f16tof32(w >> 16u);
                }
            } else {
                uint prev = mm_w.Load(boff - 2u) >> 16u;
                [unroll]
                for (uint i = 0u; i < 7u; ++i) {
                    uint cur = mm_w.Load(boff + 2u + i * 4u);
                    gguf_w_tile[w_kbase + i * 2u + 0u][wr] = f16tof32(prev);
                    gguf_w_tile[w_kbase + i * 2u + 1u][wr] = f16tof32(cur & 0xFFFFu);
                    prev = cur >> 16u;
                }
                uint last = mm_w.Load(boff + 30u);
                gguf_w_tile[w_kbase + 14u][wr] = f16tof32(prev);
                gguf_w_tile[w_kbase + 15u][wr] = f16tof32(last & 0xFFFFu);
            }
        } else {
            [unroll]
            for (uint i = 0u; i < 16u; ++i) {
                uint kk = kbase + w_kbase + i;
                float v = 0.0f;
                if (wn < pc.p1 && kk < pc.p2) {
                    v = f16tof32(load_u16_aligned(mm_w, (wn * pc.p2 + kk) * 2u));
                }
                gguf_w_tile[w_kbase + i][wr] = v;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        dot_tile_4x4(row0, col0, c0, c1, c2, c3);
        GroupMemoryBarrierWithGroupSync();
    }

    store_tile_4x4(block_row, block_col, row0, col0, c0, c1, c2, c3);
}

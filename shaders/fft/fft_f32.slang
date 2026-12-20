// fft/fft_f32.slang — cuFFT/VkFFT-style mixed-radix (2/3/4/5) Stockham FFT, Four-Step
// tiled transpose, native half-size RFFT/IRFFT, Bluestein, DCT/DST, and STFT/ISTFT kernels.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 64-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] RWByteAddressBuffer Out;

struct FftPC {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    uint p4;
    uint p5;
    uint p6;
    uint p7;
    float f0;
    float f1;
    float f2;
    float f3;
    int i0;
    int i1;
    int i2;
    int i3;
};

[[vk::push_constant]]
ConstantBuffer<FftPC> pc;

static const float PI     = 3.14159265358979323846f;
static const float TWO_PI = 6.28318530717958647692f;
static const float C3     = -0.5f;
static const float S3     = 0.86602540378443864676f;
static const float C5_1   = 0.30901699437494742410f;
static const float C5_2   = -0.80901699437494742410f;
static const float S5_1   = 0.95105651629515357212f;
static const float S5_2   = 0.58778525229247312917f;

float2 load_c64(ByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load2(idx * 8u));
}

void store_c64(uint idx, float2 v) {
    Out.Store2(idx * 8u, asuint(v));
}

float load_f32(ByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load(idx * 4u));
}

void store_f32(uint idx, float v) {
    Out.Store(idx * 4u, asuint(v));
}

float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

float2 cexp_i(float angle) {
    float s, c;
    sincos(angle, s, c);
    return float2(c, s);
}

uint pad32(uint i) {
    return i + (i >> 5u);
}

uint get_radix(uint stage, uint lo, uint hi) {
    return (stage < 8u) ? ((lo >> (stage * 4u)) & 0xFu) : ((hi >> ((stage - 8u) * 4u)) & 0xFu);
}

// Mixed-radix butterflies (in-place on loaded values x0..x{r-1})
void dft2(inout float2 x0, inout float2 x1) {
    float2 a = x0 + x1;
    float2 b = x0 - x1;
    x0 = a;
    x1 = b;
}

void dft3(inout float2 x0, inout float2 x1, inout float2 x2, float dir) {
    float2 t1 = x1 + x2;
    float2 t2 = x1 - x2;
    float2 y0 = x0 + t1;
    float2 m1 = x0 + C3 * t1;
    float2 m2 = (dir * S3) * float2(-t2.y, t2.x);
    x0 = y0;
    x1 = m1 + m2;
    x2 = m1 - m2;
}

void dft4(inout float2 x0, inout float2 x1, inout float2 x2, inout float2 x3, float dir) {
    float2 t0 = x0 + x2;
    float2 t1 = x0 - x2;
    float2 t2 = x1 + x3;
    float2 t3 = x1 - x3;
    float2 rot = dir * float2(-t3.y, t3.x);
    x0 = t0 + t2;
    x1 = t1 + rot;
    x2 = t0 - t2;
    x3 = t1 - rot;
}

void dft5(
    inout float2 x0,
    inout float2 x1,
    inout float2 x2,
    inout float2 x3,
    inout float2 x4,
    float dir
) {
    float2 s1 = x1 + x4;
    float2 d1 = x1 - x4;
    float2 s2 = x2 + x3;
    float2 d2 = x2 - x3;
    float2 y0 = x0 + s1 + s2;
    float2 a1 = x0 + C5_1 * s1 + C5_2 * s2;
    float2 a2 = x0 + C5_2 * s1 + C5_1 * s2;
    float2 b1 = dir * (S5_1 * d1 + S5_2 * d2);
    float2 b2 = dir * (S5_2 * d1 - S5_1 * d2);
    x0 = y0;
    x1 = a1 + float2(-b1.y, b1.x);
    x4 = a1 - float2(-b1.y, b1.x);
    x2 = a2 + float2(-b2.y, b2.x);
    x3 = a2 - float2(-b2.y, b2.x);
}

// ---------------------------------------------------------------------------
// Tier 1: Single-pass shared-memory mixed-radix Stockham FFT
// ---------------------------------------------------------------------------

groupshared float2 smem256A[264];
groupshared float2 smem256B[264];

[shader("compute")] [numthreads(64, 1, 1)]
void fft_shared_256(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= pc.p0) return;
    uint N = pc.p1;
    uint base = row * N;

    for (uint i = lid.x; i < N; i += 64u) {
        smem256A[pad32(i)] = load_c64(In0, base + i);
    }
    GroupMemoryBarrierWithGroupSync();

    uint buf = 0u;
    uint m = 1u;
    uint stages = pc.p2;
    float dir = pc.f0;

    for (uint s = 0u; s < stages; ++s) {
        uint r = get_radix(s, pc.p3, pc.p4);
        uint n_bf = N / r;
        uint mr = m * r;
        float angle_step = dir * TWO_PI / float(mr);

        for (uint b = lid.x; b < n_bf; b += 64u) {
            uint j = b % m;
            uint k = b / m;
            uint in0 = b;
            uint out0 = j + k * mr;

            float2 x0, x1, x2, x3, x4;
            float2 w = (j == 0u) ? float2(1.0f, 0.0f) : cexp_i(angle_step * float(j));
            if (buf == 0u) {
                x0 = smem256A[pad32(in0)];
                x1 = smem256A[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem256A[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem256A[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem256A[pad32(in0 + 4u * n_bf)];
            } else {
                x0 = smem256B[pad32(in0)];
                x1 = smem256B[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem256B[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem256B[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem256B[pad32(in0 + 4u * n_bf)];
            }
            if (j != 0u) {
                x1 = cmul(x1, w);
                if (r > 2u) { float2 w2 = cmul(w, w); x2 = cmul(x2, w2); }
                if (r > 3u) { float2 w3 = cmul(cmul(w, w), w); x3 = cmul(x3, w3); }
                if (r > 4u) { float2 w2 = cmul(w, w); x4 = cmul(x4, cmul(w2, w2)); }
            }
            if (r == 2u) dft2(x0, x1);
            else if (r == 3u) dft3(x0, x1, x2, dir);
            else if (r == 4u) dft4(x0, x1, x2, x3, dir);
            else dft5(x0, x1, x2, x3, x4, dir);

            if (buf == 0u) {
                smem256B[pad32(out0)] = x0;
                smem256B[pad32(out0 + m)] = x1;
                if (r > 2u) smem256B[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem256B[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem256B[pad32(out0 + 4u * m)] = x4;
            } else {
                smem256A[pad32(out0)] = x0;
                smem256A[pad32(out0 + m)] = x1;
                if (r > 2u) smem256A[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem256A[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem256A[pad32(out0 + 4u * m)] = x4;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        m = mr;
        buf = 1u - buf;
    }

    float scale = pc.f1;
    for (uint i = lid.x; i < N; i += 64u) {
        float2 v = (buf == 0u) ? smem256A[pad32(i)] : smem256B[pad32(i)];
        store_c64(base + i, v * scale);
    }
}

groupshared float2 smem1024A[1056];
groupshared float2 smem1024B[1056];

[shader("compute")] [numthreads(256, 1, 1)]
void fft_shared_1024(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= pc.p0) return;
    uint N = pc.p1;
    uint base = row * N;

    for (uint i = lid.x; i < N; i += 256u) {
        smem1024A[pad32(i)] = load_c64(In0, base + i);
    }
    GroupMemoryBarrierWithGroupSync();

    uint buf = 0u;
    uint m = 1u;
    uint stages = pc.p2;
    float dir = pc.f0;

    for (uint s = 0u; s < stages; ++s) {
        uint r = get_radix(s, pc.p3, pc.p4);
        uint n_bf = N / r;
        uint mr = m * r;
        float angle_step = dir * TWO_PI / float(mr);

        for (uint b = lid.x; b < n_bf; b += 256u) {
            uint j = b % m;
            uint k = b / m;
            uint in0 = b;
            uint out0 = j + k * mr;

            float2 x0, x1, x2, x3, x4;
            float2 w = (j == 0u) ? float2(1.0f, 0.0f) : cexp_i(angle_step * float(j));
            if (buf == 0u) {
                x0 = smem1024A[pad32(in0)];
                x1 = smem1024A[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem1024A[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem1024A[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem1024A[pad32(in0 + 4u * n_bf)];
            } else {
                x0 = smem1024B[pad32(in0)];
                x1 = smem1024B[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem1024B[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem1024B[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem1024B[pad32(in0 + 4u * n_bf)];
            }
            if (j != 0u) {
                x1 = cmul(x1, w);
                if (r > 2u) { float2 w2 = cmul(w, w); x2 = cmul(x2, w2); }
                if (r > 3u) { float2 w3 = cmul(cmul(w, w), w); x3 = cmul(x3, w3); }
                if (r > 4u) { float2 w2 = cmul(w, w); x4 = cmul(x4, cmul(w2, w2)); }
            }
            if (r == 2u) dft2(x0, x1);
            else if (r == 3u) dft3(x0, x1, x2, dir);
            else if (r == 4u) dft4(x0, x1, x2, x3, dir);
            else dft5(x0, x1, x2, x3, x4, dir);

            if (buf == 0u) {
                smem1024B[pad32(out0)] = x0;
                smem1024B[pad32(out0 + m)] = x1;
                if (r > 2u) smem1024B[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem1024B[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem1024B[pad32(out0 + 4u * m)] = x4;
            } else {
                smem1024A[pad32(out0)] = x0;
                smem1024A[pad32(out0 + m)] = x1;
                if (r > 2u) smem1024A[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem1024A[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem1024A[pad32(out0 + 4u * m)] = x4;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        m = mr;
        buf = 1u - buf;
    }

    float scale = pc.f1;
    for (uint i = lid.x; i < N; i += 256u) {
        float2 v = (buf == 0u) ? smem1024A[pad32(i)] : smem1024B[pad32(i)];
        store_c64(base + i, v * scale);
    }
}

// ---------------------------------------------------------------------------
// Tier 2: Global Stockham stage + bank-conflict-free tiled Four-Step transpose
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void fft_stockham_stage(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint m = pc.p2;
    uint r = pc.p3;
    uint n_bf = N / r;
    uint total = batch * n_bf;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / n_bf;
    uint b = idx % n_bf;
    uint base = row * N;
    uint j = b % m;
    uint k = b / m;
    uint mr = m * r;
    uint in0 = base + b;
    uint out0 = base + j + k * mr;
    float dir = pc.f0;
    float scale = pc.f1;

    float2 x0 = load_c64(In0, in0);
    float2 x1 = load_c64(In0, in0 + n_bf);
    float2 x2 = (r > 2u) ? load_c64(In0, in0 + 2u * n_bf) : float2(0.0f, 0.0f);
    float2 x3 = (r > 3u) ? load_c64(In0, in0 + 3u * n_bf) : float2(0.0f, 0.0f);
    float2 x4 = (r > 4u) ? load_c64(In0, in0 + 4u * n_bf) : float2(0.0f, 0.0f);

    if (j != 0u) {
        float2 w = cexp_i(dir * TWO_PI * float(j) / float(mr));
        x1 = cmul(x1, w);
        if (r > 2u) { float2 w2 = cmul(w, w); x2 = cmul(x2, w2); }
        if (r > 3u) { float2 w3 = cmul(cmul(w, w), w); x3 = cmul(x3, w3); }
        if (r > 4u) { float2 w2 = cmul(w, w); x4 = cmul(x4, cmul(w2, w2)); }
    }

    if (r == 2u) dft2(x0, x1);
    else if (r == 3u) dft3(x0, x1, x2, dir);
    else if (r == 4u) dft4(x0, x1, x2, x3, dir);
    else dft5(x0, x1, x2, x3, x4, dir);

    store_c64(out0, x0 * scale);
    store_c64(out0 + m, x1 * scale);
    if (r > 2u) store_c64(out0 + 2u * m, x2 * scale);
    if (r > 3u) store_c64(out0 + 3u * m, x3 * scale);
    if (r > 4u) store_c64(out0 + 4u * m, x4 * scale);
}

groupshared float2 trans_tile[16][17];

[shader("compute")] [numthreads(16, 16, 1)]
void fft_transpose_tiled(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint batch = pc.p0;
    uint H = pc.p1;
    uint W = pc.p2;
    uint apply_twiddle = pc.p3;
    uint b = gid.z;
    if (b >= batch) return;

    uint c = gid.x * 16u + lid.x;
    uint r = gid.y * 16u + lid.y;
    uint base = b * H * W;

    if (r < H && c < W) {
        float2 v = load_c64(In0, base + r * W + c);
        if (apply_twiddle != 0u) {
            float angle = pc.f0 * TWO_PI * (float(r) * (float(c) / float(H * W)));
            v = cmul(v, cexp_i(angle));
        }
        trans_tile[lid.y][lid.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    uint oc = gid.y * 16u + lid.x;
    uint or_ = gid.x * 16u + lid.y;
    if (or_ < W && oc < H) {
        store_c64(base + or_ * H + oc, trans_tile[lid.x][lid.y]);
    }
}

// ---------------------------------------------------------------------------
// Tier 3: Native half-size even RFFT/IRFFT & odd Hermitian expansion
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void rfft_unpack(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint out_len = M + 1u;
    uint total = batch * out_len;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / out_len;
    uint k = idx % out_len;
    uint in_base = row * M;
    float scale = pc.f1;

    if (k == 0u) {
        float2 z0 = load_c64(In0, in_base);
        store_c64(idx, float2((z0.x + z0.y) * scale, 0.0f));
        return;
    }
    if (k == M) {
        float2 z0 = load_c64(In0, in_base);
        store_c64(idx, float2((z0.x - z0.y) * scale, 0.0f));
        return;
    }
    float2 zk = load_c64(In0, in_base + k);
    float2 zm = load_c64(In0, in_base + (M - k));
    float2 E = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);
    float2 O = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));
    float2 W = cexp_i(-PI * float(k) / float(M));
    store_c64(idx, (E + cmul(W, O)) * scale);
}

[shader("compute")] [numthreads(256, 1, 1)]
void irfft_pack(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / M;
    uint k = idx % M;
    uint in_base = row * (M + 1u);

    float2 xk, xm;
    if (k == 0u) {
        xk = float2(load_c64(In0, in_base).x, 0.0f);
        xm = float2(load_c64(In0, in_base + M).x, 0.0f);
    } else {
        xk = load_c64(In0, in_base + k);
        float2 mval = load_c64(In0, in_base + (M - k));
        xm = float2(mval.x, -mval.y);
    }
    float2 E = 0.5f * (xk + xm);
    float2 diff = 0.5f * (xk - xm);
    float2 W = cexp_i(PI * float(k) / float(M));
    float2 O = cmul(W, diff);
    store_c64(idx, E + float2(-O.y, O.x));
}

[shader("compute")] [numthreads(256, 1, 1)]
void irfft_hermitian_expand(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint src_len = pc.p2;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    uint in_base = row * src_len;
    float2 v;
    if (k < src_len) {
        v = load_c64(In0, in_base + k);
        if (k == 0u || ((N & 1u) == 0u && k == (N >> 1u))) {
            v.y = 0.0f;
        }
    } else {
        float2 m = load_c64(In0, in_base + (N - k));
        v = float2(m.x, -m.y);
    }
    store_c64(idx, v);
}

[shader("compute")] [numthreads(256, 1, 1)]
void fft_pad_crop(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint src_n = pc.p1;
    uint dst_n = pc.p2;
    uint mode = pc.p3;  // 0: c64->c64, 1: f32->c64, 2: f32->f32
    uint total = batch * dst_n;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / dst_n;
    uint k = idx % dst_n;
    if (mode == 0u) {
        float2 v = (k < src_n) ? load_c64(In0, row * src_n + k) : float2(0.0f, 0.0f);
        store_c64(idx, v);
    } else if (mode == 1u) {
        float x = (k < src_n) ? load_f32(In0, row * src_n + k) : 0.0f;
        store_c64(idx, float2(x, 0.0f));
    } else {
        float x = (k < src_n) ? load_f32(In0, row * src_n + k) : 0.0f;
        store_f32(idx, x);
    }
}

// ---------------------------------------------------------------------------
// Tier 4: Bluestein chirp-z helpers & pointwise complex multiply
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void bluestein_pre(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = pc.p2;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / M;
    uint k = idx % M;
    float2 v = (k < N) ? cmul(load_c64(In0, row * N + k), load_c64(In1, k)) : float2(0.0f, 0.0f);
    store_c64(idx, v);
}

[shader("compute")] [numthreads(256, 1, 1)]
void bluestein_post(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = pc.p2;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    store_c64(idx, cmul(load_c64(In0, row * M + k), load_c64(In1, k)) * pc.f1);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c64_pointwise_mul(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint bcast = pc.p2;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint b_idx = (bcast != 0u) ? (idx % M) : idx;
    store_c64(idx, cmul(load_c64(In0, idx), load_c64(In1, b_idx)));
}

// ---------------------------------------------------------------------------
// DCT / DST helpers (Types I, II, III, IV)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void dct2_reorder(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    uint half_up = (N + 1u) >> 1u;
    uint src_k = (k < half_up) ? (2u * k) : (2u * (N - 1u - k) + 1u);
    store_f32(idx, load_f32(In0, row * N + src_k));
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct2_post(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint ortho = pc.p2;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    uint spec_len = (N >> 1u) + 1u;
    uint in_base = row * spec_len;
    float2 vk;
    if (k < spec_len) {
        vk = load_c64(In0, in_base + k);
    } else {
        float2 m = load_c64(In0, in_base + (N - k));
        vk = float2(m.x, -m.y);
    }
    float a = PI * float(k) / float(2u * N);
    float s, c;
    sincos(a, s, c);
    float val = 2.0f * (vk.x * c + vk.y * s) * pc.f1;
    if (ortho != 0u) {
        val *= (k == 0u) ? rsqrt(4.0f * float(N)) : rsqrt(2.0f * float(N));
    }
    store_f32(idx, val);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct3_pre(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint ortho = pc.p2;
    uint spec_len = (N >> 1u) + 1u;
    uint total = batch * spec_len;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / spec_len;
    uint k = idx % spec_len;
    uint in_base = row * N;

    float c0 = (ortho != 0u) ? sqrt(float(N)) : 1.0f;
    float ck = (ortho != 0u) ? sqrt(0.5f * float(N)) : 1.0f;
    if (k == 0u) {
        store_c64(idx, float2(c0 * load_f32(In0, in_base), 0.0f));
        return;
    }
    float xk = ck * load_f32(In0, in_base + k);
    float xm = ck * load_f32(In0, in_base + (N - k));
    float2 w = float2(xk, -xm);
    float2 tw = cexp_i(PI * float(k) / float(2u * N));
    float2 z = cmul(w, tw);
    if ((N & 1u) == 0u && k == (N >> 1u)) {
        z.y = 0.0f;
    }
    store_c64(idx, z);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct3_unshuffle(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint n = idx % N;
    uint src_k = ((n & 1u) == 0u) ? (n >> 1u) : (N - 1u - (n >> 1u));
    store_f32(idx, load_f32(In0, row * N + src_k) * pc.f1);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct4_pre(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = 2u * N;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / M;
    uint k = idx % M;
    if (k >= N) {
        store_c64(idx, float2(0.0f, 0.0f));
        return;
    }
    float x = load_f32(In0, row * N + k);
    float2 tw = cexp_i(-PI * float(k) / float(M));
    store_c64(idx, tw * x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct4_post(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = 2u * N;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    float2 vk = load_c64(In0, row * M + k);
    float a = PI * float(2u * k + 1u) / float(4u * N);
    float s, c;
    sincos(a, s, c);
    store_f32(idx, 2.0f * (vk.x * c + vk.y * s) * pc.f1);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dct1_extend(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint L = 2u * (N - 1u);
    uint total = batch * L;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / L;
    uint k = idx % L;
    uint src_k = (k < N) ? k : (L - k);
    store_f32(idx, load_f32(In0, row * N + src_k));
}

[shader("compute")] [numthreads(256, 1, 1)]
void dst1_extend(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint L = 2u * (N + 1u);
    uint total = batch * L;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / L;
    uint k = idx % L;
    float v = 0.0f;
    if (k >= 1u && k <= N) {
        v = load_f32(In0, row * N + (k - 1u));
    } else if (k >= N + 2u) {
        v = -load_f32(In0, row * N + (L - k - 1u));
    }
    store_f32(idx, v);
}

[shader("compute")] [numthreads(256, 1, 1)]
void dst1_extract(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint spec_len = N + 2u;  // rfft length of 2*(N+1) is (N+1) + 1 = N+2
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    // -Im(DFT(odd_ext)[k+1]) = 2 * sum x[n] sin(pi*(n+1)*(k+1)/(N+1))
    store_f32(idx, -load_c64(In0, row * spec_len + (k + 1u)).y * pc.f1);
}

[shader("compute")] [numthreads(256, 1, 1)]
void sign_alt_flip(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    float s = ((k & 1u) != 0u) ? -1.0f : 1.0f;
    store_f32(idx, s * load_f32(In0, row * N + k));
}

// ---------------------------------------------------------------------------
// STFT / ISTFT windowing & deterministic atomic-free overlap-add
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void stft_frame_window(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint sig_len = pc.p1;
    uint nperseg = pc.p2;
    uint hop = pc.p3;
    uint n_frames = pc.p4;
    uint nfft = pc.p5;
    uint total = batch * n_frames * nfft;
    uint idx = tid.x;
    if (idx >= total) return;

    uint j = idx % nfft;
    uint tmp = idx / nfft;
    uint f = tmp % n_frames;
    uint b = tmp / n_frames;

    if (j >= nperseg) {
        store_f32(idx, 0.0f);
        return;
    }
    int src = int(f * hop + j) - pc.i0;
    float val = (src >= 0 && uint(src) < sig_len) ? load_f32(In0, b * sig_len + uint(src)) : 0.0f;
    store_f32(idx, val * load_f32(In1, j));
}

[shader("compute")] [numthreads(256, 1, 1)]
void istft_overlap_add(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint out_len = pc.p1;
    uint nperseg = pc.p2;
    uint hop = pc.p3;
    uint n_frames = pc.p4;
    uint nfft = pc.p5;
    uint total = batch * out_len;
    uint idx = tid.x;
    if (idx >= total) return;

    uint t = idx % out_len;
    uint b = idx / out_len;
    int pos = int(t) + pc.i0;

    // Range of frames f such that 0 <= pos - f*hop < nperseg
    int f_min_raw = pos - int(nperseg) + 1;
    int f_min = (f_min_raw > 0) ? ((f_min_raw + int(hop) - 1) / int(hop)) : 0;
    int f_max = (pos >= 0) ? (pos / int(hop)) : -1;
    if (f_max >= int(n_frames)) f_max = int(n_frames) - 1;

    float num = 0.0f;
    float den = 0.0f;
    uint b_base = b * n_frames * nfft;
    for (int f = f_min; f <= f_max; ++f) {
        uint j = uint(pos - f * int(hop));
        float w = load_f32(In1, j);
        num += load_f32(In0, b_base + uint(f) * nfft + j) * w;
        den += w * w;
    }
    store_f32(idx, (den > 1e-12f) ? (num / den) : 0.0f);
}

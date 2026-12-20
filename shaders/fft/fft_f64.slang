// fft/fft_f64.slang — Capability-gated float64 / complex128 mixed-radix (2/3/4/5) Stockham FFT,
// Four-Step tiled transpose, native half-size RFFT/IRFFT, and Bluestein helpers.
// Uses pure FMA Cody-Waite sincos_f64 (never calls SPIR-V sin/cos on double to avoid Mesa ACO crashes).
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 64-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double2> In0;
[[vk::binding(1, 0)]] StructuredBuffer<double2> In1;
[[vk::binding(2, 0)]] RWStructuredBuffer<double2> Out;

struct FftPC64 {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    uint p4;
    uint p5;
    uint p6;
    uint p7;
    double d0;   // dir (-1.0 or +1.0)
    double d1;   // scale
    int i0;
    int i1;
    int i2;
    int i3;
};

[[vk::push_constant]]
ConstantBuffer<FftPC64> pc;

static const double PI     = 3.14159265358979323846lf;
static const double TWO_PI = 6.28318530717958647692lf;
static const double INV_PI_OVER_2 = 0.63661977236758134308lf;
static const double PI_OVER_2_HI  = 1.57079632673412561417lf;
static const double PI_OVER_2_LO  = 6.07710050650619224932e-11lf;

static const double C3   = -0.5lf;
static const double S3   = 0.86602540378443864676lf;
static const double C5_1 = 0.30901699437494742410lf;
static const double C5_2 = -0.80901699437494742410lf;
static const double S5_1 = 0.95105651629515357212lf;
static const double S5_2 = 0.58778525229247312917lf;

void sincos_f64(double x, out double s, out double c) {
    double q = floor(x * INV_PI_OVER_2 + 0.5lf);
    double r = (x - q * PI_OVER_2_HI) - q * PI_OVER_2_LO;
    double r2 = r * r;

    // Sin Taylor (degree 15): r * (1 - r^2/3! + ... - r^14/15!)
    double sp = -7.64716373181981647590e-13lf;
    sp = sp * r2 + 1.60590438368216145994e-10lf;
    sp = sp * r2 - 2.50521083854417187751e-08lf;
    sp = sp * r2 + 2.75573192239858906526e-06lf;
    sp = sp * r2 - 1.98412698412698412698e-04lf;
    sp = sp * r2 + 8.33333333333333333333e-03lf;
    sp = sp * r2 - 1.66666666666666666667e-01lf;
    double sr = r + r * (r2 * sp);

    // Cos Taylor (degree 14): 1 - r^2/2! + ... - r^14/14!
    double cp = -1.14707455977297247139e-11lf;
    cp = cp * r2 + 2.08767569878680989792e-09lf;
    cp = cp * r2 - 2.75573192239858906526e-07lf;
    cp = cp * r2 + 2.48015873015873015873e-05lf;
    cp = cp * r2 - 1.38888888888888888889e-03lf;
    cp = cp * r2 + 4.16666666666666666667e-02lf;
    cp = cp * r2 - 0.5lf;
    double cr = 1.0lf + r2 * cp;

    int quad = int(q) & 3;
    if (quad == 0) {
        s = sr;
        c = cr;
    } else if (quad == 1) {
        s = cr;
        c = -sr;
    } else if (quad == 2) {
        s = -sr;
        c = -cr;
    } else {
        s = -cr;
        c = sr;
    }
}

double2 cmul64(double2 a, double2 b) {
    return double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

double2 cexp_i64(double angle) {
    double s, c;
    sincos_f64(angle, s, c);
    return double2(c, s);
}

uint pad32(uint i) {
    return i + (i >> 5u);
}

uint get_radix(uint stage, uint lo, uint hi) {
    return (stage < 8u) ? ((lo >> (stage * 4u)) & 0xFu) : ((hi >> ((stage - 8u) * 4u)) & 0xFu);
}

void dft2_64(inout double2 x0, inout double2 x1) {
    double2 a = x0 + x1;
    double2 b = x0 - x1;
    x0 = a;
    x1 = b;
}

void dft3_64(inout double2 x0, inout double2 x1, inout double2 x2, double dir) {
    double2 t1 = x1 + x2;
    double2 t2 = x1 - x2;
    double2 y0 = x0 + t1;
    double2 m1 = x0 + C3 * t1;
    double2 m2 = (dir * S3) * double2(-t2.y, t2.x);
    x0 = y0;
    x1 = m1 + m2;
    x2 = m1 - m2;
}

void dft4_64(inout double2 x0, inout double2 x1, inout double2 x2, inout double2 x3, double dir) {
    double2 t0 = x0 + x2;
    double2 t1 = x0 - x2;
    double2 t2 = x1 + x3;
    double2 t3 = x1 - x3;
    double2 rot = dir * double2(-t3.y, t3.x);
    x0 = t0 + t2;
    x1 = t1 + rot;
    x2 = t0 - t2;
    x3 = t1 - rot;
}

void dft5_64(
    inout double2 x0,
    inout double2 x1,
    inout double2 x2,
    inout double2 x3,
    inout double2 x4,
    double dir
) {
    double2 s1 = x1 + x4;
    double2 d1 = x1 - x4;
    double2 s2 = x2 + x3;
    double2 d2 = x2 - x3;
    double2 y0 = x0 + s1 + s2;
    double2 a1 = x0 + C5_1 * s1 + C5_2 * s2;
    double2 a2 = x0 + C5_2 * s1 + C5_1 * s2;
    double2 b1 = dir * (S5_1 * d1 + S5_2 * d2);
    double2 b2 = dir * (S5_2 * d1 - S5_1 * d2);
    x0 = y0;
    x1 = a1 + double2(-b1.y, b1.x);
    x4 = a1 - double2(-b1.y, b1.x);
    x2 = a2 + double2(-b2.y, b2.x);
    x3 = a2 - double2(-b2.y, b2.x);
}

groupshared double2 smem512A[528];
groupshared double2 smem512B[528];

[shader("compute")] [numthreads(128, 1, 1)]
void fft_shared_512_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= pc.p0) return;
    uint N = pc.p1;
    uint base = row * N;

    for (uint i = lid.x; i < N; i += 128u) {
        smem512A[pad32(i)] = In0[base + i];
    }
    GroupMemoryBarrierWithGroupSync();

    uint buf = 0u;
    uint m = 1u;
    uint stages = pc.p2;
    double dir = pc.d0;

    for (uint s = 0u; s < stages; ++s) {
        uint r = get_radix(s, pc.p3, pc.p4);
        uint n_bf = N / r;
        uint mr = m * r;
        double angle_step = dir * TWO_PI / double(mr);

        for (uint b = lid.x; b < n_bf; b += 128u) {
            uint j = b % m;
            uint k = b / m;
            uint in0 = b;
            uint out0 = j + k * mr;

            double2 x0, x1, x2, x3, x4;
            double2 w = (j == 0u) ? double2(1.0, 0.0) : cexp_i64(angle_step * double(j));
            if (buf == 0u) {
                x0 = smem512A[pad32(in0)];
                x1 = smem512A[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem512A[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem512A[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem512A[pad32(in0 + 4u * n_bf)];
            } else {
                x0 = smem512B[pad32(in0)];
                x1 = smem512B[pad32(in0 + n_bf)];
                if (r > 2u) x2 = smem512B[pad32(in0 + 2u * n_bf)];
                if (r > 3u) x3 = smem512B[pad32(in0 + 3u * n_bf)];
                if (r > 4u) x4 = smem512B[pad32(in0 + 4u * n_bf)];
            }
            if (j != 0u) {
                x1 = cmul64(x1, w);
                if (r > 2u) { double2 w2 = cmul64(w, w); x2 = cmul64(x2, w2); }
                if (r > 3u) { double2 w3 = cmul64(cmul64(w, w), w); x3 = cmul64(x3, w3); }
                if (r > 4u) { double2 w2 = cmul64(w, w); x4 = cmul64(x4, cmul64(w2, w2)); }
            }
            if (r == 2u) dft2_64(x0, x1);
            else if (r == 3u) dft3_64(x0, x1, x2, dir);
            else if (r == 4u) dft4_64(x0, x1, x2, x3, dir);
            else dft5_64(x0, x1, x2, x3, x4, dir);

            if (buf == 0u) {
                smem512B[pad32(out0)] = x0;
                smem512B[pad32(out0 + m)] = x1;
                if (r > 2u) smem512B[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem512B[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem512B[pad32(out0 + 4u * m)] = x4;
            } else {
                smem512A[pad32(out0)] = x0;
                smem512A[pad32(out0 + m)] = x1;
                if (r > 2u) smem512A[pad32(out0 + 2u * m)] = x2;
                if (r > 3u) smem512A[pad32(out0 + 3u * m)] = x3;
                if (r > 4u) smem512A[pad32(out0 + 4u * m)] = x4;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        m = mr;
        buf = 1u - buf;
    }

    double scale = pc.d1;
    for (uint i = lid.x; i < N; i += 128u) {
        double2 v = (buf == 0u) ? smem512A[pad32(i)] : smem512B[pad32(i)];
        Out[base + i] = v * scale;
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void fft_stockham_stage_f64(uint3 tid : SV_DispatchThreadID) {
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
    double dir = pc.d0;
    double scale = pc.d1;

    double2 x0 = In0[in0];
    double2 x1 = In0[in0 + n_bf];
    double2 x2 = (r > 2u) ? In0[in0 + 2u * n_bf] : double2(0.0, 0.0);
    double2 x3 = (r > 3u) ? In0[in0 + 3u * n_bf] : double2(0.0, 0.0);
    double2 x4 = (r > 4u) ? In0[in0 + 4u * n_bf] : double2(0.0, 0.0);

    if (j != 0u) {
        double2 w = cexp_i64(dir * TWO_PI * double(j) / double(mr));
        x1 = cmul64(x1, w);
        if (r > 2u) { double2 w2 = cmul64(w, w); x2 = cmul64(x2, w2); }
        if (r > 3u) { double2 w3 = cmul64(cmul64(w, w), w); x3 = cmul64(x3, w3); }
        if (r > 4u) { double2 w2 = cmul64(w, w); x4 = cmul64(x4, cmul64(w2, w2)); }
    }

    if (r == 2u) dft2_64(x0, x1);
    else if (r == 3u) dft3_64(x0, x1, x2, dir);
    else if (r == 4u) dft4_64(x0, x1, x2, x3, dir);
    else dft5_64(x0, x1, x2, x3, x4, dir);

    Out[out0] = x0 * scale;
    Out[out0 + m] = x1 * scale;
    if (r > 2u) Out[out0 + 2u * m] = x2 * scale;
    if (r > 3u) Out[out0 + 3u * m] = x3 * scale;
    if (r > 4u) Out[out0 + 4u * m] = x4 * scale;
}

groupshared double2 trans_tile64[16][17];

[shader("compute")] [numthreads(16, 16, 1)]
void fft_transpose_tiled_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
        double2 v = In0[base + r * W + c];
        if (apply_twiddle != 0u) {
            double angle = pc.d0 * TWO_PI * (double(r) * double(c)) / (double(H) * double(W));
            v = cmul64(v, cexp_i64(angle));
        }
        trans_tile64[lid.y][lid.x] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    uint oc = gid.y * 16u + lid.x;
    uint or_ = gid.x * 16u + lid.y;
    if (or_ < W && oc < H) {
        Out[base + or_ * H + oc] = trans_tile64[lid.x][lid.y];
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rfft_unpack_f64(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint out_len = M + 1u;
    uint total = batch * out_len;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / out_len;
    uint k = idx % out_len;
    uint in_base = row * M;
    double scale = pc.d1;

    if (k == 0u) {
        double2 z0 = In0[in_base];
        Out[idx] = double2((z0.x + z0.y) * scale, 0.0);
        return;
    }
    if (k == M) {
        double2 z0 = In0[in_base];
        Out[idx] = double2((z0.x - z0.y) * scale, 0.0);
        return;
    }
    double2 zk = In0[in_base + k];
    double2 zm = In0[in_base + (M - k)];
    double2 E = 0.5 * double2(zk.x + zm.x, zk.y - zm.y);
    double2 O = 0.5 * double2(zk.y + zm.y, -(zk.x - zm.x));
    double2 W = cexp_i64(-PI * double(k) / double(M));
    Out[idx] = (E + cmul64(W, O)) * scale;
}

[shader("compute")] [numthreads(256, 1, 1)]
void irfft_pack_f64(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / M;
    uint k = idx % M;
    uint in_base = row * (M + 1u);

    double2 xk, xm;
    if (k == 0u) {
        xk = double2(In0[in_base].x, 0.0);
        xm = double2(In0[in_base + M].x, 0.0);
    } else {
        xk = In0[in_base + k];
        double2 mval = In0[in_base + (M - k)];
        xm = double2(mval.x, -mval.y);
    }
    double2 E = 0.5 * (xk + xm);
    double2 diff = 0.5 * (xk - xm);
    double2 W = cexp_i64(PI * double(k) / double(M));
    double2 O = cmul64(W, diff);
    Out[idx] = E + double2(-O.y, O.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void irfft_hermitian_expand_f64(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint src_len = pc.p2;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    uint in_base = row * src_len;
    double2 v;
    if (k < src_len) {
        v = In0[in_base + k];
        if (k == 0u || ((N & 1u) == 0u && k == (N >> 1u))) {
            v.y = 0.0;
        }
    } else {
        double2 m = In0[in_base + (N - k)];
        v = double2(m.x, -m.y);
    }
    Out[idx] = v;
}

[shader("compute")] [numthreads(256, 1, 1)]
void fft_pad_crop_c128(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint src_n = pc.p1;
    uint dst_n = pc.p2;
    uint total = batch * dst_n;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / dst_n;
    uint k = idx % dst_n;
    Out[idx] = (k < src_n) ? In0[row * src_n + k] : double2(0.0, 0.0);
}

[shader("compute")] [numthreads(256, 1, 1)]
void bluestein_pre_f64(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = pc.p2;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / M;
    uint k = idx % M;
    Out[idx] = (k < N) ? cmul64(In0[row * N + k], In1[k]) : double2(0.0, 0.0);
}

[shader("compute")] [numthreads(256, 1, 1)]
void bluestein_post_f64(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint N = pc.p1;
    uint M = pc.p2;
    uint total = batch * N;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / N;
    uint k = idx % N;
    Out[idx] = cmul64(In0[row * M + k], In1[k]) * pc.d1;
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_pointwise_mul(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint M = pc.p1;
    uint bcast = pc.p2;
    uint total = batch * M;
    uint idx = tid.x;
    if (idx >= total) return;

    uint b_idx = (bcast != 0u) ? (idx % M) : idx;
    Out[idx] = cmul64(In0[idx], In1[b_idx]);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_conj(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.p0;
    uint idx = tid.x;
    if (idx >= total) return;
    double2 v = In0[idx];
    Out[idx] = double2(v.x, -v.y);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_copy(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.p0;
    uint idx = tid.x;
    if (idx >= total) return;
    Out[idx] = In0[idx];
}

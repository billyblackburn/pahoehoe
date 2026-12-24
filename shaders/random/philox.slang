// shaders/random/philox.slang — Counter-based Philox4x32-10 GPU RNG (pure 32-bit uint, no shaderInt64).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 48-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] RWByteAddressBuffer Out0;

struct RngPC {
    uint n;
    uint key0;
    uint key1;
    uint ctr_lo;
    uint ctr_hi;
    uint flags;
    float p0;
    float p1;
    int i0;
    int i1;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<RngPC> pc;

static const float RNG_TWO_PI = 6.28318530717958647692f;
static const float RNG_INV_2P24 = 1.0f / 16777216.0f;

static void mulhilo32(uint a, uint b, out uint hi, out uint lo) {
    uint a0 = a & 0xFFFFu;
    uint a1 = a >> 16u;
    uint b0 = b & 0xFFFFu;
    uint b1 = b >> 16u;
    uint p0 = a0 * b0;
    uint p1 = a0 * b1;
    uint p2 = a1 * b0;
    uint p3 = a1 * b1;
    uint mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    lo = (p0 & 0xFFFFu) | (mid << 16u);
    hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
}

static uint4 philox4x32_10(uint4 ctr, uint2 key) {
    static const uint M0 = 0xD2511F53u;
    static const uint M1 = 0xCD9E8D57u;
    static const uint W0 = 0x9E3779B9u;
    static const uint W1 = 0xBB67AE85u;
    [unroll]
    for (uint r = 0u; r < 10u; ++r) {
        uint hi0, lo0, hi1, lo1;
        mulhilo32(M0, ctr.x, hi0, lo0);
        mulhilo32(M1, ctr.z, hi1, lo1);
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

static void add64(uint lo, uint hi, uint inc, out uint out_lo, out uint out_hi) {
    out_lo = lo + inc;
    out_hi = hi + ((out_lo < lo) ? 1u : 0u);
}

static float u32_to_f32_01(uint u) {
    return float(u >> 8u) * RNG_INV_2P24;
}

static float u32_to_f32_open01(uint u) {
    return (float(u >> 8u) + 0.5f) * RNG_INV_2P24;
}

static float lgamma_f32(float x) {
    float acc = 0.0f;
    while (x < 10.0f) {
        acc -= log(x);
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    return acc + 0.91893853320467274f + (x - 0.5f) * log(x) - x
         + inv * (1.0f / 12.0f + inv2 * (-1.0f / 360.0f + inv2 * (1.0f / 1260.0f)));
}

static uint4 draw4(uint thread_id) {
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, thread_id, clo, chi);
    return philox4x32_10(uint4(clo, chi, 0u, 0u), uint2(pc.key0, pc.key1));
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_uniform_f32(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    float span = pc.p1 - pc.p0;
    uint vals[4] = { r.x, r.y, r.z, r.w };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            Out0.Store(idx * 4u, asuint(pc.p0 + span * u32_to_f32_01(vals[k])));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_normal_f32(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    float mag0 = sqrt(-2.0f * log(u32_to_f32_open01(r.x)));
    float ang0 = RNG_TWO_PI * u32_to_f32_01(r.y);
    float mag1 = sqrt(-2.0f * log(u32_to_f32_open01(r.z)));
    float ang1 = RNG_TWO_PI * u32_to_f32_01(r.w);
    float zs[4] = { mag0 * cos(ang0), mag0 * sin(ang0), mag1 * cos(ang1), mag1 * sin(ang1) };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            Out0.Store(idx * 4u, asuint(pc.p0 + pc.p1 * zs[k]));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_integers_i32(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    uint span = uint(pc.i1 - pc.i0);
    uint vals[4] = { r.x, r.y, r.z, r.w };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            uint hi, lo;
            mulhilo32(vals[k], span, hi, lo);
            Out0.Store(idx * 4u, asuint(pc.i0 + int(hi)));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_bernoulli_bool(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    uint vals[4] = { r.x, r.y, r.z, r.w };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            Out0.Store(idx * 4u, (u32_to_f32_01(vals[k]) < pc.p0) ? 1u : 0u);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_exponential_f32(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    uint vals[4] = { r.x, r.y, r.z, r.w };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            float u = u32_to_f32_01(vals[k]);
            Out0.Store(idx * 4u, asuint(-pc.p0 * log(1.0f - u)));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_dropout_f32(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    uint vals[4] = { r.x, r.y, r.z, r.w };
    float drop_p = pc.p0;
    float inv_keep = pc.p1;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            float x = asfloat(In0.Load(idx * 4u));
            float keep = (u32_to_f32_01(vals[k]) >= drop_p) ? inv_keep : 0.0f;
            Out0.Store(idx * 4u, asuint(x * keep));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void rng_u32_keys(uint3 tid : SV_DispatchThreadID) {
    uint base = tid.x * 4u;
    if (base >= pc.n) return;
    uint4 r = draw4(tid.x);
    uint vals[4] = { r.x, r.y, r.z, r.w };
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k;
        if (idx < pc.n) {
            Out0.Store(idx * 4u, vals[k]);
        }
    }
}

// Marsaglia-Tsang Gamma (alpha >= 1) + Ahrens-Dieter boost (0 < alpha < 1).
[shader("compute")] [numthreads(256, 1, 1)]
void rng_gamma_f32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.n) return;
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, idx, clo, chi);
    uint2 key = uint2(pc.key0, pc.key1);

    float alpha = pc.p0;
    float scale = pc.p1;
    bool boost = (alpha < 1.0f);
    float a = boost ? (alpha + 1.0f) : alpha;
    float d = a - (1.0f / 3.0f);
    float c = 1.0f / sqrt(9.0f * d);

    float sample_val = 0.0f;
    uint sub = 0u;
    for (uint it = 0u; it < 1024u; ++it) {
        uint4 r = philox4x32_10(uint4(clo, chi, sub++, 0u), key);
        float z = sqrt(-2.0f * log(u32_to_f32_open01(r.x))) * cos(RNG_TWO_PI * u32_to_f32_01(r.y));
        float v = 1.0f + c * z;
        if (v > 0.0f) {
            v = v * v * v;
            float u = u32_to_f32_open01(r.z);
            float z2 = z * z;
            if (log(u) < 0.5f * z2 + d - d * v + d * log(v)) {
                sample_val = d * v;
                break;
            }
        }
    }
    if (boost) {
        uint4 rb = philox4x32_10(uint4(clo, chi, sub, 1u), key);
        float ub = u32_to_f32_open01(rb.x);
        sample_val *= pow(ub, 1.0f / alpha);
    }
    Out0.Store(idx * 4u, asuint(sample_val * scale));
}

// Poisson: Knuth (lam < 30) and Hoermann PTRS (lam >= 30).
[shader("compute")] [numthreads(256, 1, 1)]
void rng_poisson_i32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.n) return;
    float lam = pc.p0;
    if (lam <= 0.0f) {
        Out0.Store(idx * 4u, 0u);
        return;
    }
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, idx, clo, chi);
    uint2 key = uint2(pc.key0, pc.key1);

    if (lam < 30.0f) {
        float L = exp(-lam);
        float p = 1.0f;
        int k = 0;
        uint sub = 0u;
        uint4 r = uint4(0u);
        for (uint it = 0u; it < 256u; ++it) {
            uint lane = it & 3u;
            if (lane == 0u) r = philox4x32_10(uint4(clo, chi, sub++, 0u), key);
            uint word = (lane == 0u) ? r.x : ((lane == 1u) ? r.y : ((lane == 2u) ? r.z : r.w));
            p *= u32_to_f32_open01(word);
            if (p <= L) break;
            k += 1;
        }
        Out0.Store(idx * 4u, asuint(k));
        return;
    }

    float slam = sqrt(lam);
    float loglam = log(lam);
    float b = 0.931f + 2.53f * slam;
    float a = -0.059f + 0.02483f * b;
    float invalpha = 1.1239f + 1.1328f / (b - 3.4f);
    float vr = 0.9277f - 3.6224f / (b - 2.0f);
    int res = int(lam);
    for (uint it = 0u; it < 1024u; ++it) {
        uint4 r = philox4x32_10(uint4(clo, chi, it, 0u), key);
        float u = u32_to_f32_01(r.x) - 0.5f;
        float v = u32_to_f32_open01(r.y);
        float us = 0.5f - abs(u);
        if (us <= 0.0f) continue;
        float kf = floor((2.0f * a / us + b) * u + lam + 0.43f);
        if (us >= 0.07f && v <= vr && kf >= 0.0f) {
            res = int(kf);
            break;
        }
        if (kf < 0.0f || (us < 0.013f && v > us)) continue;
        if (log(v * invalpha / (a / (us * us) + b)) <= -lam + kf * loglam - lgamma_f32(kf + 1.0f)) {
            res = int(kf);
            break;
        }
    }
    Out0.Store(idx * 4u, asuint(res));
}

// Binomial: inversion loop (n * q < 10) and Hoermann BTRS (n * q >= 10).
[shader("compute")] [numthreads(256, 1, 1)]
void rng_binomial_i32(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.n) return;
    int nt = pc.i0;
    float p_in = pc.p0;
    if (nt <= 0 || p_in <= 0.0f) {
        Out0.Store(idx * 4u, 0u);
        return;
    }
    if (p_in >= 1.0f) {
        Out0.Store(idx * 4u, asuint(nt));
        return;
    }
    bool flip = p_in > 0.5f;
    float p = flip ? (1.0f - p_in) : p_in;
    float q = 1.0f - p;
    uint clo, chi;
    add64(pc.ctr_lo, pc.ctr_hi, idx, clo, chi);
    uint2 key = uint2(pc.key0, pc.key1);

    int k = 0;
    float np = float(nt) * p;
    if (np < 10.0f) {
        // Inverse CDF scan for small np (fast, exact, capped by nt).
        float qn = exp(float(nt) * log(q));
        float r_pq = p / q;
        float g_val = r_pq * float(nt + 1);
        uint4 r = philox4x32_10(uint4(clo, chi, 0u, 0u), key);
        float u = u32_to_f32_01(r.x);
        float prob = qn;
        float cdf = prob;
        int limit = min(nt, 512);
        while (k < limit && u > cdf) {
            k += 1;
            prob *= (g_val / float(k)) - r_pq;
            cdf += prob;
        }
    } else {
        float spq = sqrt(np * q);
        float b = 1.15f + 2.53f * spq;
        float a = -0.0873f + 0.0248f * b + 0.01f * p;
        float c = np + 0.5f;
        float vr = 0.92f - 4.2f / b;
        float alpha = (2.83f + 5.1f / b) * spq;
        float lr = log(p / q);
        float m = floor(float(nt + 1) * p);
        float lg_base = lgamma_f32(m + 1.0f) + lgamma_f32(float(nt) - m + 1.0f);
        k = int(m);
        for (uint it = 0u; it < 1024u; ++it) {
            uint4 r = philox4x32_10(uint4(clo, chi, it, 0u), key);
            float u = u32_to_f32_01(r.x) - 0.5f;
            float v = u32_to_f32_open01(r.y);
            float us = 0.5f - abs(u);
            if (us <= 0.0f) continue;
            float kf = floor((2.0f * a / us + b) * u + c);
            if (kf < 0.0f || kf > float(nt)) continue;
            if (us >= 0.07f && v <= vr) {
                k = int(kf);
                break;
            }
            float rhs = lg_base - lgamma_f32(kf + 1.0f) - lgamma_f32(float(nt) - kf + 1.0f) + (kf - m) * lr;
            if (log(v * alpha / (a / (us * us) + b)) <= rhs) {
                k = int(kf);
                break;
            }
        }
    }
    Out0.Store(idx * 4u, asuint(flip ? (nt - k) : k));
}

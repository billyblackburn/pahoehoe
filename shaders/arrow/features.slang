// shaders/arrow/features.slang
// GPU feature transformation kernels over Arrow (values, validity) buffers:
// - Numeric imputation & affine scaling (StandardScaler, MinMaxScaler, NumericImputer)
// - Clipping (Clipper)
// - Log1p (with native double-precision range reduction, no Float64 GLSL.std.450 needed)
// - Missing indicator (validity bitmap -> float32 0.0/1.0)
// - Stable hash bucketing (uint64 FNV-1a -> int32 bucket index)

struct FeatPush {
    uint n;
    uint has_v;
    uint flags;
    uint param_u;
};

[[vk::push_constant]] ConstantBuffer<FeatPush> pc;

bool bit_valid(StructuredBuffer<uint> bitmap, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bitmap[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

// High-precision natural log(y) for y > 0 in IEEE-754 double (~1e-14 accuracy)
double log_f64(double y) {
    // Extract exponent k and mantissa m in [1, 2)
    uint64_t bits = bit_cast<uint64_t>(y);
    int64_t exp_raw = int64_t((bits >> 52u) & uint64_t(0x7FFULL)) - int64_t(1023);
    uint64_t m_bits = (bits & uint64_t(0x000FFFFFFFFFFFFFULL)) | (uint64_t(1023ULL) << 52u);
    double m = bit_cast<double>(m_bits);
    // Reduce m into [sqrt(0.5), sqrt(2)] for rapid convergence
    if (m > 1.4142135623730951L) {
        m *= 0.5L;
        exp_raw += int64_t(1);
    }
    // log(m) = 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9 + t^11/11), t = (m - 1)/(m + 1)
    double t = (m - 1.0L) / (m + 1.0L);
    double t2 = t * t;
    double poly = t * (1.0L + t2 * (
        0.33333333333333333L + t2 * (
            0.2L + t2 * (
                0.14285714285714285L + t2 * (
                    0.1111111111111111L + t2 * (
                        0.09090909090909091L + t2 * (
                            0.07692307692307693L + t2 * 0.06666666666666667L
                        )
                    )
                )
            )
        )
    ));
    return 2.0L * poly + double(exp_raw) * 0.6931471805599453L;
}

// ===========================================================================
// 1. Impute & Affine Scale: out = (x - offset) * inv_scale
//    params[0]=offset, params[1]=inv_scale, params[2]=fill_val
//    flags: bit0 = impute_nulls, bit1 = clamp_01
//    Bindings: 0=x, 1=v, 2=params_d[4], 3=out
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<float> in_f32;
[[vk::binding(0, 0)]] StructuredBuffer<double> in_f64;
[[vk::binding(0, 0)]] StructuredBuffer<int> in_i32;
[[vk::binding(0, 0)]] StructuredBuffer<int64_t> in_i64;
[[vk::binding(0, 0)]] StructuredBuffer<uint> in_u32;
[[vk::binding(1, 0)]] StructuredBuffer<uint> in_v;
[[vk::binding(2, 0)]] StructuredBuffer<double> params_d;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> out_f32;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> out_f64;

double apply_affine(double x, bool valid) {
    bool impute = (pc.flags & 1u) != 0u;
    bool clamp01 = (pc.flags & 2u) != 0u;
    if (!valid) {
        if (!impute) return 0.0L;
        x = params_d[2];
    }
    double y = (x - params_d[0]) * params_d[1];
    if (clamp01) {
        if (y < 0.0L) y = 0.0L;
        if (y > 1.0L) y = 1.0L;
    }
    return y;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void affine_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool v = bit_valid(in_v, pc.has_v, i);
    out_f32[i] = float(apply_affine(v ? double(in_f32[i]) : 0.0L, v));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void affine_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool v = bit_valid(in_v, pc.has_v, i);
    out_f64[i] = apply_affine(v ? in_f64[i] : 0.0L, v);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void affine_i32_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool v = bit_valid(in_v, pc.has_v, i);
    out_f64[i] = apply_affine(v ? double(in_i32[i]) : 0.0L, v);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void affine_i64_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool v = bit_valid(in_v, pc.has_v, i);
    out_f64[i] = apply_affine(v ? double(in_i64[i]) : 0.0L, v);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void affine_u32_to_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool v = bit_valid(in_v, pc.has_v, i);
    out_f64[i] = apply_affine(v ? double(in_u32[i]) : 0.0L, v);
}

// ===========================================================================
// 2. Clipping: params_d[0]=lo, params_d[1]=hi; flags: bit0=has_lo, bit1=has_hi
// ===========================================================================
double apply_clip(double x) {
    if ((pc.flags & 1u) != 0u && x < params_d[0]) x = params_d[0];
    if ((pc.flags & 2u) != 0u && x > params_d[1]) x = params_d[1];
    return x;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clip_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(in_v, pc.has_v, i)) { out_f32[i] = 0.0f; return; }
    out_f32[i] = float(apply_clip(double(in_f32[i])));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clip_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(in_v, pc.has_v, i)) { out_f64[i] = 0.0L; return; }
    out_f64[i] = apply_clip(in_f64[i]);
}

// ===========================================================================
// 3. Log1p: flags bit0 = clip_zero (clamp negative to 0 before log1p)
//    Bindings: 0=x, 1=v, 2=out
// ===========================================================================
[[vk::binding(2, 0)]] RWStructuredBuffer<float> log_out_f32;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> log_out_f64;

[shader("compute")]
[numthreads(256, 1, 1)]
void log1p_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(in_v, pc.has_v, i)) { log_out_f32[i] = 0.0f; return; }
    double x = double(in_f32[i]);
    if ((pc.flags & 1u) != 0u && x < 0.0L) x = 0.0L;
    log_out_f32[i] = float(log_f64(1.0L + x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void log1p_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(in_v, pc.has_v, i)) { log_out_f64[i] = 0.0L; return; }
    double x = in_f64[i];
    if ((pc.flags & 1u) != 0u && x < 0.0L) x = 0.0L;
    log_out_f64[i] = log_f64(1.0L + x);
}

// ===========================================================================
// 4. Missing indicator: validity bitmap -> float32 (1.0 if null else 0.0)
//    Bindings: 0=v, 1=out_f32
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<uint> ind_v;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> ind_out_f32;

[shader("compute")]
[numthreads(256, 1, 1)]
void missing_indicator_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    bool valid = bit_valid(ind_v, pc.has_v, i);
    ind_out_f32[i] = valid ? 0.0f : 1.0f;
}

// ===========================================================================
// 5. Hash bucketing: uint64 FNV-1a hash -> int32 bucket in [0, param_u)
//    Bindings: 0=hash_u64, 1=v, 2=out_i32
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<uint64_t> in_hash_u64;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> out_bucket_i32;

[shader("compute")]
[numthreads(256, 1, 1)]
void hash_bucket_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(in_v, pc.has_v, i)) { out_bucket_i32[i] = 0; return; }
    uint64_t nb = uint64_t(max(pc.param_u, 1u));
    out_bucket_i32[i] = int(in_hash_u64[i] % nb);
}

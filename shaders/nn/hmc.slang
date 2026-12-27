// shaders/nn/hmc.slang
// Parallel-chain Hamiltonian Monte Carlo (HMC) using Slang [Differentiable] + bwd_diff().
// Each Vulkan thread runs 1 independent MCMC chain in lockstep on GPU!
// Models:
//   0 = Bayesian Linear Regression: y ~ Normal(w*x + b, exp(log_s)^2)
//   1 = Bayesian Logistic Regression: y ~ Bernoulli(sigmoid(w*x + b))
//   2 = 2D Banana (Rosenbrock) posterior: classic HMC geometry stress test

struct HmcPush {
    uint n_chains;
    uint n_data;
    uint n_leapfrog;
    uint n_steps;     // how many HMC transitions to run in this dispatch
    uint model_id;    // 0=linear, 1=logistic, 2=banana
    uint record;      // 0=warmup (no draw write), 1=sampling (write draws)
    uint draw_offset; // starting draw index in draws buffer
    uint total_draws; // stride per chain in draws buffer
    float step_size;
    float prior_std;
    uint seed;
    uint _pad;
};

[[vk::push_constant]] ConstantBuffer<HmcPush> pc;

// Bindings (strict set 0, 0..5):
// 0: data_x [n_data]
// 1: data_y [n_data]
// 2: state_q [n_chains * 3] (rw: current chain position [p0, p1, p2])
// 3: rng_state [n_chains]   (rw: per-chain PCG32 state)
// 4: draws [n_chains * total_draws * 3] (rw: recorded posterior samples)
// 5: accept_counts [n_chains] (rw: accepted proposal counter)
[[vk::binding(0, 0)]] StructuredBuffer<float> data_x;
[[vk::binding(1, 0)]] StructuredBuffer<float> data_y;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> state_q;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> rng_state;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> draws;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> accept_counts;

// ---------------------------------------------------------------------------
// Fast per-thread PCG32 RNG + Box-Muller standard normal
// ---------------------------------------------------------------------------
uint pcg_next(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand_u01(inout uint s) {
    return (float(pcg_next(s) >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

float rand_normal(inout uint s) {
    float u1 = max(rand_u01(s), 1e-7f);
    float u2 = rand_u01(s);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
}

// ---------------------------------------------------------------------------
// [Differentiable] Log-Posterior Functions — Slang bwd_diff() computes gradients!
// ---------------------------------------------------------------------------

groupshared float sm_x[256];
groupshared float sm_y[256];

// Model 0: Bayesian Linear Regression log-likelihood term with hoisted inv_sigma
[Differentiable]
float calc_inv_sigma(float log_s) {
    return exp(-clamp(log_s, -4.0f, 4.0f));
}

[Differentiable]
float linear_ll_resid_term(float w, float b, float inv_sigma, no_diff float x, no_diff float y) {
    float resid = (y - (w * x + b)) * inv_sigma;
    return -0.5f * resid * resid;
}

// Model 0 prior: Normal(0, prior_std) on w, b, and Normal(0, 1.5) on log_s
[Differentiable]
float linear_prior(float w, float b, float log_s, no_diff float pstd) {
    float inv_v = 1.0f / (pstd * pstd);
    return -0.5f * (w * w + b * b) * inv_v - 0.5f * (log_s * log_s) / 2.25f;
}

// Model 1: Bayesian Logistic Regression log-likelihood term for one data point
[Differentiable]
float logistic_ll_term(float w, float b, no_diff float x, no_diff float y) {
    float z = w * x + b;
    // Numerically stable log-sigmoid: y*z - log(1 + exp(z))
    float softplus = (z > 0.0f) ? (z + log(1.0f + exp(-z))) : log(1.0f + exp(z));
    return y * z - softplus;
}

[Differentiable]
float logistic_prior(float w, float b, no_diff float pstd) {
    float inv_v = 1.0f / (pstd * pstd);
    return -0.5f * (w * w + b * b) * inv_v;
}

// Model 2: 2D Banana (Rosenbrock-like) posterior:
//   x0 ~ Normal(0, 1.5), x1 | x0 ~ Normal(0.5 * (x0^2 - 1), 0.35)
[Differentiable]
float banana_log_prob(float q0, float q1) {
    float t0 = q0 / 1.5f;
    float t1 = (q1 - 0.5f * (q0 * q0 - 1.0f)) / 0.35f;
    return -0.5f * (t0 * t0 + t1 * t1);
}

// Evaluate U(q) = -log_prob(q) and its exact gradient dU/dq via Slang bwd_diff()
void eval_U_and_grad(float3 q, out float U, out float3 grad_U) {
    float lp = 0.0f;
    float3 g_lp = float3(0.0f, 0.0f, 0.0f);
    bool use_smem = (pc.n_data <= 256u);

    if (pc.model_id == 0u) {
        lp += linear_prior(q.x, q.y, q.z, pc.prior_std);
        DifferentialPair<float> dw = diffPair(q.x);
        DifferentialPair<float> db = diffPair(q.y);
        DifferentialPair<float> ds = diffPair(q.z);
        bwd_diff(linear_prior)(dw, db, ds, pc.prior_std, 1.0f);
        g_lp += float3(dw.d, db.d, ds.d);

        float inv_sigma = calc_inv_sigma(q.z);
        float g_inv_s = 0.0f;
        for (uint i = 0u; i < pc.n_data; ++i) {
            float xi = use_smem ? sm_x[i] : data_x[i];
            float yi = use_smem ? sm_y[i] : data_y[i];
            lp += linear_ll_resid_term(q.x, q.y, inv_sigma, xi, yi);
            DifferentialPair<float> dw_i = diffPair(q.x);
            DifferentialPair<float> db_i = diffPair(q.y);
            DifferentialPair<float> dis_i = diffPair(inv_sigma);
            bwd_diff(linear_ll_resid_term)(dw_i, db_i, dis_i, xi, yi, 1.0f);
            g_lp.x += dw_i.d;
            g_lp.y += db_i.d;
            g_inv_s += dis_i.d;
        }
        lp -= float(pc.n_data) * q.z;
        DifferentialPair<float> d_ls = diffPair(q.z);
        bwd_diff(calc_inv_sigma)(d_ls, g_inv_s);
        g_lp.z += d_ls.d - float(pc.n_data);
    } else if (pc.model_id == 1u) {
        lp += logistic_prior(q.x, q.y, pc.prior_std);
        DifferentialPair<float> dw = diffPair(q.x);
        DifferentialPair<float> db = diffPair(q.y);
        bwd_diff(logistic_prior)(dw, db, pc.prior_std, 1.0f);
        g_lp += float3(dw.d, db.d, 0.0f);

        for (uint i = 0u; i < pc.n_data; ++i) {
            float xi = use_smem ? sm_x[i] : data_x[i];
            float yi = use_smem ? sm_y[i] : data_y[i];
            lp += logistic_ll_term(q.x, q.y, xi, yi);
            DifferentialPair<float> dw_i = diffPair(q.x);
            DifferentialPair<float> db_i = diffPair(q.y);
            bwd_diff(logistic_ll_term)(dw_i, db_i, xi, yi, 1.0f);
            g_lp += float3(dw_i.d, db_i.d, 0.0f);
        }
    } else {
        lp = banana_log_prob(q.x, q.y);
        DifferentialPair<float> d0 = diffPair(q.x);
        DifferentialPair<float> d1 = diffPair(q.y);
        bwd_diff(banana_log_prob)(d0, d1, 1.0f);
        g_lp = float3(d0.d, d1.d, 0.0f);
    }

    U = -lp;
    grad_U = -g_lp;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void hmc_run(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    if (pc.n_data <= 256u) {
        for (uint i = ltid.x; i < pc.n_data; i += 64u) {
            sm_x[i] = data_x[i];
            sm_y[i] = data_y[i];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint cid = tid.x;
    if (cid >= pc.n_chains) return;

    uint rng = rng_state[cid];
    float3 q = float3(state_q[cid * 3u + 0u], state_q[cid * 3u + 1u], state_q[cid * 3u + 2u]);
    uint active_dims = (pc.model_id == 0u) ? 3u : 2u;

    float cur_U;
    float3 cur_g;
    eval_U_and_grad(q, cur_U, cur_g);

    uint accepted = accept_counts[cid];
    float eps = pc.step_size;

    for (uint s = 0u; s < pc.n_steps; ++s) {
        // 1. Sample random momentum p ~ Normal(0, I) ("kick the marble")
        float3 p0 = float3(
            rand_normal(rng),
            rand_normal(rng),
            (active_dims == 3u) ? rand_normal(rng) : 0.0f
        );
        float cur_K = 0.5f * dot(p0, p0);

        // 2. Leapfrog integration (frictionless physics in the probability bowl)
        float3 q_prop = q;
        float3 p_prop = p0 - 0.5f * eps * cur_g;
        float prop_U = cur_U;
        float3 prop_g = cur_g;
        bool valid = true;

        for (uint l = 0u; l < pc.n_leapfrog; ++l) {
            q_prop += eps * p_prop;
            if (active_dims == 2u) q_prop.z = 0.0f;
            eval_U_and_grad(q_prop, prop_U, prop_g);
            if (!(prop_U == prop_U) || abs(prop_U) > 1e20f) {
                valid = false;
                break;
            }
            if (l + 1u < pc.n_leapfrog) {
                p_prop -= eps * prop_g;
            }
        }
        if (valid) {
            p_prop -= 0.5f * eps * prop_g;
            float prop_K = 0.5f * dot(p_prop, p_prop);
            float log_alpha = (cur_U + cur_K) - (prop_U + prop_K);
            float u = rand_u01(rng);
            if ((log_alpha == log_alpha) && (log_alpha >= 0.0f || log(u) < log_alpha)) {
                q = q_prop;
                cur_U = prop_U;
                cur_g = prop_g;
                accepted += 1u;
            }
        }

        if (pc.record != 0u) {
            uint d_idx = pc.draw_offset + s;
            uint out_base = (cid * pc.total_draws + d_idx) * 3u;
            draws[out_base + 0u] = q.x;
            draws[out_base + 1u] = q.y;
            draws[out_base + 2u] = q.z;
        }
    }

    state_q[cid * 3u + 0u] = q.x;
    state_q[cid * 3u + 1u] = q.y;
    state_q[cid * 3u + 2u] = q.z;
    rng_state[cid] = rng;
    accept_counts[cid] = accepted;
}

"""Parallel-chain Bayesian Hamiltonian Monte Carlo (HMC) on Vulkan via Slang bwd_diff().

Runs hundreds to thousands of independent MCMC chains in lockstep on GPU threads
using Slang's `[Differentiable]` + `bwd_diff()` for exact log-posterior gradients,
and computes standard PyMC/ArviZ convergence diagnostics (Gelman-Rubin R-hat,
acceptance rate, 95% credible intervals).
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from pahoe.array import default_device
from pahoe.cache import shader_path
from pahoe.runtime import Device

_HMC_SHADER = "nn/hmc.slang"

_MODELS: Dict[str, Tuple[int, Tuple[str, ...]]] = {
    "linear_regression": (0, ("slope (w)", "intercept (b)", "log_sigma")),
    "logistic": (1, ("weight (w)", "bias (b)")),
    "banana": (2, ("x0", "x1")),
}


def compute_r_hat(chains_2d: np.ndarray) -> float:
    """Compute Gelman-Rubin R-hat convergence diagnostic on `(n_chains, n_draws)` array.

    Values close to 1.00 (< 1.05) indicate all parallel chains mixed to the same posterior.
    """
    m, n = chains_2d.shape
    if m < 2 or n < 4:
        return float("nan")
    chain_means = np.mean(chains_2d, axis=1)
    chain_vars = np.var(chains_2d, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n * np.var(chain_means, ddof=1))
    if W <= 1e-12:
        return 1.0
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


@dataclass
class ParameterSummary:
    name: str
    mean: float
    std: float
    p025: float
    p500: float
    p975: float
    r_hat: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mean": self.mean,
            "std": self.std,
            "p025": self.p025,
            "p500": self.p500,
            "p975": self.p975,
            "r_hat": self.r_hat,
        }


@dataclass
class InferenceResult:
    """Structured Bayesian posterior draws and PyMC/ArviZ-style diagnostics."""

    model: str
    param_names: Tuple[str, ...]
    draws: np.ndarray  # shape: (n_chains, n_draws, n_params)
    n_chains: int
    n_warmup: int
    n_draws: int
    step_size: float
    n_leapfrog: int
    accept_rate: float
    elapsed_ms: float
    draws_per_sec: float
    device_name: str
    summary: Dict[str, ParameterSummary]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "n_chains": self.n_chains,
            "n_warmup": self.n_warmup,
            "n_draws": self.n_draws,
            "total_draws": self.n_chains * self.n_draws,
            "step_size": self.step_size,
            "n_leapfrog": self.n_leapfrog,
            "accept_rate": self.accept_rate,
            "elapsed_ms": self.elapsed_ms,
            "draws_per_sec": self.draws_per_sec,
            "device": self.device_name,
            "summary": {k: v.to_dict() for k, v in self.summary.items()},
        }

    def to_posterior_dict(self) -> Dict[str, np.ndarray]:
        """Return `{param_name: array(n_chains, n_draws)}` in ArviZ/xarray posterior layout.

        Parameter names are normalized to clean identifiers (e.g. `"slope (w)"` -> `"slope"`).
        """
        out: Dict[str, np.ndarray] = {}
        for idx, raw_name in enumerate(self.param_names):
            key = raw_name.split(" (", 1)[0].strip().replace(" ", "_")
            out[key] = np.ascontiguousarray(self.draws[:, :, idx])
        return out

    def to_arviz(self, *, observed_data: Optional[Dict[str, Any]] = None) -> Any:
        """Convert posterior draws to an `arviz.InferenceData` object.

        Plugs `pahoe_workloads.mcmc` directly into the PyMC / Stan / NumPyro ArviZ ecosystem
        (`az.summary`, `az.plot_trace`, `az.plot_posterior`, `az.ess`, `az.rhat`).
        Requires optional dependency `arviz` (`pip install arviz`).
        """
        try:
            import arviz as az
        except ImportError as exc:
            raise ImportError(
                "to_arviz() requires optional dependency 'arviz'. Install with: pip install arviz"
            ) from exc

        kwargs: Dict[str, Any] = {"posterior": self.to_posterior_dict()}
        if observed_data is not None:
            kwargs["observed_data"] = {k: np.asarray(v) for k, v in observed_data.items()}
        idata = az.from_dict(**kwargs)
        if hasattr(idata, "posterior") and hasattr(idata.posterior, "attrs"):
            idata.posterior.attrs.update(
                {
                    "pahoe_model": self.model,
                    "pahoe_device": self.device_name,
                    "n_warmup": int(self.n_warmup),
                    "step_size": float(self.step_size),
                    "n_leapfrog": int(self.n_leapfrog),
                    "accept_rate": float(self.accept_rate),
                    "draws_per_sec": float(self.draws_per_sec),
                }
            )
        return idata

    def to_markdown(self) -> str:
        lines = [
            f"### HMC Posterior Summary (`{self.model}`)",
            f"- **Device:** `{self.device_name}` | **Chains:** `{self.n_chains}` × `{self.n_draws}` draws "
            f"= **{self.n_chains * self.n_draws:,}** posterior samples in **`{self.elapsed_ms:.1f} ms`** "
            f"(`{self.draws_per_sec:,.0f} draws/s`)",
            f"- **Acceptance rate:** `{self.accept_rate * 100:.1f}%` (ideal HMC target: `65%–85%`)",
            "",
            "| Parameter | Mean | Std | 2.5% (CI low) | Median | 97.5% (CI high) | R-hat |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in self.summary.values():
            lines.append(
                f"| `{p.name}` | `{p.mean:.3f}` | `{p.std:.3f}` | `{p.p025:.3f}` | "
                f"`{p.p500:.3f}` | `{p.p975:.3f}` | `{p.r_hat:.3f}` |"
            )
        return "\n".join(lines)


def sample_hmc(
    model: str = "linear_regression",
    *,
    x: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    n_chains: int = 256,
    n_warmup: int = 200,
    n_draws: int = 200,
    step_size: float = 0.05,
    n_leapfrog: int = 10,
    prior_std: float = 5.0,
    seed: int = 42,
    device: Optional[Device] = None,
) -> InferenceResult:
    """Run parallel-chain Hamiltonian Monte Carlo on Vulkan using Slang `bwd_diff()`.

    Models:
      - `"linear_regression"`: `y ~ Normal(w*x + b, exp(log_sigma)^2)` (requires `x`, `y`)
      - `"logistic"`: `y ~ Bernoulli(sigmoid(w*x + b))` (requires `x`, `y` in {0, 1})
      - `"banana"`: 2D Rosenbrock/banana posterior (`x`, `y` unused)
    """
    if model not in _MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {tuple(_MODELS)}")
    model_id, param_names = _MODELS[model]
    n_params = len(param_names)

    if model_id in (0, 1):
        if x is None or y is None:
            raise ValueError(f"Model {model!r} requires 1D arrays `x` and `y`")
        x_arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        y_arr = np.ascontiguousarray(y, dtype=np.float32).reshape(-1)
        if x_arr.shape != y_arr.shape or x_arr.size == 0:
            raise ValueError(f"x and y must be non-empty 1D arrays of equal length, got {x_arr.shape} and {y_arr.shape}")
        n_data = int(x_arr.size)
    else:
        x_arr = np.zeros((1,), dtype=np.float32)
        y_arr = np.zeros((1,), dtype=np.float32)
        n_data = 0

    dev = device or default_device()
    rng = np.random.default_rng(int(seed))

    # Overdispersed initial positions; start log_sigma > 0 so initial bowl is smooth (standard PyMC trick)
    init_q = rng.normal(0.0, 0.4, size=(n_chains, 3)).astype(np.float32)
    if model_id == 0:
        init_q[:, 2] = rng.normal(0.5, 0.2, size=(n_chains,)).astype(np.float32)
    else:
        init_q[:, 2] = 0.0
    init_rng = rng.integers(1, 2**32 - 1, size=(n_chains,), dtype=np.uint32)

    buf_x = dev.from_numpy(x_arr)
    buf_y = dev.from_numpy(y_arr)
    buf_q = dev.from_numpy(init_q.reshape(-1))
    buf_rng = dev.from_numpy(init_rng)
    buf_draws = dev.buffer((n_chains * n_draws * 3,), np.float32)
    buf_acc = dev.from_numpy(np.zeros((n_chains,), dtype=np.uint32))

    kern = dev.cached_kernel(shader_path(_HMC_SHADER), entry="hmc_run", num_buffers=6, push_bytes=48)
    grid = ((n_chains + 63) // 64, 1, 1)

    t0 = time.perf_counter()
    # Chunk dispatches into <=50 HMC steps each so Vulkan never hits GPU TDR timeout on large data
    chunk = 50
    rem_warm = int(n_warmup)
    while rem_warm > 0:
        st = min(chunk, rem_warm)
        push = struct.pack(
            "<IIIIIIIIffII",
            n_chains,
            n_data,
            int(n_leapfrog),
            st,
            model_id,
            0,  # record=0 (warmup)
            0,
            int(n_draws),
            float(step_size),
            float(prior_std),
            int(seed),
            0,
        )
        kern.dispatch([buf_x, buf_y, buf_q, buf_rng, buf_draws, buf_acc], grid, push=push)
        rem_warm -= st

    # Reset acceptance counter after warmup so accept_rate measures sampling phase
    buf_acc.upload(np.zeros((n_chains,), dtype=np.uint32))

    done = 0
    while done < int(n_draws):
        st = min(chunk, int(n_draws) - done)
        push = struct.pack(
            "<IIIIIIIIffII",
            n_chains,
            n_data,
            int(n_leapfrog),
            st,
            model_id,
            1,  # record=1 (sampling)
            done,
            int(n_draws),
            float(step_size),
            float(prior_std),
            int(seed),
            0,
        )
        kern.dispatch([buf_x, buf_y, buf_q, buf_rng, buf_draws, buf_acc], grid, push=push)
        done += st

    raw_draws = buf_draws.to_numpy().reshape(n_chains, n_draws, 3)[:, :, :n_params].copy()
    acc_counts = buf_acc.to_numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    for b in (buf_x, buf_y, buf_q, buf_rng, buf_draws, buf_acc):
        b.close()

    accept_rate = float(acc_counts.sum()) / float(max(n_chains * n_draws, 1))
    total_draws = n_chains * n_draws
    draws_per_sec = total_draws / max(elapsed_ms / 1e3, 1e-6)

    summary: Dict[str, ParameterSummary] = {}
    for idx, pname in enumerate(param_names):
        ch = raw_draws[:, :, idx]
        flat = ch.reshape(-1)
        p025, p500, p975 = np.percentile(flat, [2.5, 50.0, 97.5])
        summary[pname] = ParameterSummary(
            name=pname,
            mean=float(np.mean(flat)),
            std=float(np.std(flat, ddof=1)),
            p025=float(p025),
            p500=float(p500),
            p975=float(p975),
            r_hat=compute_r_hat(ch),
        )

    return InferenceResult(
        model=model,
        param_names=param_names,
        draws=raw_draws,
        n_chains=int(n_chains),
        n_warmup=int(n_warmup),
        n_draws=int(n_draws),
        step_size=float(step_size),
        n_leapfrog=int(n_leapfrog),
        accept_rate=accept_rate,
        elapsed_ms=elapsed_ms,
        draws_per_sec=draws_per_sec,
        device_name=dev.name,
        summary=summary,
    )


def _build_custom_hmc_source(dim: int, logp_source: str) -> str:
    """Build a complete parallel-chain Slang HMC shader around a user `[Differentiable] logp`."""
    return f"""// Auto-generated by pahoe_workloads.mcmc.sample_slang_hmc (DIM={dim})
static const int DIM = {dim};

struct CustomHmcPush {{
    uint n_chains;
    uint n_data;
    uint n_leapfrog;
    uint n_steps;
    uint record;
    uint draw_offset;
    uint total_draws;
    float step_size;
}};

[[vk::push_constant]] ConstantBuffer<CustomHmcPush> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> data;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> state_q;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> rng_state;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> draws;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> accept_counts;

uint pcg_next(inout uint s) {{
    s = s * 747796405u + 2891336453u;
    uint word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}}

float rand_u01(inout uint s) {{
    return (float(pcg_next(s) >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}}

float rand_normal(inout uint s) {{
    float u1 = max(rand_u01(s), 1e-7f);
    float u2 = rand_u01(s);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
}}

{logp_source}

void eval_U_and_grad(float q[DIM], out float U, out float grad_U[DIM]) {{
    float lp = logp(q, pc.n_data);
    DifferentialPair<float[DIM]> dq = diffPair(q);
    bwd_diff(logp)(dq, pc.n_data, 1.0f);
    U = -lp;
    [ForceUnroll]
    for (int j = 0; j < DIM; ++j) {{
        grad_U[j] = -dq.d[j];
    }}
}}

[shader("compute")]
[numthreads(64, 1, 1)]
void hmc_run(uint3 tid : SV_DispatchThreadID) {{
    uint cid = tid.x;
    if (cid >= pc.n_chains) return;

    uint rng = rng_state[cid];
    float q[DIM];
    [ForceUnroll]
    for (int j = 0; j < DIM; ++j) {{
        q[j] = state_q[cid * uint(DIM) + uint(j)];
    }}

    float cur_U;
    float cur_g[DIM];
    eval_U_and_grad(q, cur_U, cur_g);

    uint accepted = accept_counts[cid];
    float eps = pc.step_size;

    for (uint s = 0u; s < pc.n_steps; ++s) {{
        float p0[DIM];
        float p_prop[DIM];
        float q_prop[DIM];
        float cur_K = 0.0f;

        [ForceUnroll]
        for (int j = 0; j < DIM; ++j) {{
            float pj = rand_normal(rng);
            p0[j] = pj;
            cur_K += 0.5f * pj * pj;
            q_prop[j] = q[j];
            p_prop[j] = pj - 0.5f * eps * cur_g[j];
        }}

        float prop_U = cur_U;
        float prop_g[DIM];
        [ForceUnroll]
        for (int j = 0; j < DIM; ++j) prop_g[j] = cur_g[j];
        bool valid = true;

        for (uint l = 0u; l < pc.n_leapfrog; ++l) {{
            [ForceUnroll]
            for (int j = 0; j < DIM; ++j) {{
                q_prop[j] += eps * p_prop[j];
            }}
            eval_U_and_grad(q_prop, prop_U, prop_g);
            if (!isfinite(prop_U) || abs(prop_U) > 1e20f) {{
                valid = false;
                break;
            }}
            if (l + 1u < pc.n_leapfrog) {{
                [ForceUnroll]
                for (int j = 0; j < DIM; ++j) {{
                    p_prop[j] -= eps * prop_g[j];
                }}
            }}
        }}

        if (valid) {{
            float prop_K = 0.0f;
            [ForceUnroll]
            for (int j = 0; j < DIM; ++j) {{
                p_prop[j] -= 0.5f * eps * prop_g[j];
                prop_K += 0.5f * p_prop[j] * p_prop[j];
            }}
            float prop_H = prop_U + prop_K;
            float log_alpha = (cur_U + cur_K) - prop_H;
            float u = rand_u01(rng);
            if (isfinite(prop_H) && isfinite(log_alpha) && (log_alpha >= 0.0f || log(u) < log_alpha)) {{
                [ForceUnroll]
                for (int j = 0; j < DIM; ++j) {{
                    q[j] = q_prop[j];
                    cur_g[j] = prop_g[j];
                }}
                cur_U = prop_U;
                accepted += 1u;
            }}
        }}

        if (pc.record != 0u) {{
            uint d_idx = pc.draw_offset + s;
            uint out_base = (cid * pc.total_draws + d_idx) * uint(DIM);
            [ForceUnroll]
            for (int j = 0; j < DIM; ++j) {{
                draws[out_base + uint(j)] = q[j];
            }}
        }}
    }}

    [ForceUnroll]
    for (int j = 0; j < DIM; ++j) {{
        state_q[cid * uint(DIM) + uint(j)] = q[j];
    }}
    rng_state[cid] = rng;
    accept_counts[cid] = accepted;
}}
"""


def sample_slang_hmc(
    logp_source: str,
    param_names: Sequence[str],
    *,
    data: Optional[np.ndarray] = None,
    n_chains: int = 256,
    n_warmup: int = 200,
    n_draws: int = 200,
    step_size: float = 0.05,
    n_leapfrog: int = 12,
    init: Optional[np.ndarray] = None,
    init_std: float = 0.4,
    seed: int = 42,
    model_name: str = "custom_slang",
    device: Optional[Device] = None,
) -> InferenceResult:
    """Run parallel-chain GPU HMC on a user-supplied ``[Differentiable]`` Slang ``logp``.

    ``logp_source`` must define::

        [Differentiable]
        float logp(float q[DIM], no_diff uint n_data) { ... }

    It may read observed floats from ``StructuredBuffer<float> data`` (binding 0,
    length ``n_data``). Loops inside ``[Differentiable] logp`` must be annotated
    with ``[MaxIters(N)]`` or ``[ForceUnroll]`` (Slang ``E30510``). Returns an
    :class:`InferenceResult` with ``.to_posterior_dict()`` and ``.to_arviz()``
    for direct handoff to ArviZ / PyMC diagnostics.
    """
    names = tuple(str(p) for p in param_names)
    dim = len(names)
    if dim < 1 or dim > 32:
        raise ValueError(f"sample_slang_hmc supports 1 <= dim <= 32 parameters, got {dim}")
    if int(n_chains) < 1 or int(n_draws) < 1 or int(n_leapfrog) < 1 or float(step_size) <= 0.0:
        raise ValueError("n_chains, n_draws, n_leapfrog must be >= 1 and step_size must be > 0")

    n_chains_i = int(n_chains)
    n_warmup_i = int(n_warmup)
    n_draws_i = int(n_draws)
    n_leapfrog_i = int(n_leapfrog)
    step_f = float(step_size)

    if data is not None:
        data_arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32).reshape(-1))
        n_data = int(data_arr.size)
        if n_data == 0:
            data_arr = np.zeros((1,), dtype=np.float32)
    else:
        data_arr = np.zeros((1,), dtype=np.float32)
        n_data = 0

    rng = np.random.default_rng(int(seed))
    if init is None:
        init_q = rng.normal(0.0, float(init_std), size=(n_chains_i, dim)).astype(np.float32)
    else:
        init_arr = np.asarray(init, dtype=np.float32)
        if init_arr.shape == (dim,):
            init_q = (init_arr[None, :] + rng.normal(0.0, float(init_std), size=(n_chains_i, dim))).astype(np.float32)
        elif init_arr.shape == (n_chains_i, dim):
            init_q = np.ascontiguousarray(init_arr, dtype=np.float32)
        else:
            raise ValueError(
                f"init must have shape ({dim},) or ({n_chains_i}, {dim}), got {init_arr.shape}"
            )

    init_rng = rng.integers(1, 2**32 - 1, size=(n_chains_i,), dtype=np.uint32)
    dev = device or default_device()

    source = _build_custom_hmc_source(dim, logp_source)
    kern = dev.load_slang_source(source, entry="hmc_run")

    buf_data = dev.from_numpy(data_arr)
    buf_q = dev.from_numpy(init_q.reshape(-1))
    buf_rng = dev.from_numpy(init_rng)
    buf_draws = dev.buffer((n_chains_i * n_draws_i * dim,), np.float32)
    buf_acc = dev.from_numpy(np.zeros((n_chains_i,), dtype=np.uint32))
    grid = ((n_chains_i + 63) // 64, 1, 1)

    t0 = time.perf_counter()
    chunk = 50
    rem_warm = n_warmup_i
    while rem_warm > 0:
        st = min(chunk, rem_warm)
        push = struct.pack("<IIIIIIIf", n_chains_i, n_data, n_leapfrog_i, st, 0, 0, n_draws_i, step_f)
        kern.dispatch([buf_data, buf_q, buf_rng, buf_draws, buf_acc], grid, push=push)
        rem_warm -= st

    buf_acc.upload(np.zeros((n_chains_i,), dtype=np.uint32))

    done = 0
    while done < n_draws_i:
        st = min(chunk, n_draws_i - done)
        push = struct.pack("<IIIIIIIf", n_chains_i, n_data, n_leapfrog_i, st, 1, done, n_draws_i, step_f)
        kern.dispatch([buf_data, buf_q, buf_rng, buf_draws, buf_acc], grid, push=push)
        done += st

    raw_draws = buf_draws.to_numpy().reshape(n_chains_i, n_draws_i, dim).copy()
    acc_counts = buf_acc.to_numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    for b in (buf_data, buf_q, buf_rng, buf_draws, buf_acc):
        b.close()

    total_draws = n_chains_i * n_draws_i
    accept_rate = float(acc_counts.sum()) / float(max(total_draws, 1))
    draws_per_sec = total_draws / max(elapsed_ms / 1e3, 1e-6)

    summary: Dict[str, ParameterSummary] = {}
    for idx, pname in enumerate(names):
        ch = raw_draws[:, :, idx]
        flat = ch.reshape(-1)
        p025, p500, p975 = np.percentile(flat, [2.5, 50.0, 97.5])
        summary[pname] = ParameterSummary(
            name=pname,
            mean=float(np.mean(flat)),
            std=float(np.std(flat, ddof=1)),
            p025=float(p025),
            p500=float(p500),
            p975=float(p975),
            r_hat=compute_r_hat(ch),
        )

    return InferenceResult(
        model=model_name,
        param_names=names,
        draws=raw_draws,
        n_chains=n_chains_i,
        n_warmup=n_warmup_i,
        n_draws=n_draws_i,
        step_size=step_f,
        n_leapfrog=n_leapfrog_i,
        accept_rate=accept_rate,
        elapsed_ms=elapsed_ms,
        draws_per_sec=draws_per_sec,
        device_name=dev.name,
        summary=summary,
    )

"""ArviZ plugin: run GPU HMC and export an ArviZ InferenceData posterior.

Runs parallel-chain Hamiltonian Monte Carlo for a linear regression on Vulkan, then hands
the posterior draws to ArviZ in its standard ``InferenceData`` format. Plotting/summary
tools (``az.summary``, ``az.plot_trace``, ``az.ess``, ``az.rhat``, ...) remain ordinary
ArviZ calls on host arrays.

Stepping in for: PyMC/NumPyro HMC posterior sampling (normally run through those packages'
backends, here with Slang ``bwd_diff`` on Vulkan) and the manual ``az.from_dict(...)`` plumbing
needed to wrap draws in an ArviZ ``InferenceData`` (``to_arviz()`` calls ``az.from_dict`` for
you). ArviZ still owns diagnostics and plotting on the host.

Requires optional ArviZ:
    pip install arviz

Run:
    python examples/integrations/numpy/arviz_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe_workloads import mcmc

# Check the optional dependency before touching a GPU so failures are actionable.
try:
    import arviz as az
except ImportError as exc:
    raise SystemExit("arviz_example.py requires ArviZ: pip install arviz") from exc


def main() -> None:
    dev = pahoe.default_device()

    # Synthetic linear-regression data: 40 points from y = 2.2*x - 0.7 + N(0, 0.45).
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=40).astype(np.float32)
    y = (2.2 * x - 0.7 + rng.normal(0.0, 0.45, size=40)).astype(np.float32)

    # Launch 64 independent HMC chains in parallel on the GPU; each chain runs 100 warmup
    # steps (discarded) followed by 100 kept draws -> 6,400 posterior samples for
    # (slope, intercept, log_sigma). Slang bwd_diff supplies log-posterior gradients.
    res = mcmc.sample_hmc(
        "linear_regression",
        x=x,
        y=y,
        n_chains=64,
        n_warmup=100,
        n_draws=100,
        step_size=0.04,
        seed=42,
        device=dev,
    )

    # Convert to ArviZ InferenceData (posterior shape: chain x draw); this copies draws to
    # host NumPy and records pahoehoe metadata (model, device, acceptance rate) on posterior.attrs.
    idata = res.to_arviz()

    # Standard ArviZ summary (mean, sd, HDI, ESS, R-hat); printed on the host after sampling.
    summary = az.summary(idata)
    print(summary)
    print("arviz_example.py OK")


if __name__ == "__main__":
    main()

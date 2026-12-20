"""ArviZ plugin: run GPU HMC and export an ArviZ InferenceData posterior.

Requires optional ArviZ:
    pip install arviz

Run:
    python examples/plugins/arviz_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe import mcmc

try:
    import arviz as az
except ImportError as exc:
    raise SystemExit("arviz_example.py requires ArviZ: pip install arviz") from exc


def main() -> None:
    dev = pahoe.default_device()
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=40).astype(np.float32)
    y = (2.2 * x - 0.7 + rng.normal(0.0, 0.45, size=40)).astype(np.float32)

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
    idata = res.to_arviz()
    summary = az.summary(idata)
    print(summary)
    print("arviz_example.py OK")


if __name__ == "__main__":
    main()

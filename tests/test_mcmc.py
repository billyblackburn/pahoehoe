"""Bayesian posterior convergence and accuracy tests for pahoe.mcmc (parallel GPU HMC)."""

from __future__ import annotations

import math

import numpy as np
from pahoe import mcmc


def test_hmc_linear_regression_recovers_true_posterior(device):
    """Parallel GPU HMC recovers slope, intercept, and noise with R-hat ~ 1.00."""
    rng = np.random.default_rng(0)
    n = 60
    x = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
    true_w, true_b, true_sigma = 2.2, -0.7, 0.45
    y = (true_w * x + true_b + rng.normal(0.0, true_sigma, size=n)).astype(np.float32)

    res = mcmc.sample_hmc(
        "linear_regression",
        x=x,
        y=y,
        n_chains=128,
        n_warmup=250,
        n_draws=200,
        step_size=0.04,
        n_leapfrog=12,
        seed=42,
        device=device,
    )
    assert res.draws.shape == (128, 200, 3)
    assert 0.50 <= res.accept_rate <= 0.99

    sw = res.summary["slope (w)"]
    sb = res.summary["intercept (b)"]
    ss = res.summary["log_sigma"]

    assert sw.r_hat < 1.05
    assert sb.r_hat < 1.05
    assert ss.r_hat < 1.05

    # OLS estimates as reference (with weak prior_std=5.0, posterior mean is very close to OLS)
    X = np.column_stack([x, np.ones_like(x)])
    w_ols, b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert abs(sw.mean - w_ols) < 0.08
    assert abs(sb.mean - b_ols) < 0.08
    assert abs(math.exp(ss.mean) - true_sigma) < 0.15

    md = res.to_markdown()
    assert "HMC Posterior Summary" in md
    assert res.to_dict()["total_draws"] == 128 * 200
    assert set(res.to_posterior_dict().keys()) == {"slope", "intercept", "log_sigma"}


def test_hmc_logistic_and_banana_posterior(device):
    """Verify Bayesian logistic regression and 2D Banana (Rosenbrock) posterior sampling."""
    rng = np.random.default_rng(12)
    x = rng.uniform(-3.0, 3.0, size=80).astype(np.float32)
    probs = 1.0 / (1.0 + np.exp(-(2.5 * x - 0.5)))
    y = (rng.random(80) < probs).astype(np.float32)

    res_log = mcmc.sample_hmc(
        "logistic",
        x=x,
        y=y,
        n_chains=64,
        n_warmup=200,
        n_draws=150,
        step_size=0.08,
        n_leapfrog=10,
        seed=7,
        device=device,
    )
    assert res_log.summary["weight (w)"].mean > 1.0
    assert res_log.summary["weight (w)"].r_hat < 1.05

    # 2D Banana: E[x0] = 0, Var[x0] = 1.5^2 = 2.25, E[x1] = 0.5 * (E[x0^2] - 1) = 0.5 * (2.25 - 1) = 0.625
    res_ban = mcmc.sample_hmc(
        "banana",
        n_chains=128,
        n_warmup=300,
        n_draws=300,
        step_size=0.07,
        n_leapfrog=18,
        seed=9,
        device=device,
    )
    assert abs(res_ban.summary["x0"].mean - 0.0) < 0.25
    assert abs(res_ban.summary["x1"].mean - 0.625) < 0.25
    assert res_ban.summary["x0"].r_hat < 1.05
    assert res_ban.summary["x1"].r_hat < 1.05


def test_hmc_arviz_export_contract(device, monkeypatch):
    """Verify ArviZ posterior dict layout, optional-dep error, and az.from_dict() handoff."""
    import sys
    import types

    import pytest

    res = mcmc.sample_hmc(
        "banana",
        n_chains=32,
        n_warmup=50,
        n_draws=40,
        step_size=0.07,
        n_leapfrog=8,
        seed=1,
        device=device,
    )
    post = res.to_posterior_dict()
    assert set(post.keys()) == {"x0", "x1"}
    assert post["x0"].shape == (32, 40)
    assert post["x1"].shape == (32, 40)

    # Simulate arviz installed via a lightweight stub to verify exact from_dict() contract
    captured: dict = {}

    class _FakePosterior:
        def __init__(self):
            self.attrs = {}

    class _FakeInferenceData:
        def __init__(self):
            self.posterior = _FakePosterior()

    fake_az = types.ModuleType("arviz")

    def _from_dict(**kwargs):
        captured.update(kwargs)
        return _FakeInferenceData()

    fake_az.from_dict = _from_dict
    monkeypatch.setitem(sys.modules, "arviz", fake_az)

    idata = res.to_arviz(observed_data={"y": [1.0, 2.0]})
    assert set(captured["posterior"].keys()) == {"x0", "x1"}
    assert captured["posterior"]["x0"].shape == (32, 40)
    assert np.allclose(captured["observed_data"]["y"], [1.0, 2.0])
    assert idata.posterior.attrs["pahoe_model"] == "banana"
    assert idata.posterior.attrs["n_warmup"] == 50

    # Simulate arviz missing -> clear actionable ImportError
    monkeypatch.setitem(sys.modules, "arviz", None)
    with pytest.raises(ImportError, match="pip install arviz"):
        res.to_arviz()

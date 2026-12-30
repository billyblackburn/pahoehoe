"""emcee integration: vectorized GPU log-posterior evaluation over a resident Vulkan dataset.

Stepping in for: a CPU NumPy likelihood loop inside ``emcee.EnsembleSampler(..., vectorize=True)``.
emcee keeps ownership of affine-invariant stretch moves, chain storage, and acceptance
accounting; ``pahoe.Array`` keeps the observed dataset resident on Vulkan and evaluates all
walkers' log-posterior values in a single batched GPU pass per MCMC step.

Requires optional emcee:
    pip install 'emcee>=3.1'

Run:
    python examples/integrations/numpy/emcee_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        import emcee
    except ImportError as exc:
        raise SystemExit("emcee_example.py requires emcee: pip install 'emcee>=3.1'") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(123)

    # Synthetic linear regression dataset: y = true_m * x + true_b + noise.
    true_m, true_b, noise_sigma = 2.4, -1.1, 0.35
    n_data = 512
    x_np = np.linspace(-2.0, 2.0, n_data, dtype=np.float32)
    y_np = (true_m * x_np + true_b + rng.normal(0.0, noise_sigma, size=n_data)).astype(np.float32)
    inv_var = np.float32(1.0 / (noise_sigma * noise_sigma))

    # Upload dataset ONCE before sampling; only compact walker proposals cross PCIe.
    x_gpu = pahoe.asarray(x_np, device=dev)
    y_gpu = pahoe.asarray(y_np, device=dev)

    n_walkers = 32
    ndim = 2
    n_steps = 120
    p0 = np.array([true_m, true_b], dtype=np.float64) + 0.25 * rng.normal(size=(n_walkers, ndim))

    dev.reset_stats()

    def log_prob_batched(theta_batch: np.ndarray) -> np.ndarray:
        """Evaluate log-posterior for all walkers simultaneously in one GPU broadcast pass."""
        theta_f32 = np.asarray(theta_batch, dtype=np.float32)
        m = pahoe.asarray(theta_f32[:, 0:1], device=dev)
        b = pahoe.asarray(theta_f32[:, 1:2], device=dev)
        # Batched residual: (n_walkers, n_data) kept entirely on Vulkan.
        resid = (m * x_gpu[None, :] + b) - y_gpu[None, :]
        chi2 = np.sum(resid * resid, axis=1) * inv_var
        lp = -np.float32(0.5) * chi2
        # Weak Gaussian prior centered at 0 with sigma=10.
        prior = -np.float32(0.5) * ((m[:, 0] ** 2 + b[:, 0] ** 2) * np.float32(0.01))
        out = (lp + prior).to_numpy().astype(np.float64)
        # Guard flat priors out of bounds if any proposal wanders far away.
        oob = (np.abs(theta_batch[:, 0]) > 20.0) | (np.abs(theta_batch[:, 1]) > 20.0)
        out[oob] = -np.inf
        return out

    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob_batched, vectorize=True)
    sampler.random_state = np.random.RandomState(42)
    sampler.run_mcmc(p0, n_steps, progress=False)
    stats = dev.stats()

    assert stats.dispatches > n_steps, f"expected batched GPU dispatches, got {stats}"
    # Verify total uploaded bytes are strictly walker proposals (not n_data dataset re-uploads).
    # Each step uploads at most 2 half-ensemble batches of (m, b); allow generous margin vs dataset size.
    max_expected_upload_bytes = (n_steps + 2) * n_walkers * ndim * 4 * 2
    assert stats.upload_bytes <= max_expected_upload_bytes, (
        f"unexpected dataset re-upload: uploaded {stats.upload_bytes} B (limit {max_expected_upload_bytes} B)"
    )

    acc = float(np.mean(sampler.acceptance_fraction))
    assert 0.15 < acc < 0.90, f"unexpected mean acceptance fraction: {acc:.3f}"

    flat_samples = sampler.get_chain(discard=40, flat=True)
    est_m, est_b = np.median(flat_samples, axis=0)
    assert abs(est_m - true_m) < 0.15, f"slope estimate {est_m:.3f} vs true {true_m:.3f}"
    assert abs(est_b - true_b) < 0.15, f"intercept estimate {est_b:.3f} vs true {true_b:.3f}"

    print(
        f"emcee_example.py OK (m={est_m:.3f}, b={est_b:.3f}, "
        f"acc={acc:.2f}, uploads={stats.upload_bytes}B, dispatches={stats.dispatches})"
    )


if __name__ == "__main__":
    main()

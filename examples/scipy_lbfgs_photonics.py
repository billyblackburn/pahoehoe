"""Example: 2D Maxwell FDTD inverse silicon-photonics beam splitter via standard SciPy L-BFGS-B.

Plugs our pure-Slang `[Differentiable]` `bwd_diff()` FDTD adjoint solver directly into
`scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` via `pahoe.photonic_fdtd` +
`pahoe.scipy_objective` with box constraints `bounds=[(1.0, 3.5)]` — zero hand-rolled
optimizer, zero PyTorch, zero CUDA.

Run (requires optional `scipy`):
    pip install scipy
    python examples/scipy_lbfgs_photonics.py
"""

from __future__ import annotations

import time

import numpy as np
import pahoe


def main() -> None:
    w, h, pad, steps, win_start = 40, 40, 6, 48, 34
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    src_x, src_y = 9, 20

    # Fixed silicon waveguides (input + 2 split output ports) + 20x12 active design region
    eps_base = np.ones((h, w), dtype=np.float32)
    eps_base[18:22, 6:14] = 3.2
    eps_base[12:16, 26:34] = 3.2
    eps_base[24:28, 26:34] = 3.2
    design_slice = (slice(10, 30), slice(14, 26))

    pmask = np.zeros((h, w), dtype=np.float32)
    pmask[12:16, 29:32] = 1.0
    pmask[24:28, 29:32] = 1.0

    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("scipy_lbfgs_photonics.py requires SciPy: pip install scipy") from exc

    with pahoe.Device(0) as dev:
        sim = pahoe.photonic_fdtd(
            (h, w),
            pad=pad,
            steps=steps,
            win_start=win_start,
            dt=dt,
            omega=omega,
            sigma2=sigma2,
            source=(src_x, src_y),
            device=dev,
        )
        pmask_gpu = pahoe.asarray(pmask, device=dev)
        x0 = np.full((20, 12), 2.0, dtype=np.float64)
        p0 = sim.power_design(x0, eps_base, design_slice, pmask_gpu)
        scale = 1.0 / max(p0, 1e-12)

        def maxwell_loss_and_grad(x_design_gpu: pahoe.Array):
            power, grad_design = sim.power_and_grad_design(x_design_gpu, eps_base, design_slice, pmask_gpu)
            return -power * scale, grad_design * scale

        obj = pahoe.scipy_objective(maxwell_loss_and_grad, shape=x0.shape, device=dev)
        t0 = time.perf_counter()
        res = minimize(
            obj,
            x0.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1.0, 3.5)] * x0.size,
            options={"maxiter": 25, "ftol": 1e-9, "gtol": 1e-7},
        )
        dt_s = time.perf_counter() - t0
        x_opt = res.x.reshape(x0.shape)
        assert x_opt.shape == x0.shape
        p_end = -float(res.fun) / scale
        assert p_end > p0 * 3.0, f"Expected >3x power gain, got {p_end / p0:.2f}x"
        print(
            f"scipy L-BFGS-B Maxwell FDTD OK: power {p0:.3e} -> {p_end:.3e} "
            f"({p_end / p0:.2f}x gain in {res.nit} iters / {obj.n_evals} evals, {dt_s:.2f}s)"
        )


if __name__ == "__main__":
    main()

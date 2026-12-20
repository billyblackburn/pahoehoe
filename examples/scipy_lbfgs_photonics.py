"""Example: 2D Maxwell FDTD inverse silicon-photonics beam splitter via standard SciPy L-BFGS-B.

Plugs our pure-Slang `[Differentiable]` `bwd_diff()` FDTD adjoint solver directly into
`scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` via `pahoe.photonic_fdtd` +
`pahoe.scipy_objective` with box constraints `bounds=[(1.0, 3.5)]` — zero hand-rolled
optimizer, zero PyTorch, zero CUDA.

The solver adjusts the permittivity of a 20x12 design block so light launched into one input
waveguide is split between two output waveguides; the objective is total time-averaged power
in both output ports, and the adjoint gradient comes from a single backward FDTD sweep.

Stepping in for: the forward/adjoint FDTD evaluations inside SciPy's ``minimize(..., jac=True)``
loop (the role normally played by CUDA/ROCm FDTD packages or hand-written NumPy/PyTorch kernels).
SciPy still drives L-BFGS-B and bounds; ``pahoe.photonic_fdtd`` supplies the custom Slang kernels.

Run (requires optional `scipy`):
    pip install scipy
    python examples/scipy_lbfgs_photonics.py
"""

from __future__ import annotations

import time

import numpy as np
import pahoe


def main() -> None:
    # Simulation grid and time-stepping parameters:
    # - (w, h) = 40x40 cells (indexed [y, x]); pad=6 adds absorbing boundary cells around it.
    # - steps=48 FDTD steps, averaging output |Ez|^2 from step 34 onward (15-step window).
    # - dt is the FDTD timestep, omega the source's angular frequency, and sigma2 the squared
    #   width of the vertical Gaussian current source centered on src_y.
    # - source (9, 20) sits inside the input waveguide at the left edge of the grid.
    w, h, pad, steps, win_start = 40, 40, 6, 48, 34
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    src_x, src_y = 9, 20

    # Fixed silicon waveguides (input on the left, two output branches on the right) plus a
    # 20x12 active design block (rows 10:30, cols 14:26) whose permittivity is optimized.
    eps_base = np.ones((h, w), dtype=np.float32)
    eps_base[18:22, 6:14] = 3.2
    eps_base[12:16, 26:34] = 3.2
    eps_base[24:28, 26:34] = 3.2
    design_slice = (slice(10, 30), slice(14, 26))

    # Port monitor masks placed inside both output waveguides; power is sum(mask * Ez^2).
    pmask = np.zeros((h, w), dtype=np.float32)
    pmask[12:16, 29:32] = 1.0
    pmask[24:28, 29:32] = 1.0

    # Import SciPy only after setting up data so a missing package gives one clear message.
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("scipy_lbfgs_photonics.py requires SciPy: pip install scipy") from exc

    with pahoe.Device(0) as dev:
        # One handle owns the Slang forward/adjoint kernels and persistent FDTD buffers,
        # so geometry parameters are packed once and reused across every optimizer evaluation.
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
        # Upload the fixed port mask once.
        pmask_gpu = pahoe.asarray(pmask, device=dev)

        # Optimize the 20x12 design block; start from uniform permittivity 2.0.
        x0 = np.full((20, 12), 2.0, dtype=np.float64)
        # Baseline port power with the unoptimized design (no gradient needed here).
        p0 = sim.power_design(x0, eps_base, design_slice, pmask_gpu)
        # Work in normalized units so losses/gradients are O(1) and L-BFGS-B's line search
        # does not have to contend with very small raw powers.
        scale = 1.0 / max(p0, 1e-12)

        def maxwell_loss_and_grad(x_design_gpu: pahoe.Array):
            # power_and_grad_design returns (port_power, d(-port_power)/d design), where the
            # gradient is the adjoint derivative for the 20x12 block only.
            power, grad_design = sim.power_and_grad_design(
                x_design_gpu, eps_base, design_slice, pmask_gpu
            )
            # Minimize negative power to maximize transmitted power; scale gradient identically.
            return -power * scale, grad_design * scale

        # Wrap the shaped GPU callback as a flat-vector SciPy objective (uploads each trial x).
        obj = pahoe.scipy_objective(maxwell_loss_and_grad, shape=x0.shape, device=dev)
        t0 = time.perf_counter()
        res = minimize(
            obj,
            x0.ravel(),
            method="L-BFGS-B",
            jac=True,
            # Keep every design pixel within a physical permittivity range [1.0, 3.5].
            bounds=[(1.0, 3.5)] * x0.size,
            options={"maxiter": 25, "ftol": 1e-9, "gtol": 1e-7},
        )
        dt_s = time.perf_counter() - t0

        # SciPy returns a flat vector; recover the design shape and final port power.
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

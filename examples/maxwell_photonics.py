"""Headless CLI example: 2D Maxwell FDTD inverse silicon-photonics beam splitter via Slang bwd_diff().

Uses the reusable `pahoe.photonic_fdtd(...)` handle so this script stays focused on the
photonics geometry and optimizer instead of buffer/kernel boilerplate. A small hand-written
Adam loop updates a 20x12 permittivity design block to maximize power delivered to two output
waveguides. No SciPy/PyTorch/CUDA is required; see ``examples/scipy_lbfgs_photonics.py`` for
the same physics driven by standard SciPy L-BFGS-B.

Stepping in for: a PyTorch/JAX FDTD optimization loop — the custom Slang forward/adjoint kernels
cover what an FDTD library would provide, and the update loop below implements Adam directly
instead of calling ``torch.optim.Adam``. There is no drop-in Vulkan FDTD package here, so the
reusable kernels live behind ``pahoe.photonic_fdtd``; SciPy is not required.

Run:
    python examples/maxwell_photonics.py
"""

from __future__ import annotations

import time

import numpy as np
import pahoe


def main() -> None:
    # Grid 40x40 with pad=6 absorbing cells, 48 FDTD steps, output power averaged over steps
    # 34..48. dt/omega configure FDTD time stepping and source frequency; sigma2 is the
    # squared width of the vertical Gaussian current source centered at src_y.
    w, h, pad, steps, win_start, opt_steps = 40, 40, 6, 48, 34, 30
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    # Point source at (x, y) inside the left input waveguide.
    src_x, src_y = 9, 20

    # Fixed silicon waveguides (input + 2 split output ports) and 20x12 active design region.
    # Arrays are indexed [y, x]: input rows 18:22 cols 6:14; outputs at rows 12:16 and 24:28.
    eps_base = np.ones((h, w), dtype=np.float32)
    eps_base[18:22, 6:14] = 3.2
    eps_base[12:16, 26:34] = 3.2
    eps_base[24:28, 26:34] = 3.2

    # Design mask for the 20x12 block (rows 10:30, cols 14:26); total-grid initial
    # permittivity equals eps_base outside the block and 2.0 inside it.
    dmask = np.zeros((h, w), dtype=np.float32)
    dmask[10:30, 14:26] = 1.0
    eps_np = eps_base.copy()
    eps_np[dmask > 0] = 2.0

    # Masks inside both output waveguides measure transmitted time-averaged port power.
    pmask = np.zeros((h, w), dtype=np.float32)
    pmask[12:16, 29:32] = 1.0
    pmask[24:28, 29:32] = 1.0

    with pahoe.Device(0) as dev:
        # Reuse one solver handle across all Adam iterations: kernels are compiled once and
        # forward/adjoint fields stay resident on the GPU.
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
        # Upload current permittivity, fixed background, monitor mask, and design mask once.
        eps = pahoe.asarray(eps_np, device=dev)
        eps_base_gpu = pahoe.asarray(eps_base, device=dev)
        pmask_gpu = pahoe.asarray(pmask, device=dev)
        dmask_gpu = pahoe.asarray(dmask, device=dev)
        design = dmask_gpu > 0  # boolean mask selecting only the 20x12 design cells

        # Port power before any optimization, used as the baseline for the reported gain.
        p0 = sim.power(eps, pmask_gpu)

        # Adam state (first/second moment estimates) allocated on the GPU; no host round-trips
        # are needed inside the optimization loop except the kernel launches themselves.
        t0 = time.perf_counter()
        m = pahoe.zeros((h, w), dtype=pahoe.float32, device=dev)
        v = pahoe.zeros((h, w), dtype=pahoe.float32, device=dev)
        lr, b1, b2 = 0.08, 0.9, 0.999

        for step in range(1, opt_steps + 1):
            # Adjoint sweep: returns port power and d(-port_power)/d(eps) on the full grid.
            # Minimizing -power with gradient descent therefore increases output power.
            _, grad = sim.power_and_grad(eps, pmask_gpu)
            # Zero the gradient outside the design window so fixed geometry cannot change.
            grad = grad * dmask_gpu
            # Standard Adam moment updates with bias correction for the first few steps.
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * (grad * grad)
            m_hat = m / (1.0 - b1**step)
            v_hat = v / (1.0 - b2**step)
            eps = eps - lr * m_hat / (pahoe.sqrt(v_hat) + 1e-8)
            # Clamp design permittivity to [1.0, 3.5] and restore fixed cells outside the block.
            eps = pahoe.where(design, pahoe.clip(eps, 1.0, 3.5), eps_base_gpu)

        # Evaluate final port power for the optimized design and report improvement/time.
        p_end = sim.power(eps, pmask_gpu)
        dt_s = time.perf_counter() - t0
        assert p_end > p0 * 1.5
        print(f"maxwell_photonics.py OK: power {p0:.4f} -> {p_end:.4f} ({p_end / p0:.2f}x gain in {dt_s:.2f}s)")


if __name__ == "__main__":
    main()

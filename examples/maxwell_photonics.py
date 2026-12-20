"""Headless CLI example: 2D Maxwell FDTD inverse silicon-photonics beam splitter via Slang bwd_diff().

Uses the reusable `pahoe.photonic_fdtd(...)` handle so this script stays focused on the
photonics geometry and optimizer instead of buffer/kernel boilerplate.

Run:
    python examples/maxwell_photonics.py
"""

from __future__ import annotations

import time

import numpy as np
import pahoe


def main() -> None:
    w, h, pad, steps, win_start, opt_steps = 40, 40, 6, 48, 34, 30
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    src_x, src_y = 9, 20

    # Fixed silicon waveguides (input + 2 split output ports) and 20x12 active design region.
    eps_base = np.ones((h, w), dtype=np.float32)
    eps_base[18:22, 6:14] = 3.2
    eps_base[12:16, 26:34] = 3.2
    eps_base[24:28, 26:34] = 3.2

    dmask = np.zeros((h, w), dtype=np.float32)
    dmask[10:30, 14:26] = 1.0
    eps_np = eps_base.copy()
    eps_np[dmask > 0] = 2.0

    pmask = np.zeros((h, w), dtype=np.float32)
    pmask[12:16, 29:32] = 1.0
    pmask[24:28, 29:32] = 1.0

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
        eps = pahoe.asarray(eps_np, device=dev)
        eps_base_gpu = pahoe.asarray(eps_base, device=dev)
        pmask_gpu = pahoe.asarray(pmask, device=dev)
        dmask_gpu = pahoe.asarray(dmask, device=dev)
        design = dmask_gpu > 0

        p0 = sim.power(eps, pmask_gpu)
        t0 = time.perf_counter()
        m = pahoe.zeros((h, w), dtype=pahoe.float32, device=dev)
        v = pahoe.zeros((h, w), dtype=pahoe.float32, device=dev)
        lr, b1, b2 = 0.08, 0.9, 0.999
        for step in range(1, opt_steps + 1):
            _, grad = sim.power_and_grad(eps, pmask_gpu)
            grad = grad * dmask_gpu
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * (grad * grad)
            m_hat = m / (1.0 - b1**step)
            v_hat = v / (1.0 - b2**step)
            eps = eps - lr * m_hat / (pahoe.sqrt(v_hat) + 1e-8)
            eps = pahoe.where(design, pahoe.clip(eps, 1.0, 3.5), eps_base_gpu)

        p_end = sim.power(eps, pmask_gpu)
        dt_s = time.perf_counter() - t0
        assert p_end > p0 * 1.5
        print(f"maxwell_photonics.py OK: power {p0:.4f} -> {p_end:.4f} ({p_end / p0:.2f}x gain in {dt_s:.2f}s)")


if __name__ == "__main__":
    main()

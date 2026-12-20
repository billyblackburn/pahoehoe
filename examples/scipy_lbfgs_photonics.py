"""Example: 2D Maxwell FDTD inverse silicon-photonics beam splitter via standard SciPy L-BFGS-B.

Plugs our pure-Slang `[Differentiable]` `bwd_diff()` FDTD adjoint solver directly into
`scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` via `pahoe.scipy_objective`
with box constraints `bounds=[(1.0, 3.5)]` — zero hand-rolled optimizer, zero PyTorch,
zero CUDA.

Run (requires optional `scipy`):
    pip install scipy
    python examples/scipy_lbfgs_photonics.py
"""

from __future__ import annotations

import math
import struct
import time

import numpy as np
import pahoe


def main() -> None:
    w, h, pad, steps, win_start = 40, 40, 6, 48, 34
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    src_x, src_y = 9, 20
    win_len = steps - win_start + 1
    loss_weight = -2.0 / win_len

    # Fixed silicon waveguides (input + 2 split output ports) + 20x12 active design region
    eps_base = np.ones((h, w), dtype=np.float32)
    eps_base[18:22, 6:14] = 3.2
    eps_base[12:16, 26:34] = 3.2
    eps_base[24:28, 26:34] = 3.2
    dmask = np.zeros((h, w), dtype=np.float32)
    dmask[10:30, 14:26] = 1.0
    design_slice = (slice(10, 30), slice(14, 26))

    pmask = np.zeros((h, w), dtype=np.float32)
    pmask[12:16, 29:32] = 1.0
    pmask[24:28, 29:32] = 1.0

    with pahoe.Device(0) as dev:
        k_h = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_h_fwd", num_buffers=6, push_bytes=32)
        k_e = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_e_fwd", num_buffers=6, push_bytes=32)
        k_eb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_e_bwd", num_buffers=8, push_bytes=32)
        k_hb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_h_bwd", num_buffers=8, push_bytes=32)
        k_ia = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_intensity_grad_add", num_buffers=4, push_bytes=16)
        k_mg = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_mask_grad", num_buffers=4, push_bytes=16)
        k_z = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_zero_two", num_buffers=4, push_bytes=16)

        n = w * h
        g2 = ((w + 15) // 16, (h + 15) // 16, 1)
        g1 = ((n + 255) // 256, 1, 1)
        zeros = np.zeros((h, w), np.float32)

        ez = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hx = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hy = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        b_pm, b_dm = dev.from_numpy(pmask), dev.from_numpy(dmask)
        g_ez, g_hx, g_hy = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_ez2, g_hx2, g_hy2 = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_eps = dev.buffer((h, w), np.float32)

        pc_bwd = struct.pack("<IIIIIfff", w, h, pad, 0, 0, dt, 0.0, 1.0)
        pc_z = struct.pack("<Ifff", n, 0.0, 0.0, 0.0)
        pc_l = struct.pack("<Ifff", n, loss_weight, 0.0, 0.0)

        def eval_raw(x_design_np: np.ndarray) -> tuple[float, np.ndarray]:
            eps_full = eps_base.copy()
            eps_full[design_slice] = x_design_np.astype(np.float32)
            b_eps = dev.from_numpy(eps_full)

            # Forward FDTD rollout
            for t in range(steps):
                amp = min(1.0, (t + 1) / 8.0) * math.sin(omega * (t + 1))
                pc = struct.pack("<IIIIIfff", w, h, pad, src_x, src_y, dt, amp, sigma2)
                k_h.dispatch([ez[t], hx[t], hy[t], b_eps, hx[t + 1], hy[t + 1]], g2, push=pc)
                k_e.dispatch([ez[t], hx[t + 1], hy[t + 1], b_eps, ez[t + 1], ez[t + 1]], g2, push=pc)

            port_pwr = sum(float(np.sum(pmask * ez[t].to_numpy() ** 2)) for t in range(win_start, steps + 1)) / win_len

            # Reverse-mode adjoint via Slang bwd_diff()
            k_z.dispatch([b_eps, b_eps, g_ez, g_hx], g1, push=pc_z)
            k_z.dispatch([b_eps, b_eps, g_hy, g_eps], g1, push=pc_z)
            cez, chx, chy, nez, nhx, nhy = g_ez, g_hx, g_hy, g_ez2, g_hx2, g_hy2
            for t in range(steps - 1, -1, -1):
                if t + 1 >= win_start:
                    k_ia.dispatch([ez[t + 1], b_pm, cez, cez], g1, push=pc_l)
                k_z.dispatch([b_eps, b_eps, nez, nhx], g1, push=pc_z)
                k_z.dispatch([b_eps, b_eps, nhy, nhy], g1, push=pc_z)
                k_eb.dispatch([hx[t + 1], hy[t + 1], b_eps, cez, nez, chx, chy, g_eps], g2, push=pc_bwd)
                k_hb.dispatch([chx, chy, b_eps, cez, nez, nhx, nhy, g_eps], g2, push=pc_bwd)
                cez, chx, chy, nez, nhx, nhy = nez, nhx, nhy, cez, chx, chy
            k_mg.dispatch([b_eps, b_dm, g_eps, g_eps], g1, push=pc_z)

            grad_design = g_eps.to_numpy()[design_slice]
            return port_pwr, grad_design

        x0 = np.full((20, 12), 2.0, dtype=np.float64)
        p0, _ = eval_raw(x0)
        scale = 1.0 / max(p0, 1e-12)

        def maxwell_loss_and_grad(x_design_gpu: pahoe.Array):
            port_pwr, grad_design = eval_raw(x_design_gpu.to_numpy())
            return -port_pwr * scale, grad_design * scale

        try:
            from scipy.optimize import minimize
        except ImportError as exc:
            raise SystemExit("scipy_lbfgs_photonics.py requires SciPy: pip install scipy") from exc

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

"""Finite-difference permittivity gradient check and inverse-photonics beam-splitter test."""

from __future__ import annotations

import math
import struct

import numpy as np
import pahoe
import pytest

pw_photonics = pytest.importorskip("pahoe_workloads.photonics")

pytestmark = pytest.mark.vulkan


def _fdtd_fwd(k_h, k_e, ez, hx, hy, b_eps, w, h, pad, src_x, src_y, dt, omega, src_sigma2):
    grid = ((w + 15) // 16, (h + 15) // 16, 1)
    steps = len(ez) - 1
    for t in range(steps):
        # Smoothly ramped sinusoidal optical source
        ramp = min(1.0, (t + 1) / 8.0)
        amp = ramp * math.sin(omega * (t + 1))
        pc = struct.pack("<IIIIIfff", w, h, pad, src_x, src_y, dt, amp, src_sigma2)
        k_h.dispatch([ez[t], hx[t], hy[t], b_eps, hx[t + 1], hy[t + 1]], grid, push=pc)
        k_e.dispatch([ez[t], hx[t + 1], hy[t + 1], b_eps, ez[t + 1], ez[t + 1]], grid, push=pc)


def _fdtd_bwd(k_e_bwd, k_h_bwd, k_iadd, k_zero, ez, hx, hy, b_eps, b_pmask, g_ez, g_hx, g_hy, g_ez2, g_hx2, g_hy2, g_eps, w, h, pad, dt, win_start, loss_weight):
    grid_2d = ((w + 15) // 16, (h + 15) // 16, 1)
    n = w * h
    grid_1d = ((n + 255) // 256, 1, 1)
    pc = struct.pack("<IIIIIfff", w, h, pad, 0, 0, dt, 0.0, 1.0)
    pc_z = struct.pack("<Ifff", n, 0.0, 0.0, 0.0)
    pc_l = struct.pack("<Ifff", n, loss_weight, 0.0, 0.0)

    # Zero running adjoints and g_eps
    k_zero.dispatch([b_eps, b_eps, g_ez, g_hx], grid_1d, push=pc_z)
    k_zero.dispatch([b_eps, b_eps, g_hy, g_eps], grid_1d, push=pc_z)

    steps = len(ez) - 1
    cez, chx, chy = g_ez, g_hx, g_hy
    nez, nhx, nhy = g_ez2, g_hx2, g_hy2

    for t in range(steps - 1, -1, -1):
        if t + 1 >= win_start:
            k_iadd.dispatch([ez[t + 1], b_pmask, cez, cez], grid_1d, push=pc_l)

        # Zero next-step adjoint buffers
        k_zero.dispatch([b_eps, b_eps, nez, nhx], grid_1d, push=pc_z)
        k_zero.dispatch([b_eps, b_eps, nhy, nhy], grid_1d, push=pc_z)

        # Reverse E-step: ez[t+1] = f(ez[t], hx[t+1], hy[t+1], eps)
        # Propagates cez -> nez (ez[t]), accumulates into chx/chy (hx/hy[t+1]), and accumulates g_eps
        k_e_bwd.dispatch([hx[t + 1], hy[t + 1], b_eps, cez, nez, chx, chy, g_eps], grid_2d, push=pc)

        # Reverse H-step: (hx[t+1], hy[t+1]) = f(hx[t], hy[t], ez[t])
        # Propagates chx, chy -> nhx, nhy and accumulates into nez (ez[t])
        k_h_bwd.dispatch([chx, chy, b_eps, cez, nez, nhx, nhy, g_eps], grid_2d, push=pc)

        cez, chx, chy, nez, nhx, nhy = nez, nhx, nhy, cez, chx, chy


def test_maxwell_fdtd_multistep_bwd_matches_finite_differences():
    rng = np.random.default_rng(0)
    w, h, pad, steps = 20, 20, 4, 14
    dt, omega, sigma2 = 0.5, 0.55, 4.0
    src_x, src_y = 6, 10
    win_start = 10
    loss_weight = -2.0 / (steps - win_start + 1)

    eps_np = rng.uniform(1.2, 2.8, size=(h, w)).astype(np.float32)
    pmask_np = np.zeros((h, w), dtype=np.float32)
    pmask_np[8:13, 13:15] = 1.0

    with pahoe.Device(0) as dev:
        k_h = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_h_fwd", num_buffers=6, push_bytes=32)
        k_e = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_e_fwd", num_buffers=6, push_bytes=32)
        k_eb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_e_bwd", num_buffers=8, push_bytes=32)
        k_hb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_h_bwd", num_buffers=8, push_bytes=32)
        k_ia = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_intensity_grad_add", num_buffers=4, push_bytes=16)
        k_z = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_zero_two", num_buffers=4, push_bytes=16)

        zeros = np.zeros((h, w), np.float32)
        ez = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hx = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hy = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        b_eps = dev.from_numpy(eps_np)
        b_pmask = dev.from_numpy(pmask_np)

        g_ez, g_hx, g_hy = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_ez2, g_hx2, g_hy2 = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_eps = dev.buffer((h, w), np.float32)

        _fdtd_fwd(k_h, k_e, ez, hx, hy, b_eps, w, h, pad, src_x, src_y, dt, omega, sigma2)
        _fdtd_bwd(k_eb, k_hb, k_ia, k_z, ez, hx, hy, b_eps, b_pmask, g_ez, g_hx, g_hy, g_ez2, g_hx2, g_hy2, g_eps, w, h, pad, dt, win_start, loss_weight)
        grad_slang = g_eps.to_numpy().reshape(-1)

        def eval_loss(e_arr):
            b_eps.upload(e_arr)
            _fdtd_fwd(k_h, k_e, ez, hx, hy, b_eps, w, h, pad, src_x, src_y, dt, omega, sigma2)
            total = 0.0
            for t in range(win_start, steps + 1):
                f = ez[t].to_numpy()
                total += float(np.sum(pmask_np * f * f))
            return -total / (steps - win_start + 1)

        eps_fd = 1e-3
        for idx in (10 * w + 8, 10 * w + 10, 9 * w + 11, 11 * w + 12):
            ep = eps_np.reshape(-1).copy()
            ep[idx] += eps_fd
            em = eps_np.reshape(-1).copy()
            em[idx] -= eps_fd
            fd = (eval_loss(ep.reshape(h, w)) - eval_loss(em.reshape(h, w))) / (2.0 * eps_fd)
            assert abs(grad_slang[idx] - fd) < 3e-4, f"idx={idx}: slang={grad_slang[idx]} vs fd={fd}"


def test_photonic_fdtd_wrapper_gradient_and_design_slice():
    rng = np.random.default_rng(1)
    w, h, pad, steps = 20, 20, 4, 14
    dt, omega, sigma2 = 0.5, 0.55, 4.0
    src_x, src_y = 6, 10
    win_start = 10
    eps_np = rng.uniform(1.2, 2.8, size=(h, w)).astype(np.float32)
    pmask_np = np.zeros((h, w), dtype=np.float32)
    pmask_np[8:13, 13:15] = 1.0

    with pahoe.Device(0) as dev:
        sim = pw_photonics.photonic_fdtd(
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
        pm = pahoe.asarray(pmask_np, device=dev)
        power, grad = sim.power_and_grad(eps_np, pm)
        assert power > 0.0 and grad.shape == (h, w)
        eps_fd = 1e-3
        idx = (10, 8)
        ep = eps_np.copy()
        ep[idx] += eps_fd
        em = eps_np.copy()
        em[idx] -= eps_fd
        fd = (sim.power(ep, pm) - sim.power(em, pm)) / (2.0 * eps_fd)
        # returned gradient is d(-port_power)/d eps
        assert abs(grad.to_numpy()[idx] + fd) < 5e-4

        eps_base = eps_np.copy()
        design_slice = (slice(5, 10), slice(4, 9))
        eps_base[design_slice] = 2.0
        x0 = rng.uniform(1.2, 2.8, size=(5, 5)).astype(np.float32)
        p_design, grad_design = sim.power_and_grad_design(x0, eps_base, design_slice, pm)
        assert grad_design.shape == (5, 5)
        full = eps_base.copy()
        full[design_slice] = x0
        p_ref, grad_ref = sim.power_and_grad(full, pm)
        assert math.isclose(p_design, p_ref, rel_tol=1e-6)
        np.testing.assert_allclose(grad_design.to_numpy(), grad_ref.to_numpy()[design_slice], rtol=1e-6, atol=1e-8)
        assert math.isclose(sim.power_design(x0, eps_base, design_slice, pm), p_ref, rel_tol=1e-6)

        with pytest.raises(ValueError):
            pw_photonics.photonic_fdtd((h, w), steps=10, win_start=11, device=dev)
        with pytest.raises(ValueError):
            sim.power(np.zeros((h, w + 1), np.float32), pm)


def test_maxwell_fdtd_two_port_splitter_optimizes():
    w, h, pad, steps = 40, 40, 6, 48
    dt, omega, sigma2 = 0.5, 0.52, 4.0
    src_x, src_y = 9, 20
    win_start = 34
    loss_weight = -2.0 / (steps - win_start + 1)

    eps_np = np.ones((h, w), dtype=np.float32)
    # Input & dual output silicon waveguides (eps = 3.2)
    eps_np[18:22, 6:14] = 3.2
    eps_np[12:16, 26:34] = 3.2
    eps_np[24:28, 26:34] = 3.2
    # Central design region (initially uniform eps = 2.0)
    dmask_np = np.zeros((h, w), dtype=np.float32)
    dmask_np[10:30, 14:26] = 1.0
    eps_np[10:30, 14:26] = 2.0

    # Output port power monitor mask (positive at both output ports)
    pmask_np = np.zeros((h, w), dtype=np.float32)
    pmask_np[12:16, 29:32] = 1.0
    pmask_np[24:28, 29:32] = 1.0

    with pahoe.Device(0) as dev:
        k_h = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_h_fwd", num_buffers=6, push_bytes=32)
        k_e = dev.load_slang("domains/maxwell_fdtd_fwd.slang", entry="fdtd_e_fwd", num_buffers=6, push_bytes=32)
        k_eb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_e_bwd", num_buffers=8, push_bytes=32)
        k_hb = dev.load_slang("domains/maxwell_fdtd_bwd.slang", entry="fdtd_h_bwd", num_buffers=8, push_bytes=32)
        k_ia = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_intensity_grad_add", num_buffers=4, push_bytes=16)
        k_mg = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_mask_grad", num_buffers=4, push_bytes=16)
        k_ce = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_clamp_eps", num_buffers=4, push_bytes=16)
        k_z = dev.load_slang("domains/maxwell_fdtd_loss.slang", entry="fdtd_zero_two", num_buffers=4, push_bytes=16)
        k_adam = dev.load_slang("autodiff/neural_field_adam.slang", entry="adam_step", num_buffers=4, push_bytes=16)

        zeros = np.zeros((h, w), np.float32)
        ez = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hx = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        hy = [dev.from_numpy(zeros) for _ in range(steps + 1)]
        b_eps = dev.from_numpy(eps_np)
        b_pmask = dev.from_numpy(pmask_np)
        b_dmask = dev.from_numpy(dmask_np)

        g_ez, g_hx, g_hy = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_ez2, g_hx2, g_hy2 = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_eps = dev.buffer((h, w), np.float32)
        b_m, b_v = dev.from_numpy(zeros), dev.from_numpy(zeros)

        n = w * h
        grid_1d = ((n + 255) // 256, 1, 1)

        def port_power():
            _fdtd_fwd(k_h, k_e, ez, hx, hy, b_eps, w, h, pad, src_x, src_y, dt, omega, sigma2)
            return sum(float(np.sum(pmask_np * ez[t].to_numpy() ** 2)) for t in range(win_start, steps + 1)) / (steps - win_start + 1)

        p0 = port_power()
        for step in range(1, 41):
            _fdtd_fwd(k_h, k_e, ez, hx, hy, b_eps, w, h, pad, src_x, src_y, dt, omega, sigma2)
            _fdtd_bwd(k_eb, k_hb, k_ia, k_z, ez, hx, hy, b_eps, b_pmask, g_ez, g_hx, g_hy, g_ez2, g_hx2, g_hy2, g_eps, w, h, pad, dt, win_start, loss_weight)
            k_mg.dispatch([b_eps, b_dmask, g_eps, g_eps], grid_1d, push=struct.pack("<Ifff", n, 0.0, 0.0, 0.0))
            bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
            k_adam.dispatch([b_eps, g_eps, b_m, b_v], grid_1d, push=struct.pack("<Ifff", n, 0.08, bc1, bc2))
            k_ce.dispatch([b_eps, b_dmask, b_eps, b_eps], grid_1d, push=struct.pack("<Ifff", n, 0.0, 1.0, 3.5))

        p_end = port_power()
        assert p_end > p0 * 1.8, f"Photonic beam splitter did not improve: {p0:.5f} -> {p_end:.5f}"

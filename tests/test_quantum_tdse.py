"""Finite-difference potential-gradient check and quantum wavepacket steering test for 2D TDSE."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt):
    grid = ((w + 15) // 16, (h + 15) // 16, 1)
    pc_r = struct.pack("<IIff", w, h, dt, 1.0)
    pc_i = struct.pack("<IIff", w, h, dt, -1.0)
    for t in range(len(pr) - 1):
        k_fwd.dispatch([pr[t], pi[t], b_v, pr[t + 1]], grid, push=pc_r)
        k_fwd.dispatch([pi[t], pr[t + 1], b_v, pi[t + 1]], grid, push=pc_i)


def _tdse_bwd(k_bwd, k_zero, pr, pi, b_v, g_r, g_i, g_r2, g_i2, g_v, w, h, dt):
    grid_2d = ((w + 15) // 16, (h + 15) // 16, 1)
    n = w * h
    grid_1d = ((n + 255) // 256, 1, 1)
    pc_r = struct.pack("<IIff", w, h, dt, 1.0)
    pc_i = struct.pack("<IIff", w, h, dt, -1.0)
    pc_z = struct.pack("<Iff", n, 0.0, 0.0)

    # Zero g_v once before accumulating across all time steps
    k_zero.dispatch([b_v, b_v, b_v, g_v, g_r2], grid_1d, push=pc_z)
    cr, ci, nr, ni = g_r, g_i, g_r2, g_i2
    for t in range(len(pr) - 2, -1, -1):
        # Zero nr, ni
        k_zero.dispatch([b_v, b_v, b_v, nr, ni], grid_1d, push=pc_z)
        # Reverse imag half-step: pi[t+1] = f(pi[t], pr[t+1], V, -1)
        k_bwd.dispatch([pi[t], pr[t + 1], b_v, ci, ni, cr, g_v], grid_2d, push=pc_i)
        # Reverse real half-step: pr[t+1] = f(pr[t], pi[t], V, +1)
        k_bwd.dispatch([pr[t], pi[t], b_v, cr, nr, ni, g_v], grid_2d, push=pc_r)
        cr, ci, nr, ni = nr, ni, cr, ci
    return g_v


def _make_wavepacket(w, h, x0, y0, kx, ky, sigma=3.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    env = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma * sigma))
    phase = kx * (xx - x0) + ky * (yy - y0)
    pr = (env * np.cos(phase)).astype(np.float32)
    pi = (env * np.sin(phase)).astype(np.float32)
    norm = float(np.sqrt(np.sum(pr * pr + pi * pi)))
    return pr / norm, pi / norm


def test_tdse_multistep_potential_bwd_matches_finite_differences():
    rng = np.random.default_rng(0)
    w, h, steps = 16, 16, 6
    dt = 0.08
    pr0, pi0 = _make_wavepacket(w, h, 5.5, 7.5, 0.7, 0.1, sigma=2.2)
    v_np = rng.uniform(-0.3, 0.3, size=(h, w)).astype(np.float32)
    tr, ti = _make_wavepacket(w, h, 10.5, 7.5, 0.0, 0.0, sigma=2.2)
    tgt_prob = (tr * tr + ti * ti).astype(np.float32)

    with pahoe.Device(0) as dev:
        k_fwd = dev.load_slang("domains/quantum_tdse_fwd.slang", entry="tdse_step_fwd", num_buffers=4, push_bytes=16)
        k_bwd = dev.load_slang("domains/quantum_tdse_bwd.slang", entry="tdse_step_bwd", num_buffers=7, push_bytes=16)
        k_loss = dev.load_slang("domains/quantum_tdse_loss.slang", entry="tdse_prob_mse_bwd", num_buffers=5, push_bytes=12)
        k_zero = dev.load_slang("domains/quantum_tdse_loss.slang", entry="tdse_zero_pair", num_buffers=5, push_bytes=12)

        pr = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        pi = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        pr[0].upload(pr0)
        pi[0].upload(pi0)
        b_v = dev.from_numpy(v_np)
        b_tgt = dev.from_numpy(tgt_prob)
        g_r, g_i = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_r2, g_i2 = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_v = dev.buffer((h, w), np.float32)

        _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
        # Verify probability norm is well-conserved by symplectic leapfrog
        p_end = pr[-1].to_numpy() ** 2 + pi[-1].to_numpy() ** 2
        assert abs(float(p_end.sum()) - 1.0) < 0.05

        n = w * h
        k_loss.dispatch([pr[-1], pi[-1], b_tgt, g_r, g_i], ((n + 255) // 256, 1, 1), push=struct.pack("<Iff", n, 1.0, 0.0))
        _tdse_bwd(k_bwd, k_zero, pr, pi, b_v, g_r, g_i, g_r2, g_i2, g_v, w, h, dt)
        grad_v_slang = g_v.to_numpy().reshape(-1)

        # Central finite differences wrt potential V(x,y)
        eps = 1e-3
        for idx in (16 * 7 + 5, 16 * 7 + 8, 16 * 8 + 7, 16 * 6 + 6):
            vp = v_np.reshape(-1).copy()
            vm = v_np.reshape(-1).copy()
            vp[idx] += eps
            vm[idx] -= eps

            b_v.upload(vp.reshape(h, w))
            _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
            prob_p = pr[-1].to_numpy() ** 2 + pi[-1].to_numpy() ** 2
            loss_p = float(np.sum((prob_p - tgt_prob) ** 2))

            b_v.upload(vm.reshape(h, w))
            _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
            prob_m = pr[-1].to_numpy() ** 2 + pi[-1].to_numpy() ** 2
            loss_m = float(np.sum((prob_m - tgt_prob) ** 2))

            fd = (loss_p - loss_m) / (2.0 * eps)
            assert abs(grad_v_slang[idx] - fd) < 2e-4, f"idx={idx}: slang={grad_v_slang[idx]} vs fd={fd}"


def test_tdse_quantum_steering_converges():
    w, h, steps = 32, 32, 36
    dt = 0.12
    # Wavepacket travels ~4.8 cells in x (10 -> ~14.8); steer it UP to (15.0, 12.5) via sculpted V(x,y)
    pr0, pi0 = _make_wavepacket(w, h, 10.0, 16.0, 1.1, 0.0, sigma=2.8)
    tr, ti = _make_wavepacket(w, h, 15.0, 12.5, 0.0, 0.0, sigma=2.6)
    tgt_prob = (tr * tr + ti * ti).astype(np.float32)

    with pahoe.Device(0) as dev:
        k_fwd = dev.load_slang("domains/quantum_tdse_fwd.slang", entry="tdse_step_fwd", num_buffers=4, push_bytes=16)
        k_bwd = dev.load_slang("domains/quantum_tdse_bwd.slang", entry="tdse_step_bwd", num_buffers=7, push_bytes=16)
        k_loss = dev.load_slang("domains/quantum_tdse_loss.slang", entry="tdse_prob_mse_bwd", num_buffers=5, push_bytes=12)
        k_zero = dev.load_slang("domains/quantum_tdse_loss.slang", entry="tdse_zero_pair", num_buffers=5, push_bytes=12)
        k_adam = dev.load_slang("autodiff/neural_field_adam.slang", entry="adam_step", num_buffers=4, push_bytes=16)

        pr = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        pi = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        pr[0].upload(pr0)
        pi[0].upload(pi0)
        b_v = dev.from_numpy(np.zeros((h, w), np.float32))
        b_tgt = dev.from_numpy(tgt_prob)
        g_r, g_i = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_r2, g_i2 = dev.buffer((h, w), np.float32), dev.buffer((h, w), np.float32)
        g_v = dev.buffer((h, w), np.float32)
        b_m = dev.from_numpy(np.zeros((h, w), np.float32))
        b_v2 = dev.from_numpy(np.zeros((h, w), np.float32))

        n = w * h
        grid_1d = ((n + 255) // 256, 1, 1)

        _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
        p0_end = pr[-1].to_numpy() ** 2 + pi[-1].to_numpy() ** 2
        loss0 = float(np.sum((p0_end - tgt_prob) ** 2))

        for step in range(1, 101):
            _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
            k_loss.dispatch([pr[-1], pi[-1], b_tgt, g_r, g_i], grid_1d, push=struct.pack("<Iff", n, 1.0, 0.0))
            _tdse_bwd(k_bwd, k_zero, pr, pi, b_v, g_r, g_i, g_r2, g_i2, g_v, w, h, dt)
            bc1 = 1.0 - 0.9 ** step
            bc2 = 1.0 - 0.999 ** step
            k_adam.dispatch([b_v, g_v, b_m, b_v2], grid_1d, push=struct.pack("<Ifff", n, 0.04, bc1, bc2))

        _tdse_fwd(k_fwd, pr, pi, b_v, w, h, dt)
        p_end = pr[-1].to_numpy() ** 2 + pi[-1].to_numpy() ** 2
        loss_end = float(np.sum((p_end - tgt_prob) ** 2))
        assert loss_end < loss0 / 5.0, f"Quantum steering did not converge: {loss0:.5f} -> {loss_end:.5f}"

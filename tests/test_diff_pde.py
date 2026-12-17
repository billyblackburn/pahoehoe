"""Finite-difference adjoint check and inverse-PDE optimization test for Slang bwd_diff()."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def _rollout_fwd(k_fwd, states, w, h, alpha, gamma):
    grid = ((w + 15) // 16, (h + 15) // 16, 1)
    pc = struct.pack("<IIff", w, h, alpha, gamma)
    for t in range(len(states) - 1):
        k_fwd.dispatch([states[t], states[t + 1]], grid, push=pc)


def _rollout_bwd(k_bwd, k_zero, states, grad_a, grad_b, w, h, alpha, gamma):
    grid_2d = ((w + 15) // 16, (h + 15) // 16, 1)
    grid_1d = ((w * h + 255) // 256, 1, 1)
    pc_pde = struct.pack("<IIff", w, h, alpha, gamma)
    pc_zero = struct.pack("<Ifff", w * h, 0.0, 0.0, 0.0)
    cur_grad, next_grad = grad_a, grad_b
    for t in range(len(states) - 2, -1, -1):
        k_zero.dispatch([next_grad, next_grad, next_grad], grid_1d, push=pc_zero)
        k_bwd.dispatch([states[t], cur_grad, next_grad], grid_2d, push=pc_pde)
        cur_grad, next_grad = next_grad, cur_grad
    return cur_grad


def test_multistep_nonlinear_pde_bwd_matches_finite_differences():
    rng = np.random.default_rng(0)
    w, h, steps = 16, 16, 6
    alpha, gamma = 0.18, 0.12
    u0_np = rng.uniform(-0.8, 0.8, size=(h, w)).astype(np.float32)
    tgt_np = rng.uniform(-0.5, 0.5, size=(h, w)).astype(np.float32)

    with pahoe.Device(0) as dev:
        k_fwd = dev.load_slang("domains/diff_pde_fwd.slang", entry="pde_step_fwd", num_buffers=2, push_bytes=16)
        k_bwd = dev.load_slang("domains/diff_pde_bwd.slang", entry="pde_step_bwd", num_buffers=3, push_bytes=16)
        k_mse = dev.load_slang("domains/diff_pde_loss.slang", entry="mse_grad", num_buffers=3, push_bytes=16)
        k_zero = dev.load_slang("domains/diff_pde_loss.slang", entry="zero_buf", num_buffers=3, push_bytes=16)

        states = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        b_tgt = dev.from_numpy(tgt_np)
        grad_a = dev.buffer((h, w), np.float32)
        grad_b = dev.buffer((h, w), np.float32)

        states[0].upload(u0_np)
        _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
        n = w * h
        k_mse.dispatch([states[-1], b_tgt, grad_a], ((n + 255) // 256, 1, 1), push=struct.pack("<Ifff", n, 1.0 / n, 0.0, 0.0))
        grad_u0_buf = _rollout_bwd(k_bwd, k_zero, states, grad_a, grad_b, w, h, alpha, gamma)
        grad_slang = grad_u0_buf.to_numpy().reshape(-1)

        # Central finite differences on interior + corner/edge pixels
        eps = 1e-3
        for idx in (0, 7, 15, 16 * 8 + 8, 16 * 15 + 15):
            u_p = u0_np.reshape(-1).copy()
            u_m = u0_np.reshape(-1).copy()
            u_p[idx] += eps
            u_m[idx] -= eps

            states[0].upload(u_p.reshape(h, w))
            _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
            loss_p = float(np.mean((states[-1].to_numpy() - tgt_np) ** 2))

            states[0].upload(u_m.reshape(h, w))
            _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
            loss_m = float(np.mean((states[-1].to_numpy() - tgt_np) ** 2))

            fd = (loss_p - loss_m) / (2.0 * eps)
            assert abs(grad_slang[idx] - fd) < 2e-4, f"idx={idx}: slang={grad_slang[idx]} vs fd={fd}"


def test_inverse_pde_optimization_converges():
    w, h, steps = 32, 32, 10
    alpha, gamma = 0.18, 0.05
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / (w - 1)) * 2.0 - 1.0
    yn = (yy / (h - 1)) * 2.0 - 1.0
    r = np.sqrt(xn * xn + yn * yn)
    tgt_np = (0.8 * np.exp(-((r - 0.45) / 0.14) ** 2)).astype(np.float32)
    u0_init = np.zeros((h, w), dtype=np.float32)

    with pahoe.Device(0) as dev:
        k_fwd = dev.load_slang("domains/diff_pde_fwd.slang", entry="pde_step_fwd", num_buffers=2, push_bytes=16)
        k_bwd = dev.load_slang("domains/diff_pde_bwd.slang", entry="pde_step_bwd", num_buffers=3, push_bytes=16)
        k_mse = dev.load_slang("domains/diff_pde_loss.slang", entry="mse_grad", num_buffers=3, push_bytes=16)
        k_zero = dev.load_slang("domains/diff_pde_loss.slang", entry="zero_buf", num_buffers=3, push_bytes=16)
        k_adam = dev.load_slang("autodiff/neural_field_adam.slang", entry="adam_step", num_buffers=4, push_bytes=16)

        states = [dev.buffer((h, w), np.float32) for _ in range(steps + 1)]
        states[0].upload(u0_init)
        b_tgt = dev.from_numpy(tgt_np)
        grad_a = dev.buffer((h, w), np.float32)
        grad_b = dev.buffer((h, w), np.float32)
        b_m = dev.from_numpy(np.zeros((h, w), np.float32))
        b_v = dev.from_numpy(np.zeros((h, w), np.float32))

        n = w * h
        grid_1d = ((n + 255) // 256, 1, 1)

        _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
        loss0 = float(np.mean((states[-1].to_numpy() - tgt_np) ** 2))

        for step in range(1, 121):
            _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
            k_mse.dispatch([states[-1], b_tgt, grad_a], grid_1d, push=struct.pack("<Ifff", n, 1.0 / n, 0.0, 0.0))
            grad_u0 = _rollout_bwd(k_bwd, k_zero, states, grad_a, grad_b, w, h, alpha, gamma)
            bc1 = 1.0 - 0.9 ** step
            bc2 = 1.0 - 0.999 ** step
            k_adam.dispatch([states[0], grad_u0, b_m, b_v], grid_1d, push=struct.pack("<Ifff", n, 0.05, bc1, bc2))

        _rollout_fwd(k_fwd, states, w, h, alpha, gamma)
        loss_end = float(np.mean((states[-1].to_numpy() - tgt_np) ** 2))
        assert loss_end < loss0 / 20.0, f"Inverse PDE did not converge: {loss0:.5f} -> {loss_end:.5f}"

"""Finite-difference gradient check and GPU training test for neural_field_*.slang."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

N_PARAMS = 499


def _make_target(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx + 0.5) / w * 2.0 - 1.0
    y = (yy + 0.5) / h * 2.0 - 1.0
    r = np.sqrt(x * x + y * y)
    red = 0.5 + 0.45 * np.sin(x * 3.14159) * np.cos(y * 3.14159)
    grn = np.exp(-r * r * 2.5)
    blu = 0.5 + 0.45 * np.cos((x - y) * 2.5)
    return np.ascontiguousarray(np.clip(np.stack([red, grn, blu], axis=-1), 0.0, 1.0), dtype=np.float32)


def test_neural_field_bwd_matches_finite_differences():
    rng = np.random.default_rng(0)
    h = w = 16
    target = _make_target(h, w)
    w0 = (rng.normal(scale=0.3, size=N_PARAMS)).astype(np.float32)

    with pahoe.Device(0) as dev:
        k_bwd = dev.load_slang("autodiff/neural_field_bwd.slang", entry="neural_field_bwd", num_buffers=4, push_bytes=8)
        b_p = dev.from_numpy(w0)
        b_t = dev.from_numpy(target.ravel())
        b_g = dev.from_numpy(np.zeros(N_PARAMS, dtype=np.uint32))
        b_l = dev.from_numpy(np.zeros(1, dtype=np.uint32))
        push = struct.pack("<II", w, h)
        grid = ((h * w + 63) // 64, 1, 1)

        k_bwd.dispatch([b_p, b_t, b_g, b_l], grid, push=push)
        grad_ad = b_g.to_numpy().view(np.float32).copy()

        # Check 12 representative weights across all 3 layers via central finite differences
        eps = 1e-3
        zero_g = np.zeros(N_PARAMS, dtype=np.uint32)
        zero_l = np.zeros(1, dtype=np.uint32)
        for idx in (0, 35, 160, 176, 290, 432, 448, 470, 496, 497, 498):
            wp = w0.copy()
            wp[idx] += eps
            b_p.upload(wp)
            b_g.upload(zero_g)
            b_l.upload(zero_l)
            k_bwd.dispatch([b_p, b_t, b_g, b_l], grid, push=push)
            lp = float(b_l.to_numpy().view(np.float32)[0])

            wm = w0.copy()
            wm[idx] -= eps
            b_p.upload(wm)
            b_g.upload(zero_g)
            b_l.upload(zero_l)
            k_bwd.dispatch([b_p, b_t, b_g, b_l], grid, push=push)
            lm = float(b_l.to_numpy().view(np.float32)[0])

            fd = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(grad_ad[idx], fd, rtol=3e-2, atol=2e-3)


def test_neural_field_gpu_training_converges():
    rng = np.random.default_rng(42)
    h = w = 32
    target = _make_target(h, w)
    w0 = (rng.normal(scale=0.25, size=N_PARAMS)).astype(np.float32)

    with pahoe.Device(0) as dev:
        k_bwd = dev.load_slang("autodiff/neural_field_bwd.slang", entry="neural_field_bwd", num_buffers=4, push_bytes=8)
        k_adam = dev.load_slang("autodiff/neural_field_adam.slang", entry="adam_step", num_buffers=4, push_bytes=16)
        k_ren = dev.load_slang("autodiff/neural_field_render.slang", entry="neural_field_render", num_buffers=2, push_bytes=8)

        b_p = dev.from_numpy(w0)
        b_t = dev.from_numpy(target.ravel())
        b_g = dev.from_numpy(np.zeros(N_PARAMS, dtype=np.uint32))
        b_l = dev.from_numpy(np.zeros(1, dtype=np.uint32))
        b_m = dev.from_numpy(np.zeros(N_PARAMS, dtype=np.float32))
        b_v = dev.from_numpy(np.zeros(N_PARAMS, dtype=np.float32))

        push_bwd = struct.pack("<II", w, h)
        grid_bwd = ((h * w + 63) // 64, 1, 1)
        grid_adam = ((N_PARAMS + 255) // 256, 1, 1)
        zero_l = np.zeros(1, dtype=np.uint32)

        losses = []
        for step in range(1, 81):
            b_l.upload(zero_l)
            k_bwd.dispatch([b_p, b_t, b_g, b_l], grid_bwd, push=push_bwd)
            losses.append(float(b_l.to_numpy().view(np.float32)[0]))
            push_adam = struct.pack("<Ifff", N_PARAMS, 0.03, 1.0 - 0.9**step, 1.0 - 0.999**step)
            k_adam.dispatch([b_p, b_g, b_m, b_v], grid_adam, push=push_adam)

        # Render trained field at 64x64
        b_out = dev.buffer((64, 64), np.uint32)
        k_ren.dispatch([b_p, b_out], (4, 4, 1), push=struct.pack("<II", 64, 64))
        rgba = b_out.to_numpy().view(np.uint8).reshape(64, 64, 4)

    assert losses[-1] < losses[0] * 0.15, f"Expected >6x loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert rgba[..., 3].min() == 255

"""Numerical parity test for Slang [Differentiable] bwd_diff() on Vulkan."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def _silu_loss_and_grads(x: np.ndarray, w: np.ndarray, b: np.ndarray, target: np.ndarray):
    z = w * x + b
    sig = 1.0 / (1.0 + np.exp(-z))
    y = z * sig
    err = y - target
    loss = 0.5 * err * err
    dy_dz = sig * (1.0 + z * (1.0 - sig))
    dL_dz = err * dy_dz
    return loss, dL_dz * w, dL_dz * x, dL_dz


def test_slang_bwd_diff_silu_mse():
    rng = np.random.default_rng(7)
    n = 2048
    x = rng.normal(size=n).astype(np.float32)
    w = rng.normal(size=n).astype(np.float32)
    b = rng.normal(size=n).astype(np.float32)
    target = rng.normal(size=n).astype(np.float32)

    with pahoe.Device(0) as dev:
        kern = dev.load_slang("autodiff/mlp_diff.slang", entry="silu_mse_bwd", num_buffers=8, push_bytes=4)
        bx = dev.from_numpy(x)
        bw = dev.from_numpy(w)
        bb = dev.from_numpy(b)
        bt = dev.from_numpy(target)
        bloss = dev.buffer((n,), np.float32)
        bdx = dev.buffer((n,), np.float32)
        bdw = dev.buffer((n,), np.float32)
        bdb = dev.buffer((n,), np.float32)

        kern.dispatch([bx, bw, bb, bt, bloss, bdx, bdw, bdb], ((n + 255) // 256, 1, 1), push=struct.pack("<I", n))

        got_loss = bloss.to_numpy()
        got_dx = bdx.to_numpy()
        got_dw = bdw.to_numpy()
        got_db = bdb.to_numpy()

    ref_loss, ref_dx, ref_dw, ref_db = _silu_loss_and_grads(x, w, b, target)
    np.testing.assert_allclose(got_loss, ref_loss, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_dx, ref_dx, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_dw, ref_dw, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_db, ref_db, rtol=1e-5, atol=1e-5)

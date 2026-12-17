"""Numerical parity tests for Gray-Scott reaction-diffusion and tiled N-Body Slang shaders."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def test_gray_scott_step_parity():
    rng = np.random.default_rng(0)
    w, h = 32, 32
    uv = np.stack(
        [rng.uniform(0.5, 1.0, (h, w)), rng.uniform(0.0, 0.3, (h, w))],
        axis=-1,
    ).astype(np.float32)
    du, dv, feed, kill = 0.16, 0.08, 0.055, 0.062

    # NumPy 9-point periodic reference
    lap = (
        0.20 * (np.roll(uv, 1, axis=1) + np.roll(uv, -1, axis=1) + np.roll(uv, 1, axis=0) + np.roll(uv, -1, axis=0))
        + 0.05
        * (
            np.roll(np.roll(uv, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(uv, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(uv, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(uv, -1, axis=0), -1, axis=1)
        )
        - uv
    )
    uvv = uv[..., 0] * uv[..., 1] * uv[..., 1]
    ref_u = np.clip(uv[..., 0] + du * lap[..., 0] - uvv + feed * (1.0 - uv[..., 0]), 0.0, 1.0)
    ref_v = np.clip(uv[..., 1] + dv * lap[..., 1] + uvv - (feed + kill) * uv[..., 1], 0.0, 1.0)
    ref = np.stack([ref_u, ref_v], axis=-1)

    with pahoe.Device(0) as dev:
        kern = dev.load_slang("domains/gray_scott.slang", entry="gray_scott_step", num_buffers=2, push_bytes=24)
        b_in = dev.from_numpy(uv)
        b_out = dev.buffer(uv.shape, np.float32)
        kern.dispatch([b_in, b_out], ((w + 15) // 16, (h + 15) // 16, 1), push=struct.pack("<IIffff", w, h, du, dv, feed, kill))
        out = b_out.to_numpy()
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_tiled_nbody_step_parity():
    rng = np.random.default_rng(1)
    n = 300  # non-multiple of 256 to exercise partial tail tile
    pos = np.concatenate([rng.normal(size=(n, 3)), rng.uniform(0.5, 2.0, size=(n, 1))], axis=1).astype(np.float32)
    vel = rng.normal(scale=0.1, size=(n, 4)).astype(np.float32)
    vel[:, 3] = 0.0
    dt, eps2, g_const = 0.01, 0.05, 1.0

    # NumPy O(N^2) reference
    diff = pos[None, :, :3] - pos[:, None, :3]  # (N, N, 3)
    dist2 = np.sum(diff * diff, axis=-1) + eps2
    inv3 = dist2 ** (-1.5)
    acc = np.sum(diff * (pos[None, :, 3] * inv3)[:, :, None], axis=1)
    ref_v = vel[:, :3] + acc * (g_const * dt)
    ref_p = pos[:, :3] + ref_v * dt

    with pahoe.Device(0) as dev:
        kern = dev.load_slang("domains/nbody.slang", entry="nbody_step", num_buffers=4, push_bytes=16)
        bp0, bv0 = dev.from_numpy(pos), dev.from_numpy(vel)
        bp1, bv1 = dev.buffer(pos.shape, np.float32), dev.buffer(vel.shape, np.float32)
        kern.dispatch([bp0, bv0, bp1, bv1], ((n + 255) // 256, 1, 1), push=struct.pack("<Ifff", n, dt, eps2, g_const))
        out_p = bp1.to_numpy()
        out_v = bv1.to_numpy()
        np.testing.assert_allclose(out_v[:, :3], ref_v, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out_p[:, :3], ref_p, rtol=1e-4, atol=1e-4)

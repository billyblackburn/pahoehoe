"""Numerical parity tests for Slang generic activations and tiled GEMM on Vulkan."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


@pytest.mark.parametrize(
    "entry,ref_fn",
    [
        ("axpby_relu", lambda z: np.maximum(z, 0.0)),
        ("axpby_silu", lambda z: z / (1.0 + np.exp(-z))),
        ("axpby_gelu", _ref_gelu),
    ],
)
def test_generic_axpby_activation_parity(entry, ref_fn):
    rng = np.random.default_rng(0)
    n = 4096
    a = rng.normal(size=n).astype(np.float32)
    b = rng.normal(size=n).astype(np.float32)
    alpha, beta = 1.25, -0.75

    with pahoe.Device(0) as dev:
        kern = dev.load_slang("ops/axpby_act.slang", entry=entry, num_buffers=3, push_bytes=12)
        ba = dev.from_numpy(a)
        bb = dev.from_numpy(b)
        bout = dev.buffer((n,), np.float32)
        push = struct.pack("<Iff", n, alpha, beta)
        kern.dispatch([ba, bb, bout], ((n + 255) // 256, 1, 1), push=push)
        got = bout.to_numpy()

    expected = ref_fn(alpha * a + beta * b).astype(np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_tiled_matmul_parity():
    rng = np.random.default_rng(1)
    M, N, K = 70, 54, 83  # non-multiple of 16 to verify boundary guards
    A = rng.normal(size=(M, K)).astype(np.float32)
    B = rng.normal(size=(K, N)).astype(np.float32)

    with pahoe.Device(0) as dev:
        kern = dev.load_slang("ops/matmul.slang", entry="matmul_tiled", num_buffers=3, push_bytes=12)
        bA = dev.from_numpy(A)
        bB = dev.from_numpy(B)
        bC = dev.buffer((M, N), np.float32)
        push = struct.pack("<III", M, N, K)
        kern.dispatch([bA, bB, bC], ((N + 15) // 16, (M + 15) // 16, 1), push=push)
        got = bC.to_numpy()

    np.testing.assert_allclose(got, A @ B, rtol=1e-4, atol=1e-4)

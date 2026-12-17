"""Numerical parity tests for pahoe.Array, Array API 2023.12, and subgroup ML primitives."""

from __future__ import annotations

import math

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_creation_and_shapes(dev):
    z = pahoe.zeros((4, 5), device=dev)
    o = pahoe.ones((4, 5), device=dev)
    f = pahoe.full((2, 3), 3.5, device=dev)
    r = pahoe.arange(2.0, 10.0, 2.0, device=dev)
    ls = pahoe.linspace(-1.0, 1.0, 5, device=dev)

    np.testing.assert_allclose(z.to_numpy(), np.zeros((4, 5), np.float32))
    np.testing.assert_allclose(o.to_numpy(), np.ones((4, 5), np.float32))
    np.testing.assert_allclose(f.to_numpy(), np.full((2, 3), 3.5, np.float32))
    np.testing.assert_allclose(r.to_numpy(), np.arange(2.0, 10.0, 2.0, dtype=np.float32))
    np.testing.assert_allclose(ls.to_numpy(), np.linspace(-1.0, 1.0, 5, dtype=np.float32), atol=1e-6)

    # Zero-copy reshape / squeeze / expand_dims
    v = pahoe.arange(12, device=dev).reshape(3, 4)
    assert v.shape == (3, 4)
    assert pahoe.expand_dims(v, 1).shape == (3, 1, 4)
    assert pahoe.squeeze(pahoe.expand_dims(v, 1), axis=1).shape == (3, 4)


def test_unary_ops_parity(dev):
    rng = np.random.default_rng(0)
    x_np = rng.uniform(0.2, 2.5, size=1024).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    np.testing.assert_allclose((-x).to_numpy(), -x_np, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pahoe.abs(-x).to_numpy(), np.abs(-x_np), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pahoe.exp(x).to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.log(x).to_numpy(), np.log(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.sqrt(x).to_numpy(), np.sqrt(x_np), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pahoe.sin(x).to_numpy(), np.sin(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.cos(x).to_numpy(), np.cos(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.tanh(x).to_numpy(), np.tanh(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.square(x).to_numpy(), x_np ** 2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pahoe.reciprocal(x).to_numpy(), 1.0 / x_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.clip(x, 0.5, 1.5).to_numpy(), np.clip(x_np, 0.5, 1.5), atol=1e-6)

    # Activations on signed data
    s_np = rng.normal(size=1024).astype(np.float32)
    s = pahoe.asarray(s_np, device=dev)
    np.testing.assert_allclose(pahoe.relu(s).to_numpy(), np.maximum(s_np, 0.0), atol=1e-6)
    sig_ref = 1.0 / (1.0 + np.exp(-s_np))
    np.testing.assert_allclose(pahoe.sigmoid(s).to_numpy(), sig_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.silu(s).to_numpy(), s_np * sig_ref, rtol=1e-5, atol=1e-5)
    gelu_ref = 0.5 * s_np * (1.0 + np.tanh(0.7978845608 * (s_np + 0.044715 * s_np ** 3)))
    np.testing.assert_allclose(pahoe.gelu(s).to_numpy(), gelu_ref, rtol=1e-5, atol=1e-5)


def test_binary_broadcast_and_scalars(dev):
    rng = np.random.default_rng(1)
    a_np = rng.normal(size=(2, 3, 1, 5)).astype(np.float32)
    b_np = rng.normal(size=(1, 3, 4, 5)).astype(np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    np.testing.assert_allclose((a + b).to_numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a - b).to_numpy(), a_np - b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a * b).to_numpy(), a_np * b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.maximum(a, b).to_numpy(), np.maximum(a_np, b_np), atol=1e-6)
    np.testing.assert_allclose(pahoe.minimum(a, b).to_numpy(), np.minimum(a_np, b_np), atol=1e-6)

    # Scalar fast-paths (both left & right)
    np.testing.assert_allclose((a * 2.5 + 1.0).to_numpy(), a_np * 2.5 + 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((3.0 - a).to_numpy(), 3.0 - a_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a > 0.0).to_numpy(), (a_np > 0.0).astype(np.float32), atol=1e-6)


def test_transpose_and_batched_matmul(dev):
    rng = np.random.default_rng(2)
    x_np = rng.normal(size=(3, 5, 7)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_allclose(pahoe.permute_dims(x, (2, 0, 1)).to_numpy(), np.transpose(x_np, (2, 0, 1)), atol=1e-6)
    np.testing.assert_allclose(x.mT.to_numpy(), np.swapaxes(x_np, -2, -1), atol=1e-6)

    a_np = rng.normal(size=(4, 37, 29)).astype(np.float32)
    b_np = rng.normal(size=(4, 29, 41)).astype(np.float32)
    c = pahoe.asarray(a_np, device=dev) @ pahoe.asarray(b_np, device=dev)
    np.testing.assert_allclose(c.to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4)


def test_subgroup_reductions(dev):
    rng = np.random.default_rng(3)
    x_np = rng.normal(size=(5, 19, 311)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    for axis in (None, 0, 1, -1):
        for kd in (False, True):
            np.testing.assert_allclose(x.sum(axis=axis, keepdims=kd).to_numpy(), x_np.sum(axis=axis, keepdims=kd), rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(x.mean(axis=axis, keepdims=kd).to_numpy(), x_np.mean(axis=axis, keepdims=kd), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(x.max(axis=axis, keepdims=kd).to_numpy(), x_np.max(axis=axis, keepdims=kd), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(x.min(axis=axis, keepdims=kd).to_numpy(), x_np.min(axis=axis, keepdims=kd), rtol=1e-6, atol=1e-6)

    np.testing.assert_allclose(x.std(axis=-1).to_numpy(), x_np.std(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(x.argmax(axis=-1).to_numpy(), x_np.argmax(axis=-1).astype(np.float32), atol=0.0)


def test_ml_primitives_parity(dev):
    rng = np.random.default_rng(4)
    x_np = rng.normal(size=(32, 384)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(384,)).astype(np.float32)
    b_np = rng.normal(scale=0.1, size=(384,)).astype(np.float32)

    x = pahoe.asarray(x_np, device=dev)
    w = pahoe.asarray(w_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # Softmax & LogSoftmax
    shifted = x_np - x_np.max(axis=-1, keepdims=True)
    sm_ref = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    lsm_ref = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(pahoe.nn.softmax(x).to_numpy(), sm_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.nn.log_softmax(x).to_numpy(), lsm_ref, rtol=1e-4, atol=1e-4)

    # RMSNorm
    rms_ref = x_np / np.sqrt(np.mean(x_np ** 2, axis=-1, keepdims=True) + 1e-6) * w_np
    np.testing.assert_allclose(pahoe.nn.rmsnorm(x, w, eps=1e-6).to_numpy(), rms_ref, rtol=1e-5, atol=1e-5)

    # LayerNorm
    mu = x_np.mean(axis=-1, keepdims=True)
    var = np.mean((x_np - mu) ** 2, axis=-1, keepdims=True)
    ln_ref = (x_np - mu) / np.sqrt(var + 1e-5) * w_np + b_np
    np.testing.assert_allclose(pahoe.nn.layernorm(x, w, b, eps=1e-5).to_numpy(), ln_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_fused_attention_parity(dev, causal):
    rng = np.random.default_rng(5 + int(causal))
    B, H, N, M, D = 2, 4, 48, 48, 64
    q_np = rng.normal(scale=0.5, size=(B, H, N, D)).astype(np.float32)
    k_np = rng.normal(scale=0.5, size=(B, H, M, D)).astype(np.float32)
    v_np = rng.normal(scale=0.5, size=(B, H, M, D)).astype(np.float32)

    # NumPy reference
    scale = 1.0 / math.sqrt(D)
    scores = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) * scale
    if causal:
        mask = np.triu(np.ones((N, M), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    ref = np.matmul(probs, v_np)

    out = pahoe.nn.fused_attention(
        pahoe.asarray(q_np, device=dev),
        pahoe.asarray(k_np, device=dev),
        pahoe.asarray(v_np, device=dev),
        causal=causal,
    )
    np.testing.assert_allclose(out.to_numpy(), ref, rtol=1e-4, atol=1e-4)


def test_device_info_and_selection_ops(dev):
    info = dev.info()
    assert info.name == dev.name
    assert info.subgroup_size >= 4
    assert info.max_push_constant_size >= 128
    assert info.memory_mode in ("unified_zero_copy", "discrete_staging")

    rng = np.random.default_rng(11)
    a_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    b_np = rng.normal(size=(1, 4, 6)).astype(np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # 4D broadcast where
    w = pahoe.where(a > 0.0, a, b)
    np.testing.assert_allclose(w.to_numpy(), np.where(a_np > 0.0, a_np, b_np), atol=1e-6)

    # Slicing: integer index, stepped slice, ellipsis, negative index
    np.testing.assert_allclose(a[1].to_numpy(), a_np[1], atol=1e-6)
    np.testing.assert_allclose(a[:, 1:4, ::2].to_numpy(), a_np[:, 1:4, ::2], atol=1e-6)
    np.testing.assert_allclose(a[..., -1].to_numpy(), a_np[..., -1], atol=1e-6)

    # concat & stack
    c0 = pahoe.concat([a, a], axis=0)
    c1 = pahoe.concat([a, a[:, :2, :]], axis=1)
    c2 = pahoe.concat([a, a], axis=-1)
    np.testing.assert_allclose(c0.to_numpy(), np.concatenate([a_np, a_np], axis=0), atol=1e-6)
    np.testing.assert_allclose(c1.to_numpy(), np.concatenate([a_np, a_np[:, :2, :]], axis=1), atol=1e-6)
    np.testing.assert_allclose(c2.to_numpy(), np.concatenate([a_np, a_np], axis=-1), atol=1e-6)

    st = pahoe.stack([a, a * 2.0], axis=1)
    np.testing.assert_allclose(st.to_numpy(), np.stack([a_np, a_np * 2.0], axis=1), atol=1e-6)


def test_device_local_staging_path(monkeypatch):
    """Force the discrete-GPU DEVICE_LOCAL + staging transfer path and verify parity."""
    monkeypatch.setenv("PAHOE_FORCE_STAGING", "1")
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=(32, 64)).astype(np.float32)
    with pahoe.Device(0) as sdev:
        x = pahoe.asarray(x_np, device=sdev)
        assert x.buffer.is_device_local
        y = pahoe.nn.softmax(x * 1.5 - 0.25)
        assert y.buffer.is_device_local
        ref = x_np * 1.5 - 0.25
        ref -= ref.max(axis=-1, keepdims=True)
        ref = np.exp(ref) / np.exp(ref).sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(y.to_numpy(), ref, rtol=1e-5, atol=1e-5)


def test_array_api_namespace_and_custom_kernel_interop(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0, 4.0], device=dev)
    xp = x.__array_namespace__("2023.12")
    assert xp.__array_api_version__ == "2023.12"
    y = xp.sqrt(xp.square(x) + 5.0)
    np.testing.assert_allclose(y.to_numpy(), np.sqrt(np.array([1, 2, 3, 4], np.float32) ** 2 + 5.0), rtol=1e-5)

    # Zero-copy interop: pass pahoe.Array directly to an in-process Slang kernel
    src = """
    [[vk::binding(0, 0)]] StructuredBuffer<float> x;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
    struct Params { uint n; float gain; };
    [[vk::push_constant]] ConstantBuffer<Params> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void scale_shift(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.gain + 1.0f;
    }
    """
    kern = dev.load_slang_source(src, entry="scale_shift", module_name="test_arr_interop")
    out = pahoe.zeros((4,), device=dev)
    kern(grid=(1, 1, 1), x=x, out=out, n=4, gain=3.0)
    np.testing.assert_allclose(out.to_numpy(), np.array([4.0, 7.0, 10.0, 13.0], np.float32))

"""Numerical parity tests for pahoe.Array, Array API 2025.12, and subgroup ML primitives."""

from __future__ import annotations

import math
import types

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
    # Hardware sin/cos approximations vary by driver (~3e-5 on Intel ANV 25.2.8).
    np.testing.assert_allclose(pahoe.sin(x).to_numpy(), np.sin(x_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.cos(x).to_numpy(), np.cos(x_np), rtol=1e-4, atol=1e-4)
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


def test_pow_negative_base_integer_exponents(dev):
    # HLSL pow() is undefined for negative bases; pahoe matches IEEE powf/pow.
    a_np = np.array([-4.0, -2.0, -1.0, -0.5, 0.0, 2.0], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    for exp in (2, 3, 4, -2, -3, 0, 2.0, 3.0):
        got = pahoe.pow(a, exp)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), np.power(a_np, exp), rtol=1e-5, atol=1e-6)

    # Negative base with non-integer exponent stays NaN; positive base is finite.
    exp_np = np.array([0.5, 1.5, 2.5, 3.5, 2.0, 0.5], dtype=np.float32)
    exp = pahoe.asarray(exp_np, device=dev)
    got = np.power(a, exp)
    assert isinstance(got, pahoe.Array)
    np.testing.assert_allclose(got.to_numpy(), np.power(a_np, exp_np), equal_nan=True, rtol=1e-5, atol=1e-6)

    # Broadcast path exercises typed_binary.slang (2D base, 1D exponents).
    grid_np = np.arange(-3.0, 3.0, dtype=np.float32).reshape(2, 3)
    grid = pahoe.asarray(grid_np, device=dev)
    for exps in (np.array([2, 3, 4], dtype=np.float32), np.array([3, 2, 5], dtype=np.float32)):
        got_b = np.power(grid, pahoe.asarray(exps, device=dev))
        assert isinstance(got_b, pahoe.Array)
        np.testing.assert_allclose(got_b.to_numpy(), np.power(grid_np, exps), rtol=1e-5, atol=1e-6)

    # float64 path already handles negative bases; keep parity covered.
    a64_np = a_np.astype(np.float64)
    a64 = pahoe.asarray(a64_np, device=dev, dtype=pahoe.float64)
    got64 = pahoe.pow(a64, 3)
    assert got64.dtype == np.float64
    np.testing.assert_allclose(got64.to_numpy(), np.power(a64_np, 3), rtol=1e-12, atol=1e-12)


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
    cmp = a > 0.0
    assert cmp.dtype == np.bool_
    np.testing.assert_array_equal(cmp.to_numpy(), a_np > 0.0)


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
    am = x.argmax(axis=-1)
    assert am.dtype == np.int32
    np.testing.assert_array_equal(am.to_numpy(), x_np.argmax(axis=-1).astype(np.int32))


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


@pytest.mark.parametrize("force_staging", [False, True])
def test_large_buffer_download_bitwise_integrity(monkeypatch, force_staging):
    """Verify HOST_CACHED staged D2H readbacks (> 16 KB) stay bitwise exact."""
    if force_staging:
        monkeypatch.setenv("PAHOE_FORCE_STAGING", "1")
    else:
        monkeypatch.delenv("PAHOE_FORCE_STAGING", raising=False)
    x_np = np.arange(65536, dtype=np.float32) * 0.25 - 100.0
    with pahoe.Device(0) as tdev:
        g = pahoe.asarray(x_np, device=tdev)
        out = g.to_numpy()
        np.testing.assert_array_equal(out, x_np)
        y = g + 1.0
        np.testing.assert_array_equal(y.to_numpy(), x_np + 1.0)


def test_int32_bool_dtypes_creation_and_casts(dev):
    assert pahoe.int32 == np.dtype(np.int32)
    assert pahoe.bool_ == np.dtype(np.bool_)

    ai = pahoe.asarray([1, 2, 3, 4], device=dev)
    ab = pahoe.asarray([True, False, True, True], device=dev)
    af = pahoe.asarray([1.0, 2.5, -3.0], device=dev)
    assert ai.dtype == np.int32 and ai.to_numpy().dtype == np.int32
    assert ab.dtype == np.bool_ and ab.to_numpy().dtype == np.bool_
    assert af.dtype == np.float32 and af.to_numpy().dtype == np.float32
    np.testing.assert_array_equal(ai.to_numpy(), np.array([1, 2, 3, 4], np.int32))
    np.testing.assert_array_equal(ab.to_numpy(), np.array([True, False, True, True]))
    np.testing.assert_allclose(af.to_numpy(), np.array([1.0, 2.5, -3.0], np.float32))

    # Explicit dtype and astype/casts
    ei = pahoe.asarray([1.9, -2.9, 3.1], dtype=pahoe.int32, device=dev)
    eb = pahoe.asarray([0, 2, -1], dtype=bool, device=dev)
    np.testing.assert_array_equal(ei.to_numpy(), np.array([1, -2, 3], np.int32))
    np.testing.assert_array_equal(eb.to_numpy(), np.array([False, True, True]))
    assert ai.astype(np.float32).dtype == np.float32
    np.testing.assert_allclose(ai.astype(np.float32).to_numpy(), [1.0, 2.0, 3.0, 4.0])
    assert af.astype(pahoe.int32).to_numpy().tolist() == [1, 2, -3]
    np.testing.assert_array_equal(af.astype(bool).to_numpy(), [True, True, True])

    # Typed creation on GPU
    zi = pahoe.zeros((2, 3), dtype=pahoe.int32, device=dev)
    ob = pahoe.ones((2, 3), dtype=pahoe.bool_, device=dev)
    fi = pahoe.full((2, 2), 7, dtype=pahoe.int32, device=dev)
    fb = pahoe.full((2, 2), True, dtype=pahoe.bool_, device=dev)
    ar = pahoe.arange(0, 5, 1, dtype=pahoe.int32, device=dev)
    assert zi.dtype == np.int32 and np.count_nonzero(zi.to_numpy()) == 0
    assert ob.dtype == np.bool_ and ob.to_numpy().all()
    assert fi.to_numpy().tolist() == [[7, 7], [7, 7]]
    assert fb.to_numpy().all()
    assert ar.to_numpy().tolist() == [0, 1, 2, 3, 4]

    # Namespace exposes typed dtypes
    xp = ai.__array_namespace__("2025.12")
    assert xp.int32 == np.dtype(np.int32) and xp.bool == np.dtype(np.bool_)
    assert xp.float32 == np.dtype(np.float32)


def test_int32_arithmetic_and_comparisons(dev):
    rng = np.random.default_rng(12)
    a_np = rng.integers(-20, 20, size=(2, 3, 4), dtype=np.int32)
    b_np = rng.integers(-20, 20, size=(1, 3, 4), dtype=np.int32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    for name, fn, ref in (
        ("add", lambda x, y: x + y, a_np + b_np),
        ("sub", lambda x, y: x - y, a_np - b_np),
        ("mul", lambda x, y: x * y, a_np * b_np),
        ("max", lambda x, y: pahoe.maximum(x, y), np.maximum(a_np, b_np)),
        ("min", lambda x, y: pahoe.minimum(x, y), np.minimum(a_np, b_np)),
    ):
        out = fn(a, b)
        assert out.dtype == np.int32, name
        np.testing.assert_array_equal(out.to_numpy(), ref)

    # Scalar fast paths and mixed int/float promotion
    assert (a * 3).dtype == np.int32
    np.testing.assert_array_equal((a * 3).to_numpy(), a_np * 3)
    assert (a + 0.5).dtype == np.float32
    np.testing.assert_allclose((a + 0.5).to_numpy(), a_np + 0.5)
    assert (a / 2).dtype == np.float32
    np.testing.assert_allclose((a / 2).to_numpy(), a_np / 2)
    np.testing.assert_array_equal((-a).to_numpy(), -a_np)
    np.testing.assert_array_equal(pahoe.abs(a).to_numpy(), np.abs(a_np))
    np.testing.assert_array_equal(pahoe.square(a).to_numpy(), a_np * a_np)
    np.testing.assert_array_equal(pahoe.relu(a).to_numpy(), np.maximum(a_np, 0))

    # Comparisons return bool arrays, including mixed int/float and scalars
    for got, ref in (
        (a == b, a_np == b_np),
        (a != b, a_np != b_np),
        (a < b, a_np < b_np),
        (a <= b, a_np <= b_np),
        (a > b, a_np > b_np),
        (a >= b, a_np >= b_np),
        (a == 3, a_np == 3),
        (a == a.astype(np.float32), a_np == a_np.astype(np.float32)),
    ):
        assert got.dtype == np.bool_
        np.testing.assert_array_equal(got.to_numpy(), ref)

    # where with bool condition and int/float branches
    cond = a > 0
    w = pahoe.where(cond, a, b)
    assert w.dtype == np.int32
    np.testing.assert_array_equal(w.to_numpy(), np.where(a_np > 0, a_np, b_np))
    wf = pahoe.where(cond, a.astype(np.float32), -1.0)
    assert wf.dtype == np.float32
    np.testing.assert_allclose(wf.to_numpy(), np.where(a_np > 0, a_np.astype(np.float32), -1.0))
    wb = pahoe.where(cond, True, False)
    assert wb.dtype == np.bool_
    np.testing.assert_array_equal(wb.to_numpy(), a_np > 0)
    # Non-bool numeric condition is interpreted as nonzero
    w_int_cond = pahoe.where(a, 10, 20)
    assert w_int_cond.dtype == np.int32
    np.testing.assert_array_equal(w_int_cond.to_numpy(), np.where(a_np != 0, 10, 20))


def test_int32_bool_selection_reductions_and_shapes(dev):
    ix_np = np.arange(2 * 3 * 4, dtype=np.int32).reshape(2, 3, 4) - 5
    ix = pahoe.asarray(ix_np, device=dev)
    bx_np = (ix_np > 0)
    bx = pahoe.asarray(bx_np, device=dev)

    # Slicing, transpose/permute_dims, concat, stack preserve semantic dtypes
    s = ix[:, 1:3:2, ::2]
    assert s.dtype == np.int32
    np.testing.assert_array_equal(s.to_numpy(), ix_np[:, 1:3:2, ::2])
    tr = pahoe.permute_dims(ix, (2, 0, 1))
    assert tr.dtype == np.int32
    np.testing.assert_array_equal(tr.to_numpy(), np.transpose(ix_np, (2, 0, 1)))
    trb = pahoe.permute_dims(bx, (1, 2, 0))
    assert trb.dtype == np.bool_
    np.testing.assert_array_equal(trb.to_numpy(), np.transpose(bx_np, (1, 2, 0)))
    np.testing.assert_array_equal(pahoe.concat([ix, ix], axis=1).to_numpy(), np.concatenate([ix_np, ix_np], axis=1))
    assert pahoe.concat([bx, bx], axis=0).dtype == np.bool_
    np.testing.assert_array_equal(pahoe.stack([ix, ix], axis=0).to_numpy(), np.stack([ix_np, ix_np], axis=0))
    np.testing.assert_array_equal(pahoe.stack([bx, bx], axis=-1).to_numpy(), np.stack([bx_np, bx_np], axis=-1))

    # Reductions: int32/bool semantics
    for axis in (None, 0, 1, -1):
        for kd in (False, True):
            got_sum = ix.sum(axis=axis, keepdims=kd)
            assert got_sum.dtype == np.int32
            np.testing.assert_array_equal(got_sum.to_numpy(), ix_np.sum(axis=axis, keepdims=kd).astype(np.int32))
            got_prod = ix[:, :, :2].prod(axis=axis, keepdims=kd) if axis in (None, 0, 1, -1) else None
            if axis != -1:
                ref = ix_np[:, :, :2].prod(axis=axis, keepdims=kd).astype(np.int32)
                assert got_prod.dtype == np.int32
                np.testing.assert_array_equal(got_prod.to_numpy(), ref)
            got_max = ix.max(axis=axis, keepdims=kd)
            got_min = ix.min(axis=axis, keepdims=kd)
            assert got_max.dtype == np.int32 and got_min.dtype == np.int32
            np.testing.assert_array_equal(got_max.to_numpy(), ix_np.max(axis=axis, keepdims=kd).astype(np.int32))
            np.testing.assert_array_equal(got_min.to_numpy(), ix_np.min(axis=axis, keepdims=kd).astype(np.int32))

    np.testing.assert_allclose(ix.mean(axis=1).to_numpy(), ix_np.mean(axis=1), rtol=1e-5, atol=1e-5)
    assert ix.mean().dtype == np.float32
    np.testing.assert_allclose(bx.mean(axis=-1).to_numpy(), bx_np.mean(axis=-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pahoe.prod(pahoe.asarray([1.5, 2.0, 4.0], device=dev)).to_numpy(), np.float32(12.0))

    # all / any return bool
    for axis in (None, 0, 1, -1):
        a_all = bx.all(axis=axis)
        a_any = bx.any(axis=axis)
        assert a_all.dtype == np.bool_ and a_any.dtype == np.bool_
        np.testing.assert_array_equal(a_all.to_numpy(), bx_np.all(axis=axis))
        np.testing.assert_array_equal(a_any.to_numpy(), bx_np.any(axis=axis))
    np.testing.assert_array_equal(bx.prod(axis=-1).to_numpy(), bx_np.prod(axis=-1).astype(bool))
    np.testing.assert_array_equal(bx.max(axis=1).to_numpy(), bx_np.max(axis=1))

    # argmax returns int32 across dtypes
    for arr, ref in ((ix, ix_np), (bx, bx_np)):
        am = arr.argmax(axis=-1)
        assert am.dtype == np.int32
        np.testing.assert_array_equal(am.to_numpy(), ref.argmax(axis=-1).astype(np.int32))


def test_cross_entropy_style_int_labels_and_bool_mask(dev):
    logits_np = np.array(
        [[2.0, 0.5, -1.0, 0.0], [0.1, 1.2, 0.3, -0.2], [-0.5, 0.0, 0.2, 1.5]],
        dtype=np.float32,
    )
    labels_np = np.array([0, 1, 2], dtype=np.int32)
    logits = pahoe.asarray(logits_np, device=dev)
    labels = pahoe.asarray(labels_np, device=dev)
    pred = logits.argmax(axis=-1)
    assert pred.dtype == np.int32
    np.testing.assert_array_equal(pred.to_numpy(), logits_np.argmax(axis=-1).astype(np.int32))
    match = pred == labels
    assert match.dtype == np.bool_
    np.testing.assert_array_equal(match.to_numpy(), [True, True, False])
    acc = match.mean()
    assert acc.dtype == np.float32
    np.testing.assert_allclose(acc.to_numpy(), np.float32(2.0 / 3.0), rtol=1e-5)
    # Selected integer labels via where stay int32
    chosen = pahoe.where(match, labels, -1)
    assert chosen.dtype == np.int32
    np.testing.assert_array_equal(chosen.to_numpy(), [0, 1, -1])
    assert bool(pahoe.all(match).to_numpy()) is False
    assert bool(pahoe.any(match).to_numpy()) is True


def test_array_api_namespace_and_custom_kernel_interop(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0, 4.0], device=dev)
    xp = x.__array_namespace__("2025.12")
    assert xp.__array_api_version__ == "2025.12"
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


def test_numpy_array_ufunc_gpu_dispatch(dev):
    """NEP-13: standard NumPy ufuncs dispatch directly to vectorized Vulkan/Slang kernels."""
    rng = np.random.default_rng(7)
    for n in (1, 3, 5, 1027):  # exercise float4 Load4 bulk + scalar tail paths
        a_np = rng.uniform(0.2, 2.5, size=(n,)).astype(np.float32)
        b_np = rng.uniform(0.2, 2.5, size=(n,)).astype(np.float32)
        a = pahoe.asarray(a_np, device=dev)
        b = pahoe.asarray(b_np, device=dev)

        for ufunc in (
            np.negative,
            np.abs,
            np.exp,
            np.log,
            np.sqrt,
            np.sin,
            np.cos,
            np.tanh,
            np.square,
            np.reciprocal,
        ):
            got = ufunc(a)
            assert isinstance(got, pahoe.Array), f"{ufunc.__name__} did not return pahoe.Array"
            np.testing.assert_allclose(got.to_numpy(), ufunc(a_np), rtol=1e-4, atol=1e-4)

        for ufunc in (
            np.add,
            np.subtract,
            np.multiply,
            np.divide,
            np.power,
            np.maximum,
            np.minimum,
        ):
            got = ufunc(a, b)
            assert isinstance(got, pahoe.Array), f"{ufunc.__name__} did not return pahoe.Array"
            np.testing.assert_allclose(got.to_numpy(), ufunc(a_np, b_np), rtol=1e-4, atol=1e-4)

        # Mixed Array + scalar and Array + ndarray stay on GPU
        got_s1 = np.multiply(a, 2.5)
        got_s2 = np.add(1.5, a)
        got_np = np.maximum(a, b_np)
        assert isinstance(got_s1, pahoe.Array)
        assert isinstance(got_s2, pahoe.Array)
        assert isinstance(got_np, pahoe.Array)
        np.testing.assert_allclose(got_s1.to_numpy(), a_np * 2.5, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_s2.to_numpy(), 1.5 + a_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_np.to_numpy(), np.maximum(a_np, b_np), rtol=1e-5, atol=1e-5)

        # Comparisons return bool pahoe.Array
        cmp_got = np.greater(a, b)
        assert isinstance(cmp_got, pahoe.Array) and cmp_got.dtype == np.bool_
        np.testing.assert_array_equal(cmp_got.to_numpy(), np.greater(a_np, b_np))

    # Unsupported kwargs (host out=) or unsupported ufuncs (datetime isnat) fail cleanly via NEP-13 NotImplemented -> TypeError
    x = pahoe.asarray([1.0, 2.0, 3.0], device=dev)
    buf = np.empty(3, dtype=np.float32)
    with pytest.raises(TypeError):
        np.exp(x, out=buf)
    with pytest.raises(TypeError):
        np.isnat(x)
    np.testing.assert_allclose(np.add.reduceat(x, [0]).to_numpy(), np.add.reduceat(np.array([1.0, 2.0, 3.0], dtype=np.float32), [0]))


def test_extended_unary_ufuncs_and_predicates(dev):
    rng = np.random.default_rng(101)
    for n in (1, 3, 5, 1027):
        pos_np = rng.uniform(0.15, 3.0, size=(n,)).astype(np.float32)
        unit_np = rng.uniform(-0.85, 0.85, size=(n,)).astype(np.float32)
        sgn_np = rng.uniform(-3.0, 3.0, size=(n,)).astype(np.float32)
        ge1_np = rng.uniform(1.05, 5.0, size=(n,)).astype(np.float32)

        pos = pahoe.asarray(pos_np, device=dev)
        unit = pahoe.asarray(unit_np, device=dev)
        sgn = pahoe.asarray(sgn_np, device=dev)
        ge1 = pahoe.asarray(ge1_np, device=dev)

        for ufunc, arr, ref_np in (
            (np.positive, sgn, sgn_np),
            (np.floor, sgn, sgn_np),
            (np.ceil, sgn, sgn_np),
            (np.trunc, sgn, sgn_np),
            (np.rint, sgn, sgn_np),
            (np.sign, sgn, sgn_np),
            (np.exp2, unit, unit_np),
            (np.expm1, unit, unit_np),
            (np.log2, pos, pos_np),
            (np.log10, pos, pos_np),
            (np.log1p, unit, unit_np),
            (np.cbrt, sgn, sgn_np),
            (np.tan, unit, unit_np),
            (np.sinh, unit, unit_np),
            (np.cosh, unit, unit_np),
            (np.arcsin, unit, unit_np),
            (np.arccos, unit, unit_np),
            (np.arctan, sgn, sgn_np),
            (np.asinh, sgn, sgn_np),
            (np.acosh, ge1, ge1_np),
            (np.atanh, unit, unit_np),
        ):
            got = ufunc(arr)
            assert isinstance(got, pahoe.Array), f"{ufunc.__name__} did not return pahoe.Array"
            np.testing.assert_allclose(got.to_numpy(), ufunc(ref_np), rtol=1e-4, atol=1e-4)

    # Special IEEE values: sign(NaN/0/+-inf), predicates, nan_to_num, round
    spec_np = np.array([-np.inf, -2.5, -0.0, 0.0, 0.5, 1.5, 2.5, np.inf, np.nan], dtype=np.float32)
    spec = pahoe.asarray(spec_np, device=dev)
    np.testing.assert_allclose(np.sign(spec).to_numpy(), np.sign(spec_np), equal_nan=True)
    np.testing.assert_array_equal(np.isnan(spec).to_numpy(), np.isnan(spec_np))
    np.testing.assert_array_equal(np.isinf(spec).to_numpy(), np.isinf(spec_np))
    np.testing.assert_array_equal(np.isfinite(spec).to_numpy(), np.isfinite(spec_np))
    np.testing.assert_array_equal(np.signbit(spec).to_numpy(), np.signbit(spec_np))
    np.testing.assert_array_equal(np.logical_not(spec).to_numpy(), np.logical_not(spec_np))
    np.testing.assert_allclose(
        np.nan_to_num(spec, nan=-9.0, posinf=99.0, neginf=-99.0).to_numpy(),
        np.nan_to_num(spec_np, nan=-9.0, posinf=99.0, neginf=-99.0),
    )

    r_np = np.array([-1.234, 0.0, 2.567, 3.14159], dtype=np.float32)
    r = pahoe.asarray(r_np, device=dev)
    np.testing.assert_allclose(np.round(r).to_numpy(), np.round(r_np), atol=1e-5)
    np.testing.assert_allclose(np.round(r, decimals=2).to_numpy(), np.round(r_np, decimals=2), atol=1e-4)

    # Integer sign & bitwise invert (int32, bool_, and loud TypeError on float32)
    iv_np = np.array([-5, 0, 7, 15], dtype=np.int32)
    iv = pahoe.asarray(iv_np, device=dev)
    assert np.sign(iv).dtype == np.int32
    np.testing.assert_array_equal(np.sign(iv).to_numpy(), np.sign(iv_np))
    assert (~iv).dtype == np.int32
    np.testing.assert_array_equal((~iv).to_numpy(), ~iv_np)
    np.testing.assert_array_equal(np.invert(iv).to_numpy(), np.invert(iv_np))

    bv_np = np.array([True, False, True], dtype=np.bool_)
    bv = pahoe.asarray(bv_np, device=dev)
    assert (~bv).dtype == np.bool_
    np.testing.assert_array_equal((~bv).to_numpy(), ~bv_np)
    np.testing.assert_array_equal(np.logical_not(bv).to_numpy(), np.logical_not(bv_np))

    with pytest.raises(TypeError):
        _ = ~r


def test_extended_binary_ufuncs_and_operators(dev):
    rng = np.random.default_rng(102)
    a_np = rng.uniform(-5.0, 5.0, size=(2, 3, 1, 5)).astype(np.float32)
    b_np = rng.uniform(0.5, 4.0, size=(1, 3, 4, 5)).astype(np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # 4D broadcast + float4 matching-shape path
    af_np = rng.uniform(-5.0, 5.0, size=(1027,)).astype(np.float32)
    bf_np = rng.uniform(0.5, 4.0, size=(1027,)).astype(np.float32)
    af = pahoe.asarray(af_np, device=dev)
    bf = pahoe.asarray(bf_np, device=dev)

    for ufunc in (
        np.arctan2,
        np.hypot,
        np.copysign,
        np.fmax,
        np.fmin,
        np.logaddexp,
        np.floor_divide,
        np.remainder,
        np.mod,
        np.fmod,
        np.nextafter,
    ):
        got_fast = ufunc(af, bf)
        got_bc = ufunc(a, b)
        assert isinstance(got_fast, pahoe.Array) and isinstance(got_bc, pahoe.Array)
        np.testing.assert_allclose(got_fast.to_numpy(), ufunc(af_np, bf_np), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(got_bc.to_numpy(), ufunc(a_np, b_np), rtol=1e-4, atol=1e-4)

    # Operators // and %
    np.testing.assert_allclose((af // bf).to_numpy(), af_np // bf_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((af % bf).to_numpy(), af_np % bf_np, rtol=1e-4, atol=1e-4)

    # hypot extreme magnitudes & NaN vs inf; maximum/minimum vs fmax/fmin on NaNs
    hx_np = np.array([1e30, 1e-30, np.inf, np.nan, -3.0], dtype=np.float32)
    hy_np = np.array([1e30, 1e-30, np.nan, 1.0, 4.0], dtype=np.float32)
    hx = pahoe.asarray(hx_np, device=dev)
    hy = pahoe.asarray(hy_np, device=dev)
    np.testing.assert_allclose(np.hypot(hx, hy).to_numpy(), np.hypot(hx_np, hy_np), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.maximum(hx, hy).to_numpy(), np.maximum(hx_np, hy_np), equal_nan=True)
    np.testing.assert_allclose(np.minimum(hx, hy).to_numpy(), np.minimum(hx_np, hy_np), equal_nan=True)
    np.testing.assert_allclose(np.fmax(hx, hy).to_numpy(), np.fmax(hx_np, hy_np), equal_nan=True)
    np.testing.assert_allclose(np.fmin(hx, hy).to_numpy(), np.fmin(hx_np, hy_np), equal_nan=True)
    np.testing.assert_allclose(
        np.logaddexp(pahoe.asarray([np.inf, -np.inf, np.nan], device=dev), pahoe.asarray([np.inf, -np.inf, 1.0], device=dev)).to_numpy(),
        np.logaddexp(np.array([np.inf, -np.inf, np.nan], np.float32), np.array([np.inf, -np.inf, 1.0], np.float32)),
        equal_nan=True,
    )

    # Logical binary ops across float/int/bool
    la_np = np.array([0.0, 1.5, np.nan, -2.0], dtype=np.float32)
    lb_np = np.array([0.0, 0.0, 1.0, 3.0], dtype=np.float32)
    la = pahoe.asarray(la_np, device=dev)
    lb = pahoe.asarray(lb_np, device=dev)
    for ufunc in (np.logical_and, np.logical_or, np.logical_xor):
        got = ufunc(la, lb)
        assert got.dtype == np.bool_
        np.testing.assert_array_equal(got.to_numpy(), ufunc(la_np, lb_np))

    # Bitwise ops & int32 floor_divide/remainder/fmod
    ia_np = np.array([-7, -1, 0, 5, 13], dtype=np.int32)
    ib_np = np.array([3, 2, 1, 2, 4], dtype=np.int32)
    ia = pahoe.asarray(ia_np, device=dev)
    ib = pahoe.asarray(ib_np, device=dev)
    np.testing.assert_array_equal((ia // ib).to_numpy(), ia_np // ib_np)
    np.testing.assert_array_equal((ia % ib).to_numpy(), ia_np % ib_np)
    np.testing.assert_array_equal(np.fmod(ia, ib).to_numpy(), np.fmod(ia_np, ib_np))
    np.testing.assert_array_equal((ia & ib).to_numpy(), ia_np & ib_np)
    np.testing.assert_array_equal((ia | ib).to_numpy(), ia_np | ib_np)
    np.testing.assert_array_equal((ia ^ ib).to_numpy(), ia_np ^ ib_np)
    sh_np = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    sh = pahoe.asarray(sh_np, device=dev)
    np.testing.assert_array_equal((ia << sh).to_numpy(), ia_np << sh_np)
    np.testing.assert_array_equal((ia >> sh).to_numpy(), ia_np >> sh_np)

    ba_np = np.array([True, True, False, False], dtype=np.bool_)
    bb_np = np.array([True, False, True, False], dtype=np.bool_)
    ba = pahoe.asarray(ba_np, device=dev)
    bb = pahoe.asarray(bb_np, device=dev)
    assert (ba & bb).dtype == np.bool_
    np.testing.assert_array_equal((ba & bb).to_numpy(), ba_np & bb_np)
    np.testing.assert_array_equal((ba | bb).to_numpy(), ba_np | bb_np)
    np.testing.assert_array_equal((ba ^ bb).to_numpy(), ba_np ^ bb_np)

    with pytest.raises(TypeError):
        _ = af & bf


def test_numpy_array_function_dispatch(dev):
    rng = np.random.default_rng(103)
    x_np = rng.normal(size=(2, 3, 4)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    # Multi-axis reductions & ddof=1
    np.testing.assert_allclose(np.sum(x, axis=(0, 2)).to_numpy(), np.sum(x_np, axis=(0, 2)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.prod(x, axis=(0, 2)).to_numpy(), np.prod(x_np, axis=(0, 2)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.mean(x, axis=(0, 2), keepdims=True).to_numpy(), np.mean(x_np, axis=(0, 2), keepdims=True), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.max(x, axis=(0, 2)).to_numpy(), np.max(x_np, axis=(0, 2)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.min(x, axis=(0, 2)).to_numpy(), np.min(x_np, axis=(0, 2)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.var(x, axis=-1, ddof=1).to_numpy(), np.var(x_np, axis=-1, ddof=1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.std(x, axis=(0, 2), ddof=1).to_numpy(), np.std(x_np, axis=(0, 2), ddof=1), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.argmin(x, axis=-1).to_numpy(), np.argmin(x_np, axis=-1).astype(np.int32))
    np.testing.assert_array_equal(np.count_nonzero(x > 0.0, axis=-1).to_numpy(), np.count_nonzero(x_np > 0.0, axis=-1).astype(np.int32))

    # NaN-aware reductions (incl. all-NaN row and +-inf)
    xn_np = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan], [-np.inf, 2.0, np.inf]], dtype=np.float32)
    xn = pahoe.asarray(xn_np, device=dev)
    np.testing.assert_allclose(np.nansum(xn, axis=1).to_numpy(), np.nansum(xn_np, axis=1), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.nanprod(xn[:2], axis=1).to_numpy(), np.nanprod(xn_np[:2], axis=1), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.nanmean(xn[:2], axis=1).to_numpy(), np.nanmean(xn_np[:2], axis=1), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.nanmax(xn, axis=1).to_numpy(), np.nanmax(xn_np, axis=1), equal_nan=True)
    np.testing.assert_allclose(np.nanmin(xn, axis=1).to_numpy(), np.nanmin(xn_np, axis=1), equal_nan=True)
    np.testing.assert_allclose(np.nanvar(xn[:1], axis=1, ddof=1).to_numpy(), np.nanvar(xn_np[:1], axis=1, ddof=1), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.nanstd(xn[:1], axis=1, ddof=1).to_numpy(), np.nanstd(xn_np[:1], axis=1, ddof=1), rtol=1e-5, equal_nan=True)
    assert np.isnan(np.max(xn).to_numpy())
    assert np.isnan(np.min(xn).to_numpy())
    assert int(np.argmax(xn[0]).to_numpy()) == 1
    assert int(np.argmin(xn[0]).to_numpy()) == 1

    # where, clip (both & one-sided), shape & joining ops
    np.testing.assert_allclose(np.where(x > 0.0, x, -x).to_numpy(), np.where(x_np > 0.0, x_np, -x_np), atol=1e-6)
    np.testing.assert_allclose(np.clip(x, -0.5, 0.5).to_numpy(), np.clip(x_np, -0.5, 0.5), atol=1e-6)
    np.testing.assert_allclose(np.clip(x, 0.0, None).to_numpy(), np.clip(x_np, 0.0, None), atol=1e-6)
    np.testing.assert_allclose(np.clip(x, None, 0.0).to_numpy(), np.clip(x_np, None, 0.0), atol=1e-6)
    np.testing.assert_allclose(np.clip(x, min=-0.2).to_numpy(), np.clip(x_np, min=-0.2), atol=1e-6)

    np.testing.assert_allclose(np.reshape(x, (6, 4)).to_numpy(), np.reshape(x_np, (6, 4)))
    np.testing.assert_allclose(np.ravel(x).to_numpy(), np.ravel(x_np))
    np.testing.assert_allclose(np.squeeze(np.expand_dims(x, 1), axis=1).to_numpy(), x_np)
    np.testing.assert_allclose(np.transpose(x, (2, 0, 1)).to_numpy(), np.transpose(x_np, (2, 0, 1)))
    np.testing.assert_allclose(np.swapaxes(x, 0, 2).to_numpy(), np.swapaxes(x_np, 0, 2))
    np.testing.assert_allclose(np.moveaxis(x, 0, -1).to_numpy(), np.moveaxis(x_np, 0, -1))
    np.testing.assert_allclose(np.concatenate([x, x], axis=1).to_numpy(), np.concatenate([x_np, x_np], axis=1))
    np.testing.assert_allclose(np.stack([x, x], axis=0).to_numpy(), np.stack([x_np, x_np], axis=0))

    m1_np = rng.normal(size=(3, 4)).astype(np.float32)
    m2_np = rng.normal(size=(3, 4)).astype(np.float32)
    m1, m2 = pahoe.asarray(m1_np, device=dev), pahoe.asarray(m2_np, device=dev)
    np.testing.assert_allclose(np.vstack([m1, m2]).to_numpy(), np.vstack([m1_np, m2_np]))
    np.testing.assert_allclose(np.hstack([m1, m2]).to_numpy(), np.hstack([m1_np, m2_np]))
    parts = np.split(m1, 2, axis=1)
    assert len(parts) == 2
    for got_p, ref_p in zip(parts, np.split(m1_np, 2, axis=1)):
        np.testing.assert_allclose(got_p.to_numpy(), ref_p)

    # broadcast, flip, roll, tile, repeat, tril, triu, diag, diagonal, trace, meshgrid
    np.testing.assert_allclose(np.broadcast_to(m1[:, :1], (3, 4)).to_numpy(), np.broadcast_to(m1_np[:, :1], (3, 4)))
    ba, bb = np.broadcast_arrays(m1[:, :1], m2[:1, :])
    ra, rb = np.broadcast_arrays(m1_np[:, :1], m2_np[:1, :])
    np.testing.assert_allclose(ba.to_numpy(), ra)
    np.testing.assert_allclose(bb.to_numpy(), rb)

    np.testing.assert_allclose(np.flip(m1).to_numpy(), np.flip(m1_np))
    np.testing.assert_allclose(np.flip(m1, axis=1).to_numpy(), np.flip(m1_np, axis=1))
    np.testing.assert_allclose(np.roll(m1, -1, axis=1).to_numpy(), np.roll(m1_np, -1, axis=1))
    np.testing.assert_allclose(np.roll(m1, 5).to_numpy(), np.roll(m1_np, 5))
    np.testing.assert_allclose(np.tile(m1, (2, 3)).to_numpy(), np.tile(m1_np, (2, 3)))
    np.testing.assert_allclose(np.repeat(m1, 2, axis=1).to_numpy(), np.repeat(m1_np, 2, axis=1))
    np.testing.assert_allclose(np.tril(m1, k=1).to_numpy(), np.tril(m1_np, k=1))
    np.testing.assert_allclose(np.triu(m1, k=-1).to_numpy(), np.triu(m1_np, k=-1))
    np.testing.assert_allclose(np.diagonal(m1, offset=1).to_numpy(), np.diagonal(m1_np, offset=1))
    np.testing.assert_allclose(np.diag(pahoe.asarray([1.0, 2.0, 3.0], device=dev), k=-1).to_numpy(), np.diag(np.array([1.0, 2.0, 3.0], np.float32), k=-1))
    np.testing.assert_allclose(np.trace(m1, offset=1).to_numpy(), np.trace(m1_np, offset=1), rtol=1e-5)

    gx_np = np.arange(3, dtype=np.float32)
    gy_np = np.arange(4, dtype=np.float32)
    gx, gy = pahoe.asarray(gx_np, device=dev), pahoe.asarray(gy_np, device=dev)
    for idx_mode in ("xy", "ij"):
        XX, YY = np.meshgrid(gx, gy, indexing=idx_mode)
        RX, RY = np.meshgrid(gx_np, gy_np, indexing=idx_mode)
        np.testing.assert_allclose(XX.to_numpy(), RX)
        np.testing.assert_allclose(YY.to_numpy(), RY)

    # copy & *_like
    assert isinstance(np.copy(m1), pahoe.Array)
    np.testing.assert_allclose(np.zeros_like(m1).to_numpy(), np.zeros_like(m1_np))
    np.testing.assert_allclose(np.ones_like(m1).to_numpy(), np.ones_like(m1_np))
    np.testing.assert_allclose(np.full_like(m1, 7.0).to_numpy(), np.full_like(m1_np, 7.0))
    assert np.empty_like(m1).shape == m1.shape

    # matmul (1D/2D/broadcast batched) + dot/outer/vecdot/vdot/inner
    v1_np = rng.normal(size=(4,)).astype(np.float32)
    v2_np = rng.normal(size=(4,)).astype(np.float32)
    v1, v2 = pahoe.asarray(v1_np, device=dev), pahoe.asarray(v2_np, device=dev)
    np.testing.assert_allclose(np.matmul(v1, v2).to_numpy(), np.matmul(v1_np, v2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.matmul(m1, v2).to_numpy(), np.matmul(m1_np, v2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.matmul(v1, m1.T).to_numpy(), np.matmul(v1_np, m1_np.T), rtol=1e-4, atol=1e-4)
    bat_a = rng.normal(size=(2, 1, 3, 4)).astype(np.float32)
    bat_b = rng.normal(size=(1, 5, 4, 2)).astype(np.float32)
    np.testing.assert_allclose(
        np.matmul(pahoe.asarray(bat_a, device=dev), pahoe.asarray(bat_b, device=dev)).to_numpy(),
        np.matmul(bat_a, bat_b),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(np.dot(m1, m2.T).to_numpy(), np.dot(m1_np, m2_np.T), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.outer(v1, v2).to_numpy(), np.outer(v1_np, v2_np), rtol=1e-5)
    np.testing.assert_allclose(np.vdot(m1, m2).to_numpy(), np.vdot(m1_np, m2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.inner(m1, m2).to_numpy(), np.inner(m1_np, m2_np), rtol=1e-4, atol=1e-4)
    if hasattr(np, "vecdot"):
        np.testing.assert_allclose(np.vecdot(m1, m2).to_numpy(), np.vecdot(m1_np, m2_np), rtol=1e-4, atol=1e-4)

    # Comparisons & dtype helpers
    assert np.array_equal(m1, np.copy(m1)) is True
    assert np.allclose(m1, m1 + 1e-7) is True
    assert bool(np.isclose(pahoe.asarray([np.nan, np.inf], device=dev), pahoe.asarray([np.nan, np.inf], device=dev), equal_nan=True).all()) is True
    assert np.result_type(pahoe.asarray([1], device=dev), m1) == np.float32
    assert np.can_cast(pahoe.asarray([1], device=dev), np.float64) is True
    assert np.can_cast(pahoe.asarray([1], device=dev), np.float32, casting="safe") is False
    assert np.can_cast(pahoe.asarray([1], device=dev), np.float32, casting="unsafe") is True
    assert pahoe.can_cast(pahoe.asarray([1], device=dev), pahoe.float32) is True
    assert np.can_cast(m1, np.int32) is False

    # Negative slice steps & np.newaxis indexing
    np.testing.assert_allclose(m1[::-1, ::-2].to_numpy(), m1_np[::-1, ::-2])
    np.testing.assert_allclose(m1[:, np.newaxis, 1:4].to_numpy(), m1_np[:, np.newaxis, 1:4])

    # Empty (0, 4) array safety under VVL + loud empty reduction errors
    emp = pahoe.zeros((0, 4), device=dev)
    assert emp.shape == (0, 4) and emp.size == 0
    assert np.sum(emp).to_numpy() == 0.0
    assert np.prod(emp).to_numpy() == 1.0
    assert np.sum(emp, axis=0).shape == (4,)
    assert np.sum(emp, axis=1).shape == (0,)
    with pytest.raises(ValueError, match="zero-size array"):
        _ = np.max(emp)
    got_where = np.where(m1 > 0.0)
    ref_where = np.where(m1_np > 0.0)
    assert len(got_where) == len(ref_where)
    for g_idx, r_idx in zip(got_where, ref_where):
        np.testing.assert_array_equal(g_idx.to_numpy(), r_idx)
    with pytest.raises(TypeError):
        np.sum(m1, out=np.empty((), dtype=np.float32))


def test_array_api_2025_12_completeness(dev):
    x = pahoe.asarray([[1.0, 2.0], [3.0, 4.0]], device=dev)
    xp = x.__array_namespace__("2025.12")
    assert math.isclose(xp.pi, math.pi)
    assert math.isclose(xp.e, math.e)
    assert math.isinf(xp.inf) and math.isnan(xp.nan) and xp.newaxis is None
    assert xp.can_cast(xp.int32, xp.float32) is True
    assert xp.can_cast(xp.float32, xp.int32) is False
    np.testing.assert_allclose(xp.eye(3, 4, k=1, device=dev).to_numpy(), np.eye(3, 4, k=1, dtype=np.float32))
    np.testing.assert_allclose(xp.tril(x).to_numpy(), np.tril(x.to_numpy()))
    np.testing.assert_allclose(xp.triu(x).to_numpy(), np.triu(x.to_numpy()))
    np.testing.assert_allclose(xp.flip(x, axis=0).to_numpy(), np.flip(x.to_numpy(), axis=0))
    np.testing.assert_allclose(xp.roll(x, 1, axis=1).to_numpy(), np.roll(x.to_numpy(), 1, axis=1))
    np.testing.assert_allclose(xp.tile(x, (1, 2)).to_numpy(), np.tile(x.to_numpy(), (1, 2)))
    np.testing.assert_allclose(xp.repeat(x, 2, axis=0).to_numpy(), np.repeat(x.to_numpy(), 2, axis=0))
    u = xp.unstack(x, axis=0)
    assert len(u) == 2
    np.testing.assert_allclose(u[1].to_numpy(), np.array([3.0, 4.0], np.float32))
    np.testing.assert_allclose(xp.matrix_transpose(x).to_numpy(), x.to_numpy().T)
    np.testing.assert_allclose(xp.vecdot(x, x).to_numpy(), np.sum(x.to_numpy() ** 2, axis=-1))
    assert int(xp.argmin(x).to_numpy()) == 0
    assert int(xp.count_nonzero(x > 2.0).to_numpy()) == 2
    assert xp.broadcast_shapes((2, 1), (3,)) == (2, 3)
    assert isinstance(xp.broadcast_arrays(x, x), tuple)
    assert isinstance(xp.meshgrid(x[0], x[1]), tuple)
    eig = xp.linalg.eig(x)
    assert eig.eigenvalues.dtype == xp.complex64 and eig.eigenvectors.shape == (2, 2)
    assert xp.linalg.eigvals(x).shape == (2,)


def test_array_api_namespace_info(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], device=dev)
    xp = x.__array_namespace__("2025.12")

    # Module-like, hashable namespace with a stable name for ecosystem dispatch.
    assert isinstance(xp, types.ModuleType)
    assert xp.__name__ == "pahoe"
    assert isinstance(hash(xp), int)

    info = xp.__array_namespace_info__()
    assert info.capabilities() == {
        "boolean indexing": True,
        "data-dependent shapes": True,
        "max dimensions": None,
    }
    assert isinstance(info.default_device(), pahoe.Device)
    assert info.default_dtypes(device=dev) == {
        "real floating": xp.float32,
        "complex floating": xp.complex64,
        "integral": xp.int32,
        "indexing": xp.int32,
        "boolean": xp.bool,
    }

    has_float64 = dev.info().has_float64
    expected_ints = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
    expected = {"bool", "float32", "complex64"} | expected_ints
    if has_float64:
        expected |= {"float64", "complex128"}
    dtypes = info.dtypes(device=dev)
    assert set(dtypes) == expected
    for name, dt in dtypes.items():
        assert dt == getattr(xp, name)

    assert set(info.dtypes(device=dev, kind="integral")) == expected_ints
    assert set(info.dtypes(device=dev, kind="signed integer")) == {"int8", "int16", "int32", "int64"}
    assert set(info.dtypes(device=dev, kind="unsigned integer")) == {"uint8", "uint16", "uint32", "uint64"}
    assert set(info.dtypes(device=dev, kind="bool")) == {"bool"}
    expected_real = {"float32", "float64"} if has_float64 else {"float32"}
    assert set(info.dtypes(device=dev, kind="real floating")) == expected_real
    assert set(info.dtypes(device=dev, kind=("real floating", "bool"))) == (
        expected_real | {"bool"}
    )
    assert info.dtypes()["float32"] == xp.float32

    devices = info.devices()
    assert isinstance(devices, tuple) and len(devices) >= 1
    assert all(hasattr(d, "info") for d in devices)
    with pytest.raises(ValueError, match="Device handles"):
        info.dtypes(device="cpu")


def test_array_api_asarray_copy_semantics(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], device=dev)
    xp = x.__array_namespace__("2025.12")

    assert xp.asarray(x) is x
    assert xp.asarray(x, copy=None) is x
    assert xp.asarray(x, copy=False) is x

    copied = xp.asarray(x, copy=True)
    assert copied is not x and copied.buffer is not x.buffer
    np.testing.assert_array_equal(copied.to_numpy(), x.to_numpy())

    # Host transfer and dtype/device conversion require a copy, so copy=False raises.
    with pytest.raises(ValueError, match="copy=False"):
        xp.asarray([1.0, 2.0], device=dev, copy=False)
    with pytest.raises(ValueError, match="copy=False"):
        xp.asarray(x, dtype=xp.int32, copy=False)
    with pytest.raises(TypeError, match="copy must be bool or None"):
        xp.asarray(x, copy="yes")

    cast_copy = xp.asarray(x, dtype=xp.int32, copy=True)
    assert cast_copy.dtype == xp.int32 and cast_copy is not x and cast_copy.buffer is not x.buffer
    np.testing.assert_array_equal(cast_copy.to_numpy(), np.array([1, 2, 3], dtype=np.int32))


def test_slice_ellipsis_safe_with_non_slice_keys(dev):
    arr_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    arr = pahoe.asarray(arr_np, device=dev)

    np.testing.assert_array_equal(arr[..., 1].to_numpy(), arr_np[..., 1])
    np.testing.assert_array_equal(arr[1, ..., ::2].to_numpy(), arr_np[1, ..., ::2])
    np.testing.assert_array_equal(arr[..., None].to_numpy(), arr_np[..., None])
    with pytest.raises(IndexError, match="single ellipsis"):
        _ = arr[..., ...]

    # Unsupported array-index keys fail with a clean TypeError instead of dispatching
    # ``Array.__eq__`` while checking for Ellipsis membership.
    bad_idx = pahoe.asarray([0.5, 1.5], device=dev)
    with pytest.raises(TypeError, match="Unsupported index type"):
        _ = arr[bad_idx]
    with pytest.raises(TypeError, match="Unsupported index type"):
        _ = arr[1, bad_idx]
    with pytest.raises(TypeError, match="Unsupported index type"):
        _ = arr[..., bad_idx]


def test_complex_predicates_shape_and_concat(dev):
    for np_dtype, pa_dtype in ((np.complex64, pahoe.complex64), (np.complex128, pahoe.complex128)):
        if np_dtype == np.complex128 and not dev.info().has_float64:
            continue
        x_np = np.array([1 + 2j, np.nan + 1j, 1 + np.inf * 1j, -3 - 4j], dtype=np_dtype)
        x = pahoe.asarray(x_np, dtype=pa_dtype, device=dev)
        for name in ("isnan", "isinf", "isfinite"):
            np.testing.assert_array_equal(getattr(pahoe, name)(x).to_numpy(), getattr(np, name)(x_np))
        mag = np.abs(pahoe.asarray([3 + 4j], dtype=pa_dtype, device=dev)).to_numpy()
        np.testing.assert_allclose(mag, [5.0], rtol=1e-5, atol=1e-6)

        eye = pahoe.eye(3, 4, k=1, dtype=pa_dtype, device=dev)
        np.testing.assert_array_equal(eye.to_numpy(), np.eye(3, 4, k=1, dtype=np_dtype))

        m_np = np.array([[1 + 2j, 3 + 4j, 5 + 6j], [7 + 8j, 9 + 10j, 11 + 12j]], dtype=np_dtype)
        m = pahoe.asarray(m_np, dtype=pa_dtype, device=dev)
        np.testing.assert_array_equal(pahoe.tril(m).to_numpy(), np.tril(m_np))
        np.testing.assert_array_equal(pahoe.triu(m).to_numpy(), np.triu(m_np))
        np.testing.assert_array_equal(pahoe.tile(m, (2, 3)).to_numpy(), np.tile(m_np, (2, 3)))
        np.testing.assert_array_equal(pahoe.repeat(m, 2, axis=1).to_numpy(), np.repeat(m_np, 2, axis=1))
        np.testing.assert_array_equal(m[1:, ::-1].to_numpy(), m_np[1:, ::-1])

        other_np = m_np + np_dtype(1)
        other = pahoe.asarray(other_np, dtype=pa_dtype, device=dev)
        np.testing.assert_allclose((m + other).to_numpy(), m_np + other_np, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose((m - other).to_numpy(), m_np - other_np, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose((m * other).to_numpy(), m_np * other_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose((m / other).to_numpy(), m_np / other_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose((np_dtype(2) * m).to_numpy(), np_dtype(2) * m_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose((np_dtype(2) - m).to_numpy(), np_dtype(2) - m_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(pahoe.roll(m, 1, axis=1).to_numpy(), np.roll(m_np, 1, axis=1))
        np.testing.assert_array_equal(
            pahoe.repeat(m, pahoe.asarray([1, 2, 3], dtype=pahoe.int32, device=dev), axis=1).to_numpy(),
            np.repeat(m_np, [1, 2, 3], axis=1),
        )
        np.testing.assert_array_equal(pahoe.concat([m, other], axis=0).to_numpy(), np.concatenate([m_np, other_np], axis=0))
        np.testing.assert_array_equal(
            pahoe.concat([m, other], axis=None).to_numpy(),
            np.concatenate([m_np.ravel(), other_np.ravel()]),
        )
        np.testing.assert_array_equal(pahoe.equal(m, m).to_numpy(), m_np == m_np)
        np.testing.assert_array_equal(pahoe.not_equal(m, other).to_numpy(), m_np != other_np)

    with pytest.raises(ValueError, match="at least one dimension"):
        pahoe.nonzero(pahoe.asarray(1, dtype=pahoe.int32, device=dev))


def test_array_internal_modules_private_one_way_dag():
    """Enforce that split array modules stay private (`_array_*`) with zero imports from `pahoe.array`."""
    import ast
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parent.parent / "python" / "pahoe"
    public_splits = sorted(p.name for p in pkg_dir.glob("array_*.py"))
    assert public_splits == [], f"Internal split modules must be underscore-prefixed: {public_splits}"

    private_splits = sorted(pkg_dir.glob("_array_*.py"))
    expected = {
        "_array_core.py",
        "_array_ufuncs.py",
        "_array_indexing.py",
        "_array_order.py",
        "_array_numpy_protocol.py",
        "_array_api_namespace.py",
    }
    assert {p.name for p in private_splits} == expected

    for path in private_splits:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "array":
                raise AssertionError(f"{path.name}:{node.lineno} imports from façade `array` (breaks one-way DAG)")
            if isinstance(node, ast.Import) and any(a.name in ("pahoe.array", "array") for a in node.names):
                raise AssertionError(f"{path.name}:{node.lineno} imports `array` (breaks one-way DAG)")


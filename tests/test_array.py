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
    xp = ai.__array_namespace__("2023.12")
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

    # Unsupported kwargs (out=) or methods fail cleanly via NEP-13 NotImplemented -> TypeError
    x = pahoe.asarray([1.0, 2.0, 3.0], device=dev)
    buf = np.empty(3, dtype=np.float32)
    with pytest.raises(TypeError):
        np.exp(x, out=buf)
    with pytest.raises(TypeError):
        np.add.outer(x, x)

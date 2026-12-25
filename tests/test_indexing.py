"""Tests for GPU gather, scatter, compaction & fancy/boolean indexing."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest


def _has_f64(device) -> bool:
    return bool(device.info().has_float64)


# ---------------------------------------------------------------------------
# take & take_along_axis
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64, np.complex64])
def test_take_flat_and_axis_modes(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(0)
    if dtype == np.int32:
        x_np = rng.integers(-50, 50, size=(4, 5, 3), dtype=np.int32)
    elif dtype == np.complex64:
        x_np = (rng.normal(size=(4, 5, 3)) + 1j * rng.normal(size=(4, 5, 3))).astype(np.complex64)
    else:
        x_np = rng.normal(size=(4, 5, 3)).astype(dtype)
    x = pahoe.asarray(x_np, dtype=dtype, device=device)

    # Flat take with negative indices + 2D index shape
    idx_np = np.array([[0, -1, 17], [59, -60, 12]], dtype=np.int32)
    idx = pahoe.asarray(idx_np, dtype=pahoe.int32, device=device)
    np.testing.assert_array_equal(pahoe.take(x, idx).to_numpy(), np.take(x_np, idx_np))
    np.testing.assert_array_equal(np.take(x, idx).to_numpy(), np.take(x_np, idx_np))

    # Axis take across every axis (0, 1, 2, -1)
    for ax in (0, 1, 2, -1):
        dim = x_np.shape[ax]
        ax_idx_np = np.array([dim - 1, 0, -1, -dim], dtype=np.int32)
        np.testing.assert_array_equal(
            np.take(x, pahoe.asarray(ax_idx_np, dtype=pahoe.int32, device=device), axis=ax).to_numpy(),
            np.take(x_np, ax_idx_np, axis=ax),
        )

    # mode="wrap" and mode="clip"
    oob_np = np.array([-100, -6, 0, 5, 100], dtype=np.int32)
    oob = pahoe.asarray(oob_np, dtype=pahoe.int32, device=device)
    for mode in ("wrap", "clip"):
        np.testing.assert_array_equal(
            pahoe.take(x, oob, axis=1, mode=mode).to_numpy(),
            np.take(x_np, oob_np, axis=1, mode=mode),
        )
        np.testing.assert_array_equal(
            np.take(x, oob, axis=None, mode=mode).to_numpy(),
            np.take(x_np, oob_np, axis=None, mode=mode),
        )

    # mode="raise" fails loudly
    with pytest.raises(IndexError):
        pahoe.take(x, oob, axis=1, mode="raise")
    with pytest.raises(IndexError):
        pahoe.take(x, pahoe.asarray([60], dtype=pahoe.int32, device=device), axis=None)

    # Empty indices
    empty_idx = pahoe.asarray(np.empty((0,), dtype=np.int32), dtype=pahoe.int32, device=device)
    assert pahoe.take(x, empty_idx, axis=1).shape == (4, 0, 3)


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_take_along_axis(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(1)
    if dtype == np.int32:
        x_np = rng.integers(-20, 20, size=(3, 5, 4), dtype=np.int32)
    else:
        x_np = rng.normal(size=(3, 5, 4)).astype(dtype)
    x = pahoe.asarray(x_np, dtype=dtype, device=device)

    for ax in (0, 1, 2, -1):
        order_np = np.argsort(x_np, axis=ax).astype(np.int32)
        order = pahoe.asarray(order_np, dtype=pahoe.int32, device=device)
        got = np.take_along_axis(x, order, axis=ax)
        ref = np.take_along_axis(x_np, order_np, axis=ax)
        np.testing.assert_array_equal(got.to_numpy(), ref)

    # Broadcast indices along non-target axis (e.g. argmax top-1 gather)
    argm_np = np.argmax(x_np, axis=1, keepdims=True).astype(np.int32)
    argm = pahoe.asarray(argm_np, dtype=pahoe.int32, device=device)
    np.testing.assert_array_equal(
        pahoe.take_along_axis(x, argm, axis=1).to_numpy(),
        np.take_along_axis(x_np, argm_np, axis=1),
    )

    # axis=None
    flat_idx = np.array([0, -1, 10, 59], dtype=np.int32)
    np.testing.assert_array_equal(
        pahoe.take_along_axis(x, pahoe.asarray(flat_idx, dtype=pahoe.int32, device=device), axis=None).to_numpy(),
        np.take_along_axis(x_np, flat_idx, axis=None),
    )


# ---------------------------------------------------------------------------
# put & put_along_axis
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64])
def test_put_and_put_along_axis(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    a_np = np.arange(24, dtype=dtype).reshape(4, 6)
    a = pahoe.asarray(a_np.copy(), dtype=dtype, device=device)
    ind_np = np.array([0, 5, -1, 10], dtype=np.int32)
    vals_np = np.array([100, 200], dtype=dtype)  # recycled

    np.put(a_np, ind_np, vals_np)
    np.put(a, ind_np, vals_np)
    np.testing.assert_array_equal(a.to_numpy(), a_np)

    # wrap and clip modes
    oob_ind = np.array([-30, 50], dtype=np.int32)
    np.put(a_np, oob_ind, np.array([-7, -8], dtype=dtype), mode="clip")
    pahoe.put(a, oob_ind, np.array([-7, -8], dtype=dtype), mode="clip")
    np.testing.assert_array_equal(a.to_numpy(), a_np)

    with pytest.raises(IndexError):
        pahoe.put(a, np.array([24], dtype=np.int32), np.array([1], dtype=dtype), mode="raise")

    # put_along_axis
    b_np = np.zeros((3, 5), dtype=dtype)
    b = pahoe.asarray(b_np.copy(), dtype=dtype, device=device)
    idx_np = np.array([[0, 2], [4, 1], [-1, 3]], dtype=np.int32)
    v_np = np.array([[10, 20], [30, 40], [50, 60]], dtype=dtype)
    np.put_along_axis(b_np, idx_np, v_np, axis=1)
    np.put_along_axis(b, pahoe.asarray(idx_np, dtype=pahoe.int32, device=device), v_np, axis=1)
    np.testing.assert_array_equal(b.to_numpy(), b_np)


# ---------------------------------------------------------------------------
# scatter_add (atomic f32/i32 + atomic-free deterministic f64)
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64])
def test_scatter_add_flat_and_axis(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(2)
    M = 2000
    K = 16
    idx_np = rng.integers(-K, K, size=M, dtype=np.int32)
    if dtype == np.int32:
        vals_np = rng.integers(-5, 6, size=M, dtype=np.int32)
    else:
        vals_np = rng.normal(size=M).astype(dtype)

    out_np = np.zeros((K,), dtype=dtype)
    np.add.at(out_np, idx_np % K, vals_np)
    out = pahoe.zeros((K,), dtype=dtype, device=device)
    res = pahoe.scatter_add(out, idx_np, vals_np, mode="raise")
    assert res is out
    tol = 1e-11 if dtype == np.float64 else (0 if dtype == np.int32 else 1e-4)
    np.testing.assert_allclose(out.to_numpy(), out_np, rtol=tol, atol=tol)

    # Axis scatter_add
    out2_np = np.ones((3, 5, 4), dtype=dtype)
    idx2_np = np.array([0, 2, 0, -1, 2, 4, 1], dtype=np.int32)
    if dtype == np.int32:
        v2_np = rng.integers(1, 10, size=(3, 7, 4), dtype=np.int32)
    else:
        v2_np = rng.normal(size=(3, 7, 4)).astype(dtype)
    np.add.at(out2_np, (slice(None), idx2_np % 5, slice(None)), v2_np)
    out2 = pahoe.ones((3, 5, 4), dtype=dtype, device=device)
    pahoe.scatter_add(out2, idx2_np, v2_np, axis=1)
    np.testing.assert_allclose(out2.to_numpy(), out2_np, rtol=tol, atol=tol)

    # Out-of-bounds fails loudly
    with pytest.raises(IndexError):
        pahoe.scatter_add(out, np.array([K], dtype=np.int32), np.array([1], dtype=dtype), mode="raise")


# ---------------------------------------------------------------------------
# compress, flatnonzero, nonzero, argwhere
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64, np.complex64])
def test_compress_compaction(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(3)
    if dtype == np.int32:
        x_np = rng.integers(-10, 10, size=(4, 5, 3), dtype=np.int32)
    elif dtype == np.complex64:
        x_np = (rng.normal(size=(4, 5, 3)) + 1j * rng.normal(size=(4, 5, 3))).astype(np.complex64)
    else:
        x_np = rng.normal(size=(4, 5, 3)).astype(dtype)
    x = pahoe.asarray(x_np, dtype=dtype, device=device)

    cond_axis = np.array([True, False, True, True, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        np.compress(cond_axis, x, axis=1).to_numpy(),
        np.compress(cond_axis, x_np, axis=1),
    )

    # Shorter condition selects leading entries
    short_cond = np.array([False, True, True], dtype=np.bool_)
    np.testing.assert_array_equal(
        pahoe.compress(short_cond, x, axis=1).to_numpy(),
        np.compress(short_cond, x_np, axis=1),
    )

    # Flattened compress & all-False empty output
    flat_cond = np.array([True, False] * 30, dtype=np.bool_)
    np.testing.assert_array_equal(
        np.compress(flat_cond, x, axis=None).to_numpy(),
        np.compress(flat_cond, x_np, axis=None),
    )
    all_false = np.zeros((5,), dtype=np.bool_)
    out_empty = pahoe.compress(all_false, x, axis=1)
    assert out_empty.shape == (4, 0, 3)


@pytest.mark.vulkan
def test_nonzero_flatnonzero_argwhere(device):
    rng = np.random.default_rng(4)
    x_np = rng.choice([0, 0, 0, 1, -2, 3], size=(3, 4, 5)).astype(np.int32)
    x = pahoe.asarray(x_np, dtype=pahoe.int32, device=device)

    np.testing.assert_array_equal(np.flatnonzero(x).to_numpy(), np.flatnonzero(x_np))
    nz_got = np.nonzero(x)
    nz_ref = np.nonzero(x_np)
    assert len(nz_got) == 3
    for g, r in zip(nz_got, nz_ref):
        np.testing.assert_array_equal(g.to_numpy(), r)

    np.testing.assert_array_equal(np.argwhere(x).to_numpy(), np.argwhere(x_np))

    # All-zero array
    z_np = np.zeros((2, 3), dtype=np.float32)
    z = pahoe.asarray(z_np, device=device)
    assert pahoe.flatnonzero(z).shape == (0,)
    assert [a.shape for a in pahoe.nonzero(z)] == [(0,), (0,)]
    assert pahoe.argwhere(z).shape == (0, 2)

    # 0D arrays: Array API 2023.12 nonzero() requires at least 1D, while argwhere
    # retains the NumPy-compatible scalar coordinate shape.
    s1 = pahoe.asarray(True, device=device)
    s0 = pahoe.asarray(False, device=device)
    with pytest.raises(ValueError, match="at least one dimension"):
        pahoe.nonzero(s1)
    with pytest.raises(ValueError, match="at least one dimension"):
        pahoe.nonzero(s0)
    assert pahoe.argwhere(s1).shape == (1, 0)
    assert pahoe.argwhere(s0).shape == (0, 0)

    # 1D fast path
    v_np = np.array([0.0, 1.5, 0.0, -2.0, 0.0], dtype=np.float32)
    v = pahoe.asarray(v_np, device=device)
    np.testing.assert_array_equal(pahoe.nonzero(v)[0].to_numpy(), np.nonzero(v_np)[0])


# ---------------------------------------------------------------------------
# Fancy & boolean __getitem__ / __setitem__ + embedding lookup
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
def test_fancy_and_boolean_indexing(device):
    rng = np.random.default_rng(5)
    x_np = rng.normal(size=(6, 4)).astype(np.float32)
    x = pahoe.asarray(x_np.copy(), device=device)

    # Boolean full-shape mask read
    m_np = x_np > 0.0
    m = x > 0.0
    np.testing.assert_array_equal(x[m].to_numpy(), x_np[m_np])
    np.testing.assert_array_equal(x[m_np].to_numpy(), x_np[m_np])

    # Boolean row mask (leading axis)
    rm_np = np.array([True, False, True, False, False, True], dtype=np.bool_)
    np.testing.assert_array_equal(x[rm_np].to_numpy(), x_np[rm_np])
    np.testing.assert_array_equal(x[pahoe.asarray(rm_np, device=device)].to_numpy(), x_np[rm_np])

    # Mismatched mask fails loudly
    with pytest.raises(IndexError):
        _ = x[np.array([True, False], dtype=np.bool_)]

    # Embedding lookup via integer fancy index
    emb_np = rng.normal(size=(12, 8)).astype(np.float32)
    ids_np = np.array([[0, 5, -1], [3, 11, 2]], dtype=np.int32)
    emb = pahoe.asarray(emb_np, device=device)
    ids = pahoe.asarray(ids_np, dtype=pahoe.int32, device=device)
    np.testing.assert_array_equal(emb[ids].to_numpy(), emb_np[ids_np])
    np.testing.assert_array_equal(emb[[0, 5, -1]].to_numpy(), emb_np[[0, 5, -1]])

    # In-place boolean mask write (scalar + compacted 1D values)
    x_np[m_np] = -9.0
    x[m] = -9.0
    np.testing.assert_array_equal(x.to_numpy(), x_np)

    k = int(m_np.sum())
    repl = np.arange(1, k + 1, dtype=np.float32)
    x_np[m_np] = repl
    x[m] = repl
    np.testing.assert_array_equal(x.to_numpy(), x_np)

    # In-place 1D integer fancy index write
    v_np = np.arange(10, dtype=np.float32)
    v = pahoe.asarray(v_np.copy(), device=device)
    v_np[[1, -1, 4]] = np.array([99.0, 88.0, 77.0], dtype=np.float32)
    v[[1, -1, 4]] = np.array([99.0, 88.0, 77.0], dtype=np.float32)
    np.testing.assert_array_equal(v.to_numpy(), v_np)

    # Residency check: embedding lookup (mode='wrap') + masked scalar fill do zero host transfers
    device.reset_stats()
    look = pahoe.take(emb, ids, axis=0, mode="wrap")
    x[m] = 0.0
    stats = device.stats()
    assert isinstance(look, pahoe.Array)
    assert stats.uploads == 0
    assert stats.downloads == 0

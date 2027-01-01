"""Parity tests for GPU prefix scans, sort/select, searchsorted, unique, quantiles,
bincount/histogram/rankdata, NEP-18 dispatch, and Array API 2025.12 additions."""

from __future__ import annotations

import inspect

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


# ---------------------------------------------------------------------------
# Prefix scans, diff, gradient, trapezoid
# ---------------------------------------------------------------------------


def test_cumulative_scans_1d_arbitrary_lengths(dev):
    rng = np.random.default_rng(301)
    for n in (0, 1, 7, 255, 256, 257, 1024, 1025, 4100):
        x_np = rng.normal(size=n).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)

        np.testing.assert_allclose(pahoe.cumsum(x).to_numpy(), np.cumsum(x_np), rtol=1e-4, atol=2e-3)
        xn = np.clip(x_np, -0.99, 0.99).astype(np.float32)
        xv = pahoe.asarray(xn, device=dev)
        np.testing.assert_allclose(
            pahoe.cumprod(xv).to_numpy(), np.cumprod(xn, dtype=np.float32), rtol=2e-3, atol=2e-3
        )
        np.testing.assert_array_equal(pahoe.cummax(x).to_numpy(), np.maximum.accumulate(x_np))
        np.testing.assert_array_equal(pahoe.cummin(x).to_numpy(), np.minimum.accumulate(x_np))


def test_cumulative_scans_axis_int_bool_and_initial(dev):
    rng = np.random.default_rng(302)
    a_np = rng.integers(-4, 5, size=(3, 4, 7), dtype=np.int32)
    a = pahoe.asarray(a_np, device=dev)
    ops = (
        (pahoe.cumsum, lambda v, ax=None: np.cumsum(v, axis=ax, dtype=np.int32)),
        (pahoe.cumprod, lambda v, ax=None: np.cumprod(v, axis=ax, dtype=np.int32)),
        (pahoe.cummax, lambda v, ax=None: np.maximum.accumulate(v if ax is not None else v.ravel(), axis=0 if ax is None else ax)),
        (pahoe.cummin, lambda v, ax=None: np.minimum.accumulate(v if ax is not None else v.ravel(), axis=0 if ax is None else ax)),
    )
    for fn, ref in ops:
        for ax in (0, 1, 2, -1, None):
            np.testing.assert_array_equal(fn(a, axis=ax).to_numpy(), ref(a_np, ax))

    init = pahoe.cumsum(pahoe.asarray(np.array([1.0, 2.0, 3.0], np.float32), device=dev), include_initial=True)
    np.testing.assert_allclose(init.to_numpy(), np.array([0.0, 1.0, 3.0, 6.0], np.float32))

    # bool cumsum/cumprod upcast to int32; cummax/cummin remain bool
    b_np = rng.integers(0, 2, size=(2, 5), dtype=bool)
    b = pahoe.asarray(b_np, device=dev)
    assert pahoe.cumsum(b, axis=1).dtype == pahoe.int32
    np.testing.assert_array_equal(pahoe.cumsum(b, axis=1).to_numpy(), np.cumsum(b_np, axis=1, dtype=np.int32))
    np.testing.assert_array_equal(
        pahoe.cumprod(pahoe.asarray(np.ones((2, 1300), np.bool_), device=dev), axis=1).to_numpy(),
        np.ones((2, 1300), np.int32),
    )
    assert pahoe.cummax(b, axis=1).dtype == pahoe.bool_
    np.testing.assert_array_equal(pahoe.cummax(b, axis=1).to_numpy(), np.maximum.accumulate(b_np, axis=1))
    np.testing.assert_array_equal(pahoe.cummin(b, axis=1).to_numpy(), np.minimum.accumulate(b_np, axis=1))

    # larger-than-one-tile bool scan exercises apply-offset with MaxBool
    big_b_np = rng.integers(0, 2, size=(2, 1300), dtype=bool)
    big_b = pahoe.asarray(big_b_np, device=dev)
    np.testing.assert_array_equal(pahoe.cummax(big_b, axis=1).to_numpy(), np.maximum.accumulate(big_b_np, axis=1))


def test_cumulative_nep18_and_ufunc_accumulate(dev):
    rng = np.random.default_rng(303)
    x_np = rng.normal(size=(3, 6)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    for ax in (0, 1, None):
        np.testing.assert_allclose(np.cumsum(x, axis=ax).to_numpy(), np.cumsum(x_np, axis=ax), rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(
            np.cumprod(pahoe.asarray(np.clip(x_np, -0.9, 0.9), device=dev), axis=ax).to_numpy(),
            np.cumprod(np.clip(x_np, -0.9, 0.9).astype(np.float32), axis=ax, dtype=np.float32),
            rtol=2e-3,
            atol=2e-3,
        )
        if ax is None:
            # NumPy's cumulative_sum/prod require an explicit axis for >1-D inputs.
            with pytest.raises(ValueError):
                np.cumulative_sum(x, axis=None)
            with pytest.raises(ValueError):
                np.cumulative_prod(x, axis=None)
            x1_np = x_np.ravel()
            x1 = pahoe.asarray(x1_np, device=dev)
            np.testing.assert_allclose(
                np.cumulative_sum(x1, include_initial=True).to_numpy(),
                np.cumulative_sum(x1_np, include_initial=True),
                rtol=1e-4,
                atol=2e-3,
            )
            ref_prod = np.cumulative_prod(np.clip(x1_np, -0.9, 0.9).astype(np.float32))
            np.testing.assert_allclose(
                np.cumulative_prod(pahoe.asarray(np.clip(x1_np, -0.9, 0.9).astype(np.float32), device=dev)).to_numpy(),
                ref_prod,
                rtol=2e-3,
                atol=2e-3,
            )
            continue
        ref_sum = np.cumulative_sum(x_np, axis=ax, include_initial=True)
        np.testing.assert_allclose(
            np.cumulative_sum(x, axis=ax, include_initial=True).to_numpy(),
            ref_sum,
            rtol=1e-4,
            atol=2e-3,
        )
        ref_prod = np.cumulative_prod(np.clip(x_np, -0.9, 0.9).astype(np.float32), axis=ax)
        np.testing.assert_allclose(
            np.cumulative_prod(pahoe.asarray(np.clip(x_np, -0.9, 0.9), device=dev), axis=ax).to_numpy(),
            ref_prod,
            rtol=2e-3,
            atol=2e-3,
        )
    np.testing.assert_allclose(np.maximum.accumulate(x, axis=1).to_numpy(), np.maximum.accumulate(x_np, axis=1))
    np.testing.assert_allclose(np.minimum.accumulate(x, axis=0).to_numpy(), np.minimum.accumulate(x_np, axis=0))
    np.testing.assert_allclose(np.add.accumulate(x, axis=1).to_numpy(), np.add.accumulate(x_np, axis=1), rtol=1e-4, atol=2e-3)


def test_cumulative_scans_float64(dev):
    if not dev.info().has_float64:
        with pytest.raises(RuntimeError, match="shaderFloat64"):
            pahoe.cumsum(pahoe.asarray(np.ones(3, np.float64), dtype=pahoe.float64, device=dev))
        return
    rng = np.random.default_rng(3031)
    for n in (0, 1, 7, 257, 1024, 1025, 1400):
        x_np = rng.normal(size=n).astype(np.float64)
        x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
        assert pahoe.cumsum(x).dtype == pahoe.float64
        np.testing.assert_allclose(pahoe.cumsum(x).to_numpy(), np.cumsum(x_np), rtol=1e-11, atol=1e-11)
        xc_np = np.clip(x_np, -1.05, 1.05)
        xc = pahoe.asarray(xc_np, dtype=pahoe.float64, device=dev)
        assert pahoe.cumprod(xc).dtype == pahoe.float64
        np.testing.assert_allclose(pahoe.cumprod(xc).to_numpy(), np.cumprod(xc_np), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            pahoe.cummax(x).to_numpy(), np.maximum.accumulate(x_np), rtol=0, atol=0, equal_nan=True
        )
        np.testing.assert_allclose(
            pahoe.cummin(x).to_numpy(), np.minimum.accumulate(x_np), rtol=0, atol=0, equal_nan=True
        )

    # Multi-axis tiled scans, including >1 tile per row and NaN/inf extremum identities.
    a_np = rng.normal(size=(3, 1100)).astype(np.float64)
    a_np[1, 100] = np.nan
    a_np[2, :] = -np.inf
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    for axis in (0, 1, -1, None):
        ref_axis = axis
        src = a_np if axis is not None else a_np.ravel()
        np.testing.assert_allclose(
            pahoe.cumsum(a, axis=axis).to_numpy(),
            np.cumsum(src, axis=ref_axis if axis is not None else None),
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            pahoe.cummax(a, axis=axis).to_numpy(),
            np.maximum.accumulate(src, axis=ref_axis if axis is not None else 0),
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.cummin(a, axis=axis).to_numpy(),
            np.minimum.accumulate(src, axis=ref_axis if axis is not None else 0),
            rtol=0,
            atol=0,
            equal_nan=True,
        )

    # include_initial uses the operation identity (0 add, 1 mul) and works on empty inputs.
    x_np = rng.normal(size=(3, 5)).astype(np.float64)
    x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
    for axis in (0, 1, None):
        src = x_np if axis is not None else x_np.ravel()
        np.testing.assert_allclose(
            pahoe.cumsum(x, axis=axis, include_initial=True).to_numpy(),
            np.cumulative_sum(src, axis=axis, include_initial=True),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            pahoe.cumprod(x, axis=axis, include_initial=True).to_numpy(),
            np.cumulative_prod(src, axis=axis, include_initial=True),
            rtol=1e-10,
            atol=1e-10,
        )
    empty_np = np.empty((0,), dtype=np.float64)
    empty = pahoe.asarray(empty_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(
        pahoe.cumsum(empty, include_initial=True).to_numpy(),
        np.cumulative_sum(empty_np, include_initial=True),
    )
    np.testing.assert_allclose(
        pahoe.cumprod(empty, include_initial=True).to_numpy(),
        np.cumulative_prod(empty_np, include_initial=True),
    )
    empty_cols = pahoe.asarray(np.empty((2, 0), dtype=np.float64), dtype=pahoe.float64, device=dev)
    assert pahoe.cumsum(empty_cols, axis=1, include_initial=True).shape == (2, 1)
    assert pahoe.cumsum(empty_cols, axis=1, include_initial=True).to_numpy().tolist() == [[0.0], [0.0]]

    # NEP-18 / ufunc accumulate and explicit float64 dtype promotion.
    np.testing.assert_allclose(
        np.cumsum(x, axis=1).to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        np.add.accumulate(x, axis=1).to_numpy(), np.add.accumulate(x_np, axis=1), rtol=1e-11, atol=1e-11
    )
    xf_np = rng.normal(size=(2, 6)).astype(np.float32)
    xf = pahoe.asarray(xf_np, device=dev)
    up = pahoe.cumsum(xf, axis=1, dtype=pahoe.float64)
    assert up.dtype == pahoe.float64
    np.testing.assert_allclose(up.to_numpy(), np.cumsum(xf_np, axis=1, dtype=np.float64), rtol=1e-12, atol=1e-12)
    up_prod = pahoe.cumprod(
        pahoe.asarray(np.clip(xf_np, -0.9, 0.9), device=dev), axis=1, dtype=pahoe.float64
    )
    assert up_prod.dtype == pahoe.float64
    np.testing.assert_allclose(
        up_prod.to_numpy(),
        np.cumprod(np.clip(xf_np, -0.9, 0.9), axis=1, dtype=np.float64),
        rtol=1e-10,
        atol=1e-10,
    )


def test_diff_gradient_and_trapezoid(dev):
    rng = np.random.default_rng(304)
    x_np = rng.normal(size=(3, 10)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    for n in (0, 1, 2):
        for ax in (0, 1):
            ref = np.diff(x_np, n=n, axis=ax) if n > 0 else x_np.copy()
            np.testing.assert_allclose(pahoe.diff(x, n=n, axis=ax).to_numpy(), ref, rtol=1e-5, atol=1e-5)
    pre = np.asarray(np.float32(2.0))
    got = pahoe.diff(x, axis=1, prepend=pahoe.asarray(pre, device=dev)).to_numpy()
    xp = np.concatenate([np.full((3, 1), 2.0, np.float32), x_np], axis=1)
    np.testing.assert_allclose(got, np.diff(xp, axis=1), rtol=1e-5, atol=1e-5)
    got = pahoe.diff(
        x,
        axis=0,
        append=pahoe.asarray(np.arange(1, 11, dtype=np.float32)[None, :], device=dev),
    ).to_numpy()
    xa = np.concatenate([x_np, np.arange(1, 11, dtype=np.float32)[None, :]], axis=0)
    np.testing.assert_allclose(got, np.diff(xa, axis=0), rtol=1e-5, atol=1e-5)
    with pytest.raises(TypeError):
        pahoe.diff(pahoe.asarray(np.array([True, False, True]), device=dev))
    with pytest.raises(ValueError):
        pahoe.diff(x, n=-1)

    for shape in ((8,), (4, 9), (3, 4, 5)):
        f_np = rng.normal(size=shape).astype(np.float32)
        f = pahoe.asarray(f_np, device=dev)
        for eo in (1, 2):
            got = pahoe.gradient(f, edge_order=eo)
            ref = np.gradient(f_np, edge_order=eo)
            if not isinstance(got, list):
                got = [got]
                ref = [ref]
            for g, r in zip(got, ref):
                np.testing.assert_allclose(g.to_numpy(), r, rtol=1e-4, atol=1e-4)
    # nonuniform coordinates (1D and 2D), both edge orders
    x1_np = rng.normal(size=8).astype(np.float32)
    c1_np = np.array([0.0, 0.5, 2.0, 3.2, 5.0, 6.1, 9.0, 11.0], np.float32)
    f_np = rng.normal(size=(4, 5)).astype(np.float32)
    cx_np = np.array([0.0, 0.5, 2.0, 4.0, 7.0], np.float32)
    cy_np = np.array([0.0, 1.0, 3.0, 6.0], np.float32)
    x1 = pahoe.asarray(x1_np, device=dev)
    c1 = pahoe.asarray(c1_np, device=dev)
    f = pahoe.asarray(f_np, device=dev)
    cx, cy = pahoe.asarray(cx_np, device=dev), pahoe.asarray(cy_np, device=dev)
    for eo in (1, 2):
        np.testing.assert_allclose(
            pahoe.gradient(x1, c1, edge_order=eo).to_numpy(),
            np.gradient(x1_np, c1_np, edge_order=eo),
            rtol=1e-4,
            atol=1e-4,
        )
        got = pahoe.gradient(f, cy, cx, edge_order=eo)
        ref = np.gradient(f_np, cy_np, cx_np, edge_order=eo)
        for g, r in zip(got, ref):
            np.testing.assert_allclose(g.to_numpy(), r, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.gradient(f).__getitem__(0).to_numpy(), np.gradient(f_np)[0], rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        pahoe.gradient(pahoe.asarray(np.ones(2, np.float32), device=dev), edge_order=2)

    y_np = rng.normal(size=(3, 9)).astype(np.float32)
    y = pahoe.asarray(y_np, device=dev)
    for ax in (0, 1):
        np.testing.assert_allclose(pahoe.trapezoid(y, dx=0.25, axis=ax).to_numpy(), np.trapezoid(y_np, dx=0.25, axis=ax), rtol=1e-4, atol=1e-4)
        coord = pahoe.asarray(np.arange(y_np.shape[ax], dtype=np.float32) + 1.0, device=dev)
        np.testing.assert_allclose(
            pahoe.trapezoid(y, x=coord, axis=ax).to_numpy(),
            np.trapezoid(y_np, x=coord.to_numpy(), axis=ax),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(np.trapezoid(y, dx=0.5, axis=ax).to_numpy(), np.trapezoid(y_np, dx=0.5, axis=ax), rtol=1e-4, atol=1e-4)
    seg = np.cumsum((y_np[:, 1:] + y_np[:, :-1]) * 0.5, axis=1).astype(np.float32)
    np.testing.assert_allclose(pahoe.cumulative_trapezoid(y, axis=1).to_numpy(), seg, rtol=1e-4, atol=1e-4)
    ct0 = pahoe.cumulative_trapezoid(y, axis=1, initial=0.0).to_numpy()
    assert ct0.shape == (3, 9)
    np.testing.assert_allclose(ct0[:, 0], 0.0)
    np.testing.assert_allclose(ct0[:, 1:], seg, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Sort, partition, topk
# ---------------------------------------------------------------------------


def test_sort_argsort_bitonic_axes_and_dtypes(dev):
    rng = np.random.default_rng(305)
    for shape, axis in (((7,), -1), ((3, 7), -1), ((3, 4, 5), 1), ((2, 3, 4), 0)):
        x_np = rng.normal(size=shape).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)
        for desc in (False, True):
            got = pahoe.sort(x, axis=axis, descending=desc).to_numpy()
            ref = np.sort(x_np, axis=axis)
            fax = axis % len(shape)
            if desc:
                ref = np.flip(ref, axis=fax)
            np.testing.assert_allclose(got, ref, equal_nan=True)
        idx = pahoe.argsort(x, axis=axis).to_numpy()
        ref_idx = np.argsort(x_np, axis=axis, kind="stable")
        np.testing.assert_array_equal(idx, ref_idx)
        # selected indices gather the sorted values
        np.testing.assert_allclose(np.take_along_axis(x_np, idx, axis=axis), np.sort(x_np, axis=axis))

    # stable ties, int32 and bool
    i_np = rng.integers(-5, 6, size=(5, 13), dtype=np.int32)
    i = pahoe.asarray(i_np, device=dev)
    for ax in (-1, 0, 1):
        np.testing.assert_array_equal(pahoe.sort(i, axis=ax).to_numpy(), np.sort(i_np, axis=ax))
        np.testing.assert_array_equal(pahoe.argsort(i, axis=ax).to_numpy(), np.argsort(i_np, axis=ax, kind="stable"))
    b_np = rng.integers(0, 2, size=(4, 9), dtype=bool)
    b = pahoe.asarray(b_np, device=dev)
    np.testing.assert_array_equal(pahoe.sort(b, axis=-1).to_numpy(), np.sort(b_np, axis=-1))
    np.testing.assert_array_equal(pahoe.argsort(b, axis=-1).to_numpy(), np.argsort(b_np, axis=-1, kind="stable"))

    # axis=None flatten + descending + empty
    flat_np = rng.normal(size=(3, 4)).astype(np.float32)
    flat = pahoe.asarray(flat_np, device=dev)
    np.testing.assert_allclose(pahoe.sort(flat, axis=None).to_numpy(), np.sort(flat_np.ravel()))
    np.testing.assert_allclose(pahoe.sort(flat, axis=None, descending=True).to_numpy(), np.sort(flat_np.ravel())[::-1])
    np.testing.assert_array_equal(pahoe.argsort(flat, axis=None).to_numpy(), np.argsort(flat_np.ravel(), kind="stable"))
    empty = pahoe.asarray(np.empty((3, 0), np.float32), device=dev)
    assert pahoe.sort(empty, axis=-1).shape == (3, 0)
    assert pahoe.argsort(empty, axis=-1).shape == (3, 0)


def test_sort_float_specials_and_radix_paths(dev):
    rng = np.random.default_rng(306)
    special_np = np.array([np.nan, 1.0, -np.inf, np.inf, 0.0, -0.0, -3.0, 2.0, -np.nan], np.float32)
    special = pahoe.asarray(special_np, device=dev)
    got = pahoe.sort(special).to_numpy()
    ref = np.sort(special_np)
    assert np.isnan(got[-2:]).all()
    np.testing.assert_allclose(got, ref, equal_nan=True)

    # radix (L > 1024): 1D, batched rows, non-last axis, non-multiple lengths, NaN
    for n in (1025, 5000):
        x_np = rng.normal(size=n).astype(np.float32)
        if n > 1025:
            x_np[7] = np.nan
        x = pahoe.asarray(x_np, device=dev)
        got = pahoe.sort(x).to_numpy()
        ref = np.sort(x_np)
        np.testing.assert_allclose(got, ref, equal_nan=True)
        idx = pahoe.argsort(x).to_numpy()
        np.testing.assert_array_equal(idx, np.argsort(x_np, kind="stable"))
    rows_np = rng.normal(size=(3, 1500)).astype(np.float32)
    rows = pahoe.asarray(rows_np, device=dev)
    np.testing.assert_allclose(pahoe.sort(rows, axis=1).to_numpy(), np.sort(rows_np, axis=1))
    np.testing.assert_array_equal(pahoe.argsort(rows, axis=1).to_numpy(), np.argsort(rows_np, axis=1, kind="stable"))

    dup_np = rng.integers(-3, 4, size=(2, 1300), dtype=np.int32)
    dup = pahoe.asarray(dup_np, device=dev)
    np.testing.assert_array_equal(pahoe.sort(dup, axis=1).to_numpy(), np.sort(dup_np, axis=1))
    np.testing.assert_array_equal(
        pahoe.argsort(dup, axis=1).to_numpy(), np.argsort(dup_np, axis=1, kind="stable")
    )
    nd_np = rng.normal(size=(2, 1100, 3)).astype(np.float32)
    nd = pahoe.asarray(nd_np, device=dev)
    np.testing.assert_allclose(pahoe.sort(nd, axis=1).to_numpy(), np.sort(nd_np, axis=1))
    np.testing.assert_array_equal(pahoe.argsort(nd, axis=1).to_numpy(), np.argsort(nd_np, axis=1, kind="stable"))


def test_nep18_sort_partition_and_topk(dev):
    rng = np.random.default_rng(307)
    x_np = rng.normal(size=(4, 9)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_allclose(np.sort(x, axis=1).to_numpy(), np.sort(x_np, axis=1))
    np.testing.assert_array_equal(np.argsort(x, axis=1).to_numpy(), np.argsort(x_np, axis=1, kind="stable"))
    # NumPy 2.5 added descending= to np.sort/np.argsort; guard so the reference
    # check also runs against NumPy 2.4 (e.g. FreeBSD test VM).
    if "descending" in inspect.signature(np.sort).parameters:
        np.testing.assert_allclose(np.sort(x, axis=1, descending=True).to_numpy(), np.sort(x_np, axis=1)[:, ::-1])
        np.testing.assert_array_equal(
            np.argsort(x, axis=1, descending=True).to_numpy(),
            np.argsort(-x_np, axis=1, kind="stable"),
        )

    part = pahoe.partition(x, 3, axis=1).to_numpy()
    sorted_x = np.sort(x_np, axis=1)
    kth_val = np.partition(x_np, 3, axis=1)[:, 3]
    np.testing.assert_allclose(np.sort(part, axis=1), sorted_x)
    np.testing.assert_allclose(part[:, 3], kth_val)
    # np.partition's ordering within each side is unspecified (and differs by backend),
    # so verify partition invariants instead of exact NumPy array equality.
    other = np.partition(x, 3, axis=1).to_numpy()
    np.testing.assert_allclose(np.sort(other, axis=1), sorted_x)
    np.testing.assert_allclose(other[:, 3], kth_val)
    assert np.all(other[:, :3] <= other[:, 3:4])
    assert np.all(other[:, 4:] >= other[:, 3:4])
    argp = pahoe.argpartition(x, 3, axis=1).to_numpy()
    np.testing.assert_allclose(np.take_along_axis(x_np, argp, axis=1)[:, 3], np.partition(x_np, 3, axis=1)[:, 3])
    np.testing.assert_array_equal(np.argpartition(x, 3, axis=1).to_numpy().shape, argp.shape)
    for k in (1, 3, 9):
        v, i = pahoe.topk(x, k, axis=1)
        np.testing.assert_allclose(v.to_numpy(), np.sort(x_np, axis=1)[:, -k:][:, ::-1])
        np.testing.assert_allclose(np.take_along_axis(x_np, i.to_numpy(), axis=1), v.to_numpy())
    v, i = pahoe.topk(x, 3, axis=1, largest=False)
    np.testing.assert_allclose(v.to_numpy(), np.sort(x_np, axis=1)[:, :3])
    with pytest.raises(ValueError):
        pahoe.partition(x, 9, axis=1)
    with pytest.raises(ValueError):
        pahoe.topk(x, -1)
    with pytest.raises(NotImplementedError):
        pahoe.partition(x, 1, order="bad")


# ---------------------------------------------------------------------------
# searchsorted / digitize / unique
# ---------------------------------------------------------------------------


def test_searchsorted_and_digitize(dev):
    a_np = np.array([-2.0, -1.0, 0.0, 2.0, 2.0, 5.0, np.inf, np.nan], np.float32)
    a = pahoe.asarray(a_np, device=dev)
    q_np = np.array([-5.0, -2.0, 0.0, 1.5, 2.0, 5.0, 6.0, np.inf, np.nan], np.float32)
    q = pahoe.asarray(q_np, device=dev)
    q_nan_np = np.array([4.0], np.float64)
    for side in ("left", "right"):
        np.testing.assert_array_equal(
            np.searchsorted(a, q, side=side).to_numpy(), np.searchsorted(a_np, q_np, side=side)
        )
        np.testing.assert_array_equal(
            pahoe.searchsorted(a, q_nan_np, side=side).to_numpy(), np.searchsorted(a_np, q_nan_np, side=side)
        )
        scalar = np.searchsorted(a, np.float32(2.0), side=side)
        assert scalar.shape == ()
        assert int(scalar.to_numpy()) == int(np.searchsorted(a_np, np.float32(2.0), side=side))
    empty = pahoe.asarray(np.empty((0,), np.float32), device=dev)
    np.testing.assert_array_equal(pahoe.searchsorted(empty, q).to_numpy(), np.zeros(q.shape, np.int32))
    with pytest.raises(ValueError):
        pahoe.searchsorted(a, q, side="middle")
    with pytest.raises(ValueError):
        pahoe.searchsorted(pahoe.asarray(np.ones((2, 2), np.float32), device=dev), q)

    bins_np = np.array([0.0, 1.0, 2.0], np.float32)
    bins = pahoe.asarray(bins_np, device=dev)
    dx_np = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, np.nan], np.float32)
    dx = pahoe.asarray(dx_np, device=dev)
    for right in (False, True):
        np.testing.assert_array_equal(
            np.digitize(dx, bins, right=right).to_numpy(), np.digitize(dx_np, bins_np, right=right)
        )
        np.testing.assert_array_equal(pahoe.digitize(dx, bins, right=right).to_numpy(), np.digitize(dx_np, bins_np, right=right))


def test_unique_family_and_nep18(dev):
    rng = np.random.default_rng(308)
    for dtype in (np.float32, np.int32):
        if dtype == np.float32:
            x_np = np.array([3.0, 1.0, 2.0, 1.0, np.nan, 3.0, 0.0, -0.0, -np.inf, np.inf], np.float32)
        else:
            x_np = np.array([3, 1, 2, 1, -5, 3, 0, -2147483648, 2147483647, 1], np.int32)
        x = pahoe.asarray(x_np, device=dev)
        rv, ri, rinv, rc = np.unique(x_np, return_index=True, return_inverse=True, return_counts=True)
        if dtype == np.float32:
            np.testing.assert_allclose(pahoe.unique_values(x).to_numpy(), rv, equal_nan=True)
        else:
            np.testing.assert_array_equal(pahoe.unique_values(x).to_numpy(), rv)
        vals, idx, inv, cnt = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
        np.testing.assert_array_equal(idx.to_numpy(), ri)
        np.testing.assert_array_equal(inv.to_numpy(), rinv.reshape(x_np.shape))
        np.testing.assert_array_equal(cnt.to_numpy(), rc)

        counts = np.unique_counts(x)
        np.testing.assert_array_equal(counts.counts.to_numpy(), rc)
        inverse = np.unique_inverse(x)
        np.testing.assert_array_equal(inverse.inverse_indices.to_numpy(), rinv.reshape(x_np.shape))
        all_res = np.unique_all(x)
        assert all_res._fields == ("values", "indices", "inverse_indices", "counts")
        np.testing.assert_array_equal(all_res.indices.to_numpy(), ri)
        np.testing.assert_array_equal(all_res.inverse_indices.to_numpy(), rinv.reshape(x_np.shape))
        np.testing.assert_array_equal(all_res.counts.to_numpy(), rc)

    # 2D inverse preserves input shape; large radix unique
    x2_np = np.array([[3, 1], [2, 3], [1, 1]], np.int32)
    x2 = pahoe.asarray(x2_np, device=dev)
    ui = pahoe.unique_inverse(x2)
    rv, rinv = np.unique(x2_np, return_inverse=True)
    np.testing.assert_array_equal(ui.values.to_numpy(), rv)
    assert ui.inverse_indices.shape == (3, 2)
    np.testing.assert_array_equal(ui.inverse_indices.to_numpy(), rinv.reshape(3, 2))

    large_np = rng.integers(-100, 100, size=3000, dtype=np.int32)
    large = pahoe.asarray(large_np, device=dev)
    lv, lc = pahoe.unique(large, return_counts=True)
    rv, rc = np.unique(large_np, return_counts=True)
    np.testing.assert_array_equal(lv.to_numpy(), rv)
    np.testing.assert_array_equal(lc.to_numpy(), rc)
    f_large_np = rng.normal(size=3000).astype(np.float32)
    f_large_np[::7] = 0.5
    fv, fc = pahoe.unique(pahoe.asarray(f_large_np, device=dev), return_counts=True)
    rfv, rfc = np.unique(f_large_np, return_counts=True)
    np.testing.assert_allclose(fv.to_numpy(), rfv)
    np.testing.assert_array_equal(fc.to_numpy(), rfc)

    empty = pahoe.asarray(np.empty((0,), np.float32), device=dev)
    assert pahoe.unique_values(empty).shape == (0,)
    assert pahoe.unique(empty, return_counts=True)[1].shape == (0,)
    with pytest.raises(NotImplementedError):
        pahoe.unique(x2, equal_nan=False)


def _assert_unique_axis_matches(dev, x_np, axis, dtype=None):
    if dtype is None:
        x = pahoe.asarray(x_np, device=dev)
    else:
        x = pahoe.asarray(x_np, dtype=dtype, device=dev)
    got = pahoe.unique(x, axis=axis, return_index=True, return_inverse=True, return_counts=True)
    ref = np.unique(x_np, axis=axis, return_index=True, return_inverse=True, return_counts=True)
    np.testing.assert_allclose(got[0].to_numpy(), ref[0], equal_nan=True)
    np.testing.assert_array_equal(got[1].to_numpy(), ref[1])
    np.testing.assert_array_equal(got[2].to_numpy(), ref[2])
    np.testing.assert_array_equal(got[3].to_numpy(), ref[3])
    assert got[0].shape == ref[0].shape
    only = pahoe.unique(x, axis=axis)
    np.testing.assert_allclose(only.to_numpy(), ref[0], equal_nan=True)


def test_unique_axis(dev):
    a_np = np.array(
        [[3, 1, 2], [1, 2, 3], [3, 1, 2], [1, 2, 3], [5, 5, 5], [1, 2, 3]], dtype=np.int32
    )
    for axis in (0, 1, -1, -2):
        _assert_unique_axis_matches(dev, a_np, axis)

    a3_np = np.array(
        [
            [[1, 2], [3, 4], [5, 6]],
            [[1, 2], [3, 4], [5, 6]],
            [[7, 8], [9, 10], [11, 12]],
            [[7, 8], [9, 10], [11, 12]],
        ],
        dtype=np.int32,
    )
    for axis in (0, 1, 2, -1):
        _assert_unique_axis_matches(dev, a3_np, axis)

    rng = np.random.default_rng(3083)
    one_d = np.array([3, 1, 3, 2, 1], dtype=np.int32)
    _assert_unique_axis_matches(dev, one_d, 0)
    big_one_d = rng.integers(0, 5, size=1300, dtype=np.int32)
    _assert_unique_axis_matches(dev, big_one_d, 0)

    f_np = rng.normal(size=(40, 5)).astype(np.float32)
    f_np[7] = f_np[2]
    f_np[19] = f_np[2]
    f_np[30] = f_np[11]
    _assert_unique_axis_matches(dev, f_np, 0)
    f_cols = f_np.T.copy()
    f_cols[:, 8] = f_cols[:, 3]
    f_cols[:, 20] = f_cols[:, 3]
    _assert_unique_axis_matches(dev, f_cols, 1)

    b_np = rng.integers(0, 2, size=(20, 4), dtype=np.int32).astype(bool)
    b_np[10] = b_np[1]
    _assert_unique_axis_matches(dev, b_np, 0)
    _assert_unique_axis_matches(dev, b_np, 1)

    # Large row count exercises multi-block row histogram/scatter.
    big_np = rng.integers(0, 4, size=(1300, 3), dtype=np.int32)
    _assert_unique_axis_matches(dev, big_np, 0)
    _assert_unique_axis_matches(dev, big_np, 1)

    # equal_nan=True makes NaN-containing slices equal and canonicalizes -0/+0 for grouping.
    nan_rows_np = np.array(
        [[1.0, -0.0], [1.0, 0.0], [1.0, np.nan], [1.0, np.nan], [2.0, 3.0]], dtype=np.float32
    )
    nan_rows = pahoe.asarray(nan_rows_np, device=dev)
    vals, idx, inv, cnt = pahoe.unique(
        nan_rows, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    np.testing.assert_allclose(vals.to_numpy(), [[1.0, 0.0], [1.0, np.nan], [2.0, 3.0]], equal_nan=True)
    np.testing.assert_array_equal(idx.to_numpy(), [0, 2, 4])
    np.testing.assert_array_equal(inv.to_numpy(), [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(cnt.to_numpy(), [2, 2, 1])

    # Empty dimensions match NumPy's axis semantics, including zero-width slices.
    for shape, axis in (
        ((0, 3), 1),
        ((0, 3), 0),
        ((2, 0), 0),
        ((2, 0), 1),
        ((0,), 0),
    ):
        e_np = np.empty(shape, dtype=np.int32)
        _assert_unique_axis_matches(dev, e_np, axis)

    # Float64 axis path (uses float64 key maps / radix sort and f64 row helpers).
    if dev.info().has_float64:
        q_np = rng.integers(-2, 3, size=(6, 4)).astype(np.float64)
        q_np[4] = q_np[1]
        _assert_unique_axis_matches(dev, q_np, 0, dtype=pahoe.float64)
        _assert_unique_axis_matches(dev, q_np.T.copy(), 1, dtype=pahoe.float64)
        q_big_np = rng.integers(-2, 3, size=(1100, 2)).astype(np.float64)
        _assert_unique_axis_matches(dev, q_big_np, 0, dtype=pahoe.float64)

    with pytest.raises(ValueError):
        pahoe.unique(pahoe.asarray(a_np, device=dev), axis=2)
    with pytest.raises(NotImplementedError):
        pahoe.unique(pahoe.asarray(a_np, device=dev), axis=0, equal_nan=False)


# ---------------------------------------------------------------------------
# Quantiles / medians
# ---------------------------------------------------------------------------


def test_quantile_median_methods_axes_and_nep18(dev):
    rng = np.random.default_rng(309)
    for shape, axis in (((17,), None), ((4, 9), None), ((4, 9), 0), ((4, 9), 1), ((2, 5, 7), 1), ((2, 5, 7), (0, 2))):
        x_np = rng.normal(size=shape).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)
        for method in ("linear", "lower", "higher", "midpoint", "nearest"):
            got = pahoe.quantile(x, 0.37, axis=axis, method=method).to_numpy()
            ref = np.quantile(x_np, 0.37, axis=axis, method=method).astype(np.float32)
            np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-5, equal_nan=True)
        qs = [0.1, 0.5, 0.9]
        np.testing.assert_allclose(
            pahoe.quantile(x, qs, axis=axis).to_numpy(),
            np.quantile(x_np, qs, axis=axis).astype(np.float32),
            rtol=2e-5,
            atol=2e-5,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.percentile(x, [10, 50, 90], axis=axis).to_numpy(),
            np.percentile(x_np, [10, 50, 90], axis=axis).astype(np.float32),
            rtol=2e-5,
            atol=2e-5,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.median(x, axis=axis, keepdims=True).to_numpy(),
            np.median(x_np, axis=axis, keepdims=True).astype(np.float32),
            rtol=2e-5,
            atol=2e-5,
            equal_nan=True,
        )
    x_np = rng.normal(size=(3, 8)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_allclose(
        np.quantile(x, 0.25, axis=1).to_numpy(), np.quantile(x_np, 0.25, axis=1).astype(np.float32), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        np.percentile(x, [25, 75], axis=1).to_numpy(),
        np.percentile(x_np, [25, 75], axis=1).astype(np.float32),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.median(x, axis=1, keepdims=True).to_numpy(),
        np.median(x_np, axis=1, keepdims=True).astype(np.float32),
        rtol=2e-5,
        atol=2e-5,
    )

    int_np = np.array([1, 2, 3, 4], np.int32)
    int_arr = pahoe.asarray(int_np, device=dev)
    np.testing.assert_allclose(pahoe.median(int_arr).to_numpy(), np.median(int_np))
    np.testing.assert_allclose(pahoe.percentile(int_arr, 25).to_numpy(), np.percentile(int_np, 25))


def test_sort_argsort_float64(dev):
    if not dev.info().has_float64:
        with pytest.raises(RuntimeError, match="shaderFloat64"):
            pahoe.asarray(np.ones(3, np.float64), dtype=pahoe.float64, device=dev)
        return
    rng = np.random.default_rng(3081)
    for shape, axis in (
        ((17,), None),
        ((4, 9), 0),
        ((4, 9), 1),
        ((4, 9), None),
        ((2, 3, 5), 1),
        ((2, 1300), 1),
    ):
        # Small integer values produce ties without signed-zero ambiguity.
        a_np = rng.integers(-3, 4, size=shape).astype(np.float64)
        x = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
        vals = pahoe.sort(x, axis=axis)
        assert vals.dtype == pahoe.float64
        ref_vals = np.sort(a_np, axis=axis, kind="stable")
        np.testing.assert_array_equal(vals.to_numpy(), ref_vals)
        idxs = pahoe.argsort(x, axis=axis)
        assert idxs.dtype == pahoe.int32
        np.testing.assert_array_equal(idxs.to_numpy(), np.argsort(a_np, axis=axis, kind="stable"))
        desc = pahoe.sort(x, axis=axis, descending=True)
        ref_desc = ref_vals[::-1] if axis is None else np.flip(ref_vals, axis=_norm_axis_for_test(axis, len(shape)))
        np.testing.assert_array_equal(desc.to_numpy(), ref_desc)
        idx_desc = pahoe.argsort(x, axis=axis, descending=True)
        ref_idx_desc = np.argsort(-a_np, axis=axis, kind="stable")
        np.testing.assert_array_equal(idx_desc.to_numpy(), ref_idx_desc)

    # NaN ordering, signed zero preservation, and NEP-18 sort dispatch.
    special_np = np.array([3.0, np.nan, -np.inf, np.inf, -0.0, 0.0, 2.0, np.nan], dtype=np.float64)
    special = pahoe.asarray(special_np, dtype=pahoe.float64, device=dev)
    sorted_special = pahoe.sort(special).to_numpy()
    assert np.isnan(sorted_special[-2:]).all()
    finite = sorted_special[:6]
    np.testing.assert_array_equal(finite[[0, 3, 4, 5]], np.array([-np.inf, 2.0, 3.0, np.inf], np.float64))
    assert np.signbit(finite[1]) and not np.signbit(finite[2])
    finite_x = pahoe.asarray(np.array([3.0, 1.0, 2.0, 1.0], np.float64), dtype=pahoe.float64, device=dev)
    np.testing.assert_array_equal(np.sort(finite_x).to_numpy(), np.sort([3.0, 1.0, 2.0, 1.0]))
    np.testing.assert_array_equal(np.argsort(finite_x).to_numpy(), np.argsort([3.0, 1.0, 2.0, 1.0], kind="stable"))

    # Empty inputs still have the right dtype/shape.
    empty = pahoe.asarray(np.empty((0,), np.float64), dtype=pahoe.float64, device=dev)
    assert pahoe.sort(empty).dtype == pahoe.float64 and pahoe.sort(empty).shape == (0,)
    assert pahoe.argsort(empty).shape == (0,)


def _norm_axis_for_test(axis, ndim):
    ax = int(axis)
    return ax + ndim if ax < 0 else ax


def test_quantile_float64(dev):
    if not dev.info().has_float64:
        with pytest.raises(RuntimeError, match="shaderFloat64"):
            pahoe.asarray(np.ones(3, np.float64), dtype=pahoe.float64, device=dev)
        return
    rng = np.random.default_rng(3082)
    cases = (
        ((17,), None),
        ((4, 9), None),
        ((4, 9), 0),
        ((4, 9), 1),
        ((2, 5, 7), 1),
        ((2, 5, 7), (0, 2)),
        ((2, 1300), 1),
    )
    for shape, axis in cases:
        x_np = rng.normal(size=shape).astype(np.float64)
        x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
        for method in ("linear", "lower", "higher", "midpoint", "nearest"):
            got = pahoe.quantile(x, 0.37, axis=axis, method=method)
            assert got.dtype == pahoe.float64
            np.testing.assert_allclose(
                got.to_numpy(),
                np.quantile(x_np, 0.37, axis=axis, method=method),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        qs = [0.1, 0.5, 0.9]
        got_q = pahoe.quantile(x, qs, axis=axis)
        assert got_q.dtype == pahoe.float64
        np.testing.assert_allclose(
            got_q.to_numpy(),
            np.quantile(x_np, qs, axis=axis),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.percentile(x, [10, 50, 90], axis=axis).to_numpy(),
            np.percentile(x_np, [10, 50, 90], axis=axis),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.median(x, axis=axis, keepdims=True).to_numpy(),
            np.median(x_np, axis=axis, keepdims=True),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.quantile(x, 0.25, axis=axis).to_numpy(),
            np.quantile(x_np, 0.25, axis=axis),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # q with NaN produces NaNs only at that q slot.
    xq_np = np.array([[1.0, 4.0, 2.0, 3.0], [10.0, 30.0, 20.0, 40.0]], np.float64)
    xq = pahoe.asarray(xq_np, dtype=pahoe.float64, device=dev)
    got_nan_q = pahoe.quantile(xq, [0.25, np.nan, 0.75], axis=1).to_numpy()
    assert got_nan_q.shape == (3, 2)
    assert np.isnan(got_nan_q[1]).all()
    np.testing.assert_allclose(
        got_nan_q[[0, 2]],
        np.quantile(xq_np, [0.25, 0.75], axis=1),
        rtol=1e-12,
        atol=1e-12,
    )

    # NaN-aware quantiles/medians reject trailing NaNs per row, including all-NaN rows.
    nan_np = np.array(
        [
            [1.0, np.nan, 3.0, 4.0],
            [np.nan, np.nan, np.nan, np.nan],
            [-1.0, 2.0, np.nan, 0.0],
        ],
        dtype=np.float64,
    )
    nan_x = pahoe.asarray(nan_np, dtype=pahoe.float64, device=dev)
    for axis, keepdims in ((None, False), (1, False), (0, False), (1, True)):
        for method in ("linear", "lower", "higher", "midpoint", "nearest"):
            np.testing.assert_allclose(
                pahoe.nanquantile(nan_x, [0.25, 0.75], axis=axis, keepdims=keepdims, method=method).to_numpy(),
                np.nanquantile(nan_np, [0.25, 0.75], axis=axis, keepdims=keepdims, method=method),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        np.testing.assert_allclose(
            pahoe.nanmedian(nan_x, axis=axis, keepdims=keepdims).to_numpy(),
            np.nanmedian(nan_np, axis=axis, keepdims=keepdims),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.nanpercentile(nan_x, [25, 75], axis=axis, keepdims=keepdims).to_numpy(),
            np.nanpercentile(nan_np, [25, 75], axis=axis, keepdims=keepdims),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    empty = pahoe.asarray(np.empty((0,), np.float64), dtype=pahoe.float64, device=dev)
    with pytest.raises(IndexError):
        pahoe.quantile(empty, 0.5)
    assert np.isnan(pahoe.median(empty).to_numpy())
    assert np.isnan(pahoe.nanmedian(empty).to_numpy())
    assert np.isnan(pahoe.nanquantile(empty, 0.5).to_numpy())
    empty_rows = pahoe.asarray(np.empty((0, 3), np.float64), dtype=pahoe.float64, device=dev)
    assert pahoe.quantile(empty_rows, 0.5, axis=1).shape == (0,)
    empty_cols = pahoe.asarray(np.empty((2, 0), np.float64), dtype=pahoe.float64, device=dev)
    assert np.isnan(pahoe.nanmedian(empty_cols, axis=1).to_numpy()).all()


def test_nan_quantiles_and_empty_errors(dev):
    x_np = np.array([[1.0, np.nan, 3.0, 4.0], [np.nan, np.nan, np.nan, np.nan], [-1.0, 2.0, np.nan, 0.0]], np.float32)
    x = pahoe.asarray(x_np, device=dev)
    for axis, keepdims in ((None, False), (1, False), (0, False), (1, True)):
        np.testing.assert_allclose(
            pahoe.nanmedian(x, axis=axis, keepdims=keepdims).to_numpy(),
            np.nanmedian(x_np, axis=axis, keepdims=keepdims).astype(np.float32),
            rtol=2e-5,
            atol=2e-5,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            pahoe.nanquantile(x, [0.25, 0.75], axis=axis, keepdims=keepdims).to_numpy(),
            np.nanquantile(x_np, [0.25, 0.75], axis=axis, keepdims=keepdims).astype(np.float32),
            rtol=2e-5,
            atol=2e-5,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.nanmedian(x, axis=axis, keepdims=keepdims).to_numpy(),
            np.nanmedian(x_np, axis=axis, keepdims=keepdims).astype(np.float32),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.nanquantile(x, 0.5, axis=axis, keepdims=keepdims).to_numpy(),
            np.nanquantile(x_np, 0.5, axis=axis, keepdims=keepdims).astype(np.float32),
            equal_nan=True,
        )
    # empty behavior matches NumPy: quantile raises, median/nanquantile return NaN
    empty = pahoe.asarray(np.empty((0,), np.float32), device=dev)
    with pytest.raises(IndexError):
        pahoe.quantile(empty, 0.5)
    with pytest.raises(IndexError):
        np.percentile(empty, 50)
    assert np.isnan(pahoe.median(empty).to_numpy())
    assert np.isnan(pahoe.nanmedian(empty).to_numpy())
    assert np.isnan(pahoe.nanquantile(empty, 0.5).to_numpy())
    empty_rows = pahoe.asarray(np.empty((0, 3), np.float32), device=dev)
    assert pahoe.quantile(empty_rows, 0.5, axis=1).shape == (0,)

    with pytest.raises(ValueError):
        pahoe.quantile(x, 1.5)
    with pytest.raises(ValueError):
        pahoe.percentile(x, 101)
    # Full Hyndman-Fan method surface now runs on GPU (including weibull).
    for method in (
        "inverted_cdf", "averaged_inverted_cdf", "closest_observation",
        "interpolated_inverted_cdf", "hazen", "weibull",
        "median_unbiased", "normal_unbiased",
    ):
        got = pahoe.quantile(x, 0.37, axis=1, method=method).to_numpy()
        ref = np.quantile(x.to_numpy(), 0.37, axis=1, method=method)
        np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-5, equal_nan=True)
    with pytest.raises(NotImplementedError):
        pahoe.quantile(x, 0.5, weights=x)


# ---------------------------------------------------------------------------
# bincount, histogram, rankdata
# ---------------------------------------------------------------------------


def test_bincount(dev):
    x_np = np.array([0, 1, 1, 3, 2, 1], np.int32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_array_equal(pahoe.bincount(x).to_numpy(), np.bincount(x_np))
    np.testing.assert_array_equal(pahoe.bincount(x, minlength=6).to_numpy(), np.bincount(x_np, minlength=6))
    w_np = np.array([0.5, 1.0, 2.0, 0.25, 0.0, 1.5], np.float32)
    w = pahoe.asarray(w_np, device=dev)
    got = pahoe.bincount(x, weights=w, minlength=5).to_numpy()
    np.testing.assert_allclose(got, np.bincount(x_np, weights=w_np, minlength=5).astype(np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.bincount(x, weights=w).to_numpy(), np.bincount(x_np, weights=w_np).astype(np.float32))
    empty = pahoe.asarray(np.empty((0,), np.int32), device=dev)
    assert pahoe.bincount(empty, minlength=3).to_numpy().tolist() == [0, 0, 0]
    assert pahoe.bincount(empty, weights=empty, minlength=3).dtype == np.float32
    bool_b = pahoe.asarray(np.array([True, False, True, True]), device=dev)
    np.testing.assert_array_equal(pahoe.bincount(bool_b).to_numpy(), np.bincount(np.array([1, 0, 1, 1])))
    with pytest.raises(ValueError):
        pahoe.bincount(pahoe.asarray(np.array([0, -1, 2]), device=dev))
    with pytest.raises(ValueError):
        pahoe.bincount(x, weights=pahoe.asarray(np.ones(2, np.float32), device=dev))
    with pytest.raises(TypeError):
        pahoe.bincount(pahoe.asarray(np.array([1.0, 2.0], np.float32), device=dev))


def test_histogram(dev):
    rng = np.random.default_rng(310)
    x_np = rng.normal(size=1000).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    for bins in (10, 5):
        h, e = pahoe.histogram(x, bins=bins)
        rh, re = np.histogram(x_np, bins=bins)
        np.testing.assert_array_equal(h.to_numpy(), rh)
        np.testing.assert_allclose(e.to_numpy(), re, rtol=1e-5, atol=1e-5)
    w_np = np.abs(rng.normal(size=1000)).astype(np.float32)
    w = pahoe.asarray(w_np, device=dev)
    edge_np = np.array([-3.0, -1.0, 0.0, 2.0, 3.0], np.float32)
    edge = pahoe.asarray(edge_np, device=dev)
    cases = [
        (dict(range=(-2, 2)), dict(range=(-2, 2))),
        (dict(weights=w), dict(weights=w_np)),
        (dict(weights=w, density=True), dict(weights=w_np, density=True)),
        (dict(density=True), dict(density=True)),
        (dict(bins=edge), dict(bins=edge_np)),
    ]
    for py_kw, np_kw in cases:
        h, e = pahoe.histogram(x, **py_kw)
        rh, re = np.histogram(x_np, **np_kw)
        np.testing.assert_allclose(h.to_numpy(), rh, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(e.to_numpy(), re, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.histogram(x, bins=8)[0].to_numpy(), np.histogram(x_np, bins=8)[0])
    np.testing.assert_allclose(
        np.histogram(x, weights=w, bins=8)[0].to_numpy(),
        np.histogram(x_np, weights=w_np, bins=8)[0].astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    empty_h, empty_e = pahoe.histogram(pahoe.asarray(np.empty((0,), np.float32), device=dev))
    rh, re = np.histogram(np.empty((0,), np.float32))
    np.testing.assert_array_equal(empty_h.to_numpy(), rh)
    np.testing.assert_allclose(empty_e.to_numpy(), re, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        pahoe.histogram(x, bins=edge_np[::-1])
    with pytest.raises(ValueError):
        pahoe.histogram(x, weights=pahoe.asarray(np.ones(2, np.float32), device=dev))


def test_rankdata_methods_nan_and_axes(dev):
    x_np = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0], np.float32)
    x = pahoe.asarray(x_np, device=dev)
    refs = {
        "average": [5.0, 1.5, 3.5, 3.5, 6.0, 1.5],
        "min": [5.0, 1.0, 3.0, 3.0, 6.0, 1.0],
        "max": [5.0, 2.0, 4.0, 4.0, 6.0, 2.0],
        "ordinal": [5.0, 1.0, 3.0, 4.0, 6.0, 2.0],
        "dense": [3.0, 1.0, 2.0, 2.0, 4.0, 1.0],
    }
    for method, ref in refs.items():
        np.testing.assert_allclose(pahoe.rankdata(x, method=method).to_numpy(), np.asarray(ref, np.float32))

    xn_np = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0, np.nan], np.float32)
    xn = pahoe.asarray(xn_np, device=dev)
    for method, ref in refs.items():
        got = pahoe.rankdata(xn, method=method, nan_policy="omit").to_numpy()
        np.testing.assert_allclose(got[:-1], np.asarray(ref, np.float32))
        assert np.isnan(got[-1])
    assert np.isnan(pahoe.rankdata(xn, nan_policy="propagate").to_numpy()).all()

    rng = np.random.default_rng(311)
    mat_np = rng.integers(0, 5, size=(3, 6), dtype=np.int32)
    mat = pahoe.asarray(mat_np, device=dev)
    for method in ("average", "min", "max", "dense"):
        got = pahoe.rankdata(mat, method=method, axis=1).to_numpy()
        ref = np.empty_like(mat_np, dtype=np.float32)
        for r in range(3):
            vals = mat_np[r]
            uniq = np.unique(vals)
            for j, v in enumerate(vals):
                less = int((vals < v).sum())
                eq = int((vals == v).sum())
                if method == "average":
                    rank = (less + 1 + less + eq) * 0.5
                elif method == "min":
                    rank = less + 1
                elif method == "max":
                    rank = less + eq
                else:
                    rank = int(np.searchsorted(uniq, v)) + 1
                ref[r, j] = rank
        np.testing.assert_allclose(got, ref)
    got = pahoe.rankdata(mat, method="ordinal", axis=1).to_numpy()
    ref = np.argsort(np.argsort(mat_np, axis=1, kind="stable"), axis=1, kind="stable") + 1
    np.testing.assert_allclose(got, ref)

    # large radix path
    big_np = rng.integers(0, 10, size=1500, dtype=np.int32)
    got = pahoe.rankdata(pahoe.asarray(big_np, device=dev)).to_numpy()
    ref = np.empty(1500, np.float32)
    for j, v in enumerate(big_np):
        less = int((big_np < v).sum())
        eq = int((big_np == v).sum())
        ref[j] = (less + 1 + less + eq) * 0.5
    np.testing.assert_allclose(got, ref)
    with pytest.raises(ValueError):
        pahoe.rankdata(x, method="bad")
    with pytest.raises(ValueError):
        pahoe.rankdata(x, nan_policy="bad")


def _rankdata_reference_row(row, method):
    out = np.full(row.shape, np.nan, dtype=np.float32)
    valid_idx = np.flatnonzero(~np.isnan(row))
    values = row[valid_idx]
    if values.size == 0:
        return out
    if method == "ordinal":
        order = np.argsort(values, kind="stable")
        ranks = np.empty(values.size, dtype=np.float32)
        ranks[order] = np.arange(1, values.size + 1, dtype=np.float32)
        out[valid_idx] = ranks
        return out
    uniq, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    less = np.cumsum(counts) - counts
    if method == "average":
        ranks = (less + 1 + less + counts) * 0.5
    elif method == "min":
        ranks = less + 1
    elif method == "max":
        ranks = less + counts
    else:
        ranks = np.arange(1, uniq.size + 1, dtype=np.float32)
    out[valid_idx] = ranks[inverse].astype(np.float32)
    return out


def _rankdata_reference(x_np, method, axis):
    moved = np.moveaxis(x_np, axis, -1)
    out = np.empty(moved.shape, dtype=np.float32)
    for idx in np.ndindex(moved.shape[:-1]):
        out[idx] = _rankdata_reference_row(moved[idx], method)
    return np.moveaxis(out, -1, axis)


def test_rankdata_multiaxis_nan_omit(dev):
    x_np = np.array(
        [
            [3.0, np.nan, 1.0, 2.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [5.0, 5.0, np.nan, 5.0, np.nan, 5.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        dtype=np.float32,
    )
    x = pahoe.asarray(x_np, device=dev)
    for method in ("average", "min", "max", "ordinal", "dense"):
        for axis in (0, 1, -1):
            got = pahoe.rankdata(x, method=method, axis=axis, nan_policy="omit").to_numpy()
            np.testing.assert_allclose(
                got,
                _rankdata_reference(x_np, method, axis),
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True,
            )
        # propagate still propagates NaNs across the whole result
        prop = pahoe.rankdata(x, method=method, axis=1, nan_policy="propagate").to_numpy()
        assert np.isnan(prop).all()

    x3_np = np.stack([x_np[:, :4], x_np[::-1, :4]], axis=0)
    x3 = pahoe.asarray(x3_np, device=dev)
    for method in ("average", "ordinal", "dense"):
        for axis in (0, 1, 2, -1):
            got = pahoe.rankdata(x3, method=method, axis=axis, nan_policy="omit").to_numpy()
            np.testing.assert_allclose(
                got,
                _rankdata_reference(x3_np, method, axis),
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True,
            )

    no_nan_np = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::-1]
    no_nan = pahoe.asarray(no_nan_np, device=dev)
    np.testing.assert_allclose(
        pahoe.rankdata(no_nan, method="dense", axis=1, nan_policy="omit").to_numpy(),
        _rankdata_reference(no_nan_np, "dense", 1),
    )

    # Exercise the >1024-element radix-sort path with per-row NaNs.
    rng = np.random.default_rng(315)
    big_np = rng.integers(0, 7, size=(2, 1300)).astype(np.float32)
    big_np[0, ::9] = np.nan
    big_np[1, 5::13] = np.nan
    big = pahoe.asarray(big_np, device=dev)
    for method in ("average", "dense"):
        got = pahoe.rankdata(big, method=method, axis=1, nan_policy="omit").to_numpy()
        np.testing.assert_allclose(
            got,
            _rankdata_reference(big_np, method, 1),
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )


def test_array_api_namespace_sort_scan(dev):
    rng = np.random.default_rng(312)
    x_np = rng.normal(size=(3, 5)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    xp = x.__array_namespace__("2025.12")
    np.testing.assert_allclose(xp.cumulative_sum(x, axis=1).to_numpy(), np.cumulative_sum(x_np, axis=1))
    np.testing.assert_allclose(xp.cumulative_prod(x[:, :3], axis=1).to_numpy(), np.cumprod(x_np[:, :3], axis=1, dtype=np.float32), rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(xp.sort(x, axis=1).to_numpy(), np.sort(x_np, axis=1))
    np.testing.assert_array_equal(xp.argsort(x, axis=1).to_numpy(), np.argsort(x_np, axis=1, kind="stable"))
    a_np = np.array([-1.0, 0.0, 2.0], np.float32)
    a = pahoe.asarray(a_np, device=dev)
    v_np = np.array([-2.0, 0.0, 1.0, 3.0], np.float32)
    v = pahoe.asarray(v_np, device=dev)
    np.testing.assert_array_equal(xp.searchsorted(a, v).to_numpy(), np.searchsorted(a_np, v_np))
    uniq_np = np.array([3, 1, 3, 2], np.int32)
    uniq = pahoe.asarray(uniq_np, device=dev)
    np.testing.assert_array_equal(xp.unique_values(uniq).to_numpy(), np.unique(uniq_np))
    uc = xp.unique_counts(uniq)
    rv, rc = np.unique(uniq_np, return_counts=True)
    np.testing.assert_array_equal(uc.values.to_numpy(), rv)
    np.testing.assert_array_equal(uc.counts.to_numpy(), rc)
    ui = xp.unique_inverse(uniq)
    rv, rinv = np.unique(uniq_np, return_inverse=True)
    np.testing.assert_array_equal(ui.inverse_indices.to_numpy(), rinv.reshape(uniq_np.shape))
    ua = xp.unique_all(uniq)
    rv, ri, rinv, rc = np.unique(uniq_np, return_index=True, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(ua.indices.to_numpy(), ri)
    np.testing.assert_array_equal(ua.counts.to_numpy(), rc)


def test_searchsorted_sorter(dev):
    rng = np.random.default_rng(313)
    for dtype in (np.float32, np.int32):
        if dtype == np.float32:
            sorted_np = np.sort(rng.normal(size=37).astype(np.float32))
        else:
            sorted_np = np.sort(rng.integers(-50, 50, size=37, dtype=np.int32))
        perm = rng.permutation(sorted_np.size).astype(np.int32)
        shuffled = np.empty_like(sorted_np)
        shuffled[perm] = sorted_np
        a = pahoe.asarray(shuffled, device=dev)
        sorter = pahoe.asarray(perm, device=dev)
        if dtype == np.float32:
            q_np = rng.normal(size=(3, 4)).astype(np.float32)
        else:
            q_np = rng.integers(-60, 60, size=(3, 4), dtype=np.int32)
        q = pahoe.asarray(q_np, device=dev)
        for side in ("left", "right"):
            np.testing.assert_array_equal(
                pahoe.searchsorted(a, q, side=side, sorter=sorter).to_numpy(),
                np.searchsorted(sorted_np, q_np, side=side),
            )
            np.testing.assert_array_equal(
                np.searchsorted(a, q, side=side, sorter=sorter).to_numpy(),
                np.searchsorted(shuffled, q_np, side=side, sorter=perm),
            )
        # Python/NumPy sorter input and scalar query
        scalar_q = pahoe.searchsorted(a, sorted_np[5], sorter=perm.tolist())
        assert scalar_q.shape == ()
        assert int(scalar_q.to_numpy()) == 5

    a = pahoe.asarray(np.array([10.0, 20.0, 30.0], np.float32), device=dev)
    q = pahoe.asarray(np.array([5.0, 10.0, 35.0], np.float32), device=dev)
    with pytest.raises(ValueError):
        pahoe.searchsorted(a, q, sorter=pahoe.asarray(np.array([0, 1], np.int32), device=dev))
    with pytest.raises(ValueError):
        pahoe.searchsorted(a, q, sorter=np.array([0, 1, 3], np.int32))
    with pytest.raises(ValueError):
        pahoe.searchsorted(a, q, sorter=np.array([0, 1, -1], np.int32))
    with pytest.raises(TypeError):
        pahoe.searchsorted(a, q, sorter=np.array([0.0, 1.0, 2.0], np.float32))
    with pytest.raises(TypeError):
        pahoe.searchsorted(a, q, sorter=pahoe.asarray(np.array([0, 1, 2], np.float32), device=dev))


def test_select_and_isin(dev):
    rng = np.random.default_rng(314)
    x_np = rng.normal(size=(3, 5)).astype(np.float32)
    conds_np = [x_np < -0.5, x_np > 0.5]
    conds = [pahoe.asarray(c, device=dev) for c in conds_np]
    choices_np = [np.full_like(x_np, -1.0), np.full_like(x_np, 0.5)]
    choices = [pahoe.asarray(c, device=dev) for c in choices_np]
    default = pahoe.asarray(np.float32(0.25), device=dev)
    np.testing.assert_allclose(
        pahoe.select(conds, choices, default=default).to_numpy(),
        np.select(conds_np, choices_np, default=np.float32(0.25)),
    )
    np.testing.assert_allclose(
        np.select(conds, choices, default=default).to_numpy(),
        np.select(conds_np, choices_np, default=np.float32(0.25)),
    )
    # Scalar choices/default, broadcasting conditions, priority ordering, int promotion
    idx = pahoe.asarray(np.arange(6, dtype=np.int32).reshape(2, 3), device=dev)
    np.testing.assert_array_equal(
        pahoe.select([idx < 2, idx < 4], [10, 20], default=-1).to_numpy(),
        np.select([np.arange(6).reshape(2, 3) < 2, np.arange(6).reshape(2, 3) < 4], [10, 20], default=-1),
    )
    np.testing.assert_array_equal(
        pahoe.select([x_np > 0, x_np > 1], [1, 2], default=0).to_numpy(),
        np.select([x_np > 0, x_np > 1], [1, 2], default=0),
    )
    with pytest.raises(ValueError):
        pahoe.select([], [])
    with pytest.raises(ValueError):
        pahoe.select([conds[0]], [])

    for dtype in (np.float32, np.int32):
        if dtype == np.float32:
            el_np = np.array([-0.0, 0.0, 1.0, 2.5, np.nan, -3.0], np.float32)
            te_np = np.array([0.0, 2.5, 4.0, np.nan], np.float32)
        else:
            el_np = rng.integers(-10, 11, size=(3, 4), dtype=np.int32)
            te_np = rng.integers(-10, 11, size=15, dtype=np.int32)
        el = pahoe.asarray(el_np, device=dev)
        te = pahoe.asarray(te_np, device=dev)
        for invert in (False, True):
            got = pahoe.isin(el, te, invert=invert).to_numpy()
            ref = np.isin(el_np, te_np, invert=invert)
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(
                np.isin(el, te, invert=invert).to_numpy(), ref
            )
            np.testing.assert_array_equal(
                pahoe.in1d(el, te, invert=invert).to_numpy(), np.isin(el_np, te_np, invert=invert)
            )
        assert pahoe.isin(el, te).dtype == pahoe.bool_

    # Empty test set, scalar element, mixed int/float promotion
    empty = pahoe.asarray(np.empty((0,), np.float32), device=dev)
    xq = pahoe.asarray(np.array([1.0, 2.0], np.float32), device=dev)
    assert pahoe.isin(xq, empty).to_numpy().tolist() == [False, False]
    assert pahoe.isin(xq, empty, invert=True).to_numpy().tolist() == [True, True]
    assert bool(pahoe.isin(np.float32(2.0), xq).to_numpy()) is True
    assert bool(pahoe.isin(np.float32(3.0), xq).to_numpy()) is False
    mixed_el = pahoe.asarray(np.array([1, 2, 3], np.int32), device=dev)
    mixed_te = pahoe.asarray(np.array([2.0, 4.0], np.float32), device=dev)
    np.testing.assert_array_equal(pahoe.isin(mixed_el, mixed_te).to_numpy(), np.array([False, True, False]))

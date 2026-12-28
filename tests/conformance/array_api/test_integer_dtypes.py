"""Array API 2025.12 coverage for all standard integer dtypes."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

INT_DTYPES = [
    ("int8", np.int8),
    ("int16", np.int16),
    ("int32", np.int32),
    ("int64", np.int64),
    ("uint8", np.uint8),
    ("uint16", np.uint16),
    ("uint32", np.uint32),
    ("uint64", np.uint64),
]
INT_NAMES = {name for name, _ in INT_DTYPES}


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _dtype(xp, name: str) -> np.dtype:
    return getattr(xp, name)


def _accum_dtype(name: str) -> np.dtype:
    if name.startswith("uint"):
        return np.dtype(np.uint32 if name != "uint64" else np.uint64)
    return np.dtype(np.int32 if name != "int64" else np.int64)


def _expect_close(got: pahoe.Array, expected, dtype: np.dtype, rtol: float = 0.0, atol: float = 0.0) -> None:
    assert got.dtype == dtype
    expected_np = np.asarray(expected, dtype=dtype)
    assert got.shape == expected_np.shape
    if rtol or atol:
        np.testing.assert_allclose(got.to_numpy(), expected_np, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(got.to_numpy(), expected_np)


def test_integer_dtype_exposure_creation_and_promotion(dev):
    xp = pahoe.array_api
    info = xp.__array_namespace_info__()
    assert set(info.dtypes(device=dev, kind="integral")) == INT_NAMES
    assert info.default_dtypes(device=dev)["integral"] == xp.int32
    assert info.default_dtypes(device=dev)["indexing"] == xp.int32

    for name, npdt in INT_DTYPES:
        dt = _dtype(xp, name)
        assert dt == np.dtype(npdt)
        assert xp.isdtype(dt, "integral")
        assert xp.isdtype(dt, "signed integer" if name.startswith("int") else "unsigned integer")
        assert xp.can_cast(dt, xp.int64) or (name == "uint64")

        ii = xp.iinfo(dt)
        assert ii.bits == np.iinfo(npdt).bits
        assert all(isinstance(v, int) for v in (ii.bits, ii.min, ii.max))
        assert (ii.min, ii.max) == (int(np.iinfo(npdt).min), int(np.iinfo(npdt).max))

        arr_np = np.array([0, 1, 2], dtype=npdt)
        x = xp.asarray(arr_np, device=dev)
        _expect_close(x, arr_np, dt)
        _expect_close(xp.asarray([0, 1, 2], dtype=dt, device=dev), arr_np, dt)
        _expect_close(x + 1, arr_np + npdt(1), dt)
        assert (x + 1).dtype == dt
        _expect_close(x + 0.5, arr_np.astype(np.float32) + np.float32(0.5), xp.float32, rtol=1e-6)
        assert (x + 0.5).dtype == xp.float32
        _expect_close(xp.zeros((2,), dtype=dt, device=dev), np.zeros((2,), npdt), dt)
        _expect_close(xp.ones((2,), dtype=dt, device=dev), np.ones((2,), npdt), dt)
        _expect_close(xp.full((2,), 7, dtype=dt, device=dev), np.full((2,), 7, npdt), dt)
        _expect_close(
            xp.eye(3, dtype=dt, device=dev),
            np.eye(3, dtype=npdt),
            dt,
        )
        _expect_close(
            xp.arange(0, 5, dtype=dt, device=dev),
            np.arange(0, 5, dtype=npdt),
            dt,
        )

    # Python integer inputs stay int32; NumPy arrays preserve their integer dtype.
    np_int64 = np.array([1, 2], dtype=np.int64)
    assert xp.asarray(np_int64, device=dev).dtype == xp.int64
    assert xp.asarray([1, 2], device=dev).dtype == xp.int32
    assert xp.result_type(xp.int8, xp.uint8) == xp.int16
    assert xp.result_type(xp.int16, xp.uint16) == xp.int32
    assert xp.result_type(xp.int32, xp.uint32) == xp.int64
    assert xp.result_type(xp.uint8, xp.uint64) == xp.uint64


@pytest.mark.parametrize("name,npdt", INT_DTYPES)
def test_integer_elementwise_arithmetic_and_scalar_ops(dev, name, npdt):
    xp = pahoe.array_api
    dt = _dtype(xp, name)
    a_np = np.array([1, 2, 3, 4], dtype=npdt)
    b_np = np.array([2, 1, 2, 1], dtype=npdt)
    a = xp.asarray(a_np, device=dev)
    b = xp.asarray(b_np, device=dev)

    with np.errstate(all="ignore"):
        _expect_close(a + b, a_np + b_np, dt)
        _expect_close(a - b, a_np - b_np, dt)
        _expect_close(a * b, a_np * b_np, dt)
        _expect_close(a // b, a_np // b_np, dt)
        _expect_close(a % b, a_np % b_np, dt)
        _expect_close(a / b, a_np.astype(np.float32) / b_np.astype(np.float32), xp.float32, rtol=1e-6)
        _expect_close(a & b, a_np & b_np, dt)
        _expect_close(a | b, a_np | b_np, dt)
        _expect_close(a ^ b, a_np ^ b_np, dt)
        _expect_close(a << b, np.left_shift(a_np, b_np), dt)
        _expect_close(a >> b, np.right_shift(a_np, b_np), dt)
        _expect_close(~a, np.invert(a_np), dt)
        _expect_close(xp.abs(a), np.abs(a_np), dt)
        _expect_close(xp.square(a), np.square(a_np), dt)
        _expect_close(xp.sign(a - xp.asarray(npdt(2), device=dev)), np.sign(a_np - npdt(2)), dt)
        _expect_close(xp.floor(a), a_np, dt)
        _expect_close(xp.ceil(a), a_np, dt)
        _expect_close(xp.trunc(a), a_np, dt)
        _expect_close(xp.round(a), a_np, dt)
        _expect_close(xp.maximum(a, b), np.maximum(a_np, b_np), dt)
        _expect_close(xp.minimum(a, b), np.minimum(a_np, b_np), dt)
        for op_name, fn, ref in (
            ("equal", xp.equal, np.equal),
            ("not_equal", xp.not_equal, np.not_equal),
            ("less", xp.less, np.less),
            ("less_equal", xp.less_equal, np.less_equal),
            ("greater", xp.greater, np.greater),
            ("greater_equal", xp.greater_equal, np.greater_equal),
        ):
            _expect_close(fn(a, b), ref(a_np, b_np), xp.bool)
            assert getattr(a, {"equal": "__eq__", "not_equal": "__ne__", "less": "__lt__",
                               "less_equal": "__le__", "greater": "__gt__", "greater_equal": "__ge__"}[op_name])(b).dtype == xp.bool
        _expect_close(xp.logical_not(a), np.logical_not(a_np), xp.bool)
        _expect_close(xp.isnan(a), np.zeros(a_np.shape, dtype=np.bool_), xp.bool)
        _expect_close(xp.isinf(a), np.zeros(a_np.shape, dtype=np.bool_), xp.bool)
        _expect_close(xp.isfinite(a), np.ones(a_np.shape, dtype=np.bool_), xp.bool)
        _expect_close(xp.signbit(a), np.signbit(a_np), xp.bool)
        _expect_close(a == 2, a_np == npdt(2), xp.bool)
        _expect_close(2 < a, npdt(2) < a_np, xp.bool)
        _expect_close(-a, -a_np, dt)
        _expect_close(a * 2, a_np * npdt(2), dt)
        _expect_close(xp.reciprocal(a), np.reciprocal(a_np.astype(np.float32)), xp.float32, rtol=1e-6)


@pytest.mark.parametrize("name,npdt", INT_DTYPES)
def test_integer_reductions_scans_and_order_statistics(dev, name, npdt):
    xp = pahoe.array_api
    dt = _dtype(xp, name)
    acc = _accum_dtype(name)
    vals_np = np.array([[3, 1, 2], [2, 4, 3]], dtype=npdt)
    x = xp.asarray(vals_np, device=dev)
    flat = x.reshape((-1,))

    _expect_close(xp.sum(x), np.sum(vals_np, dtype=acc), acc)
    _expect_close(xp.sum(x, axis=1, keepdims=True), np.sum(vals_np, axis=1, keepdims=True, dtype=acc), acc)
    _expect_close(xp.sum(x, dtype=dt), np.sum(vals_np, dtype=npdt), dt)
    _expect_close(xp.prod(x, axis=1), np.prod(vals_np, axis=1, dtype=acc), acc)
    _expect_close(xp.prod(x, axis=0, dtype=dt), np.prod(vals_np, axis=0, dtype=npdt), dt)
    _expect_close(xp.max(x, axis=1), np.max(vals_np, axis=1), dt)
    _expect_close(xp.min(x, axis=0, keepdims=True), np.min(vals_np, axis=0, keepdims=True), dt)
    _expect_close(xp.all(x, axis=1), np.all(vals_np, axis=1), xp.bool)
    _expect_close(xp.any(x, axis=0), np.any(vals_np, axis=0), xp.bool)
    _expect_close(xp.argmax(x, axis=1), np.argmax(vals_np, axis=1).astype(np.int32), xp.int32)
    _expect_close(xp.argmin(x), np.asarray(np.argmin(vals_np), dtype=np.int32), xp.int32)
    _expect_close(
        xp.count_nonzero(x, axis=1),
        np.count_nonzero(vals_np, axis=1).astype(np.int32),
        xp.int32,
    )
    _expect_close(xp.mean(x), np.mean(vals_np, dtype=np.float32), xp.float32, rtol=1e-5, atol=1e-5)
    _expect_close(xp.var(x, axis=1), np.var(vals_np, axis=1, dtype=np.float32), xp.float32, rtol=1e-5, atol=1e-5)
    _expect_close(xp.std(x), np.std(vals_np, dtype=np.float32), xp.float32, rtol=1e-5, atol=1e-5)

    _expect_close(xp.cumulative_sum(x, axis=1), np.cumsum(vals_np, axis=1, dtype=acc), acc)
    _expect_close(xp.cumulative_sum(x), np.cumsum(vals_np.reshape(-1), dtype=acc), acc)
    cum_init = xp.cumulative_sum(x, axis=1, include_initial=True)
    init_np = np.concatenate(
        [np.zeros((2, 1), dtype=acc), np.cumsum(vals_np, axis=1, dtype=acc)], axis=1
    )
    _expect_close(cum_init, init_np, acc)
    _expect_close(xp.cumulative_prod(x, axis=1), np.cumprod(vals_np, axis=1, dtype=acc), acc)
    _expect_close(xp.cumulative_max(x, axis=1), np.maximum.accumulate(vals_np, axis=1), dt)
    _expect_close(xp.cumulative_min(x, axis=0), np.minimum.accumulate(vals_np, axis=0), dt)
    _expect_close(xp.diff(x, axis=1), np.diff(vals_np, axis=1), dt)

    _expect_close(xp.median(x), np.median(vals_np).astype(np.float32), xp.float32, rtol=1e-5)
    _expect_close(xp.quantile(x, 0.25), np.quantile(vals_np, 0.25).astype(np.float32), xp.float32, rtol=1e-5)
    flat_np = vals_np.reshape(-1)
    less = np.array([np.sum(flat_np < v) for v in flat_np], dtype=np.float32)
    equal = np.array([np.sum(flat_np == v) for v in flat_np], dtype=np.float32)
    rank_ref = (less + 1 + less + equal) * 0.5
    _expect_close(xp.rankdata(flat), rank_ref, xp.float32)


@pytest.mark.parametrize("name,npdt", INT_DTYPES)
def test_integer_sorting_searching_set_and_indexing(dev, name, npdt):
    xp = pahoe.array_api
    dt = _dtype(xp, name)
    vals_np = np.array([[3, 1, 2, 2], [0, 4, 2, 0]], dtype=npdt)
    x = xp.asarray(vals_np, device=dev)
    flat = x.reshape((-1,))

    _expect_close(xp.sort(x, axis=1), np.sort(vals_np, axis=1), dt)
    _expect_close(xp.sort(x, axis=1, descending=True), np.sort(vals_np, axis=1)[:, ::-1], dt)
    for descending in (False, True):
        expected_order = np.empty(vals_np.shape, dtype=np.int32)
        for i, row in enumerate(vals_np):
            order = sorted(range(row.size), key=lambda j: int(row[j]), reverse=descending)
            expected_order[i] = order
        _expect_close(
            xp.argsort(x, axis=1, descending=descending),
            expected_order,
            xp.int32,
        )
    topk_vals, topk_idx = xp.topk(x, 2, axis=1)
    _expect_close(topk_vals, np.sort(vals_np, axis=1)[:, -2:][:, ::-1], dt)
    assert topk_idx.dtype == xp.int32 and topk_idx.shape == (2, 2)

    sorted_flat = xp.sort(flat)
    queries_np = np.array([0, 2, 4], dtype=npdt)
    _expect_close(
        xp.searchsorted(sorted_flat, xp.asarray(queries_np, device=dev)),
        np.searchsorted(np.sort(vals_np.reshape(-1)), queries_np),
        xp.int32,
    )
    sorter = xp.argsort(flat)
    _expect_close(
        xp.searchsorted(flat, xp.asarray(queries_np, device=dev), sorter=sorter),
        np.searchsorted(
            vals_np.reshape(-1),
            queries_np,
            sorter=np.argsort(vals_np.reshape(-1), kind="stable"),
        ),
        xp.int32,
    )

    uniq_np, counts_np = np.unique(vals_np, return_counts=True)
    _expect_close(xp.unique_values(x), uniq_np, dt)
    uc = xp.unique_counts(x)
    _expect_close(uc.values, uniq_np, dt)
    _expect_close(uc.counts, counts_np.astype(np.int32), xp.int32)
    uniq_np, inverse_np = np.unique(vals_np, return_inverse=True)
    ui = xp.unique_inverse(x)
    _expect_close(ui.values, uniq_np, dt)
    _expect_close(ui.inverse_indices, inverse_np.reshape(vals_np.shape).astype(np.int32), xp.int32)
    uniq_np, idx_np, inverse_np, counts_np = np.unique(
        vals_np, return_index=True, return_inverse=True, return_counts=True
    )
    ua = xp.unique_all(x)
    _expect_close(ua.values, uniq_np, dt)
    _expect_close(ua.indices, idx_np.astype(np.int32), xp.int32)
    _expect_close(ua.inverse_indices, inverse_np.reshape(vals_np.shape).astype(np.int32), xp.int32)
    _expect_close(ua.counts, counts_np.astype(np.int32), xp.int32)
    _expect_close(
        xp.isin(x, xp.asarray(np.array([1, 4], dtype=npdt), device=dev)),
        np.isin(vals_np, [1, 4]),
        xp.bool,
    )

    mask_np = np.array([[True, False, True, False], [False, True, False, True]], dtype=np.bool_)
    mask = xp.asarray(mask_np, device=dev)
    _expect_close(xp.where(mask, x, xp.asarray(npdt(9), device=dev)), np.where(mask_np, vals_np, npdt(9)), dt)
    _expect_close(
        xp.select([mask], [x], default=xp.asarray(npdt(7), device=dev)),
        np.select([mask_np], [vals_np], default=npdt(7)),
        dt,
    )

    _expect_close(xp.take(x, xp.asarray(np.array([3, 0], dtype=np.int32), device=dev)), np.take(vals_np, [3, 0]), dt)
    wrap_idx = xp.asarray(np.array([-1, 8], dtype=np.int32), device=dev)
    _expect_close(xp.take(flat, wrap_idx, mode="wrap"), np.take(vals_np.reshape(-1), [7, 0]), dt)
    _expect_close(xp.take(flat, wrap_idx, mode="clip"), np.take(vals_np.reshape(-1), [0, 7]), dt)
    tai_idx_np = np.array([[3, 0], [1, 1]], dtype=np.int64)
    tai_idx = xp.asarray(tai_idx_np, device=dev)
    _expect_close(xp.take_along_axis(x, tai_idx, axis=1), np.take_along_axis(vals_np, tai_idx_np, axis=1), dt)

    put_target = xp.copy(x)
    xp.put(put_target, [0, 5], [9, 8])
    put_ref = vals_np.copy()
    np.put(put_ref, [0, 5], [9, 8])
    _expect_close(put_target, put_ref, dt)

    pa_target = xp.zeros((2, 4), dtype=dt, device=dev)
    xp.put_along_axis(pa_target, tai_idx, xp.asarray(np.array([[5, 6], [7, 8]], dtype=npdt), device=dev), axis=1)
    pa_ref = np.zeros((2, 4), dtype=npdt)
    np.put_along_axis(pa_ref, tai_idx_np, np.array([[5, 6], [7, 8]], dtype=npdt), axis=1)
    _expect_close(pa_target, pa_ref, dt)

    cond_np = np.array([True, False, True, True], dtype=np.bool_)
    _expect_close(
        xp.compress(xp.asarray(cond_np, device=dev), x, axis=1),
        np.compress(cond_np, vals_np, axis=1),
        dt,
    )

    nz = xp.nonzero(x)
    expected_nz = np.nonzero(vals_np)
    assert len(nz) == len(expected_nz)
    for got_coord, exp_coord in zip(nz, expected_nz):
        _expect_close(got_coord, exp_coord.astype(np.int32), xp.int32)
    _expect_close(xp.flatnonzero(x), np.flatnonzero(vals_np).astype(np.int32), xp.int32)
    _expect_close(xp.argwhere(x), np.argwhere(vals_np).astype(np.int32), xp.int32)

    slice_target = xp.copy(x)
    slice_target[:, 1:3] = xp.asarray(np.zeros((2, 2), dtype=npdt), device=dev)
    slice_ref = vals_np.copy()
    slice_ref[:, 1:3] = npdt(0)
    _expect_close(slice_target, slice_ref, dt)

    scatter_target = xp.zeros((6,), dtype=dt, device=dev)
    scatter_idx = xp.asarray(np.array([1, 1, 4], dtype=np.int32), device=dev)
    scatter_vals = xp.asarray(np.array([2, 3, 1], dtype=npdt), device=dev)
    xp.scatter_add(scatter_target, scatter_idx, scatter_vals)
    _expect_close(scatter_target, np.array([0, 5, 0, 0, 1, 0], dtype=npdt), dt)


@pytest.mark.parametrize("name,npdt", INT_DTYPES)
def test_integer_shape_manipulation_and_linalg_helpers(dev, name, npdt):
    xp = pahoe.array_api
    dt = _dtype(xp, name)
    vals_np = np.array([[3, 1, 2], [2, 4, 3]], dtype=npdt)
    x = xp.asarray(vals_np, device=dev)
    acc = _accum_dtype(name)

    _expect_close(xp.permute_dims(x, (1, 0)), np.transpose(vals_np, (1, 0)), dt)
    _expect_close(xp.roll(x, 1, axis=1), np.roll(vals_np, 1, axis=1), dt)
    _expect_close(xp.flip(x, axis=0), np.flip(vals_np, axis=0), dt)
    _expect_close(xp.tile(x, (2, 1)), np.tile(vals_np, (2, 1)), dt)
    _expect_close(xp.repeat(x, 2, axis=1), np.repeat(vals_np, 2, axis=1), dt)
    _expect_close(xp.broadcast_to(x[0], (2, 3)), np.broadcast_to(vals_np[0], (2, 3)), dt)
    _expect_close(xp.concat([x, x], axis=0), np.concatenate([vals_np, vals_np], axis=0), dt)
    _expect_close(xp.concat([x, x], axis=None), np.concatenate([vals_np.ravel(), vals_np.ravel()]), dt)
    _expect_close(xp.stack([x, x], axis=1), np.stack([vals_np, vals_np], axis=1), dt)
    grids = xp.meshgrid(x[0], x[1], indexing="ij")
    ref_grids = np.meshgrid(vals_np[0], vals_np[1], indexing="ij")
    for got, ref in zip(grids, ref_grids):
        _expect_close(got, ref, dt)

    _expect_close(xp.tril(x), np.tril(vals_np), dt)
    _expect_close(xp.triu(x, k=1), np.triu(vals_np, k=1), dt)
    _expect_close(xp.diagonal(x), np.diagonal(vals_np), dt)
    _expect_close(xp.linalg.trace(x), np.trace(vals_np, dtype=acc), acc)

    mat_np = np.array([[1, 2], [3, 4]], dtype=npdt)
    mat = xp.asarray(mat_np, device=dev)
    _expect_close(xp.matmul(mat, mat), mat_np @ mat_np, dt)
    assert (mat @ mat).dtype == dt
    _expect_close(
        xp.linalg.outer(x[0], x[1]),
        np.outer(vals_np[0], vals_np[1]).astype(npdt),
        dt,
    )
    _expect_close(
        xp.vecdot(x[0], x[1]),
        np.asarray(np.sum(vals_np[0] * vals_np[1], dtype=npdt), dtype=npdt),
        dt,
    )
    _expect_close(xp.linalg.matrix_power(mat, 2), np.linalg.matrix_power(mat_np, 2), dt)
    _expect_close(
        xp.linalg.vector_norm(x[0]),
        np.asarray(np.linalg.norm(vals_np[0].astype(np.float32)), dtype=np.float32),
        xp.float32,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("name,npdt", INT_DTYPES)
def test_integer_empty_axis_reductions_keep_result_dtype(dev, name, npdt):
    xp = pahoe.array_api
    dt = _dtype(xp, name)
    acc = _accum_dtype(name)
    vals_np = np.array([1, 2, 3], dtype=npdt)
    x = xp.asarray(vals_np, device=dev)

    for fn, np_fn in ((xp.sum, np.sum), (xp.prod, np.prod)):
        out = fn(x, axis=())
        assert out.dtype == acc
        assert out.shape == x.shape
        _expect_close(out, np_fn(vals_np, axis=(), dtype=acc), acc)
        explicit = fn(x, axis=(), dtype=dt)
        assert explicit.dtype == dt
        _expect_close(explicit, np_fn(vals_np, axis=(), dtype=npdt), dt)

    for fn, np_fn in ((xp.max, np.max), (xp.min, np.min)):
        out = fn(x, axis=())
        assert out.dtype == dt
        _expect_close(out, np_fn(vals_np, axis=()), dt)

    for fn, np_fn in ((xp.all, np.all), (xp.any, np.any)):
        out = fn(x, axis=())
        assert out.dtype == xp.bool
        assert out.shape == x.shape
        np.testing.assert_array_equal(np.asarray(out), np_fn(vals_np != 0, axis=()))


def test_uint64_asarray_precision_and_take_along_axis_default(dev):
    xp = pahoe.array_api
    vals_np = np.array([2**63 + 1, 2**64 - 1, 0], dtype=np.uint64)
    x = xp.asarray(vals_np.tolist(), dtype=xp.uint64, device=dev)
    assert x.dtype == xp.uint64
    np.testing.assert_array_equal(np.asarray(x), vals_np)
    assert int(x[0]) == 2**63 + 1

    y_np = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    idx_np = np.array([[2, 0], [0, 1]], dtype=np.int32)
    got = xp.take_along_axis(xp.asarray(y_np, device=dev), xp.asarray(idx_np, device=dev))
    np.testing.assert_array_equal(np.asarray(got), np.take_along_axis(y_np, idx_np, axis=-1))

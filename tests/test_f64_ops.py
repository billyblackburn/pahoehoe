"""Parity, residency, and stats tests for float64 GPU elementwise/reduction/shape ops."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _require_f64(dev) -> bool:
    if dev.info().has_float64:
        return True
    with pytest.raises(RuntimeError, match="shaderFloat64"):
        pahoe.asarray(np.ones(2, np.float64), dtype=pahoe.float64, device=dev)
    return False


def test_float64_unary_predicates_and_binary(dev):
    if not _require_f64(dev):
        return
    special_np = np.array([3.0, np.nan, -np.inf, np.inf, -0.0, 0.0, -2.5, 2.5], dtype=np.float64)
    x = pahoe.asarray(special_np, dtype=pahoe.float64, device=dev)

    for fn, ref in (
        (pahoe.isnan, np.isnan(special_np)),
        (pahoe.isinf, np.isinf(special_np)),
        (pahoe.isfinite, np.isfinite(special_np)),
        (pahoe.signbit, np.signbit(special_np)),
        (pahoe.logical_not, np.logical_not(special_np)),
    ):
        got = fn(x)
        assert got.dtype == pahoe.bool_
        np.testing.assert_array_equal(got.to_numpy(), ref)
    with pytest.raises(TypeError, match="integer and bool"):
        pahoe.bitwise_invert(x)

    rng = np.random.default_rng(4101)
    v_np = np.concatenate([rng.normal(size=33), np.array([-2.5, -1.5, 0.5, 1.5, 2.5])]).astype(np.float64)
    v = pahoe.asarray(v_np, dtype=pahoe.float64, device=dev)
    for fn, ref in (
        (pahoe.negative, -v_np),
        (pahoe.abs, np.abs(v_np)),
        (pahoe.floor, np.floor(v_np)),
        (pahoe.ceil, np.ceil(v_np)),
        (pahoe.trunc, np.trunc(v_np)),
        (pahoe.rint, np.rint(v_np)),
        (pahoe.sign, np.sign(v_np)),
        (pahoe.square, np.square(v_np)),
        (pahoe.relu, np.where(np.isnan(v_np), np.nan, np.maximum(v_np, 0.0))),
    ):
        got = fn(v)
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-13, atol=1e-13, equal_nan=True)

    pos_np = np.abs(v_np) + 0.25
    pos = pahoe.asarray(pos_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(pahoe.sqrt(pos).to_numpy(), np.sqrt(pos_np), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pahoe.reciprocal(pos).to_numpy(), 1.0 / pos_np, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        pahoe.clip(v, -0.75, 0.75).to_numpy(), np.clip(v_np, -0.75, 0.75), rtol=0, atol=0, equal_nan=True
    )
    exp_np = np.array([-750.0, -50.0, -1.5, -0.0, 0.0, 0.5, 1.0, 10.0, 100.0, 710.0, np.nan, np.inf, -np.inf], dtype=np.float64)
    exp_arr = pahoe.asarray(exp_np, dtype=pahoe.float64, device=dev)
    exp_got = pahoe.exp(exp_arr)
    assert exp_got.dtype == pahoe.float64
    np.testing.assert_allclose(exp_got.to_numpy(), np.exp(exp_np), rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(pahoe.exp(v).to_numpy(), np.exp(v_np), rtol=1e-13, atol=1e-13, equal_nan=True)

    a_np = np.array([3.7, -3.7, 1.0, 2.5, -1.25, 0.5], dtype=np.float64)
    b_np = np.array([2.0, 2.0, 0.25, 1.75, 3.0, 1.5], dtype=np.float64)
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    b = pahoe.asarray(b_np, dtype=pahoe.float64, device=dev)
    binary_refs = (
        (pahoe.add, np.add),
        (pahoe.subtract, np.subtract),
        (pahoe.multiply, np.multiply),
        (pahoe.divide, np.divide),
        (pahoe.floor_divide, np.floor_divide),
        (pahoe.remainder, np.remainder),
        (pahoe.fmod, np.fmod),
        (pahoe.maximum, np.maximum),
        (pahoe.minimum, np.minimum),
        (pahoe.fmax, np.fmax),
        (pahoe.fmin, np.fmin),
        (pahoe.hypot, np.hypot),
        (pahoe.copysign, np.copysign),
        (pahoe.nextafter, np.nextafter),
    )
    for fn, ref_fn in binary_refs:
        got = fn(a, b)
        assert got.dtype == pahoe.float64
        ref = ref_fn(a_np, b_np)
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    for fn, ref_fn in (
        (pahoe.equal, np.equal),
        (pahoe.not_equal, np.not_equal),
        (pahoe.less, np.less),
        (pahoe.less_equal, np.less_equal),
        (pahoe.greater, np.greater),
        (pahoe.greater_equal, np.greater_equal),
        (pahoe.logical_and, np.logical_and),
        (pahoe.logical_or, np.logical_or),
        (pahoe.logical_xor, np.logical_xor),
    ):
        got = fn(a, b)
        assert got.dtype == pahoe.bool_
        np.testing.assert_array_equal(got.to_numpy(), ref_fn(a_np, b_np))

    # Scalar operands in both positions and 4D broadcasting.
    np.testing.assert_allclose((a + 2.5).to_numpy(), a_np + 2.5, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose((10.0 - a).to_numpy(), 10.0 - a_np, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal((a > 1.0).to_numpy(), a_np > 1.0)
    mat_np = np.arange(12, dtype=np.float64).reshape(3, 4)
    row_np = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    mat = pahoe.asarray(mat_np, dtype=pahoe.float64, device=dev)
    row = pahoe.asarray(row_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose((mat + row).to_numpy(), mat_np + row_np, rtol=1e-13, atol=1e-13)
    col_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    col = pahoe.asarray(col_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose((mat * col).to_numpy(), mat_np * col_np, rtol=1e-13, atol=1e-13)
    pow_got = pahoe.pow(a, b)
    assert pow_got.dtype == pahoe.float64
    np.testing.assert_allclose(pow_got.to_numpy(), np.power(a_np, b_np), rtol=1e-12, atol=1e-12, equal_nan=True)
    # Integer exponents on negative bases and special values.
    pa_np = np.array([-2.0, -2.0, -3.0, 0.0, 0.0, 1.0, 2.0, np.nan], dtype=np.float64)
    pb_np = np.array([3.0, 2.0, 0.5, 0.0, 2.0, 5.0, -3.0, 2.0], dtype=np.float64)
    pa = pahoe.asarray(pa_np, dtype=pahoe.float64, device=dev)
    pb = pahoe.asarray(pb_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(
        pahoe.pow(pa, pb).to_numpy(), np.power(pa_np, pb_np), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(pahoe.atan2(a, b).to_numpy(), np.arctan2(a_np, b_np), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pahoe.logaddexp(a, b).to_numpy(), np.logaddexp(a_np, b_np), rtol=1e-12, atol=1e-12)


def test_float64_unique_flattened(dev):
    if not _require_f64(dev):
        return
    u_np = np.array([[3.25, -1.5, np.nan], [3.25, 0.0, -1.5], [np.nan, 2.5, 0.0]], dtype=np.float64)
    u = pahoe.asarray(u_np, dtype=pahoe.float64, device=dev)
    vals, idx, inv, cnt = pahoe.unique(u, return_index=True, return_inverse=True, return_counts=True)
    ref_vals, ref_idx, ref_inv, ref_cnt = np.unique(
        u_np, return_index=True, return_inverse=True, return_counts=True
    )
    assert vals.dtype == pahoe.float64
    assert vals.ndim == 1
    assert inv.shape == u_np.shape
    np.testing.assert_allclose(vals.to_numpy(), ref_vals, rtol=0, atol=0, equal_nan=True)
    np.testing.assert_array_equal(idx.to_numpy(), ref_idx)
    np.testing.assert_array_equal(inv.to_numpy(), ref_inv.reshape(u_np.shape))
    np.testing.assert_array_equal(cnt.to_numpy(), ref_cnt)

    # Empty float64 unique.
    empty = pahoe.asarray(np.empty((0,), dtype=np.float64), dtype=pahoe.float64, device=dev)
    ev, ei, einv, ec = pahoe.unique(empty, return_index=True, return_inverse=True, return_counts=True)
    assert ev.dtype == pahoe.float64 and ev.shape == (0,)
    assert ei.shape == (0,) and einv.shape == (0,) and ec.shape == (0,)


def test_float64_elementary_math(dev):
    if not _require_f64(dev):
        return
    rng = np.random.default_rng(4105)
    with np.errstate(all="ignore"):
        unary_cases = [
            ("exp", np.concatenate([rng.uniform(-20, 20, 128), np.array([-700.0, -50.0, -1.0, 0.0, 1.0, 100.0, 709.0, 710.0, np.inf, -np.inf, np.nan])]), np.exp),
            ("exp2", np.concatenate([rng.uniform(-20, 20, 128), np.array([-1022.0, -50.0, -1.0, 0.0, 1.0, 10.0, 1023.0, np.inf, -np.inf, np.nan])]), np.exp2),
            ("expm1", np.concatenate([rng.uniform(-2, 2, 128), np.array([-50.0, -0.5, -1e-10, 0.0, 1e-10, 0.5, 50.0, np.inf, -np.inf, np.nan])]), np.expm1),
            ("log", np.concatenate([np.exp(rng.uniform(-20, 20, 128)), np.array([0.0, -0.0, -1.0, 1.0, 5e-324, 1e-300, 1e300, np.inf, -np.inf, np.nan])]), np.log),
            ("log2", np.concatenate([np.exp(rng.uniform(-20, 20, 128)), np.array([1.0, 2.0, 1024.0, 0.5, 0.0, -1.0, np.inf, np.nan])]), np.log2),
            ("log10", np.concatenate([np.exp(rng.uniform(-20, 20, 128)), np.array([1.0, 10.0, 1000.0, 0.1, 0.0, -1.0, np.inf, np.nan])]), np.log10),
            ("log1p", np.concatenate([rng.uniform(-0.99, 5.0, 128), np.array([-1.0, -0.5, -1e-10, 0.0, 1e-10, 0.5, 100.0, -2.0, np.inf, -np.inf, np.nan])]), np.log1p),
            ("sin", np.concatenate([rng.uniform(-200, 200, 128), np.array([0.0, -0.0, np.pi / 2, -np.pi / 2, np.pi, 1e3, np.inf, -np.inf, np.nan])]), np.sin),
            ("cos", np.concatenate([rng.uniform(-200, 200, 128), np.array([0.0, -0.0, np.pi / 2, -np.pi / 2, np.pi, 1e3, np.inf, -np.inf, np.nan])]), np.cos),
            ("tan", np.concatenate([np.linspace(-1.3, 1.3, 128), np.array([0.0, -0.0, 0.5, -0.5, np.inf, -np.inf, np.nan])]), np.tan),
            ("sinh", np.concatenate([rng.uniform(-10, 10, 128), np.array([-710.0, -1.0, -0.0, 0.0, 1.0, 710.0, np.inf, -np.inf, np.nan])]), np.sinh),
            ("cosh", np.concatenate([rng.uniform(-10, 10, 128), np.array([-710.0, -1.0, -0.0, 0.0, 1.0, 710.0, np.inf, -np.inf, np.nan])]), np.cosh),
            ("tanh", np.concatenate([rng.uniform(-30, 30, 128), np.array([-1000.0, -0.0, 0.0, 1000.0, np.inf, -np.inf, np.nan])]), np.tanh),
            ("asin", np.concatenate([np.linspace(-1.0, 1.0, 128), np.array([-0.5, 0.5, 1.0001, -1.0001, np.nan])]), np.arcsin),
            ("acos", np.concatenate([np.linspace(-1.0, 1.0, 128), np.array([-0.5, 0.5, 1.0001, -1.0001, np.nan])]), np.arccos),
            ("atan", np.concatenate([rng.uniform(-100, 100, 128), np.array([-1e300, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1e300, np.inf, -np.inf, np.nan])]), np.arctan),
            ("asinh", np.concatenate([rng.uniform(-100, 100, 128), np.array([-1e200, -1e-12, -0.0, 0.0, 1e-12, 1e200, np.inf, -np.inf, np.nan])]), np.arcsinh),
            ("acosh", np.concatenate([1.0 + rng.uniform(0, 100, 128), np.array([1.0, 1.0 + 1e-12, 1e200, np.inf, 0.5, np.nan])]), np.arccosh),
            ("atanh", np.concatenate([np.linspace(-0.999, 0.999, 128), np.array([-1.0, 1.0, -1.0001, 1.0001, -1e-12, 1e-12, -0.0, 0.0, np.nan])]), np.arctanh),
        ]
        for name, x_np, ref_fn in unary_cases:
            x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
            got = getattr(pahoe, name)(x)
            assert got.dtype == pahoe.float64, name
            ref = ref_fn(x_np)
            np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=name)

        special = np.array([-np.inf, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, np.inf, np.nan], dtype=np.float64)
        x = pahoe.asarray(special, dtype=pahoe.float64, device=dev)
        y = pahoe.asarray(special[::-1].copy(), dtype=pahoe.float64, device=dev)
        np.testing.assert_allclose(pahoe.atan2(x, y).to_numpy(), np.arctan2(special, special[::-1]), rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(pahoe.logaddexp(x, y).to_numpy(), np.logaddexp(special, special[::-1]), rtol=1e-12, atol=1e-12, equal_nan=True)
        # 4D broadcast + scalar operands
        a_np = rng.uniform(-5, 5, size=(2, 3, 1, 4)).astype(np.float64)
        b_np = rng.uniform(-5, 5, size=(1, 3, 5, 4)).astype(np.float64)
        a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
        b = pahoe.asarray(b_np, dtype=pahoe.float64, device=dev)
        np.testing.assert_allclose(pahoe.atan2(a, b).to_numpy(), np.arctan2(a_np, b_np), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pahoe.logaddexp(a, b).to_numpy(), np.logaddexp(a_np, b_np), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pahoe.atan2(a, 1.5).to_numpy(), np.arctan2(a_np, 1.5), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pahoe.logaddexp(2.5, b).to_numpy(), np.logaddexp(2.5, b_np), rtol=1e-12, atol=1e-12)


def test_float64_casts_where_and_helpers(dev):
    if not _require_f64(dev):
        return
    f32_np = np.array([1.5, -2.25, 0.0, np.nan, np.inf], dtype=np.float32)
    i32_np = np.array([-3, 0, 7, 42], dtype=np.int32)
    b_np = np.array([True, False, True, False], dtype=bool)
    f32 = pahoe.asarray(f32_np, device=dev)
    i32 = pahoe.asarray(i32_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    f64_from_f32 = f32.astype(pahoe.float64)
    assert f64_from_f32.dtype == pahoe.float64
    np.testing.assert_array_equal(f64_from_f32.to_numpy(), f32_np.astype(np.float64))
    np.testing.assert_array_equal(i32.astype(pahoe.float64).to_numpy(), i32_np.astype(np.float64))
    np.testing.assert_array_equal(b.astype(pahoe.float64).to_numpy(), b_np.astype(np.float64))

    f64_np = np.array([1.9, -2.9, 0.0, np.nan, np.inf, -np.inf], dtype=np.float64)
    f64 = pahoe.asarray(f64_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(f64.astype(pahoe.float32).to_numpy(), f64_np.astype(np.float32), equal_nan=True)
    # Out-of-range float->int conversions are backend-defined; verify in-range values only.
    f64_small = pahoe.asarray(np.array([1.9, -2.9, 0.0, 7.0], np.float64), dtype=pahoe.float64, device=dev)
    np.testing.assert_array_equal(f64_small.astype(pahoe.int32).to_numpy(), np.array([1.9, -2.9, 0.0, 7.0]).astype(np.int32))
    np.testing.assert_array_equal(f64_small.astype(pahoe.bool_).to_numpy(), np.array([1.9, -2.9, 0.0, 7.0]) != 0)
    np.testing.assert_array_equal(
        pahoe.asarray(np.array([0.0, 1.0, np.nan]), dtype=pahoe.float64, device=dev).astype(pahoe.bool_).to_numpy(),
        np.array([False, True, True]),
    )

    cond_np = np.array([[True], [False]], dtype=bool)
    x_np = np.array([1.5, np.nan, -2.0], dtype=np.float64)
    y_np = np.array([9.0, 8.0, 7.0], dtype=np.float64)
    cond = pahoe.asarray(cond_np, device=dev)
    x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
    y = pahoe.asarray(y_np, dtype=pahoe.float64, device=dev)
    for c in (cond, pahoe.asarray(cond_np.astype(np.int32), device=dev), pahoe.asarray(cond_np.astype(np.float64), dtype=pahoe.float64, device=dev)):
        got = pahoe.where(c, x, y)
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), np.where(cond_np, x_np, y_np), rtol=0, atol=0, equal_nan=True)
    sel = pahoe.select([cond, pahoe.less(x, 0.0)], [x, y], default=3.5)
    assert sel.dtype == pahoe.float64

    special_np = np.array([np.nan, np.inf, -np.inf, 2.5, -0.0], dtype=np.float64)
    special = pahoe.asarray(special_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(
        pahoe.nan_to_num(special).to_numpy(),
        np.nan_to_num(special_np),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        pahoe.nan_to_num(special, nan=-1.5, posinf=100.0, neginf=-100.0).to_numpy(),
        np.nan_to_num(special_np, nan=-1.5, posinf=100.0, neginf=-100.0),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        pahoe.clip(special, -1.0, 1.0).to_numpy(),
        np.clip(special_np, -1.0, 1.0),
        rtol=0,
        atol=0,
        equal_nan=True,
    )

    close_a = pahoe.asarray(np.array([1.0, np.nan, np.inf, 2.0], np.float64), dtype=pahoe.float64, device=dev)
    close_b = pahoe.asarray(np.array([1.0 + 1e-12, np.nan, np.inf, 2.0 + 1e-10], np.float64), dtype=pahoe.float64, device=dev)
    assert pahoe.allclose(close_a, close_b, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert pahoe.allclose(close_a, close_b, rtol=1e-9, atol=1e-9, equal_nan=False) is False
    assert pahoe.array_equal(close_a, close_a, equal_nan=True)


def test_float64_reductions(dev):
    if not _require_f64(dev):
        return
    rng = np.random.default_rng(4102)
    x_np = rng.uniform(0.5, 1.5, size=(3, 300, 2)).astype(np.float64)
    x_np[1, 250, 0] = -1.25
    x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
    for axis in (None, 0, 1, 2, (0, 2)):
        kd_ref_axis = axis
        for keepdims in (False, True):
            ref_sum = np.sum(x_np, axis=kd_ref_axis, keepdims=keepdims)
            ref_mean = np.mean(x_np, axis=kd_ref_axis, keepdims=keepdims)
            ref_max = np.max(x_np, axis=kd_ref_axis, keepdims=keepdims)
            ref_min = np.min(x_np, axis=kd_ref_axis, keepdims=keepdims)
            for got, ref in (
                (pahoe.sum(x, axis=axis, keepdims=keepdims), ref_sum),
                (pahoe.mean(x, axis=axis, keepdims=keepdims), ref_mean),
                (pahoe.max(x, axis=axis, keepdims=keepdims), ref_max),
                (pahoe.min(x, axis=axis, keepdims=keepdims), ref_min),
            ):
                assert got.dtype == pahoe.float64
                np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-11, atol=1e-11)
        if axis in (None, 0, 1, 2):
            ax_arg = axis
            np.testing.assert_allclose(
                pahoe.prod(x, axis=ax_arg).to_numpy(),
                np.prod(x_np, axis=ax_arg),
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_array_equal(
                pahoe.argmax(x, axis=ax_arg).to_numpy(),
                np.argmax(x_np, axis=ax_arg).astype(np.int32),
            )
            np.testing.assert_array_equal(
                pahoe.argmin(x, axis=ax_arg).to_numpy(),
                np.argmin(x_np, axis=ax_arg).astype(np.int32),
            )
        np.testing.assert_array_equal(pahoe.all(x, axis=axis).to_numpy(), np.all(x_np, axis=axis))
        np.testing.assert_array_equal(pahoe.any(x, axis=axis).to_numpy(), np.any(x_np, axis=axis))

    # NaN/inf propagation, NaN-aware family, and argmax first-NaN index.
    nan_np = x_np.copy()
    nan_np[0, 10, 1] = np.nan
    nan_np[2, 20, 0] = np.inf
    nan_np[2, 21, 1] = -np.inf
    nx = pahoe.asarray(nan_np, dtype=pahoe.float64, device=dev)
    for fn, ref_fn, kwargs in (
        (pahoe.max, np.max, {}),
        (pahoe.min, np.min, {}),
        (pahoe.argmax, np.argmax, {}),
        (pahoe.argmin, np.argmin, {}),
    ):
        for axis in (0, 1, 2, None):
            np.testing.assert_allclose(
                fn(nx, axis=axis, **kwargs).to_numpy(),
                ref_fn(nan_np, axis=axis, **kwargs),
                rtol=0,
                atol=0,
                equal_nan=True,
            )
    for fn, ref_fn in (
        (pahoe.nansum, np.nansum),
        (pahoe.nanprod, np.nanprod),
        (pahoe.nanmean, np.nanmean),
        (pahoe.nanmax, np.nanmax),
        (pahoe.nanmin, np.nanmin),
    ):
        np.testing.assert_allclose(
            fn(nx, axis=2).to_numpy(), ref_fn(nan_np, axis=2), rtol=1e-10, atol=1e-10, equal_nan=True
        )
    np.testing.assert_allclose(
        pahoe.var(nx, axis=2).to_numpy(), np.var(nan_np, axis=2), rtol=1e-11, atol=1e-11, equal_nan=True
    )
    np.testing.assert_allclose(
        pahoe.std(nx, axis=2, correction=1.0).to_numpy(),
        np.std(nan_np, axis=2, ddof=1),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        pahoe.nanvar(nx, axis=2).to_numpy(), np.nanvar(nan_np, axis=2), rtol=1e-11, atol=1e-11, equal_nan=True
    )
    np.testing.assert_allclose(
        pahoe.nanstd(nx, axis=2, correction=1.0).to_numpy(),
        np.nanstd(nan_np, axis=2, ddof=1),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )
    np.testing.assert_array_equal(pahoe.count_nonzero(nx, axis=2).to_numpy(), np.count_nonzero(nan_np, axis=2))

    # dtype-directed accumulation and float32 inputs upcast to float64.
    xf_np = np.linspace(-1.0, 1.0, 24, dtype=np.float32).reshape(4, 6)
    xf = pahoe.asarray(xf_np, device=dev)
    got_mean = pahoe.mean(xf, axis=1, dtype=pahoe.float64)
    assert got_mean.dtype == pahoe.float64
    np.testing.assert_allclose(got_mean.to_numpy(), xf_np.astype(np.float64).mean(axis=1), rtol=1e-13, atol=1e-13)
    got_sum = pahoe.sum(xf, axis=1, dtype=pahoe.float64)
    assert got_sum.dtype == pahoe.float64
    np.testing.assert_allclose(got_sum.to_numpy(), xf_np.astype(np.float64).sum(axis=1), rtol=1e-13, atol=1e-13)

    # Empty reductions keep dtypes and identity values.
    empty = pahoe.asarray(np.empty((0, 3), dtype=np.float64), dtype=pahoe.float64, device=dev)
    s = pahoe.sum(empty, axis=0)
    assert s.dtype == pahoe.float64
    np.testing.assert_array_equal(s.to_numpy(), np.zeros(3))
    p = pahoe.prod(empty, axis=0)
    assert p.dtype == pahoe.float64
    np.testing.assert_array_equal(p.to_numpy(), np.ones(3))
    m = pahoe.mean(empty, axis=0)
    assert m.dtype == pahoe.float64
    assert np.all(np.isnan(m.to_numpy()))
    assert np.array_equal(pahoe.all(empty, axis=0).to_numpy(), np.all(np.empty((0, 3)), axis=0))
    assert np.array_equal(pahoe.any(empty, axis=0).to_numpy(), np.any(np.empty((0, 3)), axis=0))
    for fn in (pahoe.max, pahoe.min, pahoe.argmax, pahoe.argmin):
        with pytest.raises(ValueError):
            fn(empty, axis=0)


def test_float64_shape_creation(dev):
    if not _require_f64(dev):
        return
    rng = np.random.default_rng(4103)
    a_np = rng.normal(size=(2, 3, 4)).astype(np.float64)
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    b = pahoe.asarray(a_np + 1.0, dtype=pahoe.float64, device=dev)

    for got, ref in (
        (pahoe.permute_dims(a, (2, 0, 1)), np.transpose(a_np, (2, 0, 1))),
        (pahoe.transpose(a), np.transpose(a_np)),
        (pahoe.swapaxes(a, 0, 2), np.swapaxes(a_np, 0, 2)),
        (pahoe.roll(a, -1, axis=2), np.roll(a_np, -1, axis=2)),
        (pahoe.roll(a, 5), np.roll(a_np, 5)),
        (pahoe.tile(a, (2, 1, 1)), np.tile(a_np, (2, 1, 1))),
        (pahoe.repeat(a, 2, axis=1), np.repeat(a_np, 2, axis=1)),
        (pahoe.concat([a, b], axis=1), np.concatenate([a_np, a_np + 1.0], axis=1)),
        (pahoe.stack([a, b], axis=0), np.stack([a_np, a_np + 1.0], axis=0)),
    ):
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-13, atol=1e-13)

    src_np = rng.normal(size=(1, 3, 1)).astype(np.float64)
    src = pahoe.asarray(src_np, dtype=pahoe.float64, device=dev)
    got = pahoe.broadcast_to(src, (2, 3, 4))
    assert got.dtype == pahoe.float64
    np.testing.assert_allclose(got.to_numpy(), np.broadcast_to(src_np, (2, 3, 4)), rtol=1e-13, atol=1e-13)

    # Mixed float32/float64 concat upcasts entirely on GPU.
    mixed = pahoe.concat([pahoe.asarray(np.ones((2, 2), np.float32), device=dev), a[:1, :2, :2].reshape((2, 2)) * 0 + 2.0], axis=0)
    assert mixed.dtype == pahoe.float64
    np.testing.assert_allclose(mixed.to_numpy(), np.array([[1, 1], [1, 1], [2, 2], [2, 2]], dtype=np.float64))

    m_np = rng.normal(size=(3, 4)).astype(np.float64)
    m = pahoe.asarray(m_np, dtype=pahoe.float64, device=dev)
    v1_np = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    v1 = pahoe.asarray(v1_np, dtype=pahoe.float64, device=dev)
    for got, ref in (
        (pahoe.tril(m, k=1), np.tril(m_np, k=1)),
        (pahoe.triu(m, k=-1), np.triu(m_np, k=-1)),
        (pahoe.diagonal(m, offset=1), np.diagonal(m_np, offset=1)),
        (pahoe.diag(v1, k=-1), np.diag(v1_np, k=-1)),
        (pahoe.diag(m, k=0), np.diag(m_np, k=0)),
        (pahoe.eye(3, 4, k=1, dtype=pahoe.float64, device=dev), np.eye(3, 4, k=1)),
        (pahoe.arange(1.0, 5.0, 0.5, dtype=pahoe.float64, device=dev), np.arange(1.0, 5.0, 0.5)),
        (pahoe.full((2, 3), 2.5, dtype=pahoe.float64, device=dev), np.full((2, 3), 2.5)),
        (pahoe.zeros((2, 3), dtype=pahoe.float64, device=dev), np.zeros((2, 3))),
        (pahoe.ones((2, 3), dtype=pahoe.float64, device=dev), np.ones((2, 3))),
    ):
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=0, atol=0)


def test_device_stats_and_gpu_residency(dev, monkeypatch, capsys):
    if not _require_f64(dev):
        return
    rng = np.random.default_rng(4104)
    a_np = rng.normal(size=(4, 5)).astype(np.float64)
    b_np = rng.normal(size=(4, 5)).astype(np.float64)

    dev.reset_stats()
    initial = dev.stats()
    assert initial == pahoe.DeviceStats()
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    b = pahoe.asarray(b_np, dtype=pahoe.float64, device=dev)
    after_upload = dev.stats()
    assert after_upload.dispatches == 0
    assert after_upload.uploads == 2
    assert after_upload.upload_bytes == a_np.nbytes + b_np.nbytes
    assert after_upload.downloads == 0

    dev.reset_stats()
    y = (a + 1.25) * 2.0 - b / 3.0
    z = pahoe.where(y > 0.0, pahoe.sqrt(pahoe.abs(y)), 0.0)
    zt = pahoe.permute_dims(z, (1, 0))
    zb = pahoe.broadcast_to(zt, (3, 5, 4))
    zc = pahoe.concat([zb, zb], axis=0)
    red = pahoe.sum(zc, axis=0) + pahoe.mean(zc, axis=0)
    mean_axis1 = pahoe.mean(zc, axis=1)
    mx = pahoe.max(zc, axis=1)
    am = pahoe.argmax(zc, axis=1)
    pred = pahoe.logical_or(pahoe.isnan(zc), pahoe.isinf(zc))
    fin = pahoe.isfinite(zc)
    close = pahoe.isclose(zc, zc, rtol=1e-12, atol=1e-12)
    srt = pahoe.sort(zc, axis=-1)
    csum = pahoe.cumsum(zc, axis=0)
    q = pahoe.quantile(zc, 0.5, axis=1)
    final_arr = (red + pahoe.mean(q, axis=0).reshape((1, 4)) * 0.0)[0]
    mid = dev.stats()
    assert mid.uploads == 0 and mid.upload_bytes == 0
    assert mid.downloads == 0 and mid.download_bytes == 0
    assert mid.dispatches > 25
    # All intermediate results remain alive and GPU-resident; only the final row transfers.
    for arr in (y, z, zt, zb, zc, red, mean_axis1, mx, am, pred, fin, close, srt, csum, q, final_arr):
        assert isinstance(arr, pahoe.Array)
    assert final_arr.shape == (4,)
    assert final_arr.base is not None
    final_arr = final_arr.contiguous()

    dev.reset_stats()
    got = final_arr.to_numpy()
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 1 and st.download_bytes == got.nbytes
    assert st.dispatches == 0
    # Expected value via NumPy for the static-shape block.
    yy = (a_np + 1.25) * 2.0 - b_np / 3.0
    zz = np.where(yy > 0.0, np.sqrt(np.abs(yy)), 0.0)
    zzt = np.transpose(zz, (1, 0))
    zzb = np.broadcast_to(zzt, (3, 5, 4))
    zzc = np.concatenate([zzb, zzb], axis=0)
    np.testing.assert_allclose(
        got, (np.sum(zzc, axis=0) + np.mean(zzc, axis=0))[0], rtol=1e-10, atol=1e-10
    )
    # Only the final explicit download happened; red was never read back.
    assert red.shape == (5, 4)

    # Explicit sync is counted separately from transfers.
    sync_before = dev.stats().syncs
    dev.sync()
    assert dev.stats().syncs == sync_before + 1

    # Optional trace output exposes uploads, dispatches, and downloads.
    dev.reset_stats()
    monkeypatch.setenv("PAHOE_TRACE", "1")
    traced = pahoe.asarray(np.array([1.0, 2.0], np.float64), dtype=pahoe.float64, device=dev)
    _ = (traced + 1.0).to_numpy()
    monkeypatch.delenv("PAHOE_TRACE", raising=False)
    err = capsys.readouterr().err
    assert "[pahoe-trace] upload" in err
    assert "[pahoe-trace] dispatch" in err
    assert "[pahoe-trace] download" in err
    dev.reset_stats()

def _rankdata_f64_reference_row(row, method):
    out = np.full(row.shape, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(~np.isnan(row))
    values = row[valid_idx]
    if values.size == 0:
        return out
    if method == "ordinal":
        order = np.argsort(values, kind="stable")
        ranks = np.empty(values.size, dtype=np.float64)
        ranks[order] = np.arange(1, values.size + 1, dtype=np.float64)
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
        ranks = np.arange(1, uniq.size + 1, dtype=np.float64)
    out[valid_idx] = ranks[inverse]
    return out


def _rankdata_f64_reference(x_np, method, axis):
    if axis is None:
        return _rankdata_f64_reference_row(x_np.reshape(-1), method)
    moved = np.moveaxis(x_np, axis, -1)
    out = np.empty(moved.shape, dtype=np.float64)
    for idx in np.ndindex(moved.shape[:-1]):
        out[idx] = _rankdata_f64_reference_row(moved[idx], method)
    return np.moveaxis(out, -1, axis)


def test_float64_searchsorted_isin_rankdata(dev):
    if not _require_f64(dev):
        return
    a_np = np.array([-2.0, -1.0, 0.0, 2.0, 2.0, 5.0, np.inf, np.nan], dtype=np.float64)
    q_np = np.array([-5.0, -2.0, 0.0, 1.5, 2.0, 5.0, 6.0, np.inf, np.nan], dtype=np.float64)
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    q = pahoe.asarray(q_np, dtype=pahoe.float64, device=dev)
    for side in ("left", "right"):
        got = pahoe.searchsorted(a, q, side=side)
        assert got.dtype == pahoe.int32
        np.testing.assert_array_equal(got.to_numpy(), np.searchsorted(a_np, q_np, side=side))
        scalar = pahoe.searchsorted(a, 2.0, side=side)
        assert scalar.shape == () and scalar.dtype == pahoe.int32
        assert int(scalar.to_numpy()) == int(np.searchsorted(a_np, 2.0, side=side))
    np.testing.assert_array_equal(pahoe.searchsorted(a, 2.0, side="right").to_numpy(), np.searchsorted(a_np, 2.0, side="right"))
    empty = pahoe.asarray(np.empty((0,), dtype=np.float64), dtype=pahoe.float64, device=dev)
    np.testing.assert_array_equal(pahoe.searchsorted(empty, q).to_numpy(), np.zeros(q_np.shape, dtype=np.int32))

    # Permuted array + explicit sorter on GPU.
    perm = np.array([3, 0, 5, 1, 2, 4, 6, 7], dtype=np.int32)
    unordered_np = a_np[perm]
    sorter = np.argsort(unordered_np, kind="stable").astype(np.int32)
    unordered = pahoe.asarray(unordered_np, dtype=pahoe.float64, device=dev)
    s_arr = pahoe.asarray(sorter, device=dev)
    for side in ("left", "right"):
        got = pahoe.searchsorted(unordered, q, side=side, sorter=s_arr)
        ref = np.searchsorted(unordered_np, q_np, side=side, sorter=sorter)
        np.testing.assert_array_equal(got.to_numpy(), ref)
    # digitize goes through f64 searchsorted
    bins_np = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    bins = pahoe.asarray(bins_np, dtype=pahoe.float64, device=dev)
    dx_np = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, np.nan], dtype=np.float64)
    dx = pahoe.asarray(dx_np, dtype=pahoe.float64, device=dev)
    for right in (False, True):
        np.testing.assert_array_equal(
            pahoe.digitize(dx, bins, right=right).to_numpy(), np.digitize(dx_np, bins_np, right=right)
        )

    # isin / in1d including mixed float32/float64 promotion, -0/+0, NaN, and scalars.
    el_np = np.array([1.5, 2.0, 0.0, -0.0, np.nan, 7.0, -2.0], dtype=np.float64)
    te_np = np.array([2.0, 5.0, 0.0, np.nan], dtype=np.float64)
    el = pahoe.asarray(el_np, dtype=pahoe.float64, device=dev)
    te = pahoe.asarray(te_np, dtype=pahoe.float64, device=dev)
    for invert in (False, True):
        got = pahoe.isin(el, te, invert=invert)
        assert got.dtype == pahoe.bool_
        np.testing.assert_array_equal(got.to_numpy(), np.isin(el_np, te_np, invert=invert))
        np.testing.assert_array_equal(
            pahoe.in1d(el, te, invert=invert).to_numpy(), np.isin(el_np, te_np, invert=invert)
        )
    el32 = pahoe.asarray(np.array([2.0, 3.0], dtype=np.float32), device=dev)
    np.testing.assert_array_equal(pahoe.isin(el32, te).to_numpy(), np.array([True, False]))
    assert bool(pahoe.isin(np.float64(2.0), te).to_numpy()) is True
    assert bool(pahoe.isin(np.float64(3.0), te).to_numpy()) is False

    # rankdata: all methods, axes, NaN policies, dtype, and large-row GPU sort path.
    r_np = np.array(
        [
            [3.0, np.nan, 1.0, 2.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [5.0, 5.0, np.nan, 5.0, np.nan, 5.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        dtype=np.float64,
    )
    r = pahoe.asarray(r_np, dtype=pahoe.float64, device=dev)
    for method in ("average", "min", "max", "ordinal", "dense"):
        for axis in (None, 0, 1):
            got = pahoe.rankdata(r, method=method, axis=axis, nan_policy="omit")
            assert got.dtype == pahoe.float64
            ref = _rankdata_f64_reference(r_np, method, axis)
            np.testing.assert_allclose(got.to_numpy(), ref, rtol=0, atol=0, equal_nan=True)
            prop = pahoe.rankdata(r, method=method, axis=axis, nan_policy="propagate")
            assert prop.dtype == pahoe.float64
            expected_shape = (r_np.size,) if axis is None else r_np.shape
            assert prop.shape == expected_shape and np.isnan(prop.to_numpy()).all()
    good_np = np.array([[3.0, 1.0, 2.0, 2.0], [5.0, 5.0, 5.0, 1.0]], dtype=np.float64)
    good = pahoe.asarray(good_np, dtype=pahoe.float64, device=dev)
    for method in ("average", "min", "max", "ordinal", "dense"):
        for axis in (None, 0, 1):
            for policy in ("omit", "propagate"):
                got = pahoe.rankdata(good, method=method, axis=axis, nan_policy=policy)
                ref = _rankdata_f64_reference(good_np, method, axis)
                np.testing.assert_allclose(got.to_numpy(), ref, rtol=0, atol=0, equal_nan=True)
    empty = pahoe.asarray(np.empty((0,), dtype=np.float64), dtype=pahoe.float64, device=dev)
    assert pahoe.rankdata(empty).dtype == pahoe.float64 and pahoe.rankdata(empty).shape == (0,)

    # Large row count exercises float64 radix sorting inside rankdata.
    rng_large = np.random.default_rng(4106)
    big_np = rng_large.integers(-4, 5, size=(2, 1100)).astype(np.float64)
    big_np[0, 3] = np.nan
    big_np[1, 700] = np.nan
    big = pahoe.asarray(big_np, dtype=pahoe.float64, device=dev)
    for method in ("average", "dense", "ordinal"):
        got = pahoe.rankdata(big, method=method, axis=1, nan_policy="omit")
        ref = _rankdata_f64_reference(big_np, method, 1)
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=0, atol=0, equal_nan=True)

    # Residency: all search/rank kernels stay on GPU between transfer boundaries.
    dev.reset_stats()
    ss = pahoe.searchsorted(a, q)
    ii = pahoe.isin(el, te)
    rr = pahoe.rankdata(r, method="average", axis=1, nan_policy="omit")
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0 and st.dispatches > 0
    assert ss.shape == q.shape and ii.shape == el.shape and rr.shape == r.shape


def test_float64_cbrt_and_activations(dev):
    if not _require_f64(dev):
        return
    cbrt_np = np.array(
        [
            -1e308, -1e300, -64.0, -27.0, -2.5, -1.0, -1e-315, -1e-320, -0.0,
            0.0, 1e-320, 1e-315, 1.0, 2.5, 27.0, 64.0, 1e300, 1e308,
            np.inf, -np.inf, np.nan,
        ],
        dtype=np.float64,
    )
    cbrt_arr = pahoe.asarray(cbrt_np, dtype=pahoe.float64, device=dev)
    cbrt_got = pahoe.cbrt(cbrt_arr)
    assert cbrt_got.dtype == pahoe.float64
    cbrt_out = cbrt_got.to_numpy()
    # Skip subnormal elements only if backend flushes subnormals? Check exact parity first:
    np.testing.assert_allclose(cbrt_out, np.cbrt(cbrt_np), rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_array_equal(np.signbit(cbrt_out[:-1]), np.signbit(np.cbrt(cbrt_np)[:-1]))
    np.testing.assert_allclose(np.cbrt(cbrt_arr).to_numpy(), np.cbrt(cbrt_np), rtol=1e-13, atol=1e-13, equal_nan=True)

    act_np = np.array(
        [-1000.0, -50.0, -2.5, -0.5, 0.0, 0.5, 2.5, 50.0, 1000.0, np.inf, -np.inf, np.nan],
        dtype=np.float64,
    )
    act_arr = pahoe.asarray(act_np, dtype=pahoe.float64, device=dev)
    sig_ref = np.where(
        np.isnan(act_np),
        np.nan,
        np.where(
            act_np >= 0.0,
            1.0 / (1.0 + np.exp(-np.clip(act_np, -709.0, 709.0))),
            np.exp(np.clip(act_np, -709.0, 709.0)) / (1.0 + np.exp(np.clip(act_np, -709.0, 709.0))),
        ),
    )
    sig_ref = np.where(act_np == -np.inf, 0.0, np.where(act_np == np.inf, 1.0, sig_ref))
    silu_ref = np.where(
        np.isnan(act_np),
        np.nan,
        np.where(np.isinf(act_np), np.where(act_np > 0.0, np.inf, 0.0), act_np * sig_ref),
    )
    c_arg = np.sqrt(2.0 / np.pi) * (act_np + 0.044715 * act_np ** 3)
    gelu_ref = np.where(
        np.isnan(act_np),
        np.nan,
        np.where(np.isinf(act_np), np.where(act_np > 0.0, np.inf, 0.0), 0.5 * act_np * (1.0 + np.tanh(c_arg))),
    )
    for fn, ref in (
        (pahoe.sigmoid, sig_ref),
        (pahoe.silu, silu_ref),
        (pahoe.gelu, gelu_ref),
    ):
        got = fn(act_arr)
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Inverse hyperbolic ufunc aliases on float64.
    u_np = np.array([-0.75, -0.25, 0.0, 0.25, 0.75], dtype=np.float64)
    u_arr = pahoe.asarray(u_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(np.arcsinh(u_arr).to_numpy(), np.arcsinh(u_np), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.arctanh(u_arr).to_numpy(), np.arctanh(u_np), rtol=1e-12, atol=1e-12)
    c_np = np.array([1.0, 1.25, 2.5, 10.0], dtype=np.float64)
    c_arr = pahoe.asarray(c_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_allclose(np.arccosh(c_arr).to_numpy(), np.arccosh(c_np), rtol=1e-12, atol=1e-12)


def test_complex128_gpu_ops_and_residency(dev):
    if not _require_f64(dev):
        return
    rng = np.random.default_rng(4107)
    z_np = (rng.normal(size=(2, 3, 5)) + 1j * rng.normal(size=(2, 3, 5))).astype(np.complex128)
    z = pahoe.asarray(z_np, dtype=pahoe.complex128, device=dev)

    # Non-power-of-two shape + real/imag/conj/angle/permute/broadcast/cast.
    np.testing.assert_allclose(pahoe.real(z).to_numpy(), z_np.real, rtol=0, atol=0)
    np.testing.assert_allclose(pahoe.imag(z).to_numpy(), z_np.imag, rtol=0, atol=0)
    np.testing.assert_allclose(pahoe.conj(z).to_numpy(), np.conj(z_np), rtol=0, atol=0)
    np.testing.assert_allclose(pahoe.angle(z).to_numpy(), np.angle(z_np), rtol=1e-13, atol=1e-13)

    # angle on float64 including signed zero, inf, and NaN.
    rf_np = np.array([-np.inf, -2.5, -0.0, 0.0, 2.5, np.inf, np.nan], dtype=np.float64)
    rf = pahoe.asarray(rf_np, dtype=pahoe.float64, device=dev)
    ang_rf = pahoe.angle(rf)
    assert ang_rf.dtype == pahoe.float64
    np.testing.assert_allclose(ang_rf.to_numpy(), np.angle(rf_np), rtol=1e-13, atol=1e-13, equal_nan=True)

    # Casts complex64 <-> complex128 preserve imaginary part (including empty).
    z64 = pahoe.astype(z, pahoe.complex64)
    assert z64.dtype == pahoe.complex64
    np.testing.assert_allclose(z64.to_numpy(), z_np.astype(np.complex64), rtol=1e-6, atol=1e-6)
    z128_rt = pahoe.astype(z64, pahoe.complex128)
    assert z128_rt.dtype == pahoe.complex128
    np.testing.assert_allclose(z128_rt.to_numpy(), z_np.astype(np.complex64).astype(np.complex128), rtol=0, atol=0)
    empty_c64 = pahoe.asarray(np.empty((0,), dtype=np.complex64), dtype=pahoe.complex64, device=dev)
    empty_c128 = pahoe.astype(empty_c64, pahoe.complex128)
    assert empty_c128.dtype == pahoe.complex128 and empty_c128.shape == (0,)
    assert pahoe.imag(empty_c128).dtype == pahoe.float64 and pahoe.imag(empty_c128).shape == (0,)

    # permute_dims / transpose / broadcast_to on complex128.
    zt = pahoe.permute_dims(z, (2, 0, 1))
    assert zt.dtype == pahoe.complex128
    np.testing.assert_allclose(zt.to_numpy(), np.transpose(z_np, (2, 0, 1)), rtol=0, atol=0)
    np.testing.assert_allclose(pahoe.transpose(z).to_numpy(), np.transpose(z_np), rtol=0, atol=0)
    row_np = z_np[:1, :, :1]
    row = pahoe.asarray(row_np, dtype=pahoe.complex128, device=dev)
    zb = pahoe.broadcast_to(row, (2, 3, 5))
    assert zb.dtype == pahoe.complex128
    np.testing.assert_allclose(zb.to_numpy(), np.broadcast_to(row_np, (2, 3, 5)), rtol=0, atol=0)

    # isclose / allclose on complex128 including inf/NaN semantics & mixed complex64/float64.
    ca_np = np.array(
        [
            1 + 2j,
            1 + 2j,
            complex(np.inf, 0),
            complex(np.inf, 1),
            complex(np.inf, np.nan),
            complex(np.nan, 0),
            complex(np.nan, 0),
            complex(-np.inf, 0),
        ],
        dtype=np.complex128,
    )
    cb_np = np.array(
        [
            1 + 2j,
            1 + 2.00001j,
            complex(np.inf, 0),
            complex(np.inf, 2),
            complex(np.inf, np.nan),
            complex(np.nan, 1),
            complex(0, np.nan),
            complex(np.inf, 0),
        ],
        dtype=np.complex128,
    )
    ca = pahoe.asarray(ca_np, dtype=pahoe.complex128, device=dev)
    cb = pahoe.asarray(cb_np, dtype=pahoe.complex128, device=dev)
    for eq_nan in (False, True):
        got = pahoe.isclose(ca, cb, equal_nan=eq_nan)
        assert got.dtype == pahoe.bool_
        np.testing.assert_array_equal(got.to_numpy(), np.isclose(ca_np, cb_np, equal_nan=eq_nan))
        assert pahoe.allclose(ca, cb, equal_nan=eq_nan) is bool(np.allclose(ca_np, cb_np, equal_nan=eq_nan))

    # Broadcasting & mixed complex64 + float64 promotion to complex128.
    mix_c_np = np.array([1.0 + 0.0j, 2.0 + 1e-12j], dtype=np.complex64)
    mix_f_np = np.array([1.0, 2.0], dtype=np.float64)
    mix_c = pahoe.asarray(mix_c_np, dtype=pahoe.complex64, device=dev)
    mix_f = pahoe.asarray(mix_f_np, dtype=pahoe.float64, device=dev)
    np.testing.assert_array_equal(
        pahoe.isclose(mix_c, mix_f, rtol=1e-9, atol=1e-9).to_numpy(),
        np.isclose(mix_c_np, mix_f_np, rtol=1e-9, atol=1e-9),
    )

    # Zero-transfer GPU residency across the entire composed complex128 + new float64 pipeline.
    dev.reset_stats()
    r_part = pahoe.cbrt(pahoe.real(z))
    i_part = pahoe.gelu(pahoe.imag(z))
    a_part = pahoe.silu(pahoe.sigmoid(pahoe.angle(z)))
    z_t = pahoe.permute_dims(z, (2, 0, 1))
    z_b = pahoe.broadcast_to(row, (2, 3, 5))
    z_round = pahoe.astype(pahoe.astype(z, pahoe.complex64), pahoe.complex128)
    ic = pahoe.isclose(z, z_round, rtol=1e-5, atol=1e-5)
    ic2 = pahoe.isclose(mix_c, mix_f, rtol=1e-9, atol=1e-9)
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
    assert r_part.shape == z.shape and i_part.shape == z.shape and a_part.shape == z.shape
    assert z_t.shape == (5, 2, 3) and z_b.shape == z.shape and ic.shape == z.shape and ic2.shape == (2,)


def test_float64_linspace_calculus_and_histogram(dev):
    if not _require_f64(dev):
        return
    # 1. linspace (float64) with exact endpoints.
    for num in (0, 1, 2, 11, 100):
        got = pahoe.linspace(0.0, 0.3, num, dtype=pahoe.float64, device=dev)
        assert got.dtype == pahoe.float64 and got.shape == (num,)
        ref = np.linspace(0.0, 0.3, num, dtype=np.float64)
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-13, atol=1e-13)
        if num >= 1:
            assert float(got.to_numpy()[0]) == float(ref[0])
        if num >= 2:
            assert float(got.to_numpy()[-1]) == 0.3

    # 2. diff (float64), including GPU 1-element prepend/append preserving full precision.
    rng = np.random.default_rng(4108)
    x_np = rng.normal(size=(3, 9)).astype(np.float64)
    x = pahoe.asarray(x_np, dtype=pahoe.float64, device=dev)
    for n in (0, 1, 2):
        for ax in (0, 1, None):
            if n == 0:
                ref = x_np.copy()
            elif ax is None:
                ref = np.diff(x_np.ravel(), n=n)
            else:
                ref = np.diff(x_np, n=n, axis=ax)
            got = pahoe.diff(x, n=n, axis=ax)
            assert got.dtype == pahoe.float64
            np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-13, atol=1e-13)
    pre_val = 2.1234567890123
    pre_gpu = pahoe.asarray(np.array(pre_val, dtype=np.float64), dtype=pahoe.float64, device=dev)
    got_pre = pahoe.diff(x, axis=1, prepend=pre_gpu)
    assert got_pre.dtype == pahoe.float64
    np.testing.assert_allclose(
        got_pre.to_numpy(),
        np.diff(np.concatenate([np.full((3, 1), pre_val, np.float64), x_np], axis=1), axis=1),
        rtol=1e-13,
        atol=1e-13,
    )
    app_np = rng.normal(size=(1, 9)).astype(np.float64)
    got_app = pahoe.diff(x, axis=0, append=pahoe.asarray(app_np, dtype=pahoe.float64, device=dev))
    assert got_app.dtype == pahoe.float64
    np.testing.assert_allclose(
        got_app.to_numpy(),
        np.diff(np.concatenate([x_np, app_np], axis=0), axis=0),
        rtol=1e-13,
        atol=1e-13,
    )

    # 3. gradient (float64): uniform + nonuniform coordinates, edge_order 1 and 2.
    f1_np = rng.normal(size=10).astype(np.float64)
    c1_np = np.array([0.0, 0.25, 0.9, 1.8, 3.1, 4.7, 6.0, 7.2, 9.5, 12.0], dtype=np.float64)
    f2_np = rng.normal(size=(4, 5)).astype(np.float64)
    cy_np = np.array([0.0, 0.6, 2.1, 4.5], dtype=np.float64)
    cx_np = np.array([0.0, 0.4, 1.5, 3.3, 6.2], dtype=np.float64)
    f1 = pahoe.asarray(f1_np, dtype=pahoe.float64, device=dev)
    c1 = pahoe.asarray(c1_np, dtype=pahoe.float64, device=dev)
    f2 = pahoe.asarray(f2_np, dtype=pahoe.float64, device=dev)
    cy = pahoe.asarray(cy_np, dtype=pahoe.float64, device=dev)
    cx = pahoe.asarray(cx_np, dtype=pahoe.float64, device=dev)
    for eo in (1, 2):
        g_uni = pahoe.gradient(f1, 0.5, edge_order=eo)
        assert g_uni.dtype == pahoe.float64
        np.testing.assert_allclose(g_uni.to_numpy(), np.gradient(f1_np, 0.5, edge_order=eo), rtol=1e-12, atol=1e-12)
        g_nu = pahoe.gradient(f1, c1, edge_order=eo)
        assert g_nu.dtype == pahoe.float64
        np.testing.assert_allclose(g_nu.to_numpy(), np.gradient(f1_np, c1_np, edge_order=eo), rtol=1e-12, atol=1e-12)
        g2 = pahoe.gradient(f2, cy, cx, edge_order=eo)
        r2 = np.gradient(f2_np, cy_np, cx_np, edge_order=eo)
        for gg, rr in zip(g2, r2):
            assert gg.dtype == pahoe.float64
            np.testing.assert_allclose(gg.to_numpy(), rr, rtol=1e-12, atol=1e-12)

    # 4. trapezoid & cumulative_trapezoid (float64), uniform + nonuniform + axis=0 + empty.
    y_np = rng.normal(size=(4, 7)).astype(np.float64)
    y = pahoe.asarray(y_np, dtype=pahoe.float64, device=dev)
    for ax in (0, 1):
        tr_u = pahoe.trapezoid(y, dx=0.25, axis=ax)
        assert tr_u.dtype == pahoe.float64
        np.testing.assert_allclose(tr_u.to_numpy(), np.trapezoid(y_np, dx=0.25, axis=ax), rtol=1e-12, atol=1e-12)
        coord_np = np.cumsum(np.arange(1, y_np.shape[ax] + 1, dtype=np.float64) * 0.3)
        coord = pahoe.asarray(coord_np, dtype=pahoe.float64, device=dev)
        tr_nu = pahoe.trapezoid(y, x=coord, axis=ax)
        assert tr_nu.dtype == pahoe.float64
        np.testing.assert_allclose(tr_nu.to_numpy(), np.trapezoid(y_np, x=coord_np, axis=ax), rtol=1e-12, atol=1e-12)

        ym = np.moveaxis(y_np, ax, -1)
        dx_arr = np.diff(coord_np)
        seg_ref = np.cumsum((ym[..., :-1] + ym[..., 1:]) * 0.5 * dx_arr, axis=-1)
        ct = pahoe.cumulative_trapezoid(y, x=coord, axis=ax)
        assert ct.dtype == pahoe.float64
        np.testing.assert_allclose(ct.to_numpy(), np.moveaxis(seg_ref, -1, ax), rtol=1e-12, atol=1e-12)
        ct0 = pahoe.cumulative_trapezoid(y, x=coord, axis=ax, initial=0.0)
        assert ct0.dtype == pahoe.float64 and ct0.shape == y_np.shape
        init_ref = np.concatenate([np.zeros(ym.shape[:-1] + (1,), dtype=np.float64), seg_ref], axis=-1)
        np.testing.assert_allclose(ct0.to_numpy(), np.moveaxis(init_ref, -1, ax), rtol=1e-12, atol=1e-12)
    empty_t = pahoe.trapezoid(pahoe.asarray(np.empty((2, 0), dtype=np.float64), dtype=pahoe.float64, device=dev), axis=1)
    assert empty_t.dtype == pahoe.float64 and empty_t.shape == (2,)
    np.testing.assert_array_equal(empty_t.to_numpy(), np.zeros(2, dtype=np.float64))

    # 5. histogram (float64): int bins, explicit nonuniform edges, NaN, out-of-range weights, density.
    h_np = np.array([-5.0, 0.0, 0.1, 0.5, 0.5, 1.0, 2.0, 3.0, 3.5, 10.0, np.nan], dtype=np.float64)
    w_np = np.array([np.nan, 1.5, 2.0, 0.5, 3.25, 4.0, 1.0, 2.5, 0.75, 99.0, 5.0], dtype=np.float64)
    w_fin_np = np.array([7.0, 1.5, 2.0, 0.5, 3.25, 4.0, 1.0, 2.5, 0.75, 99.0, 5.0], dtype=np.float64)
    h_arr = pahoe.asarray(h_np, dtype=pahoe.float64, device=dev)
    w_arr = pahoe.asarray(w_np, dtype=pahoe.float64, device=dev)
    w_fin_arr = pahoe.asarray(w_fin_np, dtype=pahoe.float64, device=dev)
    edge_np = np.array([0.0, 0.5, 1.5, 3.5], dtype=np.float64)
    edge_arr = pahoe.asarray(edge_np, dtype=pahoe.float64, device=dev)

    for kw in (
        {"bins": 5, "range": (0.0, 3.5)},
        {"bins": 5, "range": (0.0, 3.5), "density": True},
        {"bins": 5, "range": (0.0, 3.5), "weights": w_arr},
        {"bins": 5, "range": (0.0, 3.5), "weights": w_arr, "density": True},
        {"bins": edge_arr},
        {"bins": edge_arr, "density": True},
        {"bins": edge_arr, "weights": w_fin_arr},
        {"bins": edge_arr, "weights": w_fin_arr, "density": True},
    ):
        def _to_np(k, v):
            if k == "bins" and isinstance(v, pahoe.Array):
                return edge_np
            if k == "weights":
                return w_np if v is w_arr else w_fin_np
            return v

        np_kw = {k: _to_np(k, v) for k, v in kw.items()}
        got_h, got_e = pahoe.histogram(h_arr, **kw)
        ref_h, ref_e = np.histogram(h_np, **np_kw)
        assert got_e.dtype == pahoe.float64
        np.testing.assert_allclose(got_e.to_numpy(), ref_e, rtol=1e-13, atol=1e-13)
        if kw.get("density") or kw.get("weights") is not None:
            assert got_h.dtype == pahoe.float64
            np.testing.assert_allclose(got_h.to_numpy(), ref_h, rtol=1e-12, atol=1e-12)
        else:
            assert got_h.dtype == pahoe.int32
            np.testing.assert_array_equal(got_h.to_numpy(), ref_h.astype(np.int32))

    # Explicit edges with out-of-range NaN weight: in-range bins must not be poisoned.
    # (NumPy's un-ranged cumsum path lets an out-of-range NaN weight poison all bins.)
    w_inrange_ref = np.where((h_np >= edge_np[0]) & (h_np <= edge_np[-1]), w_np, 0.0)
    for density in (False, True):
        got_h, _ = pahoe.histogram(h_arr, bins=edge_arr, weights=w_arr, density=density)
        ref_h, _ = np.histogram(h_np, bins=edge_np, weights=w_inrange_ref, density=density)
        assert got_h.dtype == pahoe.float64
        np.testing.assert_allclose(got_h.to_numpy(), ref_h, rtol=1e-12, atol=1e-12)

    # range=None on finite float64 input.
    fin_np = rng.normal(size=50).astype(np.float64)
    fin_arr = pahoe.asarray(fin_np, dtype=pahoe.float64, device=dev)
    gh, ge = pahoe.histogram(fin_arr, bins=8)
    rh, re = np.histogram(fin_np, bins=8)
    np.testing.assert_array_equal(gh.to_numpy(), rh.astype(np.int32))
    np.testing.assert_allclose(ge.to_numpy(), re, rtol=1e-13, atol=1e-13)

    # Empty input and non-monotonic bins.
    eh, ee = pahoe.histogram(pahoe.asarray(np.empty((0,), dtype=np.float64), dtype=pahoe.float64, device=dev), bins=4)
    assert eh.dtype == pahoe.int32 and ee.dtype == pahoe.float64
    np.testing.assert_array_equal(eh.to_numpy(), np.zeros(4, dtype=np.int32))
    with pytest.raises(ValueError, match="monotonically"):
        pahoe.histogram(h_arr, bins=pahoe.asarray(edge_np[::-1], dtype=pahoe.float64, device=dev))

    # 6. Zero-transfer GPU residency across the entire composed float64 pipeline.
    dev.reset_stats()
    ls = pahoe.linspace(0.0, 1.0, 10, dtype=pahoe.float64, device=dev)
    df = pahoe.diff(ls, prepend=pre_gpu)
    gr = pahoe.gradient(ls, c1, edge_order=2)
    tr = pahoe.trapezoid(gr, x=c1)
    ct_r = pahoe.cumulative_trapezoid(gr, x=c1, initial=0.0)
    hw, hew = pahoe.histogram(h_arr, bins=5, range=(0.0, 3.5), weights=w_arr, density=True)
    hu, heu = pahoe.histogram(h_arr, bins=5, range=(0.0, 3.5))
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
    assert df.shape == (10,) and tr.shape == () and ct_r.shape == (10,)
    assert hw.shape == (5,) and hew.shape == (6,) and hu.shape == (5,) and heu.shape == (6,)

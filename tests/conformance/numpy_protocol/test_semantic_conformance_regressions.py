"""Semantic-conformance regressions found by differential NumPy auditing.

Covers scalar/bool promotion, reductions (complex/0-D/where/correction),
sorting/quantiles, shape/manipulation edge cases, histogram/linalg/FFT fixes,
and the NEP-13 staging paths used for NumPy-exact dtype edge semantics.
"""

from __future__ import annotations

import warnings

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _eq(got, ref, *, rtol=1e-5, atol=1e-5):
    if isinstance(got, pahoe.Array):
        got = got.to_numpy()
    if isinstance(ref, (tuple, list)):
        assert isinstance(got, (tuple, list)) and len(got) == len(ref)
        for g, r in zip(got, ref):
            _eq(g, r, rtol=rtol, atol=atol)
        return
    ref = np.asarray(ref)
    got = np.asarray(got)
    assert got.shape == ref.shape
    if ref.dtype.kind in "fc":
        np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol, equal_nan=True)
    else:
        np.testing.assert_array_equal(got, ref)


def test_scalar_promotion_strong_numpy_scalars_and_bool_values(dev):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = pahoe.asarray(np.array([True, False, True]), device=dev)
        assert np.add(z, 2).dtype == np.int64
        _eq(np.add(z, 2), np.add(z.to_numpy(), 2))
        _eq(np.subtract(z, 2), np.subtract(z.to_numpy(), 2))
        _eq(z + 2, np.array([3, 2, 3], dtype=np.int32))
        _eq(z - 2, np.array([-1, -2, -1], dtype=np.int32))
        # NumPy scalar types are strong, Python literals remain Array-API weak.
        f32 = pahoe.asarray(np.array([1.0, 2.0], dtype=np.float32), device=dev)
        i32 = pahoe.asarray(np.array([1, 2], dtype=np.int32), device=dev)
        assert np.add(f32, np.float64(1.25)).dtype == np.float64
        # Documented Array API split: integer + float32 (even np.int64 scalar) stays float32.
        assert np.add(f32, np.int64(2)).dtype == np.float32
        assert np.add(i32, np.float32(2.5)).dtype == np.float32
        assert np.add(f32, 1.25).dtype == np.float32
        # Huge Python float scalar with float32 wraps to inf, not OverflowError.
        _eq(np.add(f32, 1e40), np.add(f32.to_numpy(), 1e40))


def test_bool_ufunc_parity_and_integer_reciprocal(dev):
    b = pahoe.asarray(np.array([True, False, True]), device=dev)
    b_np = b.to_numpy()
    assert np.abs(b).dtype == np.bool_
    _eq(np.abs(b), np.abs(b_np))
    assert np.square(b).dtype == np.int8
    _eq(np.square(b), np.square(b_np))
    assert np.left_shift(b, b).dtype == np.int8
    _eq(np.left_shift(b, b), np.left_shift(b_np, b_np))
    assert np.floor_divide(b, b).dtype == np.int8
    _eq(np.floor_divide(b, b), np.floor_divide(b_np, b_np))
    assert np.conj(b).dtype == np.int8
    _eq(np.conj(b), np.conj(b_np))
    for uf in (np.negative, np.positive, np.sign):
        with pytest.raises(TypeError):
            uf(b)
    assert np.bitwise_count(b).dtype == np.uint8
    _eq(np.bitwise_count(b), np.bitwise_count(b_np))
    # np.reciprocal keeps NumPy integer reciprocal semantics (NEP-13 staged);
    # the Array API pahoe.reciprocal(int) stays float32 per Array API tests.
    ii_np = np.array([2, -2, 1, -1, 0, 5], dtype=np.int32)
    ii = pahoe.asarray(ii_np, device=dev)
    assert np.reciprocal(ii).dtype == np.int32
    _eq(np.reciprocal(ii), np.reciprocal(ii_np))
    assert pahoe.reciprocal(ii).dtype == np.float32
    assert np.reciprocal(b).dtype == np.int8
    _eq(np.reciprocal(b), np.reciprocal(b_np))


def test_integer_power_negative_exponent_and_reciprocal_specials(dev):
    a = pahoe.asarray(np.array([2, -2, 1], dtype=np.int32), device=dev)
    ex = pahoe.asarray(np.array([-1, 2, 0], dtype=np.int32), device=dev)
    with pytest.raises(ValueError, match="negative integer powers"):
        np.power(a, ex)
    with pytest.raises(ValueError, match="negative integer powers"):
        np.power(a, -1)
    # Array operator path with non-negative exponent stays zero-download.
    dev.reset_stats()
    _ = a ** pahoe.asarray(np.array([2, 3, 0], dtype=np.int32), device=dev)
    assert dev.stats().downloads == 0
    x = pahoe.asarray(np.array([-np.inf, -0.0, 0.0, np.inf, np.nan], dtype=np.float64), device=dev)
    got = np.reciprocal(x).to_numpy()
    ref = np.reciprocal(x.to_numpy())
    np.testing.assert_array_equal(got, ref)
    assert np.array_equal(np.signbit(got), np.signbit(ref))


def test_integer_unary_numpy_promotion_and_acosh_domain(dev):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        i32 = pahoe.asarray(np.array([-2**31, -1, 1, 2, 2**31 - 1], dtype=np.int32), device=dev)
        f_dt = np.float64 if dev.info().has_float64 else np.float32
        assert np.exp(i32).dtype == f_dt
        assert np.sin(i32).dtype == f_dt
        _eq(np.acosh(i32), np.acosh(i32.to_numpy()), rtol=1e-10, atol=1e-10)
        if dev.info().has_float64:
            u32_np = np.array([2**32 - 1], dtype=np.uint32)
            u32 = pahoe.asarray(u32_np, device=dev)
            # float64 promotion preserves the exact uint32 argument for sin().
            np.testing.assert_allclose(np.sin(u32).to_numpy(), np.sin(u32_np), rtol=1e-12, atol=1e-12)
        f32_neg = pahoe.asarray(np.array([-2e9, 1.0, 1e20], dtype=np.float32), device=dev)
        _eq(np.acosh(f32_neg), np.acosh(f32_neg.to_numpy()), rtol=2e-5, atol=1e-6)


def test_vdot_complex_conjugation_and_shape(dev):
    z_np = np.array([1 + 2j, 3 - 1j], dtype=np.complex64)
    z = pahoe.asarray(z_np, device=dev)
    _eq(np.vdot(z, z), np.vdot(z_np, z_np), rtol=1e-5, atol=1e-5)
    m_np = np.array([[1 + 2j, 2 - 1j], [0 + 3j, 4 + 0j]], dtype=np.complex64)
    m = pahoe.asarray(m_np, device=dev)
    _eq(np.vdot(m, m), np.vdot(m_np, m_np), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        np.vdot(m, z[:2])
    with pytest.raises(ValueError):
        np.vdot(np.float32(2.0), z)


def test_matmul_empty_inner_and_complex_vdot(dev):
    e = pahoe.asarray(np.zeros((0,), dtype=np.float32), device=dev)
    assert np.matmul(e, e).shape == ()
    assert (e @ e).shape == ()
    m = pahoe.asarray(np.array([[1.0, 2.0]], dtype=np.float32), device=dev)
    z = pahoe.asarray(np.zeros((0, 2), dtype=np.float32), device=dev)
    assert np.matmul(m, pahoe.asarray(np.zeros((2, 0), dtype=np.float32), device=dev)).shape == (1, 0)
    assert np.matmul(z, m.T).shape == (0, 1)


def test_complex_var_std_and_nan_reductions(dev):
    x_np = np.array([[1 + 2j, 3 - 1j, 2 + 0.5j], [np.nan + 1j, 3 + 0j, 4 - 2j]], dtype=np.complex64)
    x = pahoe.asarray(x_np, device=dev)
    for fn in (np.var, np.std):
        for axis in (None, 0, 1):
            got = fn(x, axis=axis)
            ref = fn(x_np, axis=axis)
            assert got.dtype == ref.dtype
            _eq(got, ref, rtol=1e-5, atol=1e-5)
    for kw in ({"ddof": 1}, {"correction": 1.5}):
        _eq(np.var(x[0], **kw), np.var(x_np[0], **kw), rtol=1e-5, atol=1e-5)
    got_dt = np.var(x[0], dtype=np.complex64)
    assert got_dt.dtype == np.complex64
    _eq(got_dt, np.var(x_np[0], dtype=np.complex64), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="simultaneously"):
        np.var(x[0], ddof=1, correction=1)
    # ddof/correction >= N produce inf (matching NumPy's clamped denominator).
    v = pahoe.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=dev)
    _eq(np.var(v, ddof=5), np.var(v.to_numpy(), ddof=5))
    _eq(np.std(v, ddof=5), np.std(v.to_numpy(), ddof=5))
    for fn in (np.nanmean, np.nanvar, np.nanstd, np.nansum, np.nanprod, np.nanmax, np.nanmin):
        for axis in (None, 0, 1):
            got = fn(x, axis=axis)
            ref = fn(x_np, axis=axis)
            assert got.dtype == ref.dtype
            _eq(got, ref, rtol=2e-5, atol=2e-5)
    # Complex ordering/logical ops take the documented staged NumPy path.
    a = pahoe.asarray(np.array([1 + 2j, 1 + 1j, -3 + 1j], dtype=np.complex64), device=dev)
    b = pahoe.asarray(np.array([1 + 1j, -3 + 2j, -3 + 1j], dtype=np.complex64), device=dev)
    _eq(np.maximum(a, b), np.maximum(a.to_numpy(), b.to_numpy()))
    _eq(np.less(a, b), np.less(a.to_numpy(), b.to_numpy()))
    _eq(np.logical_and(a, b), np.logical_and(a.to_numpy(), b.to_numpy()))
    _eq(np.max(a), np.max(a.to_numpy()))
    _eq(np.argmax(a), np.argmax(a.to_numpy()))


def test_zero_dim_reduction_axis_rules(dev):
    z = pahoe.asarray(np.array(5.0, dtype=np.float32), device=dev)
    for fn in (np.sum, np.prod, np.max, np.min, np.all, np.any, np.argmax, np.argmin):
        for axis in (0, -1):
            got = fn(z, axis=axis)
            assert got.shape == ()
            _eq(got, fn(np.array(5.0, dtype=np.float32), axis=axis))
    for fn in (np.mean, np.var, np.std):
        for axis in (0, -1):
            with pytest.raises(np.exceptions.AxisError):
                fn(z, axis=axis)


def test_shape_manip_edge_cases(dev):
    a_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = pahoe.asarray(a_np, device=dev)
    # Negative and float split points match NumPy.
    for sec in ([-2], [-1], [1, -1], [-1, 1]):
        _eq([p.shape for p in np.split(a, sec)], [p.shape for p in np.split(a_np, sec)])
        for g, r in zip(np.split(a, sec), np.split(a_np, sec)):
            _eq(g, r)
    x5_np = np.arange(5, dtype=np.float32)
    x5 = pahoe.asarray(x5_np, device=dev)
    _eq([q for q in np.split(x5, 2.5)], np.split(x5_np, 2.5))
    _eq([q for q in np.array_split(x5, 2.5)], np.array_split(x5_np, 2.5))
    with pytest.raises(ValueError):
        np.split(x5, 2.0)
    # roll tuple/list shifts with scalar/None axis.
    for shift, axis in [((1, 2), None), ([1, -1], None), ((1, 2), 0), ((1, 2), 1)]:
        _eq(np.roll(a, shift, axis=axis), np.roll(a_np, shift, axis=axis))
    # sparse meshgrid, ravel order, stack axis=None, tuple returns.
    mg = np.meshgrid(x5, pahoe.asarray(np.arange(4, dtype=np.float32), device=dev), sparse=True)
    ref_mg = np.meshgrid(x5_np, np.arange(4, dtype=np.float32), sparse=True)
    _eq([g.shape for g in mg], [r.shape for r in ref_mg])
    for g, r in zip(mg, ref_mg):
        _eq(g, r)
    _eq(np.ravel(a.T, order="F"), np.ravel(a_np.T, order="F"))
    with pytest.raises(TypeError):
        np.stack([a, a], axis=None)
    _eq(np.atleast_1d(pahoe.asarray(np.float32(1.0), device=dev), a), np.atleast_1d(np.float32(1.0), a_np))
    assert isinstance(np.atleast_2d(a, a), tuple)
    grad = np.gradient(a)
    ref_grad = np.gradient(a_np)
    assert isinstance(grad, tuple)
    _eq(grad, ref_grad)
    # diff/cumulative edge validation and prepend dtype promotion.
    _eq(np.diff(a, n=0, axis=None), np.diff(a_np, n=0, axis=None))
    with pytest.raises(TypeError):
        np.diff(a, axis=None)
    with pytest.raises(ValueError):
        np.diff(a, n=-1, axis=None)
    _eq(np.diff(a[:1], prepend=0.0), np.diff(a_np[:1], prepend=0.0), rtol=1e-5, atol=1e-5)
    assert np.diff(a[:1], prepend=0.0).dtype == np.float64 if dev.info().has_float64 else np.float32
    with pytest.raises(ValueError):
        np.cumulative_sum(a, axis=None)
    with pytest.raises(ValueError):
        np.cumulative_prod(a, axis=None)


def test_sort_quantile_histogram_semantics(dev):
    arr_np = np.array([3.0, np.nan, -1.0, 0.0, -0.0, np.inf, -np.inf, 2.0, np.nan], dtype=np.float32)
    arr = pahoe.asarray(arr_np, device=dev)
    # NumPy keeps NaNs at the end for descending sort.
    desc = pahoe.sort(arr, descending=True).to_numpy()
    assert np.isnan(desc[-2:]).all()
    np.testing.assert_array_equal(desc[:-2], np.array([np.inf, 3.0, 2.0, 0.0, -0.0, -1.0, -np.inf], dtype=np.float32))
    # stable argsort preserves original order for equal signed zeros and NaNs.
    z_np = np.array([0.0, -0.0, 0.0, -0.0], dtype=np.float32)
    z = pahoe.asarray(z_np, device=dev)
    np.testing.assert_array_equal(np.argsort(z, stable=True).to_numpy(), np.argsort(z_np, kind="stable"))
    # All Hyndman-Fan quantile methods and NEP-18 dtype promotion.
    x_np = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    x = pahoe.asarray(x_np, device=dev)
    methods = (
        "linear", "lower", "higher", "midpoint", "nearest",
        "inverted_cdf", "averaged_inverted_cdf", "closest_observation",
        "interpolated_inverted_cdf", "hazen", "weibull",
        "median_unbiased", "normal_unbiased",
    )
    for method in methods:
        got = np.quantile(x, [0.1, 0.37, 0.9], axis=1, method=method)
        ref = np.quantile(x_np, [0.1, 0.37, 0.9], axis=1, method=method)
        assert got.dtype == ref.dtype
        _eq(got, ref, rtol=2e-5, atol=2e-5)
    i_np = np.arange(12, dtype=np.int32)
    i = pahoe.asarray(i_np, device=dev)
    assert np.median(i).dtype == np.median(i_np).dtype
    assert np.quantile(i, 0.5).dtype == np.quantile(i_np, 0.5).dtype
    assert np.quantile(i, 0.5, method="lower").dtype == np.quantile(i_np, 0.5, method="lower").dtype
    # histogram: NaN autodetect range error, string bins, edges dtype preservation.
    h_np = np.array([0.0, 1.0, np.nan], dtype=np.float32)
    h = pahoe.asarray(h_np, device=dev)
    with pytest.raises(ValueError, match="not finite"):
        np.histogram(h, bins=2)
    clean_np = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    clean = pahoe.asarray(clean_np, device=dev)
    for bins in (2, "auto", [0, 1, 2]):
        g_counts, g_edges = np.histogram(clean, bins=bins)
        r_counts, r_edges = np.histogram(clean_np, bins=bins)
        _eq(g_edges, r_edges)
        _eq(g_counts, r_counts)
    assert np.histogram(clean, bins=[0, 1, 2])[1].dtype == np.histogram(clean_np, bins=[0, 1, 2])[1].dtype
    if dev.info().has_float64:
        w = pahoe.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=dev)
        assert np.bincount(pahoe.asarray(np.array([0, 1, 2], dtype=np.int32), device=dev), weights=w).dtype == np.float64


def test_linalg_fft_and_einsum_edges(dev):
    A_np = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], dtype=np.float32)
    A = pahoe.asarray(A_np, device=dev)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(pahoe.asarray(np.ones((2, 3), dtype=np.float32), device=dev))
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(pahoe.asarray(np.ones((2, 3), dtype=np.float32), device=dev), pahoe.ones(2, dtype=pahoe.float32, device=dev))
    H_np = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    _eq(np.linalg.pinv(pahoe.asarray(H_np, device=dev), hermitian=True), np.linalg.pinv(H_np, hermitian=True), rtol=1e-5, atol=1e-5)
    C_np = np.array([[2.0, 1j], [-1j, 2.0]], dtype=np.complex64)
    C = pahoe.asarray(C_np, device=dev)
    w, v = np.linalg.eigh(C)
    w_ref, v_ref = np.linalg.eigh(C_np)
    assert w.dtype == w_ref.dtype and v.dtype == v_ref.dtype
    _eq(w, w_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(v.to_numpy() @ np.diag(w.to_numpy()) @ v.to_numpy().conj().T, C_np, rtol=1e-4, atol=1e-4)
    _eq(np.linalg.eigvalsh(C), w_ref, rtol=1e-5, atol=1e-5)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.eigh(pahoe.asarray(np.ones((2, 3), dtype=np.float32), device=dev))
    qr_raw = np.linalg.qr(A, mode="raw")
    qr_raw_ref = np.linalg.qr(A_np, mode="raw")
    assert isinstance(qr_raw, tuple) and len(qr_raw) == 2
    _eq(qr_raw, qr_raw_ref, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        np.linalg.norm(pahoe.ones((2, 3, 4), dtype=pahoe.float32, device=dev), ord=1)
    _eq(np.linalg.vector_norm(pahoe.zeros((0,), dtype=pahoe.float32, device=dev), ord=np.inf), np.array(0.0, dtype=np.float32))
    with pytest.raises(TypeError):
        np.fft.rfft(pahoe.asarray(np.array([1 + 1j, 2 + 0j], dtype=np.complex64), device=dev))
    B = pahoe.asarray(np.arange(8, dtype=np.float32).reshape(2, 2, 2), device=dev)
    with pytest.raises(ValueError):
        np.einsum("...->", B)
    with pytest.raises(ValueError):
        np.cross(pahoe.asarray(np.array([1.0, 2.0], dtype=np.float32), device=dev), pahoe.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=dev))


def test_take_along_axis_error_and_staging_stats(dev):
    x = pahoe.asarray(np.ones((3, 4), dtype=np.float32), device=dev)
    idx = pahoe.asarray(np.ones((2, 2), dtype=np.int32), device=dev)
    with pytest.raises(IndexError):
        np.take_along_axis(x, idx, axis=0)
    # Staged NEP-13 edge paths increment staged_ops.
    dev.reset_stats()
    _ = np.reciprocal(pahoe.asarray(np.array([2, 3], dtype=np.int32), device=dev))
    _ = np.maximum(
        pahoe.asarray(np.array([1 + 2j], dtype=np.complex64), device=dev),
        pahoe.asarray(np.array([1 + 1j], dtype=np.complex64), device=dev),
    )
    _ = np.bitwise_and.reduce(pahoe.asarray(np.array([7, 3, 5], dtype=np.int32), device=dev))
    assert dev.stats().staged_ops >= 3

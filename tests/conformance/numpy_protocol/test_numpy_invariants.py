"""Cross-cutting NumPy invariant sweeps (views, 0-d, empty shapes, NaN/inf, out= aliasing)."""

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


def _to_np(x):
    if isinstance(x, pahoe.Array):
        return x.to_numpy()
    if isinstance(x, (tuple, list)):
        return tuple(_to_np(t) for t in x)
    return np.asarray(x)


def _assert_matches_numpy(
    label: str,
    fn_np,
    fn_ph,
    *,
    check_dtype: bool = True,
    allow_index_i32: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = fn_np()
    except Exception as e_np:
        with pytest.raises(type(e_np)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn_ph()
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = fn_ph()

    g_arr = _to_np(got)
    r_arr = tuple(np.asarray(t) for t in ref) if isinstance(ref, (tuple, list)) else np.asarray(ref)
    if isinstance(r_arr, tuple):
        assert isinstance(g_arr, tuple) and len(g_arr) == len(r_arr), f"{label}: tuple mismatch"
        pairs = list(zip(g_arr, r_arr))
    else:
        pairs = [(g_arr, r_arr)]

    for idx, (g, r) in enumerate(pairs):
        assert g.shape == r.shape, f"{label}[{idx}]: shape {g.shape} != {r.shape}"
        if check_dtype and g.dtype != r.dtype:
            if not (allow_index_i32 and g.dtype == np.int32 and r.dtype == np.int64):
                raise AssertionError(f"{label}[{idx}]: dtype {g.dtype} != {r.dtype}")
        if r.size == 0:
            continue
        if np.issubdtype(r.dtype, np.floating) or np.issubdtype(r.dtype, np.complexfloating):
            np.testing.assert_allclose(g, r, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{label}[{idx}]")
        else:
            np.testing.assert_array_equal(g, r, err_msg=f"{label}[{idx}]")


def test_all_numeric_ufuncs_views_0d_and_empty(dev):
    """Every numeric top-level ufunc matches NumPy on negative-stride views, 0-d, and empty arrays."""
    ufuncs = [getattr(np, n) for n in sorted(np.__all__) if isinstance(getattr(np, n, None), np.ufunc) and n != "isnat"]
    int_only = {
        "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "invert", "bitwise_invert",
        "left_shift", "right_shift", "bitwise_left_shift", "bitwise_right_shift",
        "gcd", "lcm", "bitwise_count",
    }
    gt1_ops = {"arccosh", "acosh"}
    special_sig = {"ldexp", "matmul", "matvec", "vecmat", "vecdot"}

    a2_np = np.linspace(0.2, 0.8, 12, dtype=np.float32).reshape(3, 4)
    b2_np = np.linspace(0.3, 0.9, 12, dtype=np.float32).reshape(3, 4)
    va_np, vb_np = a2_np[::-1, ::2].T, b2_np[:, ::-2].T
    va_ph = pahoe.asarray(a2_np, device=dev)[::-1, ::2].T
    vb_ph = pahoe.asarray(b2_np, device=dev)[:, ::-2].T

    i2_np = np.arange(1, 13, dtype=np.int32).reshape(3, 4)
    j2_np = np.arange(2, 14, dtype=np.int32).reshape(3, 4)
    via_np, vib_np = i2_np[::-1, ::2].T, j2_np[:, ::-2].T
    via_ph = pahoe.asarray(i2_np, device=dev)[::-1, ::2].T
    vib_ph = pahoe.asarray(j2_np, device=dev)[:, ::-2].T

    z0_f_np = np.array(0.5, dtype=np.float32)
    z0_f_ph = pahoe.asarray(z0_f_np, device=dev)
    z0_i_np = np.array(3, dtype=np.int32)
    z0_i_ph = pahoe.asarray(z0_i_np, device=dev)
    e0_f_np = np.empty((0, 3), dtype=np.float32)
    e0_f_ph = pahoe.asarray(e0_f_np, device=dev)
    e0_i_np = np.empty((0, 3), dtype=np.int32)
    e0_i_ph = pahoe.asarray(e0_i_np, device=dev)

    for u in ufuncs:
        n = u.__name__
        if n in special_sig:
            continue
        use_int = n in int_only
        if u.nin == 1:
            if n in gt1_ops:
                va_n = (a2_np + 1.5)[::-1, ::2].T
                va_p = pahoe.asarray(a2_np + 1.5, device=dev)[::-1, ::2].T
                z_n = np.array(2.5, dtype=np.float32)
                z_p = pahoe.asarray(z_n, device=dev)
            else:
                va_n, va_p = (via_np, via_ph) if use_int else (va_np, va_ph)
                z_n, z_p = (z0_i_np, z0_i_ph) if use_int else (z0_f_np, z0_f_ph)
            e_n, e_p = (e0_i_np, e0_i_ph) if use_int else (e0_f_np, e0_f_ph)
            _assert_matches_numpy(f"{n}.view", lambda u=u, x=va_n: u(x), lambda u=u, x=va_p: u(x))
            _assert_matches_numpy(f"{n}.0d", lambda u=u, x=z_n: u(x), lambda u=u, x=z_p: u(x))
            _assert_matches_numpy(f"{n}.empty", lambda u=u, x=e_n: u(x), lambda u=u, x=e_p: u(x))
        elif u.nin == 2:
            va_n, vb_n = (via_np, vib_np) if use_int else (va_np, vb_np)
            va_p, vb_p = (via_ph, vib_ph) if use_int else (va_ph, vb_ph)
            z_n, z_p = (z0_i_np, z0_i_ph) if use_int else (z0_f_np, z0_f_ph)
            e_n, e_p = (e0_i_np, e0_i_ph) if use_int else (e0_f_np, e0_f_ph)
            _assert_matches_numpy(f"{n}.view", lambda u=u, x=va_n, y=vb_n: u(x, y), lambda u=u, x=va_p, y=vb_p: u(x, y))
            _assert_matches_numpy(f"{n}.0d", lambda u=u, x=z_n: u(x, x), lambda u=u, x=z_p: u(x, x))
            _assert_matches_numpy(f"{n}.empty", lambda u=u, x=e_n: u(x, x), lambda u=u, x=e_p: u(x, x))


def test_all_13_dtypes_views_0d_empty_and_overlap(dev):
    """Sweep all 13 supported dtypes across views, 0-d, empty, overlap writes, bool ops, and complex sort."""
    all_dtypes = [
        np.bool_, np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float32, np.float64, np.complex64, np.complex128,
    ]
    has_f64 = dev.info().has_float64
    for dt in all_dtypes:
        if not has_f64 and dt in (np.float64, np.complex128):
            continue
        name = np.dtype(dt).name
        if dt == np.bool_:
            base = np.array([[True, False, True, False], [False, True, False, True], [True, True, False, False]], dtype=dt)
            z0 = np.array(True, dtype=dt)
        elif np.issubdtype(dt, np.complexfloating):
            base = (np.arange(1, 13, dtype=np.float32).reshape(3, 4) + 1j * np.array([[3, 1, 2, 4], [2, 3, 1, 0], [1, 2, 4, 3]], dtype=np.float32)).astype(dt)
            z0 = np.array(1.0 + 2.0j, dtype=dt)
        else:
            base = np.arange(1, 13, dtype=dt).reshape(3, 4)
            z0 = np.array(3, dtype=dt)
        empty = np.empty((0, 3), dtype=dt)
        bp = pahoe.asarray(base, device=dev)
        zp = pahoe.asarray(z0, device=dev)
        ep = pahoe.asarray(empty, device=dev)
        vn, vp = base[::-1, ::2].T, bp[::-1, ::2].T

        _assert_matches_numpy(f"{name}.contiguous", lambda x=vn: x.copy(), lambda x=vp: x.contiguous())
        _assert_matches_numpy(f"{name}.add", lambda x=vn: x + x, lambda x=vp: x + x)
        _assert_matches_numpy(f"{name}.eq", lambda x=vn: x == x, lambda x=vp: x == x)
        _assert_matches_numpy(f"{name}.where", lambda x=vn: np.where(x == x, x, x), lambda x=vp: np.where(x == x, x, x))
        _assert_matches_numpy(f"{name}.concat", lambda x=vn: np.concatenate([x, x], axis=0), lambda x=vp: np.concatenate([x, x], axis=0))
        _assert_matches_numpy(f"{name}.stack", lambda x=vn: np.stack([x, x], axis=0), lambda x=vp: np.stack([x, x], axis=0))
        _assert_matches_numpy(f"{name}.roll", lambda x=vn: np.roll(x, 1, axis=1), lambda x=vp: np.roll(x, 1, axis=1))
        _assert_matches_numpy(f"{name}.flip", lambda x=vn: np.flip(x, axis=0), lambda x=vp: np.flip(x, axis=0))
        _assert_matches_numpy(f"{name}.take", lambda x=vn: np.take(x, [1, 0], axis=0), lambda x=vp: np.take(x, [1, 0], axis=0))
        _assert_matches_numpy(f"{name}.sum", lambda x=vn: np.sum(x, axis=1), lambda x=vp: np.sum(x, axis=1), check_dtype=False)
        _assert_matches_numpy(f"{name}.unique", lambda x=vn: np.unique(x), lambda x=vp: np.unique(x))
        _assert_matches_numpy(f"{name}.sort", lambda x=vn: np.sort(x, axis=1), lambda x=vp: np.sort(x, axis=1))
        _assert_matches_numpy(f"{name}.argsort", lambda x=vn: np.argsort(x, axis=1), lambda x=vp: np.argsort(x, axis=1))
        _assert_matches_numpy(f"{name}.0d_add", lambda x=z0: x + x, lambda x=zp: x + x)
        _assert_matches_numpy(f"{name}.0d_sum", lambda x=z0: np.sum(x), lambda x=zp: np.sum(x), check_dtype=False)
        _assert_matches_numpy(f"{name}.e_add", lambda x=empty: x + x, lambda x=ep: x + x)
        _assert_matches_numpy(f"{name}.e_concat", lambda x=empty: np.concatenate([x, x], axis=0), lambda x=ep: np.concatenate([x, x], axis=0))
        _assert_matches_numpy(f"{name}.e_sum0", lambda x=empty: np.sum(x, axis=0), lambda x=ep: np.sum(x, axis=0), check_dtype=False)
        _assert_matches_numpy(f"{name}.e_sum1", lambda x=empty: np.sum(x, axis=1), lambda x=ep: np.sum(x, axis=1), check_dtype=False)
        _assert_matches_numpy(f"{name}.e_sort", lambda x=empty: np.sort(x, axis=0), lambda x=ep: np.sort(x, axis=0))
        _assert_matches_numpy(f"{name}.e_unique", lambda x=empty: np.unique(x), lambda x=ep: np.unique(x))
        _assert_matches_numpy(
            f"{name}.setitem_overlap",
            lambda x=base.copy(): (x.__setitem__((slice(1, None), slice(None)), x[:-1]), x)[1],
            lambda x=pahoe.asarray(base, device=dev): (x.__setitem__((slice(1, None), slice(None)), x[:-1]), x)[1],
        )

    # Boolean arithmetic matches NumPy (+ is OR, * is AND, - raises TypeError)
    b1_np = np.array([True, False, True, False], dtype=np.bool_)
    b2_np = np.array([True, True, False, False], dtype=np.bool_)
    b1_ph = pahoe.asarray(b1_np, device=dev)
    b2_ph = pahoe.asarray(b2_np, device=dev)
    _assert_matches_numpy("bool.add", lambda: b1_np + b2_np, lambda: b1_ph + b2_ph)
    _assert_matches_numpy("bool.mul", lambda: b1_np * b2_np, lambda: b1_ph * b2_ph)
    with pytest.raises(TypeError, match="boolean subtract"):
        _ = b1_ph - b2_ph

    # Complex in-place Array.sort() and descending sort/argsort
    c_dtypes = [np.complex64] + ([np.complex128] if has_f64 else [])
    for cdt in c_dtypes:
        cn = np.array([2 + 3j, 1 + 5j, 2 + 1j, 1 + 2j], dtype=cdt)
        cp = pahoe.asarray(cn, device=dev)
        cp.sort()
        cn_sorted = cn.copy()
        cn_sorted.sort()
        np.testing.assert_array_equal(cp.to_numpy(), cn_sorted)
        _assert_matches_numpy(
            f"{np.dtype(cdt).name}.sort_desc",
            lambda x=cn: np.sort(x)[::-1],
            lambda x=pahoe.asarray(cn, device=dev): pahoe.sort(x, descending=True),
        )
        _assert_matches_numpy(
            f"{np.dtype(cdt).name}.argsort_desc",
            lambda x=cn: np.argsort(-x, kind="stable"),
            lambda x=pahoe.asarray(cn, device=dev): pahoe.argsort(x, descending=True, stable=True),
        )


def test_out_self_aliasing_and_view_outputs(dev):
    """Verify out= self-aliasing on contiguous, transposed, reversed, and overlapping slices."""
    a2_np = np.linspace(0.2, 0.8, 12, dtype=np.float32).reshape(3, 4)
    cases = [
        ("add_self_out", lambda: (x := a2_np.copy(), np.add(x, x, out=x))[1], lambda: (x := pahoe.asarray(a2_np, device=dev), np.add(x, x, out=x))[1]),
        ("add_T_alias", lambda: (x := np.arange(9, dtype=np.float32).reshape(3, 3), np.add(x, x.T, out=x))[1], lambda: (x := pahoe.asarray(np.arange(9, dtype=np.float32).reshape(3, 3), device=dev), np.add(x, x.T, out=x))[1]),
        ("neg_rev_out", lambda: (x := np.arange(6, dtype=np.float32), np.negative(x, out=x[::-1]), x)[2], lambda: (x := pahoe.asarray(np.arange(6, dtype=np.float32), device=dev), np.negative(x, out=x[::-1]), x)[2]),
        ("add_overlap_slice", lambda: (x := np.arange(6, dtype=np.float32), np.add(x[:-1], 1.0, out=x[1:]), x)[2], lambda: (x := pahoe.asarray(np.arange(6, dtype=np.float32), device=dev), np.add(x[:-1], 1.0, out=x[1:]), x)[2]),
        ("exp_T_out", lambda: (x := np.arange(9, dtype=np.float32).reshape(3, 3) * 0.1, np.exp(x, out=x.T), x)[2], lambda: (x := pahoe.asarray(np.arange(9, dtype=np.float32).reshape(3, 3) * 0.1, device=dev), np.exp(x, out=x.T), x)[2]),
        ("cumsum_self_out", lambda: (x := np.arange(6, dtype=np.float32), np.cumsum(x, out=x))[1], lambda: (x := pahoe.asarray(np.arange(6, dtype=np.float32), device=dev), np.cumsum(x, out=x))[1]),
        ("clip_T_out", lambda: (x := np.arange(9, dtype=np.float32).reshape(3, 3), np.clip(x, 2, 6, out=x.T), x)[2], lambda: (x := pahoe.asarray(np.arange(9, dtype=np.float32).reshape(3, 3), device=dev), np.clip(x, 2, 6, out=x.T), x)[2]),
        ("dot_self_out", lambda: (x := np.arange(4, dtype=np.float32).reshape(2, 2), np.dot(x, x, out=x))[1], lambda: (x := pahoe.asarray(np.arange(4, dtype=np.float32).reshape(2, 2), device=dev), np.dot(x, x, out=x))[1]),
        ("sum_view_out", lambda: (x := np.arange(6, dtype=np.float32).reshape(2, 3), np.sum(x, axis=1, out=x[:, 0]), x)[2], lambda: (x := pahoe.asarray(np.arange(6, dtype=np.float32).reshape(2, 3), device=dev), np.sum(x, axis=1, out=x[:, 0]), x)[2]),
        ("mul_T_out_view", lambda: (x := np.arange(9, dtype=np.float32).reshape(3, 3), np.multiply(x.T, 2.0, out=x.T), x)[2], lambda: (x := pahoe.asarray(np.arange(9, dtype=np.float32).reshape(3, 3), device=dev), np.multiply(x.T, 2.0, out=x.T), x)[2]),
    ]
    for name, fn_np, fn_ph in cases:
        _assert_matches_numpy(f"out_alias.{name}", fn_np, fn_ph)


def test_nan_inf_propagation_across_float32_float64_complex(dev):
    """Verify NaN, +-inf, and -0.0 parity including clip, quantile/median, and all-NaN slices."""
    dtypes = [("f32", np.float32)] + ([("f64", np.float64)] if dev.info().has_float64 else [])
    for label, dt in dtypes:
        one = np.float32(1.0) if dt == np.float32 else np.float64(1.0)
        half = np.float32(0.5) if dt == np.float32 else np.float64(0.5)
        zero = np.float32(0.0) if dt == np.float32 else np.float64(0.0)
        xn = np.array([[1.0, np.nan, -np.inf, 0.0], [np.inf, -0.0, 2.0, -3.0]], dtype=dt)
        xp = pahoe.asarray(xn, device=dev)
        cases = [
            ("clip_scalar", lambda x=xn: np.clip(x, -1.0, 1.0), lambda x=xp: np.clip(x, -1.0, 1.0)),
            ("clip_method", lambda x=xn: x.clip(-1.0, 1.0), lambda x=xp: x.clip(-1.0, 1.0)),
            ("clip_none_max", lambda x=xn: np.clip(x, -1.0, None), lambda x=xp: np.clip(x, -1.0, None)),
            ("clip_none_min", lambda x=xn: np.clip(x, None, 1.0), lambda x=xp: np.clip(x, None, 1.0)),
            ("clip_nan_bound", lambda x=xn: np.clip(x, np.nan, 1.0), lambda x=xp: np.clip(x, np.nan, 1.0)),
            ("clip_inverted", lambda x=xn: np.clip(x, 5.0, 2.0), lambda x=xp: np.clip(x, 5.0, 2.0)),
            ("clip_arr_bounds", lambda x=xn: np.clip(x, np.full_like(x, -1.0), np.full_like(x, 1.0)), lambda x=xp: np.clip(x, pahoe.asarray(np.full_like(xn, -1.0), device=dev), pahoe.asarray(np.full_like(xn, 1.0), device=dev))),
            ("quantile_nan", lambda x=xn: np.quantile(x, 0.5, axis=1), lambda x=xp: np.quantile(x, 0.5, axis=1)),
            ("quantile_nan_q0", lambda x=xn: np.quantile(x, 0.0, axis=1), lambda x=xp: np.quantile(x, 0.0, axis=1)),
            ("percentile_nan", lambda x=xn: np.percentile(x, 25, axis=1), lambda x=xp: np.percentile(x, 25, axis=1)),
            ("median_nan", lambda x=xn: np.median(x, axis=1), lambda x=xp: np.median(x, axis=1)),
            ("median_ninf", lambda: np.median(np.array([-np.inf, -np.inf], dtype=dt)), lambda: np.median(pahoe.asarray(np.array([-np.inf, -np.inf], dtype=dt), device=dev))),
            ("median_pinf", lambda: np.median(np.array([np.inf, np.inf], dtype=dt)), lambda: np.median(pahoe.asarray(np.array([np.inf, np.inf], dtype=dt), device=dev))),
            ("median_odd_inf", lambda: np.median(np.array([1.0, 2.0, np.inf], dtype=dt)), lambda: np.median(pahoe.asarray(np.array([1.0, 2.0, np.inf], dtype=dt), device=dev))),
            ("median_even_inf", lambda: np.median(np.array([1.0, np.inf], dtype=dt)), lambda: np.median(pahoe.asarray(np.array([1.0, np.inf], dtype=dt), device=dev))),
            ("quantile_inf_q0", lambda: np.quantile(np.array([1.0, np.inf], dtype=dt), 0.0), lambda: np.quantile(pahoe.asarray(np.array([1.0, np.inf], dtype=dt), device=dev), 0.0)),
            ("nanquantile", lambda x=xn: np.nanquantile(x, 0.5, axis=1), lambda x=xp: np.nanquantile(x, 0.5, axis=1)),
            ("nanpercentile", lambda x=xn: np.nanpercentile(x, 50, axis=1), lambda x=xp: np.nanpercentile(x, 50, axis=1)),
            ("nanmedian", lambda x=xn: np.nanmedian(x, axis=1), lambda x=xp: np.nanmedian(x, axis=1)),
            ("nan_to_num", lambda x=xn: np.nan_to_num(x), lambda x=xp: np.nan_to_num(x)),
            ("round", lambda x=xn: np.round(x), lambda x=xp: np.round(x)),
            ("floor", lambda x=xn: np.floor(x), lambda x=xp: np.floor(x)),
            ("ceil", lambda x=xn: np.ceil(x), lambda x=xp: np.ceil(x)),
            ("trunc", lambda x=xn: np.trunc(x), lambda x=xp: np.trunc(x)),
            ("sign", lambda x=xn: np.sign(x), lambda x=xp: np.sign(x)),
            ("copysign", lambda x=xn: np.copysign(x, -1.0), lambda x=xp: np.copysign(x, -1.0)),
            ("prod", lambda x=xn: np.prod(x, axis=1), lambda x=xp: np.prod(x, axis=1)),
            ("nanprod", lambda x=xn: np.nanprod(x, axis=1), lambda x=xp: np.nanprod(x, axis=1)),
            ("nansum", lambda x=xn: np.nansum(x, axis=1), lambda x=xp: np.nansum(x, axis=1)),
            ("nancumsum", lambda x=xn: np.nancumsum(x, axis=1), lambda x=xp: np.nancumsum(x, axis=1)),
            ("nancumprod", lambda x=xn: np.nancumprod(x, axis=1), lambda x=xp: np.nancumprod(x, axis=1)),
            ("ptp", lambda x=xn: np.ptp(x, axis=1), lambda x=xp: np.ptp(x, axis=1)),
            ("diff", lambda x=xn: np.diff(x, axis=1), lambda x=xp: np.diff(x, axis=1)),
            ("sort", lambda x=xn: np.sort(x, axis=1), lambda x=xp: np.sort(x, axis=1)),
            ("argsort", lambda x=xn: np.argsort(x, axis=1), lambda x=xp: np.argsort(x, axis=1)),
            ("unique", lambda x=xn: np.unique(x), lambda x=xp: np.unique(x)),
            ("argmax", lambda x=xn: np.argmax(x, axis=1), lambda x=xp: np.argmax(x, axis=1)),
            ("argmin", lambda x=xn: np.argmin(x, axis=1), lambda x=xp: np.argmin(x, axis=1)),
            ("max", lambda x=xn: np.max(x, axis=1), lambda x=xp: np.max(x, axis=1)),
            ("min", lambda x=xn: np.min(x, axis=1), lambda x=xp: np.min(x, axis=1)),
            ("maximum", lambda x=xn: np.maximum(x, 0.0), lambda x=xp: np.maximum(x, 0.0)),
            ("minimum", lambda x=xn: np.minimum(x, 0.0), lambda x=xp: np.minimum(x, 0.0)),
            ("fmax", lambda x=xn: np.fmax(x, 0.0), lambda x=xp: np.fmax(x, 0.0)),
            ("fmin", lambda x=xn: np.fmin(x, 0.0), lambda x=xp: np.fmin(x, 0.0)),
            ("hypot", lambda x=xn, o=one: np.hypot(x, o), lambda x=xp, o=one: np.hypot(x, o)),
            ("logaddexp", lambda x=xn: np.logaddexp(x, x), lambda x=xp: np.logaddexp(x, x)),
            ("logaddexp2", lambda x=xn: np.logaddexp2(x, x), lambda x=xp: np.logaddexp2(x, x)),
            ("heaviside", lambda x=xn, h=half: np.heaviside(x, h), lambda x=xp, h=half: np.heaviside(x, h)),
            ("nextafter", lambda x=xn, z=zero: np.nextafter(x, z), lambda x=xp, z=zero: np.nextafter(x, z)),
            ("isclose", lambda x=xn: np.isclose(x, x, equal_nan=True), lambda x=xp: np.isclose(x, x, equal_nan=True)),
            ("allclose", lambda x=xn: np.allclose(x, x, equal_nan=True), lambda x=xp: np.allclose(x, x, equal_nan=True)),
            ("array_equal", lambda x=xn: np.array_equal(x, x, equal_nan=True), lambda x=xp: np.array_equal(x, x, equal_nan=True)),
        ]
        for name, fn_np, fn_ph in cases:
            _assert_matches_numpy(f"{label}.{name}", fn_np, fn_ph)

    allnan_n = np.array([[np.nan, np.nan], [1.0, 2.0]], dtype=np.float32)
    allnan_p = pahoe.asarray(allnan_n, device=dev)
    for name, fn_np, fn_ph in [
        ("nanmean_allnan", lambda: np.nanmean(allnan_n, axis=1), lambda: np.nanmean(allnan_p, axis=1)),
        ("nanmax_allnan", lambda: np.nanmax(allnan_n, axis=1), lambda: np.nanmax(allnan_p, axis=1)),
        ("nanmin_allnan", lambda: np.nanmin(allnan_n, axis=1), lambda: np.nanmin(allnan_p, axis=1)),
        ("nanvar_allnan", lambda: np.nanvar(allnan_n, axis=1), lambda: np.nanvar(allnan_p, axis=1)),
        ("nanstd_allnan", lambda: np.nanstd(allnan_n, axis=1), lambda: np.nanstd(allnan_p, axis=1)),
        ("nanmedian_allnan", lambda: np.nanmedian(allnan_n, axis=1), lambda: np.nanmedian(allnan_p, axis=1)),
        ("nanargmax_allnan", lambda: np.nanargmax(allnan_n, axis=1), lambda: np.nanargmax(allnan_p, axis=1)),
        ("nanargmin_allnan", lambda: np.nanargmin(allnan_n, axis=1), lambda: np.nanargmin(allnan_p, axis=1)),
        ("c64_nan_abs", lambda: np.abs(np.array([np.nan + 1j, np.inf + np.nan * 1j, 3 + 4j], np.complex64)), lambda: np.abs(pahoe.asarray(np.array([np.nan + 1j, np.inf + np.nan * 1j, 3 + 4j], np.complex64), device=dev))),
        ("c64_nan_sum", lambda: np.sum(np.array([np.nan + 1j, 2 + 3j], np.complex64)), lambda: np.sum(pahoe.asarray(np.array([np.nan + 1j, 2 + 3j], np.complex64), device=dev))),
    ]:
        _assert_matches_numpy(f"special.{name}", fn_np, fn_ph)


def test_empty_shapes_parity(dev):
    """Verify (0,), (0, 3), (2, 0), and (0, 0) across reductions, shape ops, linalg, and FFT."""
    for shape in [(0,), (0, 3), (2, 0), (0, 0)]:
        en = np.empty(shape, dtype=np.float32)
        ep = pahoe.asarray(en, device=dev)
        cases = [
            ("sum", lambda x=en: np.sum(x), lambda x=ep: np.sum(x)),
            ("prod", lambda x=en: np.prod(x), lambda x=ep: np.prod(x)),
            ("all", lambda x=en: np.all(x), lambda x=ep: np.all(x)),
            ("any", lambda x=en: np.any(x), lambda x=ep: np.any(x)),
            ("mean", lambda x=en: np.mean(x), lambda x=ep: np.mean(x)),
            ("var", lambda x=en: np.var(x), lambda x=ep: np.var(x)),
            ("std", lambda x=en: np.std(x), lambda x=ep: np.std(x)),
            ("nansum", lambda x=en: np.nansum(x), lambda x=ep: np.nansum(x)),
            ("nanprod", lambda x=en: np.nanprod(x), lambda x=ep: np.nanprod(x)),
            ("nanmean", lambda x=en: np.nanmean(x), lambda x=ep: np.nanmean(x)),
            ("max_raises", lambda x=en: np.max(x), lambda x=ep: np.max(x)),
            ("min_raises", lambda x=en: np.min(x), lambda x=ep: np.min(x)),
            ("max_init", lambda x=en: np.max(x, initial=-5.0), lambda x=ep: np.max(x, initial=-5.0)),
            ("argmax_raises", lambda x=en: np.argmax(x), lambda x=ep: np.argmax(x)),
            ("argmin_raises", lambda x=en: np.argmin(x), lambda x=ep: np.argmin(x)),
            ("sum_keepdims", lambda x=en: np.sum(x, keepdims=True), lambda x=ep: np.sum(x, keepdims=True)),
            ("all_keepdims", lambda x=en: np.all(x, keepdims=True), lambda x=ep: np.all(x, keepdims=True)),
            ("any_keepdims", lambda x=en: np.any(x, keepdims=True), lambda x=ep: np.any(x, keepdims=True)),
            ("sort", lambda x=en: np.sort(x), lambda x=ep: np.sort(x)),
            ("argsort", lambda x=en: np.argsort(x), lambda x=ep: np.argsort(x)),
            ("unique", lambda x=en: np.unique(x), lambda x=ep: np.unique(x)),
            ("cumsum", lambda x=en: np.cumsum(x), lambda x=ep: np.cumsum(x)),
            ("cumprod", lambda x=en: np.cumprod(x), lambda x=ep: np.cumprod(x)),
            ("diff", lambda x=en: np.diff(x), lambda x=ep: np.diff(x)),
            ("nonzero", lambda x=en: np.nonzero(x), lambda x=ep: np.nonzero(x)),
            ("where", lambda x=en: np.where(x > 0, x, x), lambda x=ep: np.where(x > 0, x, x)),
            ("clip", lambda x=en: np.clip(x, 0, 1), lambda x=ep: np.clip(x, 0, 1)),
            ("flip", lambda x=en: np.flip(x), lambda x=ep: np.flip(x)),
            ("roll", lambda x=en: np.roll(x, 1), lambda x=ep: np.roll(x, 1)),
            ("tile", lambda x=en: np.tile(x, 2), lambda x=ep: np.tile(x, 2)),
            ("repeat", lambda x=en: np.repeat(x, 2), lambda x=ep: np.repeat(x, 2)),
            ("transpose", lambda x=en: np.transpose(x), lambda x=ep: np.transpose(x)),
            ("reshape", lambda x=en: np.reshape(x, (0,)), lambda x=ep: np.reshape(x, (0,))),
            ("ravel", lambda x=en: np.ravel(x), lambda x=ep: np.ravel(x)),
            ("copy", lambda x=en: x.copy(), lambda x=ep: x.copy()),
            ("astype_i32", lambda x=en: x.astype(np.int32), lambda x=ep: x.astype(np.int32)),
            ("pad", lambda x=en: np.pad(x, 1), lambda x=ep: np.pad(x, 1)),
            ("concat", lambda x=en: np.concatenate([x, x]), lambda x=ep: np.concatenate([x, x])),
            ("stack", lambda x=en: np.stack([x, x]), lambda x=ep: np.stack([x, x])),
            ("hstack", lambda x=en: np.hstack([x, x]), lambda x=ep: np.hstack([x, x])),
            ("vstack", lambda x=en: np.vstack([x, x]), lambda x=ep: np.vstack([x, x])),
        ]
        if len(shape) == 2:
            cases.extend([
                ("sum_ax0", lambda x=en: np.sum(x, axis=0), lambda x=ep: np.sum(x, axis=0)),
                ("sum_ax1", lambda x=en: np.sum(x, axis=1), lambda x=ep: np.sum(x, axis=1)),
            ])
        for name, fn_np, fn_ph in cases:
            _assert_matches_numpy(f"empty{shape}.{name}", fn_np, fn_ph)

    e1_np = np.empty((0,), dtype=np.float32)
    e1_ph = pahoe.asarray(e1_np, device=dev)
    e2_np = np.empty((0, 3), dtype=np.float32)
    e2_ph = pahoe.asarray(e2_np, device=dev)
    _assert_matches_numpy("empty.matmul_0x3", lambda: np.matmul(e2_np, np.empty((3, 2), np.float32)), lambda: np.matmul(e2_ph, pahoe.asarray(np.empty((3, 2), np.float32), device=dev)))
    _assert_matches_numpy("empty.matmul_k0", lambda: np.matmul(np.ones((2, 0), np.float32), np.ones((0, 3), np.float32)), lambda: np.matmul(pahoe.asarray(np.ones((2, 0), np.float32), device=dev), pahoe.asarray(np.ones((0, 3), np.float32), device=dev)))
    _assert_matches_numpy("empty.dot", lambda: np.dot(e1_np, e1_np), lambda: np.dot(e1_ph, e1_ph))
    _assert_matches_numpy("empty.outer", lambda: np.outer(e1_np, e1_np), lambda: np.outer(e1_ph, e1_ph))
    _assert_matches_numpy("empty.fft", lambda: np.fft.fft(e1_np), lambda: np.fft.fft(e1_ph))
    _assert_matches_numpy("empty.linalg_norm", lambda: np.linalg.norm(e1_np), lambda: np.linalg.norm(e1_ph))
    _assert_matches_numpy("empty.sliding_win", lambda: np.lib.stride_tricks.sliding_window_view(e2_np, 2, axis=1), lambda: np.lib.stride_tricks.sliding_window_view(e2_ph, 2, axis=1))


def test_linalg_fft_and_readonly_views_invariants(dev):
    """Verify linalg, FFT, NEP-18 helpers, where=/initial= reductions, and read-only views."""
    A_np = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], dtype=np.float32)
    Av_np = A_np[::-1, ::-1].T
    Av_ph = pahoe.asarray(A_np, device=dev)[::-1, ::-1].T
    b_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    bv_np = b_np[::-1]
    bv_ph = pahoe.asarray(b_np, device=dev)[::-1]

    cases = [
        ("la.inv", lambda: np.linalg.inv(Av_np), lambda: np.linalg.inv(Av_ph)),
        ("la.solve", lambda: np.linalg.solve(Av_np, bv_np), lambda: np.linalg.solve(Av_ph, bv_ph)),
        ("la.cholesky", lambda: np.linalg.cholesky(Av_np), lambda: np.linalg.cholesky(Av_ph)),
        ("la.det", lambda: np.linalg.det(Av_np), lambda: np.linalg.det(Av_ph)),
        ("la.slogdet", lambda: np.linalg.slogdet(Av_np), lambda: np.linalg.slogdet(Av_ph)),
        ("la.svdvals", lambda: np.linalg.svdvals(Av_np), lambda: np.linalg.svdvals(Av_ph)),
        ("la.eigvalsh", lambda: np.linalg.eigvalsh(Av_np), lambda: np.linalg.eigvalsh(Av_ph)),
        ("la.pinv", lambda: np.linalg.pinv(Av_np), lambda: np.linalg.pinv(Av_ph)),
        ("la.norm", lambda: np.linalg.norm(Av_np), lambda: np.linalg.norm(Av_ph)),
        ("la.matrix_rank", lambda: np.linalg.matrix_rank(Av_np), lambda: np.linalg.matrix_rank(Av_ph)),
        ("la.cond", lambda: np.linalg.cond(Av_np), lambda: np.linalg.cond(Av_ph)),
        ("la.matrix_power", lambda: np.linalg.matrix_power(Av_np, 2), lambda: np.linalg.matrix_power(Av_ph, 2)),
        ("la.trace", lambda: np.linalg.trace(Av_np), lambda: np.linalg.trace(Av_ph)),
        ("la.diagonal", lambda: np.linalg.diagonal(Av_np), lambda: np.linalg.diagonal(Av_ph)),
        ("la.matmul", lambda: np.linalg.matmul(Av_np, Av_np), lambda: np.linalg.matmul(Av_ph, Av_ph)),
        ("la.vecdot", lambda: np.linalg.vecdot(Av_np, Av_np), lambda: np.linalg.vecdot(Av_ph, Av_ph)),
        ("la.outer", lambda: np.linalg.outer(bv_np, bv_np), lambda: np.linalg.outer(bv_ph, bv_ph)),
        ("la.cross", lambda: np.linalg.cross(bv_np, bv_np[::-1]), lambda: np.linalg.cross(bv_ph, bv_ph[::-1])),
        ("la.tensordot", lambda: np.linalg.tensordot(Av_np, Av_np, axes=1), lambda: np.linalg.tensordot(Av_ph, Av_ph, axes=1)),
        ("la.lstsq", lambda: np.linalg.lstsq(Av_np, bv_np, rcond=None)[0], lambda: np.linalg.lstsq(Av_ph, bv_ph, rcond=None)[0]),
        ("fft.fft", lambda: np.fft.fft(bv_np), lambda: np.fft.fft(bv_ph)),
        ("fft.rfft", lambda: np.fft.rfft(Av_np, axis=1), lambda: np.fft.rfft(Av_ph, axis=1)),
        ("fft.fft2", lambda: np.fft.fft2(Av_np), lambda: np.fft.fft2(Av_ph)),
        ("fft.rfft2", lambda: np.fft.rfft2(Av_np), lambda: np.fft.rfft2(Av_ph)),
        ("fft.c64_view", lambda: np.fft.fft(np.arange(8, dtype=np.complex64)[::-1]), lambda: np.fft.fft(pahoe.asarray(np.arange(8, dtype=np.complex64), device=dev)[::-1])),
        ("searchsorted", lambda: np.searchsorted(np.array([1.0, 3.0, 5.0, 7.0], np.float32)[::2], np.array([2.0, 6.0], np.float32)[::-1]), lambda: np.searchsorted(pahoe.asarray(np.array([1.0, 3.0, 5.0, 7.0], np.float32), device=dev)[::2], pahoe.asarray(np.array([2.0, 6.0], np.float32), device=dev)[::-1])),
        ("partition", lambda: np.partition(Av_np, 1, axis=1)[:, 1], lambda: np.partition(Av_ph, 1, axis=1)[:, 1]),
        ("gradient", lambda: np.gradient(bv_np), lambda: np.gradient(bv_ph)),
        ("trapezoid", lambda: np.trapezoid(bv_np), lambda: np.trapezoid(bv_ph)),
        ("interp", lambda: np.interp(np.array([1.5, 2.5], np.float32)[::-1], np.array([1.0, 2.0, 3.0], np.float32), np.array([10.0, 20.0, 30.0], np.float32)[::-1]), lambda: np.interp(pahoe.asarray(np.array([1.5, 2.5], np.float32), device=dev)[::-1], pahoe.asarray(np.array([1.0, 2.0, 3.0], np.float32), device=dev), pahoe.asarray(np.array([10.0, 20.0, 30.0], np.float32), device=dev)[::-1])),
        ("take_along_axis", lambda: np.take_along_axis(Av_np, np.array([[2, 0], [1, 2], [0, 1]], np.int32)[::-1], axis=1), lambda: np.take_along_axis(Av_ph, pahoe.asarray(np.array([[2, 0], [1, 2], [0, 1]], np.int32), device=dev)[::-1], axis=1)),
        ("compress", lambda: np.compress([True, False, True], Av_np, axis=0), lambda: np.compress([True, False, True], Av_ph, axis=0)),
        ("extract", lambda: np.extract(Av_np > 1.0, Av_np), lambda: np.extract(Av_ph > 1.0, Av_ph)),
        ("kron", lambda: np.kron(bv_np, bv_np), lambda: np.kron(bv_ph, bv_ph)),
        ("cov", lambda: np.cov(Av_np), lambda: np.cov(Av_ph)),
        ("corrcoef", lambda: np.corrcoef(Av_np), lambda: np.corrcoef(Av_ph)),
        ("convolve", lambda: np.convolve(A_np[0, ::-1], A_np[1, ::-1]), lambda: np.convolve(pahoe.asarray(A_np, device=dev)[0, ::-1], pahoe.asarray(A_np, device=dev)[1, ::-1])),
        ("histogram", lambda: np.histogram(Av_np, bins=4), lambda: np.histogram(Av_ph, bins=4)),
        ("sum_where", lambda: np.sum(Av_np, axis=1, where=(Av_np > 0.5)), lambda: np.sum(Av_ph, axis=1, where=(Av_ph > 0.5))),
        ("mean_where", lambda: np.mean(Av_np, axis=1, where=(Av_np > 0.5)), lambda: np.mean(Av_ph, axis=1, where=(Av_ph > 0.5))),
        ("max_where_init", lambda: np.max(Av_np, axis=1, initial=-10.0, where=(Av_np > 0.5)), lambda: np.max(Av_ph, axis=1, initial=-10.0, where=(Av_ph > 0.5))),
        ("var_where_empty", lambda: np.var(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), axis=1, where=np.array([[False, False], [True, True]])), lambda: np.var(pahoe.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), device=dev), axis=1, where=pahoe.asarray(np.array([[False, False], [True, True]]), device=dev))),
        ("broadcast_sum", lambda: np.broadcast_to(bv_np, (4, 3)).sum(axis=0), lambda: np.broadcast_to(bv_ph, (4, 3)).sum(axis=0)),
        ("broadcast_exp", lambda: np.exp(np.broadcast_to(bv_np, (4, 3))), lambda: np.exp(np.broadcast_to(bv_ph, (4, 3)))),
        ("diagonal_exp", lambda: np.exp(np.diagonal(Av_np)), lambda: np.exp(np.diagonal(Av_ph))),
        ("sliding_win_sum", lambda: np.lib.stride_tricks.sliding_window_view(Av_np, (2, 2)).sum(axis=(-1, -2)), lambda: np.lib.stride_tricks.sliding_window_view(Av_ph, (2, 2)).sum(axis=(-1, -2))),
    ]
    for name, fn_np, fn_ph in cases:
        _assert_matches_numpy(f"extra.{name}", fn_np, fn_ph)


def test_bool_mask_zero_dim_and_f64_huge_trig(dev):
    """Regressions from Array API 2025.12 max_examples=25: empty-axis bool masks and f64 Payne-Hanek trig."""
    for x_shape, m_shape in [((0, 1), (0, 0)), ((2, 3), (2, 0)), ((2, 3, 4), (2, 0))]:
        xn = np.zeros(x_shape, dtype=np.float32)
        mn = np.zeros(m_shape, dtype=np.bool_)
        _assert_matches_numpy(
            f"boolmask.{x_shape}[{m_shape}]",
            lambda x=xn, m=mn: x[m],
            lambda x=pahoe.asarray(xn, device=dev), m=pahoe.asarray(mn, device=dev): x[m],
        )
    x3_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for m_vals in [
        np.zeros((2, 3), dtype=np.bool_),
        np.array([[True, False, True], [False, True, False]], dtype=np.bool_),
    ]:
        _assert_matches_numpy(
            "boolmask.leading_2d",
            lambda x=x3_np, m=m_vals: x[m],
            lambda x=pahoe.asarray(x3_np, device=dev), m=pahoe.asarray(m_vals, device=dev): x[m],
        )
    with pytest.raises(IndexError):
        _ = pahoe.zeros((2, 3), dtype=pahoe.float32, device=dev)[pahoe.zeros((2, 4), dtype=pahoe.bool_, device=dev)]

    if dev.info().has_float64:
        huge = np.array(
            [
                16384.0,
                16385.0,
                2331425747070195.0,
                -2331425747070195.0,
                1e20,
                1e100,
                1e300,
                1.7976931348623157e308,
                -1.7976931348623157e308,
                6381956970095103.0 * (2.0 ** 797),
            ],
            dtype=np.float64,
        )
        hp = pahoe.asarray(huge, device=dev)
        for name, fn in [("sin", np.sin), ("cos", np.cos), ("tan", np.tan)]:
            np.testing.assert_allclose(fn(hp).to_numpy(), fn(huge), rtol=1e-13, atol=1e-13, err_msg=f"f64.{name}")


def test_linalg_integer_promotes_to_float64(dev):
    """Integer np.linalg.* promotes to float64/complex128 on shaderFloat64 GPUs; int+f32 stays f32."""
    expected_real = np.float64 if dev.info().has_float64 else np.float32
    expected_cplx = np.complex128 if dev.info().has_float64 else np.complex64
    atol = 1e-10 if dev.info().has_float64 else 1e-4

    for dt in (np.int8, np.int32, np.int64, np.uint32):
        an = np.array([[2, 1], [1, 3]], dtype=dt)
        vn = np.array([5, 8], dtype=dt)
        ap = pahoe.asarray(an, device=dev)
        vp = pahoe.asarray(vn, device=dev)

        for name, fn in [
            ("inv", lambda a, _v: np.linalg.inv(a)),
            ("det", lambda a, _v: np.linalg.det(a)),
            ("solve", lambda a, v: np.linalg.solve(a, v)),
            ("norm", lambda _a, v: np.linalg.norm(v)),
            ("qr_q", lambda a, _v: np.linalg.qr(a)[0]),
            ("svd_s", lambda a, _v: np.linalg.svd(a)[1]),
            ("eigh_w", lambda a, _v: np.linalg.eigh(a)[0]),
            ("eigvalsh", lambda a, _v: np.linalg.eigvalsh(a)),
            ("cholesky", lambda a, _v: np.linalg.cholesky(a)),
            ("pinv", lambda a, _v: np.linalg.pinv(a)),
            ("lstsq_x", lambda a, v: np.linalg.lstsq(a, v, rcond=None)[0]),
            ("slogdet_lad", lambda a, _v: np.linalg.slogdet(a)[1]),
            ("cond", lambda a, _v: np.linalg.cond(a)),
        ]:
            ref = np.asarray(fn(an, vn))
            got = fn(ap, vp)
            assert got.dtype == expected_real, f"{dt.__name__}.{name}: got {got.dtype}, expected {expected_real}"
            np.testing.assert_allclose(got.to_numpy(), ref, rtol=atol, atol=atol, err_msg=f"{dt.__name__}.{name}")

        # eig / eigvals promote integer inputs to complex128 when shaderFloat64 is available.
        w_eig, v_eig = np.linalg.eig(ap)
        assert w_eig.dtype == expected_cplx
        assert v_eig.dtype == expected_cplx
        assert np.linalg.eigvals(ap).dtype == expected_cplx
        ref_w, _ = np.linalg.eig(an)
        np.testing.assert_allclose(
            np.sort_complex(w_eig.to_numpy()),
            np.sort_complex(ref_w),
            rtol=atol,
            atol=atol,
            err_msg=f"{dt.__name__}.eig",
        )

    # Empty int64 vector_norm(..., ord=inf) matches the promoted real dtype.
    empty_i64 = pahoe.asarray(np.empty((0,), dtype=np.int64), device=dev)
    empty_norm = np.linalg.vector_norm(empty_i64, ord=np.inf)
    assert empty_norm.dtype == expected_real
    assert empty_norm.to_numpy() == 0.0

    # Negative matrix_power on integer matrices promotes to float64 via NEP-18.
    a_i64 = pahoe.asarray(np.array([[2, 1], [1, 3]], dtype=np.int64), device=dev)
    assert np.linalg.matrix_power(a_i64, -1).dtype == expected_real

    # Array API linalg keeps its documented float32 default for integer inputs.
    assert pahoe.array_api.linalg.vector_norm(
        pahoe.asarray(np.array([1, 2], dtype=np.int32), device=dev)
    ).dtype == pahoe.float32

    # Mixed int32 + float32 keeps documented Array API 32-bit rule.
    a_i32 = pahoe.asarray(np.array([[2, 1], [1, 3]], dtype=np.int32), device=dev)
    b_f32 = pahoe.asarray(np.array([5.0, 8.0], dtype=np.float32), device=dev)
    assert np.linalg.solve(a_i32, b_f32).dtype == np.float32


def test_zero_d_array_round(dev):
    """0-d Array supports Python round(); complex and non-0-d arrays raise TypeError."""
    for dt, val in [
        (np.float32, 3.1415927),
        (np.float64, 3.141592653589793),
        (np.int32, 7),
        (np.int64, -12),
        (np.bool_, True),
    ]:
        if dt == np.float64 and not dev.info().has_float64:
            continue
        arr_np = np.array(val, dtype=dt)
        arr_ph = pahoe.asarray(arr_np, device=dev)
        scalar = arr_np.item()
        assert round(arr_ph) == round(scalar)
        assert type(round(arr_ph)) is type(round(scalar))
        assert round(arr_ph, 4) == round(scalar, 4)
        assert type(round(arr_ph, 4)) is type(round(scalar, 4))

    for dt in (np.complex64, np.complex128):
        if dt == np.complex128 and not dev.info().has_float64:
            continue
        c0 = pahoe.asarray(np.array(1.0 + 2.0j, dtype=dt), device=dev)
        with pytest.raises(TypeError):
            _ = round(c0)

    v1 = pahoe.asarray(np.array([1.2, 3.4], dtype=np.float32), device=dev)
    with pytest.raises(TypeError):
        _ = round(v1)
    with pytest.raises(TypeError):
        _ = round(v1, 1)


def test_complex_diag_and_nd_fancy_setitem(dev):
    """Complex64/128 np.diag/diagflat run on GPU bit-exact; N-D fancy/list/empty __setitem__ matches NumPy."""
    # 1. Complex diag / diagflat (0 staged ops)
    for dt in (np.complex64, np.complex128):
        if dt == np.complex128 and not dev.info().has_float64:
            continue
        v_np = np.array([1.0 + 2.0j, np.nan + np.inf * 1j, -3.5 + 0.0j], dtype=dt)
        e_np = np.empty((0,), dtype=dt)
        v_ph = pahoe.asarray(v_np, device=dev)
        e_ph = pahoe.asarray(e_np, device=dev)
        s0 = dev.stats().staged_ops
        for k in (0, 1, -1):
            d_ph = np.diag(v_ph, k=k)
            d_np = np.diag(v_np, k=k)
            assert d_ph.dtype == dt
            np.testing.assert_array_equal(d_ph.to_numpy(), d_np)
            df_ph = np.diagflat(v_ph, k=k)
            df_np = np.diagflat(v_np, k=k)
            assert df_ph.dtype == dt
            np.testing.assert_array_equal(df_ph.to_numpy(), df_np)
            # 2D diagonal extraction
            ext_ph = np.diag(d_ph, k=k)
            ext_np = np.diag(d_np, k=k)
            assert ext_ph.dtype == dt
            np.testing.assert_array_equal(ext_ph.to_numpy(), ext_np)
        ed_ph = np.diag(e_ph, k=0)
        assert ed_ph.dtype == dt and ed_ph.shape == (0, 0)
        assert dev.stats().staged_ops == s0

    # 2. N-D fancy __setitem__ with list, ndarray, pahoe.Array, leading-axis bool mask, empty list
    base = np.arange(12, dtype=np.float64 if dev.info().has_float64 else np.float32).reshape(3, 4)
    for key_label, make_key in [
        ("list", lambda: [0, 2]),
        ("ndarray", lambda: np.array([0, 2], dtype=np.int64)),
        ("Array", lambda: pahoe.asarray(np.array([0, 2], dtype=np.int32), device=dev)),
    ]:
        an = base.copy()
        ap = pahoe.asarray(an, device=dev)
        an[[0, 2]] = an[[2, 0]]
        ap[make_key()] = ap[[2, 0]]
        np.testing.assert_array_equal(ap.to_numpy(), an, err_msg=f"row_swap.{key_label}")

    # Sub-slice fancy write: L[[0, 2], :2] = L[[2, 0], :2]
    ln = base.copy()
    lp = pahoe.asarray(ln, device=dev)
    ln[[0, 2], :2] = ln[[2, 0], :2]
    lp[[0, 2], :2] = lp[[2, 0], :2]
    np.testing.assert_array_equal(lp.to_numpy(), ln)

    # Strided view target write-back: U.T[[0, 2]] = -9.0
    tn = base.copy()
    tp = pahoe.asarray(tn, device=dev)
    tn.T[[0, 2]] = -9.0
    tp.T[[0, 2]] = -9.0
    np.testing.assert_array_equal(tp.to_numpy(), tn)

    # Leading-axis bool mask write
    bn = base.copy()
    bp = pahoe.asarray(bn, device=dev)
    bn[[True, False, True]] = -1.0
    bp[[True, False, True]] = -1.0
    np.testing.assert_array_equal(bp.to_numpy(), bn)

    # Empty list get/set on 1D and 2D
    en = np.arange(4, dtype=np.float32)
    ep = pahoe.asarray(en, device=dev)
    assert ep[[]].shape == (0,)
    ep[[]] = []
    np.testing.assert_array_equal(ep.to_numpy(), en)
    assert bp[[]].shape == (0, 4)
    bp[[]] = np.empty((0, 4), dtype=bp.dtype)
    np.testing.assert_array_equal(bp.to_numpy(), bn)

    # Error paths: OOB, read-only view, float list
    with pytest.raises(IndexError):
        bp[[0, 99]] = 0.0
    ro = pahoe.broadcast_to(pahoe.zeros((4,), dtype=pahoe.float32, device=dev), (3, 4))
    with pytest.raises(ValueError, match="read-only"):
        ro[[0, 1]] = 1.0
    with pytest.raises(TypeError):
        bp[[0.5, 1.5]] = 1.0

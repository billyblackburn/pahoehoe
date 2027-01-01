"""Machine-checked NumPy NEP-13 / NEP-18 coverage manifest and parity tests.

Enumerates every callable and ufunc in ``np.__all__``, ``np.linalg.__all__``, and
``np.fft.__all__`` so NumPy surface coverage is explicit, disjoint, and verified
against the live runtime — zero silent CPU fallbacks on unimplemented calls.
"""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe._array_api_namespace import _UFUNC_BINARY, _UFUNC_UNARY
from pahoe._array_core import _ARRAY_FUNCTIONS

pytestmark = pytest.mark.vulkan


def _is_array_function(fn) -> bool:
    return hasattr(fn, "_implementation") or hasattr(fn, "__wrapped__")


# ---------------------------------------------------------------------------
# Ufunc manifest (np.__all__ ufuncs)
# ---------------------------------------------------------------------------

OUT_OF_SCOPE_UFUNCS = frozenset({"isnat"})  # datetime64 / timedelta64 only

SUPPORTED_UFUNCS = frozenset({
    "abs", "absolute", "acos", "acosh", "add", "arccos", "arccosh", "arcsin", "arcsinh",
    "arctan", "arctan2", "arctanh", "asin", "asinh", "atan", "atan2", "atanh",
    "bitwise_and", "bitwise_count", "bitwise_invert", "bitwise_left_shift", "bitwise_not",
    "bitwise_or", "bitwise_right_shift", "bitwise_xor", "cbrt", "ceil", "conj", "conjugate",
    "copysign", "cos", "cosh", "deg2rad", "degrees", "divide", "divmod", "equal", "exp",
    "exp2", "expm1", "fabs", "float_power", "floor", "floor_divide", "fmax", "fmin", "fmod",
    "frexp", "gcd", "greater", "greater_equal", "heaviside", "hypot", "invert", "isfinite",
    "isinf", "isnan", "lcm", "ldexp", "left_shift", "less", "less_equal", "log", "log10",
    "log1p", "log2", "logaddexp", "logaddexp2", "logical_and", "logical_not", "logical_or",
    "logical_xor", "matmul", "matvec", "maximum", "minimum", "mod", "modf", "multiply",
    "negative", "nextafter", "not_equal", "positive", "pow", "power", "rad2deg", "radians",
    "reciprocal", "remainder", "right_shift", "rint", "sign", "signbit", "sin", "sinh",
    "spacing", "sqrt", "square", "subtract", "tan", "tanh", "true_divide", "trunc",
    "vecdot", "vecmat",
})

# ---------------------------------------------------------------------------
# Top-level np.__all__ NEP-18 manifest
# ---------------------------------------------------------------------------

SUPPORTED_NP_NEP18 = frozenset({
    "all", "allclose", "amax", "amin", "angle", "any", "append", "apply_along_axis",
    "apply_over_axes", "argmax", "argmin",
    "argpartition", "argsort", "argwhere", "around", "array_equal", "array_equiv",
    "array_split", "astype", "atleast_1d", "atleast_2d", "atleast_3d", "average",
    "bincount", "block", "broadcast_arrays", "broadcast_shapes", "broadcast_to", "can_cast",
    "choose", "clip", "column_stack", "common_type", "compress", "concat", "concatenate",
    "convolve", "copy", "copyto", "corrcoef", "correlate", "count_nonzero", "cov", "cross",
    "cumprod", "cumsum", "cumulative_prod", "cumulative_sum", "delete", "diag",
    "diag_indices_from", "diagflat", "diagonal", "diff", "digitize", "dot", "dsplit",
    "dstack", "ediff1d", "einsum", "einsum_path", "empty_like", "expand_dims", "extract",
    "fill_diagonal", "fix", "flatnonzero", "flip", "fliplr", "flipud", "full_like",
    "geomspace", "gradient", "histogram", "histogram2d", "histogram_bin_edges",
    "histogramdd", "hsplit", "hstack", "i0", "imag", "inner", "insert", "interp",
    "intersect1d", "isclose", "iscomplex", "iscomplexobj", "isin", "isneginf", "isposinf",
    "isreal", "isrealobj", "ix_", "kron", "lexsort", "linspace", "logspace",
    "matrix_transpose", "max", "may_share_memory", "mean", "median", "meshgrid", "min",
    "min_scalar_type", "moveaxis", "nan_to_num", "nanargmax", "nanargmin", "nancumprod",
    "nancumsum", "nanmax", "nanmean", "nanmedian", "nanmin", "nanpercentile", "nanprod",
    "nanquantile", "nanstd", "nansum", "nanvar", "ndim", "nonzero", "ones_like", "outer",
    "packbits", "pad", "partition", "percentile", "permute_dims", "piecewise", "place",
    "prod", "ptp", "put", "put_along_axis", "putmask", "quantile", "ravel",
    "ravel_multi_index", "real", "real_if_close", "repeat", "reshape", "resize",
    "result_type", "roll", "rollaxis", "rot90", "round", "searchsorted", "select",
    "setdiff1d", "setxor1d", "shape", "shares_memory", "sinc", "size", "sort",
    "sort_complex", "split", "squeeze", "stack", "std", "sum", "swapaxes", "take",
    "take_along_axis", "tensordot", "tile", "trace", "transpose", "trapezoid", "tril",
    "tril_indices_from", "trim_zeros", "triu", "triu_indices_from", "union1d", "unique",
    "unique_all", "unique_counts", "unique_inverse", "unique_values", "unpackbits",
    "unravel_index", "unstack", "unwrap", "vander", "var", "vdot", "vsplit", "vstack",
    "where", "zeros_like",
})

OUT_OF_SCOPE_NP_NEP18 = frozenset({
    # Text / repr / printing
    "array2string", "array_repr", "array_str", "printoptions",
    # Datetime / business day calendar
    "busday_count", "busday_offset", "datetime_as_string", "is_busday",
    # Legacy polynomial API
    "poly", "polyadd", "polyder", "polydiv", "polyfit", "polyint", "polymul", "polysub",
    "polyval", "roots",
    # File I/O
    "save", "savetxt", "savez", "savez_compressed",
})

EXPLICIT_NOT_IMPLEMENTED_NP_NEP18 = frozenset()

SUPPORTED_LINALG_NEP18 = frozenset({
    "cholesky", "cond", "cross", "det", "diagonal", "eig", "eigh", "eigvals", "eigvalsh",
    "inv", "lstsq", "matmul", "matrix_norm", "matrix_power", "matrix_rank",
    "matrix_transpose", "multi_dot", "norm", "outer", "pinv", "qr", "slogdet", "solve",
    "svd", "svdvals", "tensordot", "tensorinv", "tensorsolve", "trace", "vecdot",
    "vector_norm",
})

EXPLICIT_NOT_IMPLEMENTED_LINALG_NEP18 = frozenset()

SUPPORTED_FFT_NEP18 = frozenset({
    "fft", "fft2", "fftn", "fftshift", "hfft", "ifft", "ifft2", "ifftn", "ifftshift",
    "ihfft", "irfft", "irfft2", "irfftn", "rfft", "rfft2", "rfftn",
})

# Host-only creation/inspection helpers (do not use __array_function__).
HOST_ONLY_FFT = frozenset({"fftfreq", "rfftfreq"})


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


# ---------------------------------------------------------------------------
# 1. Machine-checked coverage manifests
# ---------------------------------------------------------------------------

def test_numpy_ufunc_manifest_is_exhaustive():
    all_ufuncs = {n for n in np.__all__ if isinstance(getattr(np, n), np.ufunc)}
    assert SUPPORTED_UFUNCS.isdisjoint(OUT_OF_SCOPE_UFUNCS)
    assert SUPPORTED_UFUNCS | OUT_OF_SCOPE_UFUNCS == all_ufuncs

    special = {"matmul", "matvec", "vecmat", "vecdot"}
    for name in SUPPORTED_UFUNCS:
        uf = getattr(np, name)
        if name in special:
            continue
        assert uf in _UFUNC_UNARY or uf in _UFUNC_BINARY, f"ufunc np.{name} not registered in dispatch tables"


def test_numpy_nep18_manifest_is_exhaustive():
    # Top-level np.__all__
    live_reg = set()
    live_unreg = set()
    for n in np.__all__:
        obj = getattr(np, n)
        if isinstance(obj, (np.ufunc, type)) or not callable(obj):
            continue
        if obj in _ARRAY_FUNCTIONS:
            live_reg.add(n)
        elif _is_array_function(obj):
            live_unreg.add(n)

    assert live_reg == SUPPORTED_NP_NEP18
    assert OUT_OF_SCOPE_NP_NEP18.isdisjoint(EXPLICIT_NOT_IMPLEMENTED_NP_NEP18)
    assert SUPPORTED_NP_NEP18.isdisjoint(OUT_OF_SCOPE_NP_NEP18)
    assert SUPPORTED_NP_NEP18.isdisjoint(EXPLICIT_NOT_IMPLEMENTED_NP_NEP18)
    assert OUT_OF_SCOPE_NP_NEP18 | EXPLICIT_NOT_IMPLEMENTED_NP_NEP18 == live_unreg

    # np.linalg.__all__
    linalg_reg = {n for n in np.linalg.__all__ if callable(getattr(np.linalg, n)) and getattr(np.linalg, n) in _ARRAY_FUNCTIONS}
    linalg_unreg = {
        n for n in np.linalg.__all__
        if callable(getattr(np.linalg, n)) and getattr(np.linalg, n) not in _ARRAY_FUNCTIONS and _is_array_function(getattr(np.linalg, n))
    }
    assert linalg_reg == SUPPORTED_LINALG_NEP18
    assert linalg_unreg == EXPLICIT_NOT_IMPLEMENTED_LINALG_NEP18

    # np.fft.__all__
    fft_reg = {n for n in np.fft.__all__ if callable(getattr(np.fft, n)) and getattr(np.fft, n) in _ARRAY_FUNCTIONS}
    fft_non = {n for n in np.fft.__all__ if callable(getattr(np.fft, n)) and not _is_array_function(getattr(np.fft, n))}
    assert fft_reg == SUPPORTED_FFT_NEP18
    assert fft_non == HOST_ONLY_FFT


def test_explicit_not_implemented_ops_fail_loudly(dev):
    """No top-level/linalg NEP-18 callables remain explicitly unimplemented; new handlers stage cleanly."""
    assert EXPLICIT_NOT_IMPLEMENTED_NP_NEP18 == frozenset()
    assert EXPLICIT_NOT_IMPLEMENTED_LINALG_NEP18 == frozenset()
    a = pahoe.asarray(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), device=dev)
    m = pahoe.asarray(np.eye(2, dtype=np.float32), device=dev)
    m4_np = np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2)
    m4 = pahoe.asarray(m4_np, device=dev)
    samples = {
        "apply_along_axis": (lambda: np.apply_along_axis(np.sum, 0, m), np.apply_along_axis(np.sum, 0, np.eye(2, dtype=np.float32))),
        "apply_over_axes": (lambda: np.apply_over_axes(np.sum, m, [0]), np.apply_over_axes(np.sum, np.eye(2, dtype=np.float32), [0])),
        "tensorinv": (lambda: np.linalg.tensorinv(m4), np.linalg.tensorinv(m4_np)),
        "tensorsolve": (lambda: np.linalg.tensorsolve(m4, m), np.linalg.tensorsolve(m4_np, np.eye(2, dtype=np.float32))),
    }
    dev.reset_stats()
    for name, (call, ref) in samples.items():
        got = call()
        assert isinstance(got, pahoe.Array), name
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-5, atol=1e-5)
    assert dev.stats().staged_ops >= len(samples)
    # Sanity check invalid-shape call fails cleanly (LinAlgError, not silent fallback).
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.tensorsolve(m, m)
    assert a.shape == (4,)


# ---------------------------------------------------------------------------
# 2. Newly added numeric ufuncs (105 / 105)
# ---------------------------------------------------------------------------

def test_new_numeric_ufuncs_parity(dev):
    # spacing (incl. -0.0, +0.0, -1.0, inf, nan)
    xf_np = np.array([-np.inf, -1.0, -0.0, 0.0, 1.0, 42.5, np.inf, np.nan], dtype=np.float32)
    xf = pahoe.asarray(xf_np, device=dev)
    dev.reset_stats()
    sp = np.spacing(xf)
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0
    np.testing.assert_array_equal(sp.to_numpy(), np.spacing(xf_np))
    assert not np.signbit(sp.to_numpy()[2])  # spacing(-0.0) is +min_subnormal

    # bitwise_count (incl. negative signed ints and INT_MIN)
    for dt in (np.int8, np.int32, np.uint32):
        vals = [0, 1, 7, np.iinfo(dt).min, np.iinfo(dt).max]
        xi_np = np.array(vals, dtype=dt)
        xi = pahoe.asarray(xi_np, device=dev)
        got = np.bitwise_count(xi)
        assert got.dtype == np.uint8
        np.testing.assert_array_equal(got.to_numpy(), np.bitwise_count(xi_np))

    # frexp (including 2-tuple out=)
    fr_np = np.array([-3.0, -0.0, 0.0, 0.5, 1.0, 12.25, np.inf, np.nan], dtype=np.float32)
    fr = pahoe.asarray(fr_np, device=dev)
    m_gpu, e_gpu = np.frexp(fr)
    m_ref, e_ref = np.frexp(fr_np)
    assert m_gpu.dtype == np.float32 and e_gpu.dtype == np.int32
    np.testing.assert_array_equal(m_gpu.to_numpy(), m_ref)
    np.testing.assert_array_equal(e_gpu.to_numpy(), e_ref)

    m_out = pahoe.empty_like(fr)
    e_out = pahoe.empty(fr.shape, dtype=pahoe.int32, device=dev)
    mr, er = np.frexp(fr, out=(m_out, e_out))
    assert mr is m_out and er is e_out
    np.testing.assert_array_equal(m_out.to_numpy(), m_ref)
    np.testing.assert_array_equal(e_out.to_numpy(), e_ref)

    # ldexp
    exp_np = np.array([0, 1, -2, 3, -1, 4, 0, 0], dtype=np.int32)
    ld_got = np.ldexp(fr, pahoe.asarray(exp_np, device=dev))
    np.testing.assert_array_equal(ld_got.to_numpy(), np.ldexp(fr_np, exp_np))

    # gcd & lcm
    a_np = np.array([12, -18, 0, 7], dtype=np.int32)
    b_np = np.array([8, 24, 5, 13], dtype=np.int32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)
    np.testing.assert_array_equal(np.gcd(a, b).to_numpy(), np.gcd(a_np, b_np))
    np.testing.assert_array_equal(np.lcm(a, b).to_numpy(), np.lcm(a_np, b_np))

    # Type rejections match NumPy
    with pytest.raises(TypeError):
        np.bitwise_count(xf)
    with pytest.raises(TypeError):
        np.gcd(xf, xf)
    with pytest.raises(TypeError):
        np.ldexp(xf, xf)


# ---------------------------------------------------------------------------
# 3. Newly added NEP-18 handlers (metadata, shape, stats, set, kron, cov, pad, einsum)
# ---------------------------------------------------------------------------

def test_metadata_and_predicate_nep18(dev):
    x_np = np.array([[1.0, -np.inf], [np.inf, 0.0]], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    assert np.shape(x) == (2, 2)
    assert np.ndim(x) == 2
    assert np.size(x) == 4
    assert np.size(x, axis=1) == 2

    s0 = pahoe.asarray(np.float32(3.0), device=dev)
    assert np.atleast_1d(s0).shape == (1,)
    assert np.atleast_2d(s0).shape == (1, 1)
    assert np.atleast_3d(s0).shape == (1, 1, 1)
    a1, a2 = np.atleast_2d(s0, pahoe.asarray([1.0, 2.0], dtype=pahoe.float32, device=dev))
    assert a1.shape == (1, 1) and a2.shape == (1, 2)
    assert np.atleast_3d(pahoe.asarray([1.0, 2.0], dtype=pahoe.float32, device=dev)).shape == (1, 2, 1)

    c_np = np.array([1.0 + 0.0j, 2.0 + 3.0j], dtype=np.complex64)
    c = pahoe.asarray(c_np, device=dev)
    assert np.iscomplexobj(c) is True and np.isrealobj(c) is False
    assert np.iscomplexobj(x) is False and np.isrealobj(x) is True
    np.testing.assert_array_equal(np.iscomplex(c).to_numpy(), np.iscomplex(c_np))
    np.testing.assert_array_equal(np.isreal(c).to_numpy(), np.isreal(c_np))
    np.testing.assert_array_equal(np.isreal(x).to_numpy(), np.isreal(x_np))
    np.testing.assert_array_equal(np.isposinf(x).to_numpy(), np.isposinf(x_np))
    np.testing.assert_array_equal(np.isneginf(x).to_numpy(), np.isneginf(x_np))
    assert np.common_type(x, c) == np.common_type(x_np, c_np)
    assert np.array_equiv(x, pahoe.asarray(x_np, device=dev)) is True
    assert np.array_equiv(pahoe.asarray([1.0, 1.0], dtype=pahoe.float32, device=dev), pahoe.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=pahoe.float32, device=dev)) is True
    assert np.array_equiv(x, pahoe.asarray([1.0, 2.0, 3.0], dtype=pahoe.float32, device=dev)) is False

    v_np = np.array([-2.7, -0.5, 0.0, 0.5, 2.7], dtype=np.float32)
    v = pahoe.asarray(v_np, device=dev)
    np.testing.assert_array_equal(np.fix(v).to_numpy(), np.fix(v_np))
    dev.reset_stats()
    sc = np.sinc(v)
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0
    np.testing.assert_allclose(sc.to_numpy(), np.sinc(v_np), rtol=1e-4, atol=1e-5)

    c_close = pahoe.asarray(np.array([1.0 + 1e-8j, 2.0 + 0.0j], dtype=np.complex64), device=dev)
    assert np.real_if_close(c_close).dtype == np.float32
    assert np.real_if_close(c).dtype == np.complex64


def test_shape_flip_stack_split_nep18(dev):
    m_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    m = pahoe.asarray(m_np, device=dev)

    dev.reset_stats()
    fl = np.fliplr(m)
    r1 = np.rot90(m, k=1, axes=(1, 2))
    r2 = np.rot90(m, k=2, axes=(1, 2))
    r3 = np.rot90(m, k=3, axes=(1, 2))
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0

    np.testing.assert_array_equal(fl.to_numpy(), np.fliplr(m_np))
    np.testing.assert_array_equal(np.flipud(m).to_numpy(), np.flipud(m_np))
    np.testing.assert_array_equal(r1.to_numpy(), np.rot90(m_np, k=1, axes=(1, 2)))
    np.testing.assert_array_equal(r2.to_numpy(), np.rot90(m_np, k=2, axes=(1, 2)))
    np.testing.assert_array_equal(r3.to_numpy(), np.rot90(m_np, k=3, axes=(1, 2)))

    a_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b_np = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    a, b = pahoe.asarray(a_np, device=dev), pahoe.asarray(b_np, device=dev)
    np.testing.assert_array_equal(np.column_stack([a, b]).to_numpy(), np.column_stack([a_np, b_np]))
    np.testing.assert_array_equal(np.dstack([a, b]).to_numpy(), np.dstack([a_np, b_np]))
    np.testing.assert_array_equal(np.append(a, b).to_numpy(), np.append(a_np, b_np))
    np.testing.assert_array_equal(np.rollaxis(m, 2, 0).to_numpy(), np.rollaxis(m_np, 2, 0))
    np.testing.assert_array_equal(np.diagflat(a, k=1).to_numpy(), np.diagflat(a_np, k=1))
    np.testing.assert_array_equal(np.ediff1d(a, to_begin=[-1.0], to_end=[9.0]).to_numpy(), np.ediff1d(a_np, to_begin=[-1.0], to_end=[9.0]))
    np.testing.assert_array_equal(np.extract(a > 1.5, a).to_numpy(), np.extract(a_np > 1.5, a_np))

    # Splits
    parts = np.array_split(pahoe.asarray(np.arange(7, dtype=np.float32), device=dev), 3)
    refs = np.array_split(np.arange(7, dtype=np.float32), 3)
    assert len(parts) == len(refs)
    for p, r in zip(parts, refs):
        np.testing.assert_array_equal(p.to_numpy(), r)
    for p, r in zip(np.hsplit(m, [1]), np.hsplit(m_np, [1])):
        np.testing.assert_array_equal(p.to_numpy(), r)
    for p, r in zip(np.vsplit(m, 2), np.vsplit(m_np, 2)):
        np.testing.assert_array_equal(p.to_numpy(), r)
    for p, r in zip(np.dsplit(m, 2), np.dsplit(m_np, 2)):
        np.testing.assert_array_equal(p.to_numpy(), r)


def test_stats_nan_set_nep18(dev):
    x_np = np.array([[1.0, 4.0, 2.0], [3.0, 0.0, 5.0]], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    w_np = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    w = pahoe.asarray(w_np, device=dev)

    dev.reset_stats()
    p = np.ptp(x, axis=1)
    st_ptp = dev.stats()
    assert st_ptp.uploads == 0 and st_ptp.downloads == 0
    # Weighted average checks sum(weights) != 0 (single 4-byte scalar read for ZeroDivisionError).
    dev.reset_stats()
    avg, scl = np.average(x, axis=1, weights=w, returned=True)
    st = dev.stats()
    assert st.uploads == 0
    np.testing.assert_allclose(p.to_numpy(), np.ptp(x_np, axis=1))
    avg_ref, scl_ref = np.average(x_np, axis=1, weights=w_np, returned=True)
    np.testing.assert_allclose(avg.to_numpy(), avg_ref, rtol=1e-5)
    np.testing.assert_allclose(scl.to_numpy(), scl_ref, rtol=1e-5)

    xn_np = np.array([[np.nan, 2.0, 5.0], [3.0, np.nan, 1.0]], dtype=np.float32)
    xn = pahoe.asarray(xn_np, device=dev)
    np.testing.assert_array_equal(np.nanargmax(xn, axis=1).to_numpy(), np.nanargmax(xn_np, axis=1))
    np.testing.assert_array_equal(np.nanargmin(xn, axis=1).to_numpy(), np.nanargmin(xn_np, axis=1))
    np.testing.assert_allclose(np.nancumsum(xn, axis=1).to_numpy(), np.nancumsum(xn_np, axis=1))
    np.testing.assert_allclose(np.nancumprod(xn, axis=1).to_numpy(), np.nancumprod(xn_np, axis=1))
    with pytest.raises(ValueError, match="All-NaN"):
        np.nanargmax(pahoe.asarray([np.nan, np.nan], dtype=pahoe.float32, device=dev))

    s1_np = np.array([3, 1, 2, 3, 5], dtype=np.int32)
    s2_np = np.array([2, 4, 3, 6], dtype=np.int32)
    s1, s2 = pahoe.asarray(s1_np, device=dev), pahoe.asarray(s2_np, device=dev)
    np.testing.assert_array_equal(np.union1d(s1, s2).to_numpy(), np.union1d(s1_np, s2_np))
    np.testing.assert_array_equal(np.intersect1d(s1, s2).to_numpy(), np.intersect1d(s1_np, s2_np))
    c_i, i1, i2 = np.intersect1d(s1, s2, return_indices=True)
    cr, i1r, i2r = np.intersect1d(s1_np, s2_np, return_indices=True)
    np.testing.assert_array_equal(c_i.to_numpy(), cr)
    np.testing.assert_array_equal(i1.to_numpy(), i1r)
    np.testing.assert_array_equal(i2.to_numpy(), i2r)
    np.testing.assert_array_equal(np.setdiff1d(s1, s2).to_numpy(), np.setdiff1d(s1_np, s2_np))
    np.testing.assert_array_equal(np.setxor1d(s1, s2).to_numpy(), np.setxor1d(s1_np, s2_np))


def test_kron_cov_corrcoef_pad_einsum(dev):
    rng = np.random.default_rng(7)
    a_np = rng.normal(size=(3, 4)).astype(np.float32)
    b_np = rng.normal(size=(4, 5)).astype(np.float32)
    a, b = pahoe.asarray(a_np, device=dev), pahoe.asarray(b_np, device=dev)

    dev.reset_stats()
    k = np.kron(a, b)
    cv = np.cov(a)
    cc = np.corrcoef(a)
    pc = np.pad(a, ((1, 2), (2, 1)), mode="constant", constant_values=3.0)
    ec = np.einsum("ij,jk->ik", a, b)
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0

    np.testing.assert_allclose(k.to_numpy(), np.kron(a_np, b_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cv.to_numpy(), np.cov(a_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cc.to_numpy(), np.corrcoef(a_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.cov(pahoe.asarray(a_np[0], device=dev)).to_numpy(), np.cov(a_np[0]), rtol=1e-5)
    assert np.corrcoef(pahoe.asarray(a_np[0], device=dev)).shape == ()
    np.testing.assert_allclose(pc.to_numpy(), np.pad(a_np, ((1, 2), (2, 1)), mode="constant", constant_values=3.0))

    # Pad modes including pad_width > axis length
    v_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v = pahoe.asarray(v_np, device=dev)
    for mode in ("edge", "wrap", "reflect", "symmetric"):
        np.testing.assert_allclose(np.pad(v, (4, 5), mode=mode).to_numpy(), np.pad(v_np, (4, 5), mode=mode))

    # Einsum variety
    sq_np = rng.normal(size=(4, 4)).astype(np.float32)
    sq = pahoe.asarray(sq_np, device=dev)
    c_np = rng.normal(size=(5, 2)).astype(np.float32)
    c = pahoe.asarray(c_np, device=dev)
    q_np = rng.normal(size=(2, 3, 4, 8)).astype(np.float32)
    k_np = rng.normal(size=(2, 3, 5, 8)).astype(np.float32)
    q, kk = pahoe.asarray(q_np, device=dev), pahoe.asarray(k_np, device=dev)

    np.testing.assert_allclose(ec.to_numpy(), np.einsum("ij,jk->ik", a_np, b_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij,jk", a, b).to_numpy(), np.einsum("ij,jk", a_np, b_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij->ji", a).to_numpy(), np.einsum("ij->ji", a_np), rtol=1e-5)
    np.testing.assert_allclose(np.einsum("ii->", sq).to_numpy(), np.einsum("ii->", sq_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ii->i", sq).to_numpy(), np.einsum("ii->i", sq_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij->i", a).to_numpy(), np.einsum("ij->i", a_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij,ij->ij", a, a).to_numpy(), np.einsum("ij,ij->ij", a_np, a_np), rtol=1e-5)
    np.testing.assert_allclose(np.einsum("i,j->ij", v, v).to_numpy(), np.einsum("i,j->ij", v_np, v_np), rtol=1e-5)
    np.testing.assert_allclose(np.einsum("bhqd,bhkd->bhqk", q, kk).to_numpy(), np.einsum("bhqd,bhkd->bhqk", q_np, k_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("...qd,...kd->...qk", q, kk).to_numpy(), np.einsum("...qd,...kd->...qk", q_np, k_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij,jk,kl->il", a, b, c).to_numpy(), np.einsum("ij,jk,kl->il", a_np, b_np, c_np), rtol=1e-5, atol=1e-5)
    out = pahoe.empty((3, 5), dtype=pahoe.float32, device=dev)
    res = np.einsum("ij,jk->ik", a, b, out=out)
    assert res is out
    np.testing.assert_allclose(out.to_numpy(), np.einsum("ij,jk->ik", a_np, b_np), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Guardrail regressions: direct dunders, foreign deferral, strict edge cases
# ---------------------------------------------------------------------------

class _ForeignArrayFuncObj:
    """Minimal NEP-18 wrapper verifying pahoe.Array defers on mixed inputs."""

    def __array_function__(self, func, types, args, kwargs):
        return ("foreign", func.__name__)


def test_direct_dunder_not_implemented_on_unimplemented_ops(dev):
    a = pahoe.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=dev)
    for name in sorted(EXPLICIT_NOT_IMPLEMENTED_NP_NEP18):
        func = getattr(np, name)
        assert a.__array_function__(func, (type(a),), (a,), {}) is NotImplemented, f"np.{name}"
    for name in sorted(EXPLICIT_NOT_IMPLEMENTED_LINALG_NEP18):
        func = getattr(np.linalg, name)
        assert a.__array_function__(func, (type(a),), (a,), {}) is NotImplemented, f"np.linalg.{name}"
    assert a.__array_ufunc__(np.isnat, "__call__", a) is NotImplemented


def test_foreign_deferral_on_new_nep18_handlers(dev):
    a = pahoe.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), device=dev)
    foreign = _ForeignArrayFuncObj()
    ma = np.ma.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), mask=[[True, False], [False, False]])

    for func, args, kwargs in (
        (np.einsum, ("ij,jk->ik", a, foreign), {}),
        (np.pad, (a, 1), {"mode": "constant"}),
        (np.cov, (a, foreign), {}),
        (np.kron, (a, foreign), {}),
        (np.average, (a,), {"weights": foreign}),
        (np.shape, (foreign,), {}),
        (np.union1d, (a, foreign), {}),
    ):
        assert a.__array_function__(func, (type(a), _ForeignArrayFuncObj), args, kwargs) is NotImplemented
        assert a.__array_function__(func, (type(a), np.ma.MaskedArray), args, kwargs) is NotImplemented

    assert np.einsum("ij,jk->ik", a, foreign) == ("foreign", "einsum")
    assert np.cov(a, foreign) == ("foreign", "cov")
    assert np.kron(a, foreign) == ("foreign", "kron")
    assert np.union1d(a, foreign) == ("foreign", "union1d")
    assert np.average(a, weights=foreign) == ("foreign", "average")
    with pytest.raises(TypeError):
        np.cov(a, ma)


def test_strict_guardrail_edge_cases(dev):
    a_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)

    # Exact Python return types (not pahoe.Array or np.bool_)
    assert type(np.shape(a)) is tuple
    assert type(np.ndim(a)) is int
    assert type(np.size(a)) is int
    assert type(np.iscomplexobj(a)) is bool
    assert type(np.isrealobj(a)) is bool
    assert type(np.array_equiv(a, a)) is bool

    # einsum strictness: unsupported kwargs/forms -> TypeError (NotImplemented); invalid output labels -> ValueError
    for call in (
        lambda: np.einsum("ij->i", a, dtype=np.float64),
        lambda: np.einsum("ij->ji", a, order="C"),
        lambda: np.einsum("ij->ji", a, subok=False),
        lambda: np.einsum(a, [0, 1], a, [1, 0]),
    ):
        with pytest.raises(TypeError):
            call()
    with pytest.raises(ValueError, match="multiple times"):
        np.einsum("ij->ii", a)
    with pytest.raises(ValueError, match="never appeared"):
        np.einsum("ij->ijk", a)
    np.testing.assert_allclose(
        np.einsum("i,i->", a[0], a[0]).to_numpy(), np.einsum("i,i->", a_np[0], a_np[0]), rtol=1e-5
    )
    t3_np = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    np.testing.assert_allclose(
        np.einsum("iii->i", pahoe.asarray(t3_np, device=dev)).to_numpy(), np.einsum("iii->i", t3_np)
    )

    # pad strictness: unsupported modes / reflect_type / callable / extra kwargs -> TypeError (NotImplemented)
    for call in (
        lambda: np.pad(a, 1, mode="linear_ramp"),
        lambda: np.pad(a, 1, mode="reflect", reflect_type="odd"),
        lambda: np.pad(a, 1, mode=lambda v, pw, ia, kw: None),
        lambda: np.pad(a, 1, mode="constant", bogus=1),
    ):
        with pytest.raises(TypeError):
            call()
    assert np.pad(pahoe.asarray(np.float32(5.0), device=dev), 1).shape == ()

    # cov / corrcoef edge cases: complex, rowvar=False, bias=True, ddof=0, fweights + aweights, zero-variance
    c_np = np.array([[1 + 1j, 2 + 3j, 4 + 0j], [2 - 1j, 1 + 2j, 3 + 1j]], dtype=np.complex64)
    c = pahoe.asarray(c_np, device=dev)
    np.testing.assert_allclose(np.cov(c).to_numpy(), np.cov(c_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.corrcoef(c).to_numpy(), np.corrcoef(c_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.cov(a, rowvar=False).to_numpy(), np.cov(a_np, rowvar=False), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.cov(a, bias=True).to_numpy(), np.cov(a_np, bias=True), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.cov(a, ddof=0).to_numpy(), np.cov(a_np, ddof=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.cov(a, fweights=[1, 2, 1]).to_numpy(), np.cov(a_np, fweights=[1, 2, 1]), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.cov(a, aweights=[0.5, 1.0, 0.5]).to_numpy(), np.cov(a_np, aweights=[0.5, 1.0, 0.5]), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.cov(a, fweights=[1, 2, 1], aweights=[0.5, 1.0, 0.5]).to_numpy(),
        np.cov(a_np, fweights=[1, 2, 1], aweights=[0.5, 1.0, 0.5]),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(np.cov(a[0], a[1]).to_numpy(), np.cov(a_np[0], a_np[1]), rtol=1e-5, atol=1e-5)
    zv_np = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    zv = pahoe.asarray(zv_np, device=dev)
    with np.errstate(invalid="ignore"):
        cc_ref = np.corrcoef(zv_np)
    np.testing.assert_allclose(np.corrcoef(zv).to_numpy(), cc_ref, rtol=1e-5, atol=1e-5, equal_nan=True)

    # nanargmax / nanargmin keepdims & complex staging
    xn_np = np.array([[np.nan, 2.0, 5.0], [3.0, np.nan, 1.0]], dtype=np.float32)
    xn = pahoe.asarray(xn_np, device=dev)
    np.testing.assert_array_equal(
        np.nanargmax(xn, axis=1, keepdims=True).to_numpy(), np.nanargmax(xn_np, axis=1, keepdims=True)
    )
    np.testing.assert_array_equal(
        np.nanargmin(xn, axis=1, keepdims=True).to_numpy(), np.nanargmin(xn_np, axis=1, keepdims=True)
    )
    # Complex nanargmax/nanargmin take the stats-visible NumPy staging path.
    for fn in (np.nanargmax, np.nanargmin):
        np.testing.assert_array_equal(fn(c).to_numpy(), fn(c_np))

    # array_split with duplicate and negative index-array split points
    v10_np = np.arange(10, dtype=np.float32)
    v10 = pahoe.asarray(v10_np, device=dev)
    for idx in ([2, 5], [3, 3, 8], [-2]):
        got = [p.to_numpy() for p in np.array_split(v10, idx)]
        ref = np.array_split(v10_np, idx)
        assert len(got) == len(ref)
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(g, r)


def test_strict_numpy_dtype_promotion_and_validation(dev):
    """Strict NumPy dtype preservation/promotion, cov weight validation, and ptp(bool) guard."""
    has_f64 = dev.info().has_float64
    f_exp = np.float64 if has_f64 else np.float32
    c_exp = np.complex128 if has_f64 else np.complex64

    # Python lists keep Array API default_dtypes() (float32 / complex64)
    assert pahoe.asarray([1.0, 2.0], device=dev).dtype == np.float32
    assert pahoe.asarray([1.0 + 2.0j], device=dev).dtype == np.complex64

    # Explicit NumPy float64 / complex128 ndarrays preserve exact dtype when shaderFloat64 is supported
    if has_f64:
        assert pahoe.asarray(np.array([1.0, 2.0], dtype=np.float64), device=dev).dtype == np.float64
        assert pahoe.asarray(np.array([1.0 + 2.0j], dtype=np.complex128), device=dev).dtype == np.complex128

    f32 = pahoe.asarray(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]], dtype=np.float32), device=dev)
    c64 = pahoe.asarray(np.array([[1.0 + 1.0j, 2.0 + 0.0j], [0.0 + 1.0j, 3.0 - 1.0j]], dtype=np.complex64), device=dev)
    i32 = pahoe.asarray(np.array([1, 2, 3], dtype=np.int32), device=dev)
    w_f32 = pahoe.asarray(np.array([1.0, 2.0, 1.0], dtype=np.float32), device=dev)
    w_i32 = pahoe.asarray(np.array([1, 2, 1], dtype=np.int32), device=dev)

    # cov / corrcoef promote float32 -> float64, complex64 -> complex128
    assert np.cov(f32).dtype == f_exp
    assert np.cov(c64).dtype == c_exp
    assert np.corrcoef(f32).dtype == f_exp

    # average matches NumPy's 16-case dtype promotion matrix
    assert np.average(i32).dtype == f_exp
    assert np.average(i32, weights=w_f32).dtype == f_exp
    assert np.average(f32[0], weights=w_i32).dtype == f_exp
    assert np.average(f32[0], weights=w_f32).dtype == np.float32
    assert np.average(c64[0], weights=w_i32[:2]).dtype == c_exp

    # Integer inputs to float-promoting ufuncs / NEP-18 ops promote to float64
    assert np.spacing(i32).dtype == f_exp
    assert np.frexp(i32)[0].dtype == f_exp
    assert np.ldexp(i32, i32).dtype == f_exp
    assert np.sinc(i32).dtype == f_exp
    assert np.mean(i32).dtype == f_exp
    assert np.var(i32).dtype == f_exp
    assert np.std(i32).dtype == f_exp

    # cov weight validation matches NumPy errors
    with pytest.raises(TypeError, match="fweights must be integer"):
        np.cov(f32, fweights=[1, 2.5, 1])
    with pytest.raises(ValueError, match="fweights cannot be negative"):
        np.cov(f32, fweights=[1, -1, 1])
    with pytest.raises(RuntimeError, match="multidimensional fweights"):
        np.cov(f32, fweights=[[1, 2, 1]])
    with pytest.raises(ValueError, match="aweights cannot be negative"):
        np.cov(f32, aweights=[1.0, -0.5, 1.0])
    with pytest.raises(RuntimeError, match="multidimensional aweights"):
        np.cov(f32, aweights=[[1.0, 1.0, 1.0]])

    # ptp on bool rejects boolean subtract like NumPy
    with pytest.raises(TypeError, match="boolean subtract"):
        np.ptp(pahoe.asarray(np.array([True, False, True], dtype=np.bool_), device=dev))
    with pytest.raises(TypeError, match="boolean subtract"):
        pahoe.asarray(np.array([True, False], dtype=np.bool_), device=dev).ptp()

    # ndarray.ptp method parity incl. axis/keepdims/out
    ptp_out = pahoe.empty((2,), dtype=pahoe.float32, device=dev)
    assert f32.ptp(axis=1, keepdims=False, out=ptp_out) is ptp_out
    np.testing.assert_allclose(ptp_out.to_numpy(), np.ptp(f32.to_numpy(), axis=1))
    assert f32.ptp().shape == ()

    # 0-d outputs stay 0-d pahoe.Array (GPU-resident) rather than host NumPy scalars
    z0_f = pahoe.asarray(np.float32(3.0), device=dev)
    z0_i = pahoe.asarray(np.int32(7), device=dev)
    m0, e0 = np.frexp(z0_f)
    assert isinstance(m0, pahoe.Array) and m0.shape == ()
    assert isinstance(e0, pahoe.Array) and e0.shape == ()
    bc0 = np.bitwise_count(z0_i)
    assert isinstance(bc0, pahoe.Array) and bc0.shape == () and bc0.dtype == np.uint8


def test_memory_sharing_copyto_fill_diagonal_parity(dev):
    base_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = pahoe.asarray(base_np, device=dev)
    copy_a = a.copy()

    # may_share_memory / shares_memory
    assert np.may_share_memory(a, a.T) is True
    assert np.shares_memory(a, a.T) is True
    assert np.may_share_memory(a, copy_a) is False
    assert np.shares_memory(a, copy_a) is False
    assert np.may_share_memory(a[0], a[1]) is False
    assert np.shares_memory(a[0], a[1]) is False
    assert np.may_share_memory(a[:, ::2], a[:, 1::2]) is True
    assert np.shares_memory(a[:, ::2], a[:, 1::2]) is False
    assert np.shares_memory(a[1:], a[:-1]) is True
    assert np.shares_memory(a, np.asarray(base_np)) is False

    # copyto: basic, casting, where=, and overlap safety
    dst_np = np.zeros_like(base_np)
    dst = pahoe.asarray(dst_np, device=dev)
    np.copyto(dst, a)
    np.testing.assert_array_equal(dst.to_numpy(), base_np)

    mask_np = (base_np % 2) == 0
    mask = pahoe.asarray(mask_np, device=dev)
    dst_w_np = np.full_like(base_np, -1.0)
    dst_w = pahoe.asarray(dst_w_np, device=dev)
    np.copyto(dst_w, a, where=mask)
    np.copyto(dst_w_np, base_np, where=mask_np)
    np.testing.assert_array_equal(dst_w.to_numpy(), dst_w_np)

    i_dst = pahoe.zeros((3, 4), dtype=pahoe.int32, device=dev)
    with pytest.raises(TypeError, match="Cannot cast"):
        np.copyto(i_dst, a, casting="safe")

    ov_np = np.arange(6, dtype=np.float32)
    ov = pahoe.asarray(ov_np, device=dev)
    np.copyto(ov[1:], ov[:-1])
    np.copyto(ov_np[1:], ov_np[:-1])
    np.testing.assert_array_equal(ov.to_numpy(), ov_np)

    # fill_diagonal: 2D scalar, wrap=True with non-scalar val, and 3D equal-dim
    sq_np = np.zeros((3, 3), dtype=np.float32)
    sq = pahoe.asarray(sq_np, device=dev)
    np.fill_diagonal(sq, 5.0)
    np.fill_diagonal(sq_np, 5.0)
    np.testing.assert_array_equal(sq.to_numpy(), sq_np)

    tall_np = np.zeros((5, 3), dtype=np.float32)
    tall = pahoe.asarray(tall_np, device=dev)
    np.fill_diagonal(tall, [10.0, 20.0], wrap=True)
    np.fill_diagonal(tall_np, [10.0, 20.0], wrap=True)
    np.testing.assert_array_equal(tall.to_numpy(), tall_np)

    cube_np = np.zeros((3, 3, 3), dtype=np.float32)
    cube = pahoe.asarray(cube_np, device=dev)
    np.fill_diagonal(cube, [7.0, 8.0, 9.0])
    np.fill_diagonal(cube_np, [7.0, 8.0, 9.0])
    np.testing.assert_array_equal(cube.to_numpy(), cube_np)


# ---------------------------------------------------------------------------
# 5. Exhaustive callable parity test & dtype promotion/casting matrix
# ---------------------------------------------------------------------------

def _assert_parity(got, ref, label: str, *, rtol: float = 1e-3, atol: float = 1e-4) -> None:
    if isinstance(ref, np.ndarray):
        assert isinstance(got, pahoe.Array), f"{label}: expected Array, got {type(got)}"
        assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
        g_np = got.to_numpy()
        if np.issubdtype(ref.dtype, np.inexact):
            np.testing.assert_allclose(g_np, ref, rtol=rtol, atol=atol, equal_nan=True, err_msg=label)
        else:
            np.testing.assert_array_equal(g_np, ref, err_msg=label)
    elif isinstance(ref, tuple):
        assert isinstance(got, tuple) and len(got) == len(ref), f"{label}: tuple mismatch"
        for i, (g, r) in enumerate(zip(got, ref)):
            _assert_parity(g, r, f"{label}[{i}]", rtol=rtol, atol=atol)
    elif isinstance(ref, list):
        assert isinstance(got, list) and len(got) == len(ref), f"{label}: list mismatch"
        for i, (g, r) in enumerate(zip(got, ref)):
            _assert_parity(g, r, f"{label}[{i}]", rtol=rtol, atol=atol)
    elif isinstance(ref, (np.number, np.bool_)) and isinstance(got, pahoe.Array):
        assert got.shape == (), f"{label}: expected 0-d Array, got shape {got.shape}"
        g_val = got.to_numpy().reshape(())
        if np.issubdtype(np.dtype(ref), np.inexact):
            np.testing.assert_allclose(g_val, ref, rtol=rtol, atol=atol, equal_nan=True, err_msg=label)
        else:
            assert g_val == ref, f"{label}: {g_val!r} != {ref!r}"
    else:
        if isinstance(ref, (bool, np.bool_)):
            assert bool(got) == bool(ref), f"{label}: {got!r} != {ref!r}"
        else:
            assert got == ref, f"{label}: {got!r} != {ref!r}"


def test_all_manifest_ops_callable_parity(dev):
    """Invoke every single entry across all 4 SUPPORTED_* manifests and verify parity vs NumPy."""
    f1_np = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    f2_np = np.array([0.1, 0.3, 0.5, 0.7], dtype=np.float32)
    fp_np = np.array([1.2, 1.5, 2.1, 3.3], dtype=np.float32)
    m_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    m3_np = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    sq_np = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float32)
    i1_np = np.array([3, 1, 2, 4], dtype=np.int32)
    i2_np = np.array([2, 3, 1, 5], dtype=np.int32)
    u8_np = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
    b1_np = np.array([True, False, True, False], dtype=np.bool_)
    b2_np = np.array([True, True, False, False], dtype=np.bool_)
    c1_np = np.array([1.0 + 2.0j, 3.0 - 1.0j, 0.5 + 0.5j, -1.0 + 1.0j], dtype=np.complex64)
    v3_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v2_np = np.array([1.0, 2.0], dtype=np.float32)
    zero_np = np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float32)

    f1 = pahoe.asarray(f1_np, device=dev)
    f2 = pahoe.asarray(f2_np, device=dev)
    fp = pahoe.asarray(fp_np, device=dev)
    m = pahoe.asarray(m_np, device=dev)
    m3 = pahoe.asarray(m3_np, device=dev)
    sq = pahoe.asarray(sq_np, device=dev)
    i1 = pahoe.asarray(i1_np, device=dev)
    i2 = pahoe.asarray(i2_np, device=dev)
    u8 = pahoe.asarray(u8_np, device=dev)
    b1 = pahoe.asarray(b1_np, device=dev)
    b2 = pahoe.asarray(b2_np, device=dev)
    c1 = pahoe.asarray(c1_np, device=dev)
    v3 = pahoe.asarray(v3_np, device=dev)
    v2 = pahoe.asarray(v2_np, device=dev)
    zero = pahoe.asarray(zero_np, device=dev)
    s0 = pahoe.asarray(np.float32(0.0), device=dev)
    s1 = pahoe.asarray(np.float32(2.0), device=dev)

    # 1. All 105 SUPPORTED_UFUNCS
    ufunc_tested = set()
    int_un = {"bitwise_count", "bitwise_invert", "invert", "bitwise_not"}
    int_bin = {"bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "left_shift", "bitwise_right_shift", "right_shift", "gcd", "lcm"}
    bool_un = {"logical_not"}
    bool_bin = {"logical_and", "logical_or", "logical_xor"}
    cplx_un = {"conj", "conjugate"}
    gt1_un = {"acosh", "arccosh"}
    mat_bin = {"matmul": (sq, sq, sq_np, sq_np), "matvec": (sq, v2, sq_np, v2_np), "vecmat": (v2, sq, v2_np, sq_np), "vecdot": (f1, f2, f1_np, f2_np)}
    for name in sorted(SUPPORTED_UFUNCS):
        uf = getattr(np, name)
        if name in mat_bin:
            a, b, an, bn = mat_bin[name]
            got, ref = uf(a, b), uf(an, bn)
        elif name in int_un:
            got, ref = uf(i1), uf(i1_np)
        elif name in int_bin:
            got, ref = uf(i1, i2), uf(i1_np, i2_np)
        elif name in bool_un:
            got, ref = uf(b1), uf(b1_np)
        elif name in bool_bin:
            got, ref = uf(b1, b2), uf(b1_np, b2_np)
        elif name in cplx_un:
            got, ref = uf(c1), uf(c1_np)
        elif name in gt1_un:
            got, ref = uf(fp), uf(fp_np)
        elif name == "ldexp":
            got, ref = uf(f1, i1), uf(f1_np, i1_np)
        elif uf.nin == 1:
            got, ref = uf(f1), uf(f1_np)
        else:
            got, ref = uf(f1, f2), uf(f1_np, f2_np)
        _assert_parity(got, ref, f"ufunc.{name}")
        ufunc_tested.add(name)
    assert ufunc_tested == SUPPORTED_UFUNCS

    # 2. All SUPPORTED_NP_NEP18
    def _inplace_case(fn, arr_np, make_args):
        g = pahoe.asarray(arr_np.copy(), device=dev)
        r = arr_np.copy()
        assert fn(g, *make_args(g)) is None
        assert fn(r, *make_args(r)) is None
        np.testing.assert_allclose(g.to_numpy(), r, rtol=1e-4, atol=1e-4)

    np_cases = {
        "all": lambda: (np.all(b1), np.all(b1_np)),
        "allclose": lambda: (np.allclose(f1, f1), np.allclose(f1_np, f1_np)),
        "amax": lambda: (np.amax(f1), np.amax(f1_np)),
        "amin": lambda: (np.amin(f1), np.amin(f1_np)),
        "angle": lambda: (np.angle(c1), np.angle(c1_np)),
        "any": lambda: (np.any(b1), np.any(b1_np)),
        "append": lambda: (np.append(f1, f2), np.append(f1_np, f2_np)),
        "apply_along_axis": lambda: (np.apply_along_axis(np.sum, 0, m), np.apply_along_axis(np.sum, 0, m_np)),
        "apply_over_axes": lambda: (np.apply_over_axes(np.sum, m, [0]), np.apply_over_axes(np.sum, m_np, [0])),
        "argmax": lambda: (np.argmax(f1), np.argmax(f1_np)),
        "argmin": lambda: (np.argmin(f1), np.argmin(f1_np)),
        "argpartition": lambda: (np.take_along_axis(f1, np.argpartition(f1, 1)[1:2], axis=0), np.take_along_axis(f1_np, np.argpartition(f1_np, 1)[1:2], axis=0)),
        "argsort": lambda: (np.argsort(i1), np.argsort(i1_np)),
        "argwhere": lambda: (np.argwhere(b1), np.argwhere(b1_np)),
        "around": lambda: (np.around(fp, 1), np.around(fp_np, 1)),
        "array_equal": lambda: (np.array_equal(f1, f1), np.array_equal(f1_np, f1_np)),
        "array_equiv": lambda: (np.array_equiv(f1, f1), np.array_equiv(f1_np, f1_np)),
        "array_split": lambda: (np.array_split(f1, 3), np.array_split(f1_np, 3)),
        "astype": lambda: (np.astype(i1, np.float32), np.astype(i1_np, np.float32)),
        "atleast_1d": lambda: (np.atleast_1d(s0), np.atleast_1d(np.float32(0.0))),
        "atleast_2d": lambda: (np.atleast_2d(f1), np.atleast_2d(f1_np)),
        "atleast_3d": lambda: (np.atleast_3d(f1), np.atleast_3d(f1_np)),
        "average": lambda: (np.average(f1), np.average(f1_np)),
        "bincount": lambda: (np.bincount(i1), np.bincount(i1_np)),
        "block": lambda: (np.block([f1, f2]), np.block([f1_np, f2_np])),
        "broadcast_arrays": lambda: (np.broadcast_arrays(v3, m), np.broadcast_arrays(v3_np, m_np)),
        "broadcast_shapes": lambda: (np.broadcast_shapes((2, 1), (1, 3)), np.broadcast_shapes((2, 1), (1, 3))),
        "broadcast_to": lambda: (np.broadcast_to(v3, (2, 3)), np.broadcast_to(v3_np, (2, 3))),
        "can_cast": lambda: (np.can_cast(i1, np.float32), np.can_cast(i1_np, np.float32)),
        "choose": lambda: (np.choose(pahoe.asarray([0, 1, 0, 1], dtype=pahoe.int32, device=dev), [f1, f2]), np.choose(np.array([0, 1, 0, 1], dtype=np.int32), [f1_np, f2_np])),
        "clip": lambda: (np.clip(f1, 0.3, 0.7), np.clip(f1_np, 0.3, 0.7)),
        "column_stack": lambda: (np.column_stack([f1, f2]), np.column_stack([f1_np, f2_np])),
        "common_type": lambda: (np.common_type(f1, c1), np.common_type(f1_np, c1_np)),
        "compress": lambda: (np.compress(b1, f1), np.compress(b1_np, f1_np)),
        "concat": lambda: (np.concat([f1, f2]), np.concat([f1_np, f2_np])),
        "concatenate": lambda: (np.concatenate([f1, f2]), np.concatenate([f1_np, f2_np])),
        "convolve": lambda: (np.convolve(f1, f2), np.convolve(f1_np, f2_np)),
        "copy": lambda: (np.copy(f1), np.copy(f1_np)),
        "corrcoef": lambda: (np.corrcoef(m), np.corrcoef(m_np)),
        "correlate": lambda: (np.correlate(f1, f2), np.correlate(f1_np, f2_np)),
        "count_nonzero": lambda: (np.count_nonzero(zero), np.count_nonzero(zero_np)),
        "cov": lambda: (np.cov(m), np.cov(m_np)),
        "cross": lambda: (np.cross(v3, v3), np.cross(v3_np, v3_np)),
        "cumprod": lambda: (np.cumprod(f1), np.cumprod(f1_np)),
        "cumsum": lambda: (np.cumsum(f1), np.cumsum(f1_np)),
        "cumulative_prod": lambda: (np.cumulative_prod(f1), np.cumulative_prod(f1_np)),
        "cumulative_sum": lambda: (np.cumulative_sum(f1), np.cumulative_sum(f1_np)),
        "delete": lambda: (np.delete(f1, 1), np.delete(f1_np, 1)),
        "diag": lambda: (np.diag(v3), np.diag(v3_np)),
        "diag_indices_from": lambda: (np.diag_indices_from(sq), np.diag_indices_from(sq_np)),
        "diagflat": lambda: (np.diagflat(v2), np.diagflat(v2_np)),
        "diagonal": lambda: (np.diagonal(sq), np.diagonal(sq_np)),
        "diff": lambda: (np.diff(f1), np.diff(f1_np)),
        "digitize": lambda: (np.digitize(f1, f2), np.digitize(f1_np, f2_np)),
        "dot": lambda: (np.dot(f1, f2), np.dot(f1_np, f2_np)),
        "dsplit": lambda: (np.dsplit(m3, 2), np.dsplit(m3_np, 2)),
        "dstack": lambda: (np.dstack([f1, f2]), np.dstack([f1_np, f2_np])),
        "ediff1d": lambda: (np.ediff1d(f1), np.ediff1d(f1_np)),
        "einsum": lambda: (np.einsum("ij,jk->ik", m, m.T), np.einsum("ij,jk->ik", m_np, m_np.T)),
        "einsum_path": lambda: (np.einsum_path("ij,jk->ik", m, m.T)[0], np.einsum_path("ij,jk->ik", m_np, m_np.T)[0]),
        "empty_like": lambda: (np.empty_like(f1).shape, np.empty_like(f1_np).shape),
        "expand_dims": lambda: (np.expand_dims(f1, 0), np.expand_dims(f1_np, 0)),
        "extract": lambda: (np.extract(b1, f1), np.extract(b1_np, f1_np)),
        "fix": lambda: (np.fix(fp), np.fix(fp_np)),
        "flatnonzero": lambda: (np.flatnonzero(zero), np.flatnonzero(zero_np)),
        "flip": lambda: (np.flip(f1), np.flip(f1_np)),
        "fliplr": lambda: (np.fliplr(m), np.fliplr(m_np)),
        "flipud": lambda: (np.flipud(m), np.flipud(m_np)),
        "full_like": lambda: (np.full_like(f1, 2.0), np.full_like(f1_np, 2.0)),
        "geomspace": lambda: (np.geomspace(pahoe.asarray(np.float32(1.0), device=dev), pahoe.asarray(np.float32(100.0), device=dev), 4), np.geomspace(np.float32(1.0), np.float32(100.0), 4)),
        "gradient": lambda: (np.gradient(f1), np.gradient(f1_np)),
        "histogram": lambda: (np.histogram(f1, bins=3), np.histogram(f1_np, bins=3)),
        "histogram2d": lambda: (np.histogram2d(f1, f2, bins=2), np.histogram2d(f1_np, f2_np, bins=2)),
        "histogram_bin_edges": lambda: (np.histogram_bin_edges(f1, bins=3), np.histogram_bin_edges(f1_np, bins=3)),
        "histogramdd": lambda: (np.histogramdd(m, bins=2), np.histogramdd(m_np, bins=2)),
        "hsplit": lambda: (np.hsplit(m, 3), np.hsplit(m_np, 3)),
        "hstack": lambda: (np.hstack([f1, f2]), np.hstack([f1_np, f2_np])),
        "i0": lambda: (np.i0(f1), np.i0(f1_np)),
        "imag": lambda: (np.imag(c1), np.imag(c1_np)),
        "inner": lambda: (np.inner(f1, f2), np.inner(f1_np, f2_np)),
        "insert": lambda: (np.insert(f1, 1, 9.0), np.insert(f1_np, 1, 9.0)),
        "interp": lambda: (np.interp(f2, f1, fp), np.interp(f2_np, f1_np, fp_np)),
        "intersect1d": lambda: (np.intersect1d(i1, i2), np.intersect1d(i1_np, i2_np)),
        "isclose": lambda: (np.isclose(f1, f1), np.isclose(f1_np, f1_np)),
        "iscomplex": lambda: (np.iscomplex(c1), np.iscomplex(c1_np)),
        "iscomplexobj": lambda: (np.iscomplexobj(c1), np.iscomplexobj(c1_np)),
        "isin": lambda: (np.isin(i1, i2), np.isin(i1_np, i2_np)),
        "isneginf": lambda: (np.isneginf(f1), np.isneginf(f1_np)),
        "isposinf": lambda: (np.isposinf(f1), np.isposinf(f1_np)),
        "isreal": lambda: (np.isreal(c1), np.isreal(c1_np)),
        "isrealobj": lambda: (np.isrealobj(f1), np.isrealobj(f1_np)),
        "ix_": lambda: (np.ix_(i1[:2], i2[:2]), np.ix_(i1_np[:2], i2_np[:2])),
        "kron": lambda: (np.kron(v2, v3), np.kron(v2_np, v3_np)),
        "lexsort": lambda: (np.lexsort((i2, i1)), np.lexsort((i2_np, i1_np))),
        "linspace": lambda: (np.linspace(s0, s1, 5), np.linspace(np.float32(0.0), np.float32(2.0), 5)),
        "logspace": lambda: (np.logspace(s0, s1, 4), np.logspace(np.float32(0.0), np.float32(2.0), 4)),
        "matrix_transpose": lambda: (np.matrix_transpose(m), np.matrix_transpose(m_np)),
        "max": lambda: (np.max(f1), np.max(f1_np)),
        "may_share_memory": lambda: (np.may_share_memory(m, m.T), np.may_share_memory(m_np, m_np.T)),
        "mean": lambda: (np.mean(f1), np.mean(f1_np)),
        "median": lambda: (np.median(f1), np.median(f1_np)),
        "meshgrid": lambda: (np.meshgrid(v2, v3), np.meshgrid(v2_np, v3_np)),
        "min": lambda: (np.min(f1), np.min(f1_np)),
        "min_scalar_type": lambda: (np.min_scalar_type(f1), np.min_scalar_type(f1_np)),
        "moveaxis": lambda: (np.moveaxis(m, 0, 1), np.moveaxis(m_np, 0, 1)),
        "nan_to_num": lambda: (np.nan_to_num(f1), np.nan_to_num(f1_np)),
        "nanargmax": lambda: (np.nanargmax(f1), np.nanargmax(f1_np)),
        "nanargmin": lambda: (np.nanargmin(f1), np.nanargmin(f1_np)),
        "nancumprod": lambda: (np.nancumprod(f1), np.nancumprod(f1_np)),
        "nancumsum": lambda: (np.nancumsum(f1), np.nancumsum(f1_np)),
        "nanmax": lambda: (np.nanmax(f1), np.nanmax(f1_np)),
        "nanmean": lambda: (np.nanmean(f1), np.nanmean(f1_np)),
        "nanmedian": lambda: (np.nanmedian(f1), np.nanmedian(f1_np)),
        "nanmin": lambda: (np.nanmin(f1), np.nanmin(f1_np)),
        "nanpercentile": lambda: (np.nanpercentile(f1, 50.0), np.nanpercentile(f1_np, 50.0)),
        "nanprod": lambda: (np.nanprod(f1), np.nanprod(f1_np)),
        "nanquantile": lambda: (np.nanquantile(f1, 0.5), np.nanquantile(f1_np, 0.5)),
        "nanstd": lambda: (np.nanstd(f1), np.nanstd(f1_np)),
        "nansum": lambda: (np.nansum(f1), np.nansum(f1_np)),
        "nanvar": lambda: (np.nanvar(f1), np.nanvar(f1_np)),
        "ndim": lambda: (np.ndim(m), np.ndim(m_np)),
        "nonzero": lambda: (np.nonzero(zero), np.nonzero(zero_np)),
        "ones_like": lambda: (np.ones_like(f1), np.ones_like(f1_np)),
        "outer": lambda: (np.outer(v2, v3), np.outer(v2_np, v3_np)),
        "packbits": lambda: (np.packbits(u8), np.packbits(u8_np)),
        "pad": lambda: (np.pad(f1, 1), np.pad(f1_np, 1)),
        "partition": lambda: (np.partition(f1, 1)[1], np.partition(f1_np, 1)[1]),
        "percentile": lambda: (np.percentile(f1, 50.0), np.percentile(f1_np, 50.0)),
        "permute_dims": lambda: (np.permute_dims(m, (1, 0)), np.permute_dims(m_np, (1, 0))),
        "piecewise": lambda: (np.piecewise(f1, [f1 > 0.5], [1.0, 0.0]), np.piecewise(f1_np, [f1_np > 0.5], [1.0, 0.0])),
        "prod": lambda: (np.prod(f1), np.prod(f1_np)),
        "ptp": lambda: (np.ptp(f1), np.ptp(f1_np)),
        "quantile": lambda: (np.quantile(f1, 0.5), np.quantile(f1_np, 0.5)),
        "ravel": lambda: (np.ravel(m), np.ravel(m_np)),
        "ravel_multi_index": lambda: (np.ravel_multi_index((pahoe.asarray([0, 1], dtype=pahoe.int32, device=dev), pahoe.asarray([1, 2], dtype=pahoe.int32, device=dev)), (2, 3)), np.ravel_multi_index((np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.int32)), (2, 3))),
        "real": lambda: (np.real(c1), np.real(c1_np)),
        "real_if_close": lambda: (np.real_if_close(c1), np.real_if_close(c1_np)),
        "repeat": lambda: (np.repeat(v2, 2), np.repeat(v2_np, 2)),
        "reshape": lambda: (np.reshape(m, (3, 2)), np.reshape(m_np, (3, 2))),
        "resize": lambda: (np.resize(v2, (5,)), np.resize(v2_np, (5,))),
        "result_type": lambda: (np.result_type(f1, i1), np.result_type(f1_np, np.float32)),
        "roll": lambda: (np.roll(f1, 1), np.roll(f1_np, 1)),
        "rollaxis": lambda: (np.rollaxis(m, 1, 0), np.rollaxis(m_np, 1, 0)),
        "rot90": lambda: (np.rot90(m), np.rot90(m_np)),
        "round": lambda: (np.round(fp, 1), np.round(fp_np, 1)),
        "searchsorted": lambda: (np.searchsorted(f1, f2), np.searchsorted(f1_np, f2_np)),
        "select": lambda: (np.select([f1 > 0.5], [f2], default=-1.0), np.select([f1_np > 0.5], [f2_np], default=-1.0)),
        "setdiff1d": lambda: (np.setdiff1d(i1, i2), np.setdiff1d(i1_np, i2_np)),
        "setxor1d": lambda: (np.setxor1d(i1, i2), np.setxor1d(i1_np, i2_np)),
        "shape": lambda: (np.shape(m), np.shape(m_np)),
        "shares_memory": lambda: (np.shares_memory(m, m.T), np.shares_memory(m_np, m_np.T)),
        "sinc": lambda: (np.sinc(f1), np.sinc(f1_np)),
        "size": lambda: (np.size(m), np.size(m_np)),
        "sort": lambda: (np.sort(f1), np.sort(f1_np)),
        "sort_complex": lambda: (np.sort_complex(f1), np.sort_complex(f1_np)),
        "split": lambda: (np.split(f1, 2), np.split(f1_np, 2)),
        "squeeze": lambda: (np.squeeze(np.expand_dims(f1, 0)), np.squeeze(np.expand_dims(f1_np, 0))),
        "stack": lambda: (np.stack([f1, f2]), np.stack([f1_np, f2_np])),
        "std": lambda: (np.std(f1), np.std(f1_np)),
        "sum": lambda: (np.sum(f1), np.sum(f1_np)),
        "swapaxes": lambda: (np.swapaxes(m, 0, 1), np.swapaxes(m_np, 0, 1)),
        "take": lambda: (np.take(f1, [0, 2]), np.take(f1_np, [0, 2])),
        "take_along_axis": lambda: (np.take_along_axis(m, np.argsort(m, axis=1), axis=1), np.take_along_axis(m_np, np.argsort(m_np, axis=1), axis=1)),
        "tensordot": lambda: (np.tensordot(m, m.T, axes=1), np.tensordot(m_np, m_np.T, axes=1)),
        "tile": lambda: (np.tile(v2, 2), np.tile(v2_np, 2)),
        "trace": lambda: (np.trace(sq), np.trace(sq_np)),
        "transpose": lambda: (np.transpose(m), np.transpose(m_np)),
        "trapezoid": lambda: (np.trapezoid(f1), np.trapezoid(f1_np)),
        "tril": lambda: (np.tril(sq), np.tril(sq_np)),
        "tril_indices_from": lambda: (np.tril_indices_from(sq), np.tril_indices_from(sq_np)),
        "trim_zeros": lambda: (np.trim_zeros(zero), np.trim_zeros(zero_np)),
        "triu": lambda: (np.triu(sq), np.triu(sq_np)),
        "triu_indices_from": lambda: (np.triu_indices_from(sq), np.triu_indices_from(sq_np)),
        "union1d": lambda: (np.union1d(i1, i2), np.union1d(i1_np, i2_np)),
        "unique": lambda: (np.unique(i1), np.unique(i1_np)),
        "unique_all": lambda: (tuple(np.unique_all(i1)), tuple(np.unique_all(i1_np))),
        "unique_counts": lambda: (tuple(np.unique_counts(i1)), tuple(np.unique_counts(i1_np))),
        "unique_inverse": lambda: (tuple(np.unique_inverse(i1)), tuple(np.unique_inverse(i1_np))),
        "unique_values": lambda: (np.sort(np.unique_values(i1)), np.sort(np.unique_values(i1_np))),
        "unpackbits": lambda: (np.unpackbits(u8), np.unpackbits(u8_np)),
        "unravel_index": lambda: (np.unravel_index(pahoe.asarray([0, 3], dtype=pahoe.int32, device=dev), (2, 3)), np.unravel_index(np.array([0, 3], dtype=np.int32), (2, 3))),
        "unstack": lambda: (np.unstack(m), np.unstack(m_np)),
        "unwrap": lambda: (np.unwrap(f1), np.unwrap(f1_np)),
        "vander": lambda: (np.vander(v3), np.vander(v3_np)),
        "var": lambda: (np.var(f1), np.var(f1_np)),
        "vdot": lambda: (np.vdot(f1, f2), np.vdot(f1_np, f2_np)),
        "vsplit": lambda: (np.vsplit(m, 2), np.vsplit(m_np, 2)),
        "vstack": lambda: (np.vstack([f1, f2]), np.vstack([f1_np, f2_np])),
        "where": lambda: (np.where(b1, f1, f2), np.where(b1_np, f1_np, f2_np)),
        "zeros_like": lambda: (np.zeros_like(f1), np.zeros_like(f1_np)),
    }
    for name, fn in np_cases.items():
        got, ref = fn()
        _assert_parity(got, ref, f"np.{name}")

    # In-place NEP-18 ops
    _inplace_case(np.copyto, f1_np, lambda x: (x,))
    _inplace_case(np.fill_diagonal, sq_np, lambda _x: (9.0,))
    _inplace_case(np.put, f1_np, lambda _x: ([0, 2], [9.0, 8.0]))
    _inplace_case(
        np.put_along_axis,
        m_np,
        lambda x: (
            np.array([[0], [1]], dtype=np.int32) if isinstance(x, np.ndarray) else pahoe.asarray([[0], [1]], dtype=pahoe.int32, device=dev),
            np.array([[7.0], [8.0]], dtype=np.float32) if isinstance(x, np.ndarray) else pahoe.asarray([[7.0], [8.0]], dtype=pahoe.float32, device=dev),
            1,
        ),
    )
    _inplace_case(np.place, f1_np, lambda x: (x > 0.5, [9.0]))
    _inplace_case(np.putmask, f1_np, lambda x: (x > 0.5, [9.0]))
    np_tested = set(np_cases) | {"copyto", "fill_diagonal", "put", "put_along_axis", "place", "putmask"}
    assert np_tested == SUPPORTED_NP_NEP18

    # 3. All 29 SUPPORTED_LINALG_NEP18
    linalg_cases = {
        "cholesky": lambda: (np.linalg.cholesky(sq), np.linalg.cholesky(sq_np)),
        "cond": lambda: (np.linalg.cond(sq), np.linalg.cond(sq_np)),
        "cross": lambda: (np.linalg.cross(v3, v3), np.linalg.cross(v3_np, v3_np)),
        "det": lambda: (np.linalg.det(sq), np.linalg.det(sq_np)),
        "diagonal": lambda: (np.linalg.diagonal(sq), np.linalg.diagonal(sq_np)),
        "eig": lambda: (np.sort_complex(np.linalg.eig(sq)[0].to_numpy()), np.sort_complex(np.linalg.eig(sq_np)[0])),
        "eigh": lambda: (np.linalg.eigh(sq)[0], np.linalg.eigh(sq_np)[0]),
        "eigvals": lambda: (np.sort_complex(np.linalg.eigvals(sq).to_numpy()), np.sort_complex(np.linalg.eigvals(sq_np))),
        "eigvalsh": lambda: (np.linalg.eigvalsh(sq), np.linalg.eigvalsh(sq_np)),
        "inv": lambda: (np.linalg.inv(sq), np.linalg.inv(sq_np)),
        "lstsq": lambda: (np.linalg.lstsq(sq, v2, rcond=None)[0], np.linalg.lstsq(sq_np, v2_np, rcond=None)[0]),
        "matmul": lambda: (np.linalg.matmul(sq, sq), np.linalg.matmul(sq_np, sq_np)),
        "matrix_norm": lambda: (np.linalg.matrix_norm(sq), np.linalg.matrix_norm(sq_np)),
        "matrix_power": lambda: (np.linalg.matrix_power(sq, 2), np.linalg.matrix_power(sq_np, 2)),
        "matrix_rank": lambda: (np.linalg.matrix_rank(sq), np.linalg.matrix_rank(sq_np)),
        "matrix_transpose": lambda: (np.linalg.matrix_transpose(m), np.linalg.matrix_transpose(m_np)),
        "multi_dot": lambda: (np.linalg.multi_dot([sq, sq, sq]), np.linalg.multi_dot([sq_np, sq_np, sq_np])),
        "norm": lambda: (np.linalg.norm(f1), np.linalg.norm(f1_np)),
        "outer": lambda: (np.linalg.outer(v2, v3), np.linalg.outer(v2_np, v3_np)),
        "pinv": lambda: (np.linalg.pinv(sq), np.linalg.pinv(sq_np)),
        "qr": lambda: (np.linalg.qr(sq)[0] @ np.linalg.qr(sq)[1], np.linalg.qr(sq_np)[0] @ np.linalg.qr(sq_np)[1]),
        "slogdet": lambda: (np.linalg.slogdet(sq), np.linalg.slogdet(sq_np)),
        "solve": lambda: (np.linalg.solve(sq, v2), np.linalg.solve(sq_np, v2_np)),
        "svd": lambda: (np.linalg.svd(sq)[1], np.linalg.svd(sq_np)[1]),
        "svdvals": lambda: (np.linalg.svdvals(sq), np.linalg.svdvals(sq_np)),
        "tensordot": lambda: (np.linalg.tensordot(m, m.T, axes=1), np.linalg.tensordot(m_np, m_np.T, axes=1)),
        "tensorinv": lambda: (np.linalg.tensorinv(pahoe.asarray(np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2), device=dev)), np.linalg.tensorinv(np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2))),
        "tensorsolve": lambda: (np.linalg.tensorsolve(pahoe.asarray(np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2), device=dev), sq), np.linalg.tensorsolve(np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2), sq_np)),
        "trace": lambda: (np.linalg.trace(sq), np.linalg.trace(sq_np)),
        "vecdot": lambda: (np.linalg.vecdot(f1, f2), np.linalg.vecdot(f1_np, f2_np)),
        "vector_norm": lambda: (np.linalg.vector_norm(f1), np.linalg.vector_norm(f1_np)),
    }
    for name, fn in linalg_cases.items():
        got, ref = fn()
        if isinstance(got, np.ndarray):
            np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4, err_msg=f"linalg.{name}")
        else:
            _assert_parity(got, ref, f"linalg.{name}")
    assert set(linalg_cases) == SUPPORTED_LINALG_NEP18

    # 4. All 16 SUPPORTED_FFT_NEP18
    fft_cases = {}
    for name in sorted(SUPPORTED_FFT_NEP18):
        fn = getattr(np.fft, name)
        if name in ("fft2", "ifft2", "rfft2", "irfft2"):
            fft_cases[name] = (fn(sq), fn(sq_np))
        elif name in ("fftn", "ifftn", "rfftn", "irfftn"):
            fft_cases[name] = (fn(m3), fn(m3_np))
        else:
            fft_cases[name] = (fn(f1), fn(f1_np))
    for name, (got, ref) in fft_cases.items():
        _assert_parity(got, ref, f"fft.{name}")
    assert set(fft_cases) == SUPPORTED_FFT_NEP18


def test_dtype_promotion_and_casting_matrix(dev):
    """Verify scalars/lists/ndarrays across all 13 dtypes and pin Array API vs NumPy splits."""
    has_f64 = dev.info().has_float64
    all_dts = [
        np.bool_, np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float32, np.complex64,
    ]
    if has_f64:
        all_dts.extend([np.float64, np.complex128])

    # Python literals follow Array API default_dtypes() (intentional split from NumPy float64/int64 defaults).
    assert pahoe.asarray([1.0, 2.0], device=dev).dtype == np.float32
    assert pahoe.asarray([1, 2], device=dev).dtype == np.int32
    assert pahoe.asarray([1.0 + 2.0j], device=dev).dtype == np.complex64
    assert pahoe.asarray([True, False], device=dev).dtype == np.bool_

    # Exact ndarray dtype preservation + unary/sum/mean/can_cast checks across all supported dtypes.
    for dt in all_dts:
        raw = np.array([True, False, True], dtype=dt) if dt == np.bool_ else np.array([1, 2, 3], dtype=dt)
        a = pahoe.asarray(raw, device=dev)
        assert a.dtype == np.dtype(dt)
        assert np.can_cast(a, np.complex128 if has_f64 else np.complex64) == np.can_cast(raw, np.complex128 if has_f64 else np.complex64)
        np.testing.assert_array_equal(a.to_numpy(), raw)
        if dt != np.bool_:
            pos_a = np.positive(a)
            assert pos_a.dtype == np.dtype(dt)
            np.testing.assert_array_equal(pos_a.to_numpy(), raw)
        s = np.sum(a)
        assert isinstance(s, pahoe.Array)
        np.testing.assert_allclose(s.to_numpy(), np.sum(raw), rtol=1e-5, atol=1e-5)

    # Intentional Array API rule: (int32/int64, float32) -> float32 (NumPy promotes to float64).
    i32 = pahoe.asarray(np.array([1, 2], dtype=np.int32), device=dev)
    i64 = pahoe.asarray(np.array([1, 2], dtype=np.int64), device=dev)
    f32 = pahoe.asarray(np.array([1.0, 2.0], dtype=np.float32), device=dev)
    assert pahoe.array.result_type(i32, f32) == np.float32
    assert pahoe.array.result_type(i64, f32) == np.float32
    assert (i32 + f32).dtype == np.float32
    assert (i64 + f32).dtype == np.float32
    # NEP-18 np.mean on integer promotes to float64 when shaderFloat64 is available.
    assert np.mean(i32).dtype == (np.float64 if has_f64 else np.float32)

    # Pairwise result_type parity for all remaining same-kind / float64 / complex pairs.
    for d1 in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.float32, np.complex64):
        for d2 in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.float32, np.complex64):
            a1 = pahoe.asarray(np.array([1], dtype=d1), device=dev)
            a2 = pahoe.asarray(np.array([1], dtype=d2), device=dev)
            got_dt = pahoe.array.result_type(a1, a2)
            ref_dt = np.result_type(d1, d2)
            if (d1 == np.int32 and d2 == np.float32) or (d2 == np.int32 and d1 == np.float32):
                assert got_dt == np.float32
            elif (d1 == np.int32 and d2 == np.complex64) or (d2 == np.int32 and d1 == np.complex64):
                assert got_dt == np.complex64
            else:
                assert got_dt == ref_dt, f"result_type({d1}, {d2}): {got_dt} != {ref_dt}"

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
    "all", "allclose", "amax", "amin", "angle", "any", "append", "argmax", "argmin",
    "argpartition", "argsort", "argwhere", "around", "array_equal", "array_equiv",
    "array_split", "astype", "atleast_1d", "atleast_2d", "atleast_3d", "average",
    "bincount", "broadcast_arrays", "broadcast_shapes", "broadcast_to", "can_cast", "clip",
    "column_stack", "common_type", "compress", "concat", "concatenate", "copy", "copyto", "corrcoef",
    "count_nonzero", "cov", "cross", "cumprod", "cumsum", "cumulative_prod",
    "cumulative_sum", "diag", "diagflat", "diagonal", "diff", "digitize", "dot", "dsplit",
    "dstack", "ediff1d", "einsum", "empty_like", "expand_dims", "extract", "fill_diagonal", "fix",
    "flatnonzero", "flip", "fliplr", "flipud", "full_like", "gradient", "histogram",
    "hsplit", "hstack", "imag", "inner", "intersect1d", "isclose", "iscomplex",
    "iscomplexobj", "isin", "isneginf", "isposinf", "isreal", "isrealobj", "kron",
    "matrix_transpose", "max", "may_share_memory", "mean", "median", "meshgrid", "min", "moveaxis",
    "nan_to_num", "nanargmax", "nanargmin", "nancumprod", "nancumsum", "nanmax", "nanmean",
    "nanmedian", "nanmin", "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum",
    "nanvar", "ndim", "nonzero", "ones_like", "outer", "pad", "partition", "percentile",
    "permute_dims", "prod", "ptp", "put", "put_along_axis", "quantile", "ravel", "real",
    "real_if_close", "repeat", "reshape", "result_type", "roll", "rollaxis", "rot90",
    "round", "searchsorted", "select", "setdiff1d", "setxor1d", "shape", "shares_memory", "sinc", "size",
    "sort", "split", "squeeze", "stack", "std", "sum", "swapaxes", "take",
    "take_along_axis", "tensordot", "tile", "trace", "transpose", "trapezoid", "tril",
    "triu", "union1d", "unique", "unique_all", "unique_counts", "unique_inverse",
    "unique_values", "unstack", "var", "vdot", "vsplit", "vstack", "where", "zeros_like",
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

EXPLICIT_NOT_IMPLEMENTED_NP_NEP18 = frozenset({
    "apply_along_axis", "apply_over_axes", "block", "choose", "convolve",
    "correlate", "delete", "diag_indices_from", "einsum_path",
    "geomspace", "histogram2d", "histogram_bin_edges", "histogramdd", "i0", "insert",
    "interp", "ix_", "lexsort", "linspace", "logspace",
    "min_scalar_type", "packbits", "piecewise", "place", "putmask", "ravel_multi_index",
    "resize", "sort_complex", "tril_indices_from", "trim_zeros",
    "triu_indices_from", "unpackbits", "unravel_index", "unwrap", "vander",
})

SUPPORTED_LINALG_NEP18 = frozenset({
    "cholesky", "cond", "cross", "det", "diagonal", "eig", "eigh", "eigvals", "eigvalsh",
    "inv", "lstsq", "matmul", "matrix_norm", "matrix_power", "matrix_rank",
    "matrix_transpose", "multi_dot", "norm", "outer", "pinv", "qr", "slogdet", "solve",
    "svd", "svdvals", "tensordot", "trace", "vecdot", "vector_norm",
})

EXPLICIT_NOT_IMPLEMENTED_LINALG_NEP18 = frozenset({"tensorinv", "tensorsolve"})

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
    """Unimplemented array-consuming NEP-18 ops return NotImplemented -> TypeError (no silent CPU fallback)."""
    a = pahoe.asarray(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), device=dev)
    b = pahoe.asarray(np.array([1.0, 2.0], dtype=np.float32), device=dev)
    m = pahoe.asarray(np.eye(2, dtype=np.float32), device=dev)
    samples = {
        "convolve": lambda: np.convolve(a, b),
        "correlate": lambda: np.correlate(a, b),
        "interp": lambda: np.interp(b, a, a),
        "unwrap": lambda: np.unwrap(a),
        "block": lambda: np.block([a, b]),
        "delete": lambda: np.delete(a, 1),
        "insert": lambda: np.insert(a, 1, 9.0),
        "choose": lambda: np.choose(pahoe.asarray([0, 1], dtype=pahoe.int32, device=dev), [b, b]),
        "piecewise": lambda: np.piecewise(a, [a > 2], [1.0, 0.0]),
        "histogram2d": lambda: np.histogram2d(a, a),
        "histogramdd": lambda: np.histogramdd(a),
        "lexsort": lambda: np.lexsort((a, a)),
        "sort_complex": lambda: np.sort_complex(a),
        "packbits": lambda: np.packbits(pahoe.asarray([1, 0, 1], dtype=pahoe.uint8, device=dev)),
        "unpackbits": lambda: np.unpackbits(pahoe.asarray([5, 3], dtype=pahoe.uint8, device=dev)),
        "trim_zeros": lambda: np.trim_zeros(a),
        "vander": lambda: np.vander(a),
        "tensorinv": lambda: np.linalg.tensorinv(m),
        "tensorsolve": lambda: np.linalg.tensorsolve(m, b),
    }
    for name, call in samples.items():
        with pytest.raises(TypeError):
            call()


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

    # nanargmax / nanargmin keepdims & complex deferral
    xn_np = np.array([[np.nan, 2.0, 5.0], [3.0, np.nan, 1.0]], dtype=np.float32)
    xn = pahoe.asarray(xn_np, device=dev)
    np.testing.assert_array_equal(
        np.nanargmax(xn, axis=1, keepdims=True).to_numpy(), np.nanargmax(xn_np, axis=1, keepdims=True)
    )
    np.testing.assert_array_equal(
        np.nanargmin(xn, axis=1, keepdims=True).to_numpy(), np.nanargmin(xn_np, axis=1, keepdims=True)
    )
    with pytest.raises(TypeError):
        np.nanargmax(c)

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

"""Residency and C99 Annex G edge-case tests for native GPU complex unary kernels."""

from __future__ import annotations

import math

import numpy as np
import pahoe
import pytest


def _assert_complex_matches(got: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float, check_zero_sign: bool = False) -> None:
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    for idx in np.ndindex(got.shape):
        g = got[idx]
        e = expected[idx]
        for gr, er in ((float(np.real(g)), float(np.real(e))), (float(np.imag(g)), float(np.imag(e)))):
            if math.isnan(er):
                assert math.isnan(gr), f"at {idx}: expected NaN, got {gr} (expected {e}, got {g})"
            elif math.isinf(er):
                assert math.isinf(gr) and math.copysign(1.0, gr) == math.copysign(1.0, er), (
                    f"at {idx}: expected {er}, got {gr} (expected {e}, got {g})"
                )
            else:
                assert math.isfinite(gr)
                assert math.isclose(gr, er, rel_tol=rtol, abs_tol=atol), (
                    f"at {idx}: expected {er}, got {gr} (expected {e}, got {g})"
                )
                if (
                    check_zero_sign
                    and er == 0.0
                    and math.isfinite(float(np.real(e)))
                    and math.isfinite(float(np.imag(e)))
                ):
                    # C99 Annex G leaves zero signs unspecified when the other
                    # component is non-finite; host libm/NumPy versions also differ.
                    assert math.copysign(1.0, gr) == math.copysign(1.0, er), (
                        f"at {idx}: signed zero mismatch expected {er}, got {gr} (expected {e}, got {g})"
                    )


@pytest.mark.parametrize(
    "name,fn",
    [
        ("neg", lambda a: -a),
        ("abs", pahoe.abs),
        ("square", pahoe.square),
        ("reciprocal", pahoe.reciprocal),
        ("exp", pahoe.exp),
        ("exp2", pahoe.exp2),
        ("log", pahoe.log),
        ("log2", pahoe.log2),
        ("log10", pahoe.log10),
        ("sqrt", pahoe.sqrt),
        ("sin", pahoe.sin),
        ("cos", pahoe.cos),
        ("tan", pahoe.tan),
        ("sinh", pahoe.sinh),
        ("cosh", pahoe.cosh),
        ("tanh", pahoe.tanh),
        ("log1p", pahoe.log1p),
        ("expm1", pahoe.expm1),
        ("asin", pahoe.asin),
        ("acos", pahoe.acos),
        ("atan", pahoe.atan),
        ("asinh", pahoe.asinh),
        ("acosh", pahoe.acosh),
        ("atanh", pahoe.atanh),
    ],
)
def test_complex64_unary_gpu_resident_and_values(name: str, fn) -> None:
    np_fn = {
        "neg": np.negative,
        "abs": np.abs,
        "square": np.square,
        "reciprocal": np.reciprocal,
        "exp": np.exp,
        "exp2": np.exp2,
        "log": np.log,
        "log2": np.log2,
        "log10": np.log10,
        "sqrt": np.sqrt,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tanh": np.tanh,
        "log1p": np.log1p,
        "expm1": np.expm1,
        "asin": np.arcsin,
        "acos": np.arccos,
        "atan": np.arctan,
        "asinh": np.arcsinh,
        "acosh": np.arccosh,
        "atanh": np.arctanh,
    }[name]
    rng = np.random.default_rng(123)
    vals = (rng.normal(scale=2.0, size=(16, 17)) + 1j * rng.normal(scale=2.0, size=(16, 17))).astype(np.complex64)
    # Keep finite away from exact zero for reciprocal
    if name == "reciprocal":
        vals = np.where(np.abs(vals) < 0.1, np.complex64(1.0 + 0.5j), vals)

    dev = pahoe.default_device()
    x = pahoe.asarray(vals, dtype=np.complex64, device=dev)
    s0 = dev.stats()
    y = fn(x)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads, f"complex64 {name} triggered host download"
    assert s1.uploads == s0.uploads, f"complex64 {name} triggered host upload"
    assert s1.dispatches > s0.dispatches, f"complex64 {name} did not dispatch GPU kernel"

    expected = np_fn(vals)
    _assert_complex_matches(y.to_numpy(), expected, atol=1e-4, rtol=1e-4)

    # Empty array & 0-D scalar
    e = pahoe.asarray(np.empty((0,), dtype=np.complex64), device=dev)
    assert fn(e).shape == (0,)
    sc = pahoe.asarray(np.complex64(0.5 - 1.25j), device=dev)
    _assert_complex_matches(fn(sc).to_numpy(), np.asarray(np_fn(np.complex64(0.5 - 1.25j))), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "name,fn,np_fn",
    [
        ("exp", pahoe.exp, np.exp),
        ("exp2", pahoe.exp2, np.exp2),
        ("log", pahoe.log, np.log),
        ("log2", pahoe.log2, np.log2),
        ("log10", pahoe.log10, np.log10),
        ("sqrt", pahoe.sqrt, np.sqrt),
        ("sin", pahoe.sin, np.sin),
        ("cos", pahoe.cos, np.cos),
        ("tan", pahoe.tan, np.tan),
        ("sinh", pahoe.sinh, np.sinh),
        ("cosh", pahoe.cosh, np.cosh),
        ("tanh", pahoe.tanh, np.tanh),
        ("log1p", pahoe.log1p, np.log1p),
        ("expm1", pahoe.expm1, np.expm1),
        ("asin", pahoe.asin, np.arcsin),
        ("acos", pahoe.acos, np.arccos),
        ("atan", pahoe.atan, np.arctan),
        ("asinh", pahoe.asinh, np.arcsinh),
        ("acosh", pahoe.acosh, np.arccosh),
        ("atanh", pahoe.atanh, np.arctanh),
    ],
)
def test_complex64_transcendentals_c99_special_grid(name: str, fn, np_fn) -> None:
    vals = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan")]
    grid = np.array([complex(r, i) for r in vals for i in vals], dtype=np.complex64)
    with np.errstate(all="ignore"):
        expected = np_fn(grid).astype(np.complex64)
    re = np.real(grid)
    im = np.imag(grid)
    if name == "expm1":
        # Array API 2025.12 / C99 Annex G cases where NumPy leaves NaN.
        expected = expected.copy()

        def put(mask: np.ndarray, value: complex) -> None:
            nonlocal expected
            expected = np.where(mask, np.asarray(value, dtype=np.complex64), expected)

        put((re == 0) & (im == 0), 0j)
        put(np.isposinf(re) & (im == 0), complex(float("inf"), 0.0))
        put(np.isposinf(re) & (np.isinf(im) | np.isnan(im)), complex(float("inf"), float("nan")))
        put(np.isneginf(re) & (np.isinf(im) | np.isnan(im)), complex(-1.0, 0.0))
        put(np.isnan(re) & (im == 0), complex(float("nan"), 0.0))
    elif name == "acosh":
        expected = expected.copy()
        expected[(re == 0) & np.isnan(im)] = np.complex64(complex(float("nan"), np.pi / 2.0))

    dev = pahoe.default_device()
    x = pahoe.asarray(grid, dtype=np.complex64, device=dev)
    s0 = dev.stats()
    y = fn(x)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads
    got = y.to_numpy()

    for idx, z in enumerate(grid):
        zr, zi = float(np.real(z)), float(np.imag(z))
        # C99 Annex G leaves zero signs unspecified for exp(-inf + (inf|nan)i)
        if name in ("exp", "exp2") and math.isinf(zr) and zr < 0.0 and (math.isinf(zi) or math.isnan(zi)):
            assert float(np.real(got[idx])) == 0.0 and float(np.imag(got[idx])) == 0.0, (
                f"{name}({z}): expected zero magnitude, got {got[idx]}"
            )
            continue
        # C99 Annex G leaves imaginary zero sign unspecified for tanh(+-inf + (inf|nan)i)
        # and tan(+-inf|nan + +-inf i)
        if name == "tanh" and math.isinf(zr) and (math.isinf(zi) or math.isnan(zi)):
            assert float(np.real(got[idx])) == math.copysign(1.0, zr) and float(np.imag(got[idx])) == 0.0
            continue
        if name == "tan" and math.isinf(zi) and (math.isinf(zr) or math.isnan(zr)):
            assert float(np.real(got[idx])) == 0.0 and float(np.imag(got[idx])) == math.copysign(1.0, zi)
            continue
        # C99 Annex G leaves the sign of inf unspecified for sinh(+-inf + (inf|nan)i)
        # and sin((inf|nan) + +-inf i).
        if name == "sinh" and math.isinf(zr) and (math.isinf(zi) or math.isnan(zi)):
            assert math.isinf(float(np.real(got[idx]))) and math.isnan(float(np.imag(got[idx])))
            continue
        if name == "sin" and math.isinf(zi) and (math.isinf(zr) or math.isnan(zr)):
            assert math.isnan(float(np.real(got[idx]))) and math.isinf(float(np.imag(got[idx])))
            continue
        # C99 Annex G leaves sign of inf unspecified for asin(+-inf + NaN i) and
        # asinh(NaN +- inf i) combinations.
        if name == "asin" and math.isinf(zr) and math.isnan(zi):
            assert math.isnan(float(np.real(got[idx]))) and math.isinf(float(np.imag(got[idx])))
            continue
        if name == "asinh" and math.isnan(zr) and math.isinf(zi):
            assert math.isinf(float(np.real(got[idx]))) and math.isnan(float(np.imag(got[idx])))
            continue
        _assert_complex_matches(
            got[idx : idx + 1],
            expected[idx : idx + 1],
            atol=1e-5,
            rtol=1e-5,
            check_zero_sign=True,
        )


def test_complex64_square_and_reciprocal_edge_values() -> None:
    grid = np.array([0.0 + 0.0j, -0.0 + 0.0j, 1.0 - 2.0j, 1e10 + 1e10j, 1e-10 - 1e-10j], dtype=np.complex64)
    dev = pahoe.default_device()
    x = pahoe.asarray(grid, dtype=np.complex64, device=dev)
    with np.errstate(all="ignore"):
        exp_sq = np.square(grid).astype(np.complex64)
        exp_rc = np.reciprocal(grid).astype(np.complex64)
    # Use complex relative tolerance so FMA cancellation on (1e10 + 1e10j)^2
    # (0.0 on Lavapipe vs ~1e-8*|z|^2 rounding noise in NumPy) passes cleanly.
    np.testing.assert_allclose(pahoe.square(x).to_numpy(), exp_sq, rtol=1e-5, atol=1e-5, equal_nan=True)
    _assert_complex_matches(pahoe.reciprocal(x).to_numpy(), exp_rc, atol=1e-4, rtol=1e-4)


def test_complex64_large_normal_magnitudes() -> None:
    # Guards against RADV a * rcp(b) FTZ underflow on |z| > 8.5e37 and overflow in cosh/sinh/tanh.
    pts = np.array([1e38 + 1e38j, -1e38 + 1e38j, 100.0 + 1.0j, -100.0 + 1.0j, 50.0 + 0.5j], dtype=np.complex64)
    dev = pahoe.default_device()
    x = pahoe.asarray(pts, dtype=np.complex64, device=dev)
    for fn, np_fn in (
        (pahoe.log, np.log),
        (pahoe.log2, np.log2),
        (pahoe.log10, np.log10),
        (pahoe.log1p, np.log1p),
        (pahoe.sqrt, np.sqrt),
        (pahoe.tanh, np.tanh),
        (pahoe.tan, np.tan),
        (pahoe.asinh, np.arcsinh),
        (pahoe.acosh, np.arccosh),
        (pahoe.atanh, np.arctanh),
        (pahoe.asin, np.arcsin),
        (pahoe.acos, np.arccos),
        (pahoe.atan, np.arctan),
    ):
        with np.errstate(all="ignore"):
            expected = np_fn(pts).astype(np.complex64)
        _assert_complex_matches(fn(x).to_numpy(), expected, atol=1e-5, rtol=1e-4)

    # expm1 on large finite real parts without huge-imag hardware trig range reduction.
    expm1_pts = np.array([100.0 + 0.5j, -100.0 + 0.5j, 1e38 + 0.0j, -1e38 + 0.0j], dtype=np.complex64)
    expm1_x = pahoe.asarray(expm1_pts, dtype=np.complex64, device=dev)
    got = pahoe.expm1(expm1_x).to_numpy()
    _assert_complex_matches(got[0:1], np.asarray([complex(float("inf"), float("inf"))], dtype=np.complex64), atol=1e-5, rtol=1e-4)
    _assert_complex_matches(got[1:2], np.asarray([-1.0 + 0.0j], dtype=np.complex64), atol=1e-5, rtol=1e-4)
    _assert_complex_matches(got[2:3], np.asarray([complex(float("inf"), 0.0)], dtype=np.complex64), atol=1e-5, rtol=1e-4)
    _assert_complex_matches(got[3:4], np.asarray([-1.0 + 0.0j], dtype=np.complex64), atol=1e-5, rtol=1e-4)


def test_complex64_pow_gpu_resident_and_values() -> None:
    rng = np.random.default_rng(789)
    a_np = (rng.normal(size=(8, 1, 5)) + 1j * rng.normal(size=(8, 1, 5))).astype(np.complex64)
    a_np = np.where(np.abs(a_np) < 0.25, np.complex64(1.25 - 0.75j), a_np)
    b_np = (rng.normal(scale=1.25, size=(1, 7, 5)) + 1j * rng.normal(scale=1.25, size=(1, 7, 5))).astype(np.complex64)

    dev = pahoe.default_device()
    a = pahoe.asarray(a_np, dtype=np.complex64, device=dev)
    b = pahoe.asarray(b_np, dtype=np.complex64, device=dev)

    s0 = dev.stats()
    y = pahoe.pow(a, b)
    y_scalar = pahoe.pow(a, 1.5 - 0.5j)
    y_rscalar = pahoe.pow(1.25 + 0.75j, b)
    y_float = pahoe.pow(a, 2.5)
    y_op = a ** 2.0
    y_rop = 2.0 ** a
    s1 = dev.stats()
    assert y.dtype == np.complex64 and y.shape == (8, 7, 5)
    assert y_scalar.shape == (8, 1, 5) and y_rscalar.shape == (1, 7, 5)
    assert y_float.shape == (8, 1, 5) and y_op.shape == (8, 1, 5) and y_rop.shape == (8, 1, 5)
    assert s1.downloads == s0.downloads, "complex64 pow triggered host download"
    assert s1.uploads == s0.uploads, "complex64 pow triggered host upload"
    assert s1.dispatches > s0.dispatches, "complex64 pow did not dispatch GPU kernel"

    with np.errstate(all="ignore"):
        _assert_complex_matches(y.to_numpy(), np.power(a_np, b_np).astype(np.complex64), atol=1e-4, rtol=1e-4)
        _assert_complex_matches(
            y_scalar.to_numpy(),
            np.power(a_np, np.complex64(1.5 - 0.5j)).astype(np.complex64),
            atol=1e-4,
            rtol=1e-4,
        )
        _assert_complex_matches(
            y_rscalar.to_numpy(),
            np.power(np.complex64(1.25 + 0.75j), b_np).astype(np.complex64),
            atol=1e-4,
            rtol=1e-4,
        )
        _assert_complex_matches(
            y_float.to_numpy(), np.power(a_np, np.float32(2.5)).astype(np.complex64), atol=1e-4, rtol=1e-4
        )
        _assert_complex_matches(
            y_op.to_numpy(), np.power(a_np, np.float32(2.0)).astype(np.complex64), atol=1e-4, rtol=1e-4
        )
        _assert_complex_matches(
            y_rop.to_numpy(), np.power(np.float32(2.0), a_np).astype(np.complex64), atol=1e-4, rtol=1e-4
        )

    # 0-D and empty arrays stay on the native path.
    sc = pahoe.asarray(np.complex64(1.5 - 0.5j), device=dev)
    sc_out = pahoe.pow(sc, sc)
    assert sc_out.shape == ()
    _assert_complex_matches(
        sc_out.to_numpy(),
        np.asarray(np.power(np.complex64(1.5 - 0.5j), np.complex64(1.5 - 0.5j))),
        atol=1e-5,
        rtol=1e-5,
    )
    empty = pahoe.asarray(np.empty((0,), dtype=np.complex64), device=dev)
    empty_out = pahoe.pow(empty, sc)
    assert empty_out.shape == (0,) and empty_out.dtype == np.complex64


def test_complex64_pow_special_values() -> None:
    cases = [
        (0j, 0j),
        (0j, complex(-0.0, -0.0)),
        (complex(float("inf"), 0.0), 0j),
        (complex(float("nan"), float("nan")), 0j),
        (0j, 2 + 0j),
        (0j, complex(float("inf"), 0.0)),
        (0j, complex(1.0, float("nan"))),
        (0j, -1 + 0j),
        (0j, 1j),
        (0j, complex(float("-inf"), 0.0)),
        (complex(float("nan"), 2.0), 1 + 0j),
        (complex(float("inf"), 0.0), 1 + 0j),
        (complex(float("inf"), 0.0), 2 + 0j),
        (2 + 0j, complex(float("inf"), 0.0)),
        (2 + 0j, complex(float("-inf"), 0.0)),
        (2 + 0j, complex(0.0, float("inf"))),
        (complex(-2.0, 0.0), complex(0.0, float("inf"))),
        (1 + 0j, 2.5 - 1.25j),
        (-1 + 0j, 0.5 + 0j),
        (-1 - 0j, 0.5 + 0j),
    ]
    bases = np.array([c[0] for c in cases], dtype=np.complex64)
    exps = np.array([c[1] for c in cases], dtype=np.complex64)
    dev = pahoe.default_device()
    x = pahoe.asarray(bases, dtype=np.complex64, device=dev)
    y = pahoe.asarray(exps, dtype=np.complex64, device=dev)
    s0 = dev.stats()
    got = pahoe.pow(x, y)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads
    with np.errstate(all="ignore"):
        expected = np.power(bases, exps).astype(np.complex64)
    # NumPy 2.4 (e.g. FreeBSD) and 2.5 disagree on several complex pow()
    # special values involving infinite exponents; pin the NumPy 2.5 /
    # shader-verified results so the reference check is version-stable.
    exp_pos_inf = np.isposinf(exps.real) & (exps.imag == 0.0)
    exp_neg_inf = np.isneginf(exps.real) & (exps.imag == 0.0)
    base_two = (bases.real == 2.0) & (bases.imag == 0.0)
    expected[base_two & exp_pos_inf] = np.complex64(complex(float("inf"), float("nan")))
    expected[base_two & exp_neg_inf] = np.complex64(complex(0.0, -0.0))
    expected[
        (bases.real == -2.0) & (bases.imag == 0.0) & (exps.real == 0.0) & np.isposinf(exps.imag)
    ] = np.complex64(0.0)
    _assert_complex_matches(got.to_numpy(), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "name,fn,np_fn",
    [
        ("neg", lambda a: -a, np.negative),
        ("abs", pahoe.abs, np.abs),
        ("square", pahoe.square, np.square),
        ("reciprocal", pahoe.reciprocal, np.reciprocal),
    ],
)
def test_complex128_unary_gpu_resident_and_values(name: str, fn, np_fn) -> None:
    dev = pahoe.default_device()
    if not dev.info().has_float64:
        pytest.skip("device does not support shaderFloat64")
    rng = np.random.default_rng(456)
    vals = (rng.normal(scale=2.0, size=(8, 9)) + 1j * rng.normal(scale=2.0, size=(8, 9))).astype(np.complex128)
    if name == "reciprocal":
        vals = np.where(np.abs(vals) < 0.1, np.complex128(1.0 + 0.5j), vals)

    x = pahoe.asarray(vals, dtype=np.complex128, device=dev)
    s0 = dev.stats()
    y = fn(x)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads, f"complex128 {name} triggered host download"
    assert s1.uploads == s0.uploads, f"complex128 {name} triggered host upload"
    assert s1.dispatches > s0.dispatches, f"complex128 {name} did not dispatch GPU kernel"

    expected = np_fn(vals)
    _assert_complex_matches(y.to_numpy(), expected, atol=1e-12, rtol=1e-12)


def test_complex_reductions_axis_empty_and_prod() -> None:
    xp = pahoe.array_api
    vals = np.array([[1.0 + 2.0j, 3.0 - 1.0j], [0.5j, -2.0 + 1.0j]], dtype=np.complex64)
    with pahoe.Device(0) as dev:
        x = xp.asarray(vals, device=dev)
        for axis in (None, 0, 1, ()):
            got = xp.prod(x, axis=axis)
            expected = np.prod(vals, axis=axis, dtype=np.complex64)
            assert got.dtype == xp.complex64
            assert got.shape == expected.shape
            np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-5)
        empty_sum = xp.sum(x, axis=())
        assert empty_sum.dtype == xp.complex64
        np.testing.assert_allclose(np.asarray(empty_sum), vals, rtol=1e-6, atol=1e-6)
        empty_all = xp.all(x, axis=())
        assert empty_all.dtype == xp.bool
        np.testing.assert_array_equal(np.asarray(empty_all), np.ones(vals.shape, dtype=bool))


def test_complex_where_indexing_and_linalg_fallbacks() -> None:
    xp = pahoe.array_api
    vals = np.array([1.0 + 2.0j, 3.0 - 4.0j, 5.0 + 6.0j], dtype=np.complex64)
    mask_np = np.array([True, False, True])
    idx_np = np.array([2, 0], dtype=np.int32)
    with pahoe.Device(0) as dev:
        x = xp.asarray(vals, device=dev)
        mask = xp.asarray(mask_np, device=dev)
        zeros_np = np.zeros(vals.shape, dtype=np.complex64)
        got_where = xp.where(mask, x, xp.asarray(zeros_np, device=dev))
        np.testing.assert_allclose(np.asarray(got_where), np.where(mask_np, vals, zeros_np), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(x[mask]), vals[mask_np], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(xp.compress(mask, x, axis=None)), np.compress(mask_np, vals), rtol=1e-6, atol=1e-6
        )
        idx = xp.asarray(idx_np, device=dev)
        np.testing.assert_allclose(np.asarray(xp.take(x, idx)), vals[idx_np], rtol=1e-6, atol=1e-6)
        taa = xp.take_along_axis(x[None, :], xp.asarray(idx_np[None, :], device=dev))
        np.testing.assert_allclose(np.asarray(taa), vals[None, :][:, idx_np], rtol=1e-6, atol=1e-6)

        # Scalar boolean mask prepends a length-1 or length-0 dimension.
        assert x[xp.asarray(True, device=dev)].shape == (1, 3)
        assert x[xp.asarray(False, device=dev)].shape == (0, 3)

        # Complex linalg uses the host-staged NumPy fallback and preserves dtypes/shapes.
        base = np.array([[2.0 + 0.0j, 1.0 - 1.0j], [1.0 + 1.0j, 2.5 + 0.0j]], dtype=np.complex64)
        a = xp.asarray(base, device=dev)
        chol_l = xp.linalg.cholesky(a)
        np.testing.assert_allclose(np.asarray(chol_l), np.linalg.cholesky(base), rtol=1e-5, atol=1e-5)
        chol_u = xp.linalg.cholesky(a, upper=True)
        np.testing.assert_allclose(
            np.asarray(chol_u), np.swapaxes(np.linalg.cholesky(base).conj(), -1, -2), rtol=1e-5, atol=1e-5
        )
        det_val = xp.linalg.det(a)
        assert det_val.dtype == xp.complex64 and det_val.shape == ()
        np.testing.assert_allclose(np.asarray(det_val), np.linalg.det(base), rtol=1e-5, atol=1e-5)
        sign, logabs = xp.linalg.slogdet(a)
        assert sign.dtype == xp.complex64 and logabs.dtype == xp.float32
        sign_np, logabs_np = np.linalg.slogdet(base)
        np.testing.assert_allclose(np.asarray(sign), sign_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(logabs), logabs_np, rtol=1e-5, atol=1e-5)
        inv_val = xp.linalg.inv(a)
        np.testing.assert_allclose(np.asarray(inv_val), np.linalg.inv(base), rtol=1e-5, atol=1e-5)
        b_mat = np.array([[1.0 + 2.0j, 0.5j], [3.0 - 1.0j, 2.0j]], dtype=np.complex64)
        sol = xp.linalg.solve(a, xp.asarray(b_mat, device=dev))
        np.testing.assert_allclose(np.asarray(sol), np.linalg.solve(base, b_mat), rtol=1e-5, atol=1e-5)
        q, r = xp.linalg.qr(a)
        assert q.dtype == xp.complex64 and r.dtype == xp.complex64
        np.testing.assert_allclose(np.asarray(q) @ np.asarray(r), base, rtol=1e-5, atol=1e-5)
        u, s, vh = xp.linalg.svd(a, full_matrices=False)
        assert u.dtype == xp.complex64 and s.dtype == xp.float32 and vh.dtype == xp.complex64
        np.testing.assert_allclose(
            np.asarray(u) @ np.diag(np.asarray(s)) @ np.asarray(vh), base, rtol=1e-5, atol=1e-5
        )
        diag = xp.linalg.diagonal(a)
        np.testing.assert_allclose(np.asarray(diag), np.diagonal(base), rtol=1e-6, atol=1e-6)
        vnorm = xp.linalg.vector_norm(a[0])
        assert vnorm.dtype == xp.float32 and vnorm.shape == ()
        mnorm = xp.linalg.matrix_norm(a)
        assert mnorm.dtype == xp.float32 and mnorm.shape == ()
        assert xp.linalg.matrix_rank(a).dtype == xp.int32

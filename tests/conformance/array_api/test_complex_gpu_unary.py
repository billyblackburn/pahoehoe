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
                if check_zero_sign and er == 0.0:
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
    ],
)
def test_complex64_transcendentals_c99_special_grid(name: str, fn, np_fn) -> None:
    vals = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan")]
    grid = np.array([complex(r, i) for r in vals for i in vals], dtype=np.complex64)
    with np.errstate(all="ignore"):
        expected = np_fn(grid).astype(np.complex64)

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
        (pahoe.sqrt, np.sqrt),
        (pahoe.tanh, np.tanh),
        (pahoe.tan, np.tan),
    ):
        with np.errstate(all="ignore"):
            expected = np_fn(pts).astype(np.complex64)
        _assert_complex_matches(fn(x).to_numpy(), expected, atol=1e-5, rtol=1e-4)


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

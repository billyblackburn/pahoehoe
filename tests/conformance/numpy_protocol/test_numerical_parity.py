"""Differential numerical parity tests against CPU NumPy & float64 references.

Covers float32 unary transcendentals (normal, wide-range, near-zero, subnormal,
signed zero, inf, NaN, out-of-domain), float64 unary (shaderFloat64-gated),
complex64 C99 special values, binary IEEE edge cases, and reductions.
"""

from __future__ import annotations

import math

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


def _ulp_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ia = a.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
    oa = np.where(ia < 0, 0x80000000 - ia, ia)
    ob = np.where(ib < 0, 0x80000000 - ib, ib)
    return np.abs(oa - ob)


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_float32_hardened_exp_hyperbolic_and_wide_trig(dev):
    n = 16384

    def check_ulp(fn, x: np.ndarray, ref_fn, max_ulp: int, label: str) -> None:
        x32 = x.astype(np.float32, copy=False)
        got = fn(pahoe.asarray(x32, device=dev)).to_numpy()
        ref = ref_fn(x32.astype(np.float64)).astype(np.float32)
        finite = np.isfinite(got) & np.isfinite(ref)
        assert np.array_equal(np.isnan(got), np.isnan(ref)), f"{label}: NaN mismatch"
        assert np.array_equal(np.isinf(got), np.isinf(ref)), f"{label}: Inf mismatch"
        inf_m = np.isinf(ref)
        if np.any(inf_m):
            assert np.array_equal(np.signbit(got[inf_m]), np.signbit(ref[inf_m])), f"{label}: Inf sign mismatch"
        if np.any(finite):
            ulps = _ulp_f32(got[finite], ref[finite])
            assert int(np.max(ulps)) <= max_ulp, f"{label}: max ULP {int(np.max(ulps))} > {max_ulp}"

    check_ulp(np.exp, np.linspace(-20.0, 20.0, n), np.exp, 2, "exp[-20,20]")
    check_ulp(np.exp, np.array([-104.0, -103.5, -88.0, -0.0, 0.0, 88.0, 88.7, 89.0, -np.inf, np.inf, np.nan]), np.exp, 4, "exp_edges")
    check_ulp(np.expm1, np.linspace(-10.0, 10.0, n), np.expm1, 4, "expm1")
    check_ulp(np.tanh, np.linspace(-20.0, 20.0, n), np.tanh, 3, "tanh[-20,20]")
    check_ulp(np.arctanh, np.linspace(-0.999, 0.999, n), np.arctanh, 6, "atanh[-0.999,0.999]")
    check_ulp(np.sinh, np.linspace(-15.0, 15.0, n), np.sinh, 4, "sinh[-15,15]")
    check_ulp(np.cosh, np.linspace(-15.0, 15.0, n), np.cosh, 4, "cosh[-15,15]")
    check_ulp(np.tan, np.linspace(-1.5, 1.5, n), np.tan, 12, "tan[-1.5,1.5]")
    log_x = np.geomspace(1e-30, 1e30, n).astype(np.float32)
    check_ulp(np.log, log_x, np.log, 4, "log[1e-30,1e30]")
    check_ulp(np.log2, log_x, np.log2, 5, "log2[1e-30,1e30]")
    check_ulp(np.log10, log_x, np.log10, 5, "log10[1e-30,1e30]")
    check_ulp(np.arctan, np.concatenate([np.linspace(-1e4, 1e4, n), np.geomspace(1e-30, 1e30, n // 2).astype(np.float32)]), np.arctan, 4, "atan")
    check_ulp(np.arcsin, np.linspace(-1.0, 1.0, n), np.arcsin, 6, "asin[-1,1]")
    check_ulp(np.arccos, np.linspace(-1.0, 1.0, n), np.arccos, 6, "acos[-1,1]")

    # Wide-range sin/cos (Payne-Hanek + 3-part Cody-Waite) must stay accurate past 1e5 and 1e9.
    for lo, hi in ((-math.pi, math.pi), (0.0, 1e5), (0.0, 1e9), (-1e9, -1e5)):
        x32 = np.linspace(lo, hi, n, dtype=np.float32)
        gx = pahoe.asarray(x32, device=dev)
        sin_got = np.sin(gx).to_numpy()
        cos_got = np.cos(gx).to_numpy()
        sin_ref = np.sin(x32.astype(np.float64)).astype(np.float32)
        cos_ref = np.cos(x32.astype(np.float64)).astype(np.float32)
        sin_err = float(np.max(np.abs(sin_got - sin_ref)))
        cos_err = float(np.max(np.abs(cos_got - cos_ref)))
        assert sin_err < 2e-6, f"sin[{lo},{hi}] max abs err {sin_err:.2e}"
        assert cos_err < 2e-6, f"cos[{lo},{hi}] max abs err {cos_err:.2e}"


def test_wide_trig_near_multiples_of_pi_over_2(dev):
    """Sweep argument-reduction boundaries near k*pi/2 up to 1e6; catches cutoff/reassociation drift."""
    ks = np.concatenate([
        np.arange(1, 200000, dtype=np.int64),
        np.arange(1, 50000, dtype=np.int64) * 10,
        np.arange(1, 50000, dtype=np.int64) * 100,
    ])
    x32 = (ks.astype(np.float64) * (math.pi / 2.0) + np.linspace(-1.0, 1.0, ks.size)).astype(np.float32)
    gx = pahoe.asarray(x32, device=dev)
    for fn in (np.sin, np.cos):
        got = fn(gx).to_numpy()
        ref = fn(x32.astype(np.float64)).astype(np.float32)
        max_err = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        assert max_err < 2e-6, f"{fn.__name__} near k*pi/2 max abs err {max_err:.2e}"


def test_float32_special_values_subnormals_and_signed_zeros(dev):
    sub = np.nextafter(np.float32(0.0), np.float32(1.0))
    vals = np.array(
        [-np.inf, -1e20, -10.0, -1.0, -0.5, -sub, -0.0, 0.0, sub, 0.5, 1.0, 10.0, 1e20, np.inf, np.nan],
        dtype=np.float32,
    )
    x = pahoe.asarray(vals, device=dev)

    # Exact signed-zero preservation for odd functions.
    for fn in (np.sin, np.tan, np.sinh, np.tanh, np.arcsin, np.arctan, np.arcsinh, np.arctanh, np.expm1):
        got = fn(x).to_numpy()
        ref = fn(vals)
        zero_idx = (vals == 0.0)
        assert np.array_equal(np.signbit(got[zero_idx]), np.signbit(ref[zero_idx])), f"{fn.__name__} signed zero"
        assert np.array_equal(np.isnan(got), np.isnan(ref)), f"{fn.__name__} NaN"

    # Special infinities / out-of-domain NaNs.
    for fn in (np.sin, np.cos, np.tan, np.exp, np.expm1, np.log, np.log1p, np.sqrt, np.sinh, np.cosh, np.tanh):
        got = fn(x).to_numpy()
        ref = fn(vals)
        assert np.array_equal(np.isnan(got), np.isnan(ref)), f"{fn.__name__} NaN mask"
        inf_m = np.isfinite(ref)
        if np.any(inf_m):
            np.testing.assert_allclose(got[inf_m], ref[inf_m], rtol=1e-5, atol=1e-6)
        assert np.array_equal(np.isinf(got), np.isinf(ref)), f"{fn.__name__} Inf mask"

    # Large finite sinh/cosh near float32 overflow edge (must not overflow prematurely at 88.7..89.4).
    edge = np.array([-89.2, -88.8, -88.5, 88.5, 88.8, 89.2], dtype=np.float32)
    ex = pahoe.asarray(edge, device=dev)
    np.testing.assert_allclose(np.sinh(ex).to_numpy(), np.sinh(edge), rtol=1e-5)
    np.testing.assert_allclose(np.cosh(ex).to_numpy(), np.cosh(edge), rtol=1e-5)

    # cos(±0.0) == +1.0, sqrt(-0.0) == -0.0, sign(±0.0) == +0.0
    z = pahoe.asarray(np.array([-0.0, 0.0], dtype=np.float32), device=dev)
    assert np.all(np.cos(z).to_numpy() == 1.0)
    assert np.array_equal(np.signbit(np.sqrt(z).to_numpy()), np.array([True, False]))
    assert np.array_equal(np.signbit(np.sign(z).to_numpy()), np.array([False, False]))


def test_float64_unary_parity(dev):
    if not dev.info().has_float64:
        pytest.skip("device lacks shaderFloat64")
    x64 = np.array([-10.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 10.0, -np.inf, np.inf, np.nan], dtype=np.float64)
    gx = pahoe.asarray(x64, dtype=np.float64, device=dev)
    for fn in (np.exp, np.expm1, np.log, np.sqrt, np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh, np.arctan):
        got = fn(gx).to_numpy()
        ref = fn(x64)
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_complex64_unary_c99_specials_and_large_args(dev):
    vals = np.array(
        [
            0.0 + 0.0j, -0.0 + 0.0j, 0.0 - 0.0j, 1.0 + 2.0j, -3.5 + 0.25j,
            1e5 + 0.5j, -1e5 + 0.5j, 0.0 + 1e5j,
            np.inf + 0.0j, -np.inf + 1.0j, np.nan + 1.0j,
        ],
        dtype=np.complex64,
    )
    z = pahoe.asarray(vals, dtype=np.complex64, device=dev)
    for fn in (np.exp, np.log, np.sqrt, np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh, np.arcsin, np.arccos, np.arctan):
        got = fn(z).to_numpy()
        ref = fn(vals)
        assert got.dtype == np.complex64
        fin = np.isfinite(ref.real) & np.isfinite(ref.imag)
        if np.any(fin):
            np.testing.assert_allclose(got[fin], ref[fin], rtol=2e-4, atol=2e-5)


def test_binary_edge_cases_and_reductions_parity(dev):
    a = np.array([-np.inf, -7.5, -1.0, -0.0, 0.0, 1.0, 7.5, np.inf, np.nan], dtype=np.float32)
    b = np.array([-2.0, -3.0, 0.0, -0.0, 2.0, 3.0, -0.0, 1.0, 2.0], dtype=np.float32)
    ga, gb = pahoe.asarray(a, device=dev), pahoe.asarray(b, device=dev)

    # atan2 over all special-value sign combinations + subnormal coordinates (FTZ-safe zero checks).
    special = np.array(
        [np.nan, np.inf, -np.inf, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0,
         np.nextafter(np.float32(0.0), np.float32(1.0)), -np.nextafter(np.float32(0.0), np.float32(1.0))],
        dtype=np.float32,
    )
    yy, xx = np.meshgrid(special, special, indexing="ij")
    got_xy = np.arctan2(pahoe.asarray(yy.ravel(), device=dev), pahoe.asarray(xx.ravel(), device=dev)).to_numpy()
    ref_xy = np.arctan2(yy.ravel(), xx.ravel())
    assert np.array_equal(np.isnan(got_xy), np.isnan(ref_xy))
    assert np.array_equal(np.isinf(got_xy), np.isinf(ref_xy))
    fin_xy = np.isfinite(ref_xy)
    np.testing.assert_allclose(got_xy[fin_xy], ref_xy[fin_xy], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.signbit(got_xy[ref_xy == 0]), np.signbit(ref_xy[ref_xy == 0]))

    for fn in (np.divide, np.floor_divide, np.remainder, np.fmod, np.arctan2, np.hypot, np.logaddexp, np.logaddexp2, np.nextafter, np.copysign):
        with np.errstate(all="ignore"):
            got = fn(ga, gb).to_numpy()
            ref = fn(a, b)
        # Intentional spec split: Array API 2025.12 defines floor_divide(±inf, finite) = ±inf,
        # whereas NumPy 2.x returns NaN.
        mask = np.ones_like(a, dtype=bool)
        if fn is np.floor_divide:
            mask = ~(np.isinf(a) & np.isfinite(b))
        assert np.array_equal(np.isnan(got[mask]), np.isnan(ref[mask])), f"{fn.__name__} NaN mismatch"
        fin = np.isfinite(ref) & mask
        if np.any(fin):
            np.testing.assert_allclose(got[fin], ref[fin], rtol=1e-5, atol=1e-6)

    # Reductions with NaN, signed zeros, and large N(0, 1) tolerance check.
    rng = np.random.default_rng(42)
    big = rng.standard_normal(262144).astype(np.float32)
    gbig = pahoe.asarray(big, device=dev)
    ref_sum = float(np.sum(big.astype(np.float64)))
    assert abs(float(np.sum(gbig).to_numpy()) - ref_sum) < 2e-4
    np.testing.assert_allclose(np.mean(gbig).to_numpy(), np.mean(big), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.var(gbig).to_numpy(), np.var(big), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.std(gbig).to_numpy(), np.std(big), rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(np.min(gbig).to_numpy(), np.min(big))
    np.testing.assert_array_equal(np.max(gbig).to_numpy(), np.max(big))

    with_nan = np.array([1.0, np.nan, 3.0, -2.0], dtype=np.float32)
    gn = pahoe.asarray(with_nan, device=dev)
    for fn in (np.sum, np.prod, np.mean, np.min, np.max):
        assert np.isnan(float(fn(gn).to_numpy())), f"{fn.__name__} did not propagate NaN"

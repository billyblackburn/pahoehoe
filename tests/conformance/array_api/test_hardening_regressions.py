"""Regression coverage for edge cases surfaced by deep Array API 2025.12 fuzzing."""

from __future__ import annotations

import cmath

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_complex64_huge_imaginary_trig_accuracy(dev):
    """Payne-Hanek reduction keeps exp/cosh/tanh/sinh accurate for huge float32 angles."""
    xp = pahoe.array_api
    y_vals = (65011708.0, 14680032.0, 106568876032.0, 3.0e38)
    xs = (
        [complex(1.0, y) for y in y_vals]
        + [complex(0.5, 106568876032.0)]
        + [complex(15.0, 1.0e30)]
    )
    z = pahoe.asarray(np.asarray(xs, dtype=np.complex64), device=dev)
    for name in ("exp", "cosh", "tanh", "sinh"):
        got = getattr(xp, name)(z).to_numpy()
        for value, out in zip(xs, got):
            z64 = np.complex64(value)
            expected = getattr(cmath, name)(complex(float(z64.real), float(z64.imag)))
            assert out.dtype == np.complex64
            np.testing.assert_allclose(out, expected, rtol=2e-5, atol=2e-5, err_msg=f"{name}({value})")


def test_complex64_round_half_even_components(dev):
    xp = pahoe.array_api
    z_np = np.asarray([1.5 + 2.5j, -2.5 + 3.5j, 0.5 - 1.5j], dtype=np.complex64)
    out = xp.round(pahoe.asarray(z_np, device=dev))
    assert out.dtype == np.complex64
    got = out.to_numpy()
    expected = np.asarray(
        [complex(round(float(v.real)), round(float(v.imag))) for v in z_np],
        dtype=np.complex64,
    )
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_float32_broadcast_division_and_floor_divide_accuracy(dev):
    xp = pahoe.array_api
    x_np = np.asarray([1.0, 1.5, 2.0, 3.0], dtype=np.float32)
    s = xp.asarray(3.0, dtype=xp.float32, device=dev)
    x = xp.asarray(x_np, device=dev)
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(xp.divide(s, x).to_numpy(), np.divide(np.float32(3.0), x_np))
        np.testing.assert_array_equal(
            xp.floor_divide(s, x).to_numpy(), np.floor_divide(np.float32(3.0), x_np)
        )
        np.testing.assert_array_equal(
            xp.remainder(s, x).to_numpy(), np.remainder(np.float32(3.0), x_np)
        )
        np.testing.assert_array_equal(xp.fmod(s, x).to_numpy(), np.fmod(np.float32(3.0), x_np))
    # Reflected Python-scalar operators must be IEEE-accurate and agree with the 0-D broadcast path.
    np.testing.assert_array_equal((3.0 / x).to_numpy(), np.divide(np.float32(3.0), x_np))
    np.testing.assert_array_equal((3.0 // x).to_numpy(), xp.floor_divide(s, x).to_numpy())


def test_complex64_cumulative_sum_and_prod(dev):
    xp = pahoe.array_api
    z_np = np.asarray([1.0 + 2.0j, 2.0 - 1.0j, 0.0 + 1.0j], dtype=np.complex64)
    z = pahoe.asarray(z_np, device=dev)
    np.testing.assert_allclose(
        xp.cumulative_sum(z, axis=0).to_numpy(),
        np.cumsum(z_np, axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        xp.cumulative_prod(z, axis=0).to_numpy(),
        np.cumprod(z_np, axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    sum_init = xp.cumulative_sum(z, axis=0, include_initial=True)
    prod_init = xp.cumulative_prod(z, axis=0, include_initial=True)
    assert sum_init.dtype == np.complex64 and prod_init.dtype == np.complex64
    assert sum_init.shape == (4,) and prod_init.shape == (4,)
    assert sum_init.to_numpy()[0] == np.complex64(0.0)
    assert prod_init.to_numpy()[0] == np.complex64(1.0)
    np.testing.assert_allclose(sum_init.to_numpy()[1:], np.cumsum(z_np), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(prod_init.to_numpy()[1:], np.cumprod(z_np), rtol=1e-6, atol=1e-6)
    # Empty axis with include_initial matches the Array API initial-element shape.
    empty = xp.asarray(np.zeros((0,), dtype=np.complex64), device=dev)
    init_empty = xp.cumulative_sum(empty, axis=0, include_initial=True)
    assert init_empty.shape == (1,)
    assert init_empty.to_numpy()[0] == np.complex64(0.0)


def test_expand_dims_out_of_bounds_raises_index_error(dev):
    xp = pahoe.array_api
    x0 = xp.asarray(np.asarray(1.0, dtype=np.float32), device=dev)
    x1 = xp.asarray(np.zeros((0,), dtype=bool), device=dev)
    for x, axis in ((x0, 2), (x0, -3), (x1, 2)):
        with pytest.raises(IndexError):
            xp.expand_dims(x, axis=axis)


def test_where_broadcast_over_4d(dev):
    xp = pahoe.array_api
    for dt in (bool, np.float32, np.complex64):
        cond_np = np.asarray(True)
        x1_np = np.asarray(np.ones((1, 1, 1, 1, 1), dtype=dt))
        x2_np = np.asarray(np.zeros((1, 1, 1, 1, 1), dtype=dt))
        got = xp.where(
            pahoe.asarray(cond_np, device=dev),
            pahoe.asarray(x1_np, device=dev),
            pahoe.asarray(x2_np, device=dev),
        )
        expected = np.where(cond_np, x1_np, x2_np)
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got.to_numpy(), expected)


def test_linalg_solve_batched_5d(dev):
    xp = pahoe.array_api
    rng = np.random.default_rng(7)
    a_np = (
        rng.standard_normal((1, 1, 1, 2, 2)).astype(np.float32)
        + np.eye(2, dtype=np.float32) * 3.0
    )
    b_np = rng.standard_normal((1, 1, 1, 2, 1)).astype(np.float32)
    res = xp.linalg.solve(pahoe.asarray(a_np, device=dev), pahoe.asarray(b_np, device=dev))
    expected = np.linalg.solve(a_np, b_np)
    assert res.shape == expected.shape
    assert res.dtype == np.float32
    np.testing.assert_allclose(res.to_numpy(), expected, rtol=1e-4, atol=1e-5)


def test_empty_host_int_boolean_setitem_is_noop(dev):
    xp = pahoe.array_api
    x = xp.asarray(np.zeros((0,), dtype=np.uint8), device=dev)
    mask = xp.asarray(np.zeros((0,), dtype=bool), device=dev)
    x[mask] = 0
    assert x.shape == (0,)
    assert x.dtype == np.uint8
    assert x.to_numpy().size == 0


def test_unique_all_complex64_and_scalar(dev):
    xp = pahoe.array_api
    z_np = np.asarray(
        [1.0 + 2.0j, 1.0 + 2.0j, complex(np.nan, 0.0), complex(np.nan, 0.0), 3.0 - 1.0j],
        dtype=np.complex64,
    )
    z = pahoe.asarray(z_np, device=dev)
    res = xp.unique_all(z)
    assert res.values.dtype == np.complex64
    assert res.values.shape == res.counts.shape == res.indices.shape
    assert res.inverse_indices.shape == z.shape
    assert res.inverse_indices.dtype == np.int32
    # Conforming NaNs are distinct in unique_all: two NaN entries each with count 1.
    vals = res.values.to_numpy()
    counts = res.counts.to_numpy()
    n_nan = int(np.isnan(vals.real).sum())
    assert n_nan == 2
    assert np.all(counts[np.isnan(vals.real)] == 1)
    # Non-NaN value appears once with count 2; inverse indices reconstruct every element.
    unique_non_nan = vals[~np.isnan(vals.real)]
    assert sorted(unique_non_nan.tolist(), key=lambda c: (c.real, c.imag)) == [
        1.0 + 2.0j,
        3.0 - 1.0j,
    ]
    inv = res.inverse_indices.to_numpy()
    for i in range(z_np.size):
        if np.isnan(z_np[i].real):
            assert np.isnan(vals[inv[i]].real)
        else:
            assert vals[inv[i]] == z_np[i]
    # Scalar (0-D) complex input previously raised NotImplementedError.
    scalar = xp.unique_all(pahoe.asarray(np.asarray(2.0 + 1.0j, dtype=np.complex64), device=dev))
    assert scalar.values.shape == (1,)
    assert scalar.values.to_numpy()[0] == np.complex64(2.0 + 1.0j)
    assert scalar.counts.to_numpy()[0] == 1


def test_float32_extreme_div_mod_pow_log1p_asinh(dev):
    xp = pahoe.array_api
    # Large-divisor division (avoids RADV a * rcp(b) underflow when |b| > ~8.5e37)
    a_np = np.asarray([1e38, -3e38, 1e38, 3.4e38], dtype=np.float32)
    b_np = np.asarray([1e38, 1.5e38, -2e38, 3.4e38], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)
    np.testing.assert_allclose(xp.divide(a, b).to_numpy(), np.divide(a_np, b_np), rtol=1e-6)
    # Broadcast path (typed_binary.slang)
    b1 = pahoe.asarray(np.asarray([1e38], dtype=np.float32), device=dev)
    np.testing.assert_allclose(
        xp.divide(a, b1).to_numpy(), np.divide(a_np, np.float32(1e38)), rtol=1e-6
    )

    # Large-quotient remainder / fmod (quotient ULP > 1)
    ma_np = np.asarray([3e38, -3e38, 1e20, -1e20], dtype=np.float32)
    mb_np = np.asarray([1e30, 1e30, 3.0, -3.0], dtype=np.float32)
    ma = pahoe.asarray(ma_np, device=dev)
    mb = pahoe.asarray(mb_np, device=dev)
    np.testing.assert_array_equal(xp.remainder(ma, mb).to_numpy(), np.remainder(ma_np, mb_np))
    np.testing.assert_array_equal(xp.fmod(ma, mb).to_numpy(), np.fmod(ma_np, mb_np))
    mb1 = pahoe.asarray(np.asarray([1e30], dtype=np.float32), device=dev)
    np.testing.assert_array_equal(
        xp.remainder(ma, mb1).to_numpy(), np.remainder(ma_np, np.float32(1e30))
    )
    np.testing.assert_array_equal(xp.fmod(ma, mb1).to_numpy(), np.fmod(ma_np, np.float32(1e30)))

    # Exact fast-path exponents in power (+-1, +-2, +-0.5)
    base_np = np.asarray([0.25, 2.0, 3.0, 9.0, 16.0], dtype=np.float32)
    base = pahoe.asarray(base_np, device=dev)
    for exp_val in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
        exp_arr = pahoe.asarray(np.full_like(base_np, exp_val), device=dev)
        np.testing.assert_allclose(
            xp.pow(base, exp_arr).to_numpy(), np.power(base_np, np.float32(exp_val)), rtol=1e-6
        )

    # Extreme-value log1p and asinh
    big_np = np.asarray([1e7, 1e20, 3e38, -3e38], dtype=np.float32)
    big = pahoe.asarray(big_np, device=dev)
    np.testing.assert_allclose(
        xp.log1p(big[:3]).to_numpy(), np.log1p(big_np[:3]), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(xp.asinh(big).to_numpy(), np.arcsinh(big_np), rtol=1e-6, atol=1e-6)

    # NaN truthiness and not_equal
    nan_np = np.asarray([np.nan, 0.0, -0.0, 1.0], dtype=np.float32)
    nan_a = pahoe.asarray(nan_np, device=dev)
    np.testing.assert_array_equal(nan_a.astype(xp.bool).to_numpy(), nan_np.astype(bool))
    np.testing.assert_array_equal(xp.logical_not(nan_a).to_numpy(), np.logical_not(nan_np))
    np.testing.assert_array_equal(xp.not_equal(nan_a, nan_a).to_numpy(), np.not_equal(nan_np, nan_np))
    assert bool(xp.any(nan_a[:1]).to_numpy()) is True
    assert bool(xp.all(nan_a[:1]).to_numpy()) is True

"""NumPy NEP-13 (__array_ufunc__) and NEP-18 (__array_function__) conformance tests."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_array_is_not_ndarray_subclass(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], dtype=np.float32, device=dev)
    assert not isinstance(x, np.ndarray)
    np.testing.assert_array_equal(x.to_numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(x), np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_nep13_ufunc_dispatch_stays_on_gpu(dev):
    a_np = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32)
    b_np = np.array([1.5, 0.5, 3.0, 2.0], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    y = np.exp(a)
    assert isinstance(y, pahoe.Array)
    np.testing.assert_allclose(y.to_numpy(), np.exp(a_np), rtol=1e-5, atol=1e-5)

    # Scalar on left & ndarray mixed with pahoe.Array stay on GPU
    left = np.add(2.0, a)
    right = np.multiply(a, b_np)
    assert isinstance(left, pahoe.Array)
    assert isinstance(right, pahoe.Array)
    np.testing.assert_allclose(left.to_numpy(), 2.0 + a_np, rtol=1e-6)
    np.testing.assert_allclose(right.to_numpy(), a_np * b_np, rtol=1e-6)

    # Comparison returns bool pahoe.Array
    mask = np.greater(a, b)
    assert isinstance(mask, pahoe.Array) and mask.dtype == np.bool_
    np.testing.assert_array_equal(mask.to_numpy(), a_np > b_np)


def test_nep13_ufunc_accumulate(dev):
    x_np = np.array([1.0, 2.0, 3.0, 2.0], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    for ufunc in (np.add, np.multiply, np.maximum, np.minimum):
        got = ufunc.accumulate(x, axis=0)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), ufunc.accumulate(x_np, axis=0), rtol=1e-5, atol=1e-5)


def test_nep13_unsupported_method_returns_not_implemented(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], dtype=np.float32, device=dev)
    res = x.__array_ufunc__(np.add, "at", x, np.array([0]))
    assert res is NotImplemented


def test_nep18_array_function_dispatch_core(dev):
    x_np = np.array([[3.0, 1.0, 4.0], [1.0, 5.0, 9.0]], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)

    s = np.sum(x, axis=1)
    assert isinstance(s, pahoe.Array)
    np.testing.assert_allclose(s.to_numpy(), np.sum(x_np, axis=1), rtol=1e-5)

    c = np.clip(x, 2.0, 5.0)
    assert isinstance(c, pahoe.Array)
    np.testing.assert_allclose(c.to_numpy(), np.clip(x_np, 2.0, 5.0), rtol=1e-5)

    srt = np.sort(x, axis=1)
    assert isinstance(srt, pahoe.Array)
    np.testing.assert_allclose(srt.to_numpy(), np.sort(x_np, axis=1), rtol=1e-5)

    cs = np.cumsum(x, axis=1)
    assert isinstance(cs, pahoe.Array)
    np.testing.assert_allclose(cs.to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-5)

    idx = np.argsort(x, axis=1)
    assert isinstance(idx, pahoe.Array)
    np.testing.assert_array_equal(idx.to_numpy(), np.argsort(x_np, axis=1))

    q = np.quantile(x, 0.5, axis=1)
    assert isinstance(q, pahoe.Array)
    np.testing.assert_allclose(q.to_numpy(), np.quantile(x_np, 0.5, axis=1), rtol=1e-4)

    X = np.fft.rfft(x, axis=1)
    assert isinstance(X, pahoe.Array)
    np.testing.assert_allclose(X.to_numpy(), np.fft.rfft(x_np, axis=1), rtol=1e-4, atol=1e-4)

    nrm = np.linalg.norm(x, axis=1)
    assert isinstance(nrm, pahoe.Array)
    np.testing.assert_allclose(nrm.to_numpy(), np.linalg.norm(x_np, axis=1), rtol=1e-4)


def test_nep18_zero_host_transfer_residency(dev):
    x_np = np.linspace(0.25, 2.0, 64, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    dev.reset_stats()

    y = np.exp(x)
    z = np.clip(y, 1.0, 5.0)
    s = np.cumsum(z)
    total = np.sum(s)
    stats = dev.stats()

    assert stats.uploads == 0, f"unexpected host upload in GPU pipeline: {stats}"
    assert stats.downloads == 0, f"unexpected host download in GPU pipeline: {stats}"
    assert stats.dispatches > 0
    np.testing.assert_allclose(total.to_numpy(), np.sum(np.cumsum(np.clip(np.exp(x_np), 1.0, 5.0))), rtol=1e-3)


def test_nep18_unimplemented_function_returns_not_implemented(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], dtype=np.float32, device=dev)

    def _fake_np_fn(a):
        return a

    assert x.__array_function__(_fake_np_fn, (pahoe.Array,), (x,), {}) is NotImplemented

"""NumPy protocol conformance tests (__array__, NEP-13 __array_ufunc__, NEP-18 __array_function__)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


class _ForeignUfuncObj:
    """Custom object implementing __array_ufunc__ to verify deferral."""

    def __init__(self, tag="foreign"):
        self.tag = tag
        self.calls = []

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        self.calls.append((ufunc, method))
        return ("handled", self.tag, ufunc.__name__, method)


class _OptOutObj:
    """Custom object setting __array_ufunc__ = None to verify operator deferral."""

    __array_ufunc__ = None

    def __radd__(self, other):
        return ("radd_handled", other)

    def __rmatmul__(self, other):
        return ("rmatmul_handled", other)


class _ForeignArrayFuncObj:
    """Custom object implementing __array_function__ to verify NEP-18 deferral."""

    def __array_function__(self, func, types, args, kwargs):
        return ("nep18_handled", func.__name__)


def test_array_is_not_ndarray_subclass(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], dtype=np.float32, device=dev)
    assert not isinstance(x, np.ndarray)
    np.testing.assert_array_equal(x.to_numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(x), np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_dunder_array_numpy2_copy_semantics(dev):
    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)

    np.testing.assert_array_equal(np.asarray(x), x_np)
    np.testing.assert_array_equal(np.asarray(x, dtype=np.float64), x_np.astype(np.float64))
    np.testing.assert_array_equal(np.asarray(x, copy=True), x_np)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        np.asarray(x, copy=False)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        x.__array__(copy=False)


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


def test_nep13_extended_ufuncs(dev):
    deg_np = np.array([-180.0, 0.0, 90.0, 180.0], dtype=np.float32)
    deg = pahoe.asarray(deg_np, device=dev)
    for fn in (np.deg2rad, np.radians):
        got = fn(deg)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), fn(deg_np), rtol=1e-5, atol=1e-5)
    rad_np = np.deg2rad(deg_np)
    rad = pahoe.asarray(rad_np, device=dev)
    for fn in (np.rad2deg, np.degrees):
        got = fn(rad)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), fn(rad_np), rtol=1e-5, atol=1e-4)

    int_np = np.array([-3, 0, 4], dtype=np.int32)
    fabs_got = np.fabs(pahoe.asarray(int_np, device=dev))
    exp_dt = np.float64 if dev.info().has_float64 else np.float32
    assert isinstance(fabs_got, pahoe.Array) and fabs_got.dtype == exp_dt
    np.testing.assert_allclose(fabs_got.to_numpy(), np.fabs(int_np).astype(exp_dt))
    with pytest.raises(TypeError):
        np.fabs(pahoe.asarray(np.array([1.0 + 2.0j], dtype=np.complex64), device=dev))

    # logaddexp2 including ±inf and NaN
    x_np = np.array([-10.0, 0.0, 3.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    y_np = np.array([-9.0, 0.0, 1.0, -np.inf, -np.inf, 1.0], dtype=np.float32)
    lae = np.logaddexp2(pahoe.asarray(x_np, device=dev), pahoe.asarray(y_np, device=dev))
    assert isinstance(lae, pahoe.Array)
    with np.errstate(invalid="ignore"):
        exp_lae = np.logaddexp2(x_np, y_np)
    np.testing.assert_allclose(lae.to_numpy(), exp_lae, rtol=1e-5, atol=1e-5, equal_nan=True)

    # heaviside including 0 and NaN
    hx_np = np.array([-2.0, 0.0, 3.0, np.nan], dtype=np.float32)
    h0_np = np.array([0.5, 0.25, 0.5, 0.75], dtype=np.float32)
    hv = np.heaviside(pahoe.asarray(hx_np, device=dev), pahoe.asarray(h0_np, device=dev))
    assert isinstance(hv, pahoe.Array)
    np.testing.assert_allclose(hv.to_numpy(), np.heaviside(hx_np, h0_np), equal_nan=True)

    # divmod (2-output) including exact integer-ratio & tiny-magnitude edge cases
    a_np = np.array([7.0, -7.0, 8.0, 10.5, 9.0, -9.0, 3.0, -1e-30], dtype=np.float32)
    b_np = np.array([3.0, 3.0, 2.0, 4.0, 3.0, 3.0, 0.3, 1.0], dtype=np.float32)
    q, r = np.divmod(pahoe.asarray(a_np, device=dev), pahoe.asarray(b_np, device=dev))
    exp_q, exp_r = np.divmod(a_np, b_np)
    assert isinstance(q, pahoe.Array) and isinstance(r, pahoe.Array)
    np.testing.assert_allclose(q.to_numpy(), exp_q, rtol=1e-5)
    np.testing.assert_allclose(r.to_numpy(), exp_r, rtol=1e-5, atol=1e-6)

    # modf (2-output) including ±inf and NaN
    m_np = np.array([-2.75, 0.0, 3.25, np.inf, -np.inf, np.nan], dtype=np.float32)
    frac, whole = np.modf(pahoe.asarray(m_np, device=dev))
    exp_frac, exp_whole = np.modf(m_np)
    assert isinstance(frac, pahoe.Array) and isinstance(whole, pahoe.Array)
    np.testing.assert_allclose(frac.to_numpy(), exp_frac, rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(whole.to_numpy(), exp_whole, rtol=1e-5, equal_nan=True)

    # float_power promotes to float64
    fp = np.float_power(
        pahoe.asarray(np.array([2.0, 3.0], dtype=np.float32), device=dev),
        pahoe.asarray(np.array([3.0, 2.0], dtype=np.float32), device=dev),
    )
    assert isinstance(fp, pahoe.Array) and fp.dtype == np.float64
    np.testing.assert_allclose(fp.to_numpy(), np.float_power(np.array([2.0, 3.0], dtype=np.float32), np.array([3.0, 2.0], dtype=np.float32)))

    # matvec & vecmat (including complex conjugation on vecmat)
    if hasattr(np, "matvec") and hasattr(np, "vecmat"):
        M_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        v_np = np.array([5.0, 6.0], dtype=np.float32)
        mv = np.matvec(pahoe.asarray(M_np, device=dev), pahoe.asarray(v_np, device=dev))
        vm = np.vecmat(pahoe.asarray(v_np, device=dev), pahoe.asarray(M_np, device=dev))
        assert isinstance(mv, pahoe.Array) and isinstance(vm, pahoe.Array)
        np.testing.assert_allclose(mv.to_numpy(), np.matvec(M_np, v_np), rtol=1e-5)
        np.testing.assert_allclose(vm.to_numpy(), np.vecmat(v_np, M_np), rtol=1e-5)

        u_c = np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64)
        M_c = np.array([[1.0 + 0.0j, 0.0 + 1.0j], [2.0 + 0.0j, 1.0 + 0.0j]], dtype=np.complex64)
        vm_c = np.vecmat(pahoe.asarray(u_c, device=dev), pahoe.asarray(M_c, device=dev))
        assert isinstance(vm_c, pahoe.Array)
        np.testing.assert_allclose(vm_c.to_numpy(), np.vecmat(u_c, M_c), rtol=1e-5, atol=1e-5)


def test_nep13_out_where_casting_and_multi_output(dev):
    a_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b_np = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    dst = pahoe.zeros((4,), dtype=np.float32, device=dev)
    view = dst.reshape(2, 2)

    out_res = np.add(a, 5.0, out=dst)
    assert out_res is dst
    np.testing.assert_allclose(dst.to_numpy(), a_np + 5.0)
    np.testing.assert_allclose(view.to_numpy(), (a_np + 5.0).reshape(2, 2))

    # Self-alias safety
    self_res = np.multiply(a, 2.0, out=a)
    assert self_res is a
    np.testing.assert_allclose(a.to_numpy(), a_np * 2.0)

    # Broadcast into out
    dst2 = pahoe.zeros((2, 4), dtype=np.float32, device=dev)
    b_res = np.add(pahoe.asarray(a_np, device=dev), 1.0, out=dst2)
    assert b_res is dst2
    np.testing.assert_allclose(dst2.to_numpy(), np.broadcast_to(a_np + 1.0, (2, 4)))

    # casting="same_kind" enforced loudly
    int_dst = pahoe.zeros((4,), dtype=np.int32, device=dev)
    with pytest.raises(TypeError, match="Cannot cast output"):
        np.add(a, 1.5, out=int_dst, casting="same_kind")

    # out= combined with where=
    w_dst = pahoe.asarray(b_np.copy(), device=dev)
    mask = pahoe.asarray([True, False, True, False], dtype=np.bool_, device=dev)
    w_res = np.add(pahoe.asarray(a_np, device=dev), 100.0, out=w_dst, where=mask)
    assert w_res is w_dst
    expected_w = b_np.copy()
    np.add(a_np, 100.0, out=expected_w, where=mask.to_numpy())
    np.testing.assert_allclose(w_dst.to_numpy(), expected_w)

    # Multi-output divmod & modf with out=(q, r) and out=(q, None)
    q_dst = pahoe.zeros((4,), dtype=np.float32, device=dev)
    r_dst = pahoe.zeros((4,), dtype=np.float32, device=dev)
    num = pahoe.asarray(np.array([7.0, 8.0, 9.0, 10.0], dtype=np.float32), device=dev)
    q_out, r_out = np.divmod(num, 3.0, out=(q_dst, r_dst))
    assert q_out is q_dst and r_out is r_dst
    exp_q, exp_r = np.divmod(num.to_numpy(), 3.0)
    np.testing.assert_allclose(q_dst.to_numpy(), exp_q)
    np.testing.assert_allclose(r_dst.to_numpy(), exp_r)

    q_only, r_new = np.modf(pahoe.asarray(np.array([1.25, 2.5, 3.75, 4.0], dtype=np.float32), device=dev), out=(q_dst, None))
    assert q_only is q_dst and isinstance(r_new, pahoe.Array) and r_new is not r_dst
    exp_f, exp_i = np.modf(np.array([1.25, 2.5, 3.75, 4.0], dtype=np.float32))
    np.testing.assert_allclose(q_only.to_numpy(), exp_f)
    np.testing.assert_allclose(r_new.to_numpy(), exp_i)


def test_nep13_ufunc_reduce_accumulate_and_outer(dev):
    x_np = np.array([[1.0, 2.0, 3.0], [4.0, 1.5, 2.0]], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)

    # reduce across ufuncs, default axis=0, axis=None, keepdims, dtype, out
    for ufunc in (np.add, np.multiply, np.maximum, np.minimum):
        got0 = ufunc.reduce(x)
        assert isinstance(got0, pahoe.Array)
        np.testing.assert_allclose(got0.to_numpy(), ufunc.reduce(x_np), rtol=1e-5, atol=1e-5)

        got_all = ufunc.reduce(x, axis=None, keepdims=True)
        assert isinstance(got_all, pahoe.Array)
        np.testing.assert_allclose(got_all.to_numpy(), ufunc.reduce(x_np, axis=None, keepdims=True), rtol=1e-5, atol=1e-5)

    b_np = np.array([[True, False, True], [True, True, False]], dtype=np.bool_)
    b = pahoe.asarray(b_np, device=dev)
    assert isinstance(np.logical_and.reduce(b, axis=1), pahoe.Array)
    np.testing.assert_array_equal(np.logical_and.reduce(b, axis=1).to_numpy(), np.logical_and.reduce(b_np, axis=1))
    np.testing.assert_array_equal(np.logical_or.reduce(b, axis=1).to_numpy(), np.logical_or.reduce(b_np, axis=1))

    rdst = pahoe.zeros((3,), dtype=np.float64, device=dev)
    rres = np.add.reduce(x, axis=0, dtype=np.float64, out=rdst)
    assert rres is rdst
    np.testing.assert_allclose(rdst.to_numpy(), np.add.reduce(x_np, axis=0, dtype=np.float64))

    # accumulate with and without out=
    v_np = np.array([1.0, 2.0, 3.0, 2.0], dtype=np.float32)
    v = pahoe.asarray(v_np, device=dev)
    for ufunc in (np.add, np.multiply, np.maximum, np.minimum):
        got = ufunc.accumulate(v, axis=0)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), ufunc.accumulate(v_np, axis=0), rtol=1e-5, atol=1e-5)
    acc_dst = pahoe.zeros((4,), dtype=np.float32, device=dev)
    assert np.add.accumulate(v, axis=0, out=acc_dst) is acc_dst
    np.testing.assert_allclose(acc_dst.to_numpy(), np.add.accumulate(v_np, axis=0))

    # outer across binary ufuncs, 1D & 2D, and out=
    u_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    w_np = np.array([10.0, 20.0], dtype=np.float32)
    u = pahoe.asarray(u_np, device=dev)
    w = pahoe.asarray(w_np, device=dev)
    for ufunc in (np.multiply, np.add, np.subtract, np.greater):
        got = ufunc.outer(u, w)
        assert isinstance(got, pahoe.Array)
        np.testing.assert_allclose(got.to_numpy(), ufunc.outer(u_np, w_np))

    got_2d = np.add.outer(x, w)
    assert got_2d.shape == (2, 3, 2)
    np.testing.assert_allclose(got_2d.to_numpy(), np.add.outer(x_np, w_np))

    o_dst = pahoe.zeros((3, 2), dtype=np.float32, device=dev)
    assert np.multiply.outer(u, w, out=o_dst) is o_dst
    np.testing.assert_allclose(o_dst.to_numpy(), np.multiply.outer(u_np, w_np))


def test_nep13_and_operator_deferral(dev):
    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    foreign = _ForeignUfuncObj()

    assert np.add(x, foreign) == ("handled", "foreign", "add", "__call__")
    assert np.add(foreign, x) == ("handled", "foreign", "add", "__call__")
    assert x.__array_ufunc__(np.add, "__call__", x, 1.0, out=(foreign,)) is NotImplemented

    optout = _OptOutObj()
    assert (x + optout) == ("radd_handled", x)
    assert (x @ optout) == ("rmatmul_handled", x)

    # ndarray subclass (MaskedArray) must defer rather than being stripped
    ma = np.ma.array(np.array([10.0, 20.0, 30.0], dtype=np.float32), mask=[True, False, False])
    assert x.__array_ufunc__(np.add, "__call__", x, ma) is NotImplemented
    assert x.__add__(ma) is NotImplemented
    with pytest.raises(TypeError):
        np.add(x, ma)
    # x.__add__(ma) defers; MaskedArray.__radd__ now completes cleanly via np.shape/np.ndim/np.asarray.
    ma_res = x + ma
    assert isinstance(ma_res, np.ma.MaskedArray)
    np.testing.assert_array_equal(ma_res.mask, [True, False, False])
    np.testing.assert_allclose(ma_res.compressed(), [22.0, 33.0])

    # Unsupported ufunc (datetime-only isnat) and unknown ufunc methods return NotImplemented
    assert x.__array_ufunc__(np.isnat, "__call__", x) is NotImplemented
    assert x.__array_ufunc__(np.add, "unknown_method", x, np.array([0])) is NotImplemented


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


def test_nep18_bugfixes_and_out_support(dev):
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b_np = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # concatenate(axis=None) flattens to (8,)
    cat = np.concatenate((a, b), axis=None)
    assert isinstance(cat, pahoe.Array) and cat.shape == (8,)
    np.testing.assert_allclose(cat.to_numpy(), np.concatenate((a_np, b_np), axis=None))

    # 1-arg np.where returns nonzero index tuple
    w_idx = np.where(a > 2.0)
    exp_idx = np.where(a_np > 2.0)
    assert isinstance(w_idx, tuple) and len(w_idx) == 2
    for got_i, exp_i in zip(w_idx, exp_idx):
        assert isinstance(got_i, pahoe.Array)
        np.testing.assert_array_equal(got_i.to_numpy(), exp_i)

    with pytest.raises(ValueError, match="either both or neither"):
        np.where(a > 2.0, a)

    # reshape(copy=True / False)
    r_view = np.reshape(a, (4,), copy=False)
    r_copy = np.reshape(a, (4,), copy=True)
    assert isinstance(r_view, pahoe.Array) and r_view.buffer is a.buffer
    assert isinstance(r_copy, pahoe.Array) and r_copy.buffer is not a.buffer
    np.testing.assert_allclose(r_copy.to_numpy(), a_np.reshape((4,)))

    # *_like(..., shape=...)
    assert np.zeros_like(a, shape=(2, 3)).shape == (2, 3)
    assert np.ones_like(a, shape=(2, 3)).shape == (2, 3)
    assert np.full_like(a, 7.0, shape=(2, 3)).shape == (2, 3)
    assert np.empty_like(a, shape=(2, 3)).shape == (2, 3)
    np.testing.assert_allclose(np.full_like(a, 7.0, shape=(2, 3)).to_numpy(), np.full((2, 3), 7.0, dtype=np.float32))

    # can_cast honors casting=
    assert np.can_cast(a, np.int32, casting="unsafe") is True
    assert np.can_cast(a, np.int32, casting="safe") is False

    # NEP-18 out= support
    sum_dst = pahoe.zeros((2,), dtype=np.float32, device=dev)
    assert np.sum(a, axis=1, out=sum_dst) is sum_dst
    np.testing.assert_allclose(sum_dst.to_numpy(), np.sum(a_np, axis=1))

    clip_dst = pahoe.zeros((2, 2), dtype=np.float32, device=dev)
    assert np.clip(a, 2.0, 3.0, out=clip_dst) is clip_dst
    np.testing.assert_allclose(clip_dst.to_numpy(), np.clip(a_np, 2.0, 3.0))

    cs_dst = pahoe.zeros((2, 2), dtype=np.float32, device=dev)
    assert np.cumsum(a, axis=1, out=cs_dst) is cs_dst
    np.testing.assert_allclose(cs_dst.to_numpy(), np.cumsum(a_np, axis=1))

    dot_dst = pahoe.zeros((2, 2), dtype=np.float32, device=dev)
    assert np.dot(a, b, out=dot_dst) is dot_dst
    np.testing.assert_allclose(dot_dst.to_numpy(), np.dot(a_np, b_np))


def test_nep18_linalg_and_tensor_dispatch(dev):
    A_np = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    B_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    v1_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v2_np = np.array([4.0, 5.0, 6.0], dtype=np.float32)

    A = pahoe.asarray(A_np, device=dev)
    B = pahoe.asarray(B_np, device=dev)
    v1 = pahoe.asarray(v1_np, device=dev)
    v2 = pahoe.asarray(v2_np, device=dev)

    vals, vecs = np.linalg.eig(A)
    assert isinstance(vals, pahoe.Array) and isinstance(vecs, pahoe.Array)
    np.testing.assert_allclose(np.sort(vals.to_numpy().real), np.sort(np.linalg.eigvals(A_np).real), rtol=1e-4, atol=1e-4)

    vals_only = np.linalg.eigvals(A)
    assert isinstance(vals_only, pahoe.Array)
    np.testing.assert_allclose(np.sort(vals_only.to_numpy().real), np.sort(np.linalg.eigvals(A_np).real), rtol=1e-4, atol=1e-4)

    np.testing.assert_allclose(np.linalg.cross(v1, v2).to_numpy(), np.linalg.cross(v1_np, v2_np), rtol=1e-5)
    np.testing.assert_allclose(np.cross(v1, v2).to_numpy(), np.cross(v1_np, v2_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.diagonal(A).to_numpy(), np.linalg.diagonal(A_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.matmul(A, B).to_numpy(), np.linalg.matmul(A_np, B_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.matrix_power(A, 3).to_numpy(), np.linalg.matrix_power(A_np, 3), rtol=1e-4)
    np.testing.assert_allclose(np.linalg.tensordot(A, B, axes=1).to_numpy(), np.linalg.tensordot(A_np, B_np, axes=1), rtol=1e-5)
    np.testing.assert_allclose(np.tensordot(A, B, axes=1).to_numpy(), np.tensordot(A_np, B_np, axes=1), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.matrix_transpose(A).to_numpy(), np.linalg.matrix_transpose(A_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.outer(v1, v2).to_numpy(), np.linalg.outer(v1_np, v2_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.trace(A).to_numpy(), np.linalg.trace(A_np), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.vecdot(v1, v2).to_numpy(), np.linalg.vecdot(v1_np, v2_np), rtol=1e-5)


def test_nep18_deferral_and_unimplemented(dev):
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    ma = np.ma.array(np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32), mask=[[True, False], [False, False]])

    assert a.__array_function__(np.concatenate, (pahoe.Array, np.ma.MaskedArray), ((a, ma),), {}) is NotImplemented
    with pytest.raises(TypeError):
        np.concatenate((a, ma))

    foreign = _ForeignArrayFuncObj()
    assert np.concatenate((a, foreign)) == ("nep18_handled", "concatenate")

    def _fake_np_fn(x):
        return x

    assert a.__array_function__(_fake_np_fn, (pahoe.Array,), (a,), {}) is NotImplemented


def test_nep13_nep18_zero_host_transfer_residency(dev):
    x_np = np.linspace(0.25, 2.0, 64, dtype=np.float32)
    v_np = np.linspace(0.1, 1.0, 8, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    v = pahoe.asarray(v_np, device=dev)
    tmp = pahoe.zeros((64,), dtype=np.float32, device=dev)
    sum_dst = pahoe.zeros((), dtype=np.float32, device=dev)
    dev.reset_stats()

    np.exp(x, out=tmp)
    z = np.clip(tmp, 1.0, 5.0)
    s = np.cumsum(z)
    r = np.add.reduce(s)
    outer = np.multiply.outer(v, v)
    mm = np.linalg.matmul(outer, outer)
    td = np.tensordot(mm, outer, axes=2)
    np.sum(s, out=sum_dst)
    combined = r + td
    stats = dev.stats()

    assert stats.uploads == 0, f"unexpected host upload in GPU pipeline: {stats}"
    assert stats.downloads == 0, f"unexpected host download in GPU pipeline: {stats}"
    assert stats.dispatches > 0

    exp_s = np.cumsum(np.clip(np.exp(x_np), 1.0, 5.0))
    exp_o = np.multiply.outer(v_np, v_np)
    exp_comb = np.add.reduce(exp_s) + np.tensordot(np.linalg.matmul(exp_o, exp_o), exp_o, axes=2)
    np.testing.assert_allclose(sum_dst.to_numpy(), np.sum(exp_s), rtol=1e-3)
    np.testing.assert_allclose(combined.to_numpy(), exp_comb, rtol=1e-3)


def test_transpose_and_permute_dims_call_level(dev):
    """Regression: np.transpose and np.permute_dims share one function object in NumPy 2.x."""
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = pahoe.asarray(a_np, device=dev)

    np.testing.assert_array_equal(np.transpose(a).to_numpy(), np.transpose(a_np))
    np.testing.assert_array_equal(np.transpose(a, (1, 0)).to_numpy(), np.transpose(a_np, (1, 0)))
    np.testing.assert_array_equal(np.transpose(a, axes=(1, 0)).to_numpy(), np.transpose(a_np, axes=(1, 0)))
    np.testing.assert_array_equal(a.T.to_numpy(), a_np.T)
    if hasattr(np, "matrix_transpose"):
        np.testing.assert_array_equal(np.matrix_transpose(a).to_numpy(), np.matrix_transpose(a_np))
    if hasattr(np, "permute_dims"):
        np.testing.assert_array_equal(np.permute_dims(a, (1, 0)).to_numpy(), np.permute_dims(a_np, (1, 0)))
        if np.permute_dims is np.transpose:
            np.testing.assert_array_equal(np.permute_dims(a).to_numpy(), np.permute_dims(a_np))


def test_array_model_copy_view_aliasing_contract(dev):
    """Pin true NumPy strided view semantics, overlap safety, read-only guards, and interop."""
    base_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = pahoe.asarray(base_np, device=dev)

    # Slices, transposes, flips, squeeze/expand_dims, broadcast_to, diagonal return O(1) views.
    views = [
        (a[1:], base_np[1:]),
        (a[:, 1:], base_np[:, 1:]),
        (a[::-1], base_np[::-1]),
        (a[:, ::2], base_np[:, ::2]),
        (a[0], base_np[0]),
        (a[..., None], base_np[..., None]),
        (a[:1], base_np[:1]),
        (a.T, base_np.T),
        (a.mT, base_np.mT),
        (np.transpose(a, (1, 0)), np.transpose(base_np, (1, 0))),
        (np.swapaxes(a, 0, 1), np.swapaxes(base_np, 0, 1)),
        (np.moveaxis(a, 0, 1), np.moveaxis(base_np, 0, 1)),
        (np.flip(a), np.flip(base_np)),
        (np.fliplr(a), np.fliplr(base_np)),
        (np.flipud(a), np.flipud(base_np)),
        (np.rot90(a), np.rot90(base_np)),
        (np.squeeze(a[:1], axis=0), np.squeeze(base_np[:1], axis=0)),
        (np.expand_dims(a, axis=1), np.expand_dims(base_np, axis=1)),
        (np.broadcast_to(a[0], (3, 4)), np.broadcast_to(base_np[0], (3, 4))),
        (np.broadcast_to(a[:1], (1, 4)), np.broadcast_to(base_np[:1], (1, 4))),
        (np.diagonal(a), np.diagonal(base_np)),
        (np.ravel(a), np.ravel(base_np)),
        (np.reshape(a, (12,), copy=False), np.reshape(base_np, (12,), copy=False)),
    ]
    for v, v_np in views:
        assert v._storage_buffer is a._storage_buffer
        assert v.base is a
        assert v.strides == v_np.strides
        assert v.itemsize == v_np.itemsize
        assert v.nbytes == v_np.nbytes
        assert v.is_c_contiguous == v_np.flags.c_contiguous
        np.testing.assert_array_equal(v.to_numpy(), v_np)

    # .T follows NumPy: reverse all axes for every ndim (0D/1D identity views, 3D+ reverse).
    for shape in ((), (4,), (2, 3, 4)):
        base = np.arange(int(np.prod(shape)) if shape else 1, dtype=np.float32).reshape(shape)
        arr = pahoe.asarray(base, device=dev)
        tv = arr.T
        assert tv._storage_buffer is arr._storage_buffer
        assert tv.shape == base.T.shape and tv.strides == base.T.strides
        np.testing.assert_array_equal(tv.to_numpy(), base.T)

    # Non-exact-flat views refuse raw .buffer exposure.
    for nf in (a[1:], a[:, 1:], a[::-1], a.T, np.broadcast_to(a[0], (3, 4)), np.diagonal(a)):
        with pytest.raises(ValueError, match="strided or offset view"):
            _ = nf.buffer

    # Incompatible reshape(copy=False) raises; default reshape copies cleanly.
    with pytest.raises(ValueError):
        a.T.reshape(-1, copy=False)
    r_copy = a.T.reshape(-1)
    assert r_copy._storage_buffer is not a._storage_buffer and r_copy.base is None
    np.testing.assert_array_equal(r_copy.to_numpy(), base_np.T.reshape(-1))

    # Shared-memory mutation through views (basic, slice, augmented, ufunc out=, boolean mask).
    m_np = base_np.copy()
    m = pahoe.asarray(m_np, device=dev)
    b = m.T
    b[0, 0] = 77.0
    m_np.T[0, 0] = 77.0
    np.testing.assert_array_equal(m.to_numpy(), m_np)

    s = m[0]
    s[0] = 99.0
    s_np = m_np[0]
    s_np[0] = 99.0
    s += 10.0
    s_np += 10.0
    np.testing.assert_array_equal(m.to_numpy(), m_np)

    x_np = np.ones((3, 3), dtype=np.float32)
    y_np = np.full((3, 3), 2.0, dtype=np.float32)
    np.add(pahoe.asarray(x_np, device=dev), pahoe.asarray(y_np, device=dev), out=m[:, 1:])
    np.add(x_np, y_np, out=m_np[:, 1:])
    np.testing.assert_array_equal(m.to_numpy(), m_np)

    m.T[m.T > 5.0] = 0.0
    m_np.T[m_np.T > 5.0] = 0.0
    np.testing.assert_array_equal(m.to_numpy(), m_np)

    # Overlap safety on self-referential writes.
    ov_np = np.arange(6, dtype=np.float32)
    ov = pahoe.asarray(ov_np, device=dev)
    ov[1:] = ov[:-1]
    ov_np[1:] = ov_np[:-1]
    np.testing.assert_array_equal(ov.to_numpy(), ov_np)

    ov[:] = ov[::-1]
    ov_np[:] = ov_np[::-1]
    np.testing.assert_array_equal(ov.to_numpy(), ov_np)

    sq_np = np.arange(9, dtype=np.float32).reshape(3, 3)
    sq = pahoe.asarray(sq_np, device=dev)
    sq.T[...] = sq
    sq_np.T[...] = sq_np
    np.testing.assert_array_equal(sq.to_numpy(), sq_np)

    ov_copyto_np = np.arange(6, dtype=np.float32)
    ov_copyto = pahoe.asarray(ov_copyto_np, device=dev)
    np.copyto(ov_copyto[1:], ov_copyto[:-1])
    np.copyto(ov_copyto_np[1:], ov_copyto_np[:-1])
    np.testing.assert_array_equal(ov_copyto.to_numpy(), ov_copyto_np)

    # Read-only views (broadcast_to, diagonal) enforce ValueError on write.
    bv = np.broadcast_to(a[0], (3, 4))
    dv = np.diagonal(a)
    assert bv.writeable is False and dv.writeable is False
    for ro in (bv, dv):
        with pytest.raises(ValueError, match="read-only"):
            ro[...] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            ro += 1.0
        with pytest.raises(ValueError, match="read-only"):
            np.copyto(ro, 1.0)

    # Scalar boolean indexing matches NumPy (not treated as integer 1 / 0).
    for key in (True, False, np.bool_(True), np.bool_(False)):
        np.testing.assert_array_equal(a[key].to_numpy(), base_np[key])
    np.testing.assert_array_equal(a[True, :].to_numpy(), base_np[True, :])
    bt_np = base_np.copy()
    bt = pahoe.asarray(bt_np, device=dev)
    bt[True] = 3.0
    bt_np[True] = 3.0
    np.testing.assert_array_equal(bt.to_numpy(), bt_np)
    bt[False] = 99.0
    bt_np[False] = 99.0
    np.testing.assert_array_equal(bt.to_numpy(), bt_np)

    # All dtypes (float64/complex128 gated on shaderFloat64) + 5D strided views & mutation.
    dtypes = [np.float32, np.complex64, np.int32, np.int64, np.int8, np.uint8, np.bool_]
    if dev.info().has_float64:
        dtypes.extend([np.float64, np.complex128])
    for dt in dtypes:
        raw = (np.arange(12) % 2 == 0) if dt == np.bool_ else np.arange(12).astype(dt)
        arr_np = raw.reshape(3, 4)
        arr = pahoe.asarray(arr_np, dtype=dt, device=dev)
        tv = arr.T
        assert tv._storage_buffer is arr._storage_buffer and tv.strides == arr_np.T.strides
        np.testing.assert_array_equal(tv.to_numpy(), arr_np.T)
        tv[1, 0] = True if dt == np.bool_ else dt(5)
        arr_np.T[1, 0] = True if dt == np.bool_ else dt(5)
        np.testing.assert_array_equal(arr.to_numpy(), arr_np)

    d5_np = np.arange(2 * 3 * 2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2, 3, 2)
    d5 = pahoe.asarray(d5_np, device=dev)
    v5 = np.transpose(d5, (4, 2, 0, 3, 1))[::-1, :, :, ::2, :]
    v5_np = np.transpose(d5_np, (4, 2, 0, 3, 1))[::-1, :, :, ::2, :]
    assert v5._storage_buffer is d5._storage_buffer and v5.strides == v5_np.strides
    np.testing.assert_array_equal(v5.to_numpy(), v5_np)
    v5[...] = v5 * 2.0 + 1.0
    v5_np[...] = v5_np * 2.0 + 1.0
    np.testing.assert_array_equal(d5.to_numpy(), d5_np)

    # Views flowing through ufuncs, reductions, matmul, linalg, fft, sort, DLPack, and custom kernels.
    np.testing.assert_allclose(np.exp(a.T).to_numpy(), np.exp(base_np.T), rtol=1e-5)
    np.testing.assert_allclose(np.sum(a[:, ::2], axis=0).to_numpy(), np.sum(base_np[:, ::2], axis=0), rtol=1e-5)
    np.testing.assert_allclose((a.T @ a).to_numpy(), base_np.T @ base_np, rtol=1e-4)
    _, sv, _ = pahoe.linalg.svd(a.T)
    np.testing.assert_allclose(sv.to_numpy(), np.linalg.svd(base_np.T, compute_uv=False), rtol=1e-4, atol=1e-4)
    v1d = pahoe.asarray(np.arange(16, dtype=np.float32), device=dev)
    np.testing.assert_allclose(pahoe.fft.fft(v1d[::2]).to_numpy(), np.fft.fft(np.arange(16, dtype=np.float32)[::2]), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.sort(v1d[::-1]).to_numpy(), np.sort(np.arange(16, dtype=np.float32)[::-1]))

    # DLPack: CPU export succeeds on view; kDLVulkan export rejects copy=False on view.
    np.testing.assert_array_equal(np.from_dlpack(a.T), base_np.T)
    with pytest.raises(BufferError):
        pahoe.dlpack.export_vulkan_dlpack(a.T, copy=False)
    cap_vk = pahoe.dlpack.export_vulkan_dlpack(a.T)
    np.testing.assert_array_equal(pahoe.dlpack.import_vulkan_dlpack(cap_vk, device=dev).to_numpy(), base_np.T)

    # Custom Slang kernel: read-only view auto-materializes; writable view raises ValueError.
    kern = dev.load_slang_source(
        """
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> y;
[shader("compute")]
[numthreads(64, 1, 1)]
void double_copy(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    y[i] = x[i] * 2.0;
}
""",
        entry="double_copy",
    )
    out_flat = pahoe.zeros((12,), dtype=np.float32, device=dev)
    kern(x=a.T, y=out_flat, grid=(1, 1, 1))
    np.testing.assert_array_equal(out_flat.to_numpy(), (base_np.T * 2.0).ravel())
    with pytest.raises(ValueError, match="Writable kernel argument"):
        kern(x=out_flat, y=a.T, grid=(1, 1, 1))


def test_ndarray_methods_and_inplace_sort_partition(dev):
    base_np = np.array([[3.0, 1.0, 4.0], [1.0, 5.0, 2.0]], dtype=np.float32)
    a = pahoe.asarray(base_np, device=dev)

    # View-returning methods
    assert a.transpose()._storage_buffer is a._storage_buffer
    np.testing.assert_array_equal(a.transpose().to_numpy(), base_np.transpose())
    np.testing.assert_array_equal(a.transpose(1, 0).to_numpy(), base_np.transpose(1, 0))
    np.testing.assert_array_equal(a.swapaxes(0, 1).to_numpy(), base_np.swapaxes(0, 1))
    s1 = a.reshape(1, 2, 3).squeeze(axis=0)
    assert s1._storage_buffer is a._storage_buffer and s1.shape == (2, 3)
    np.testing.assert_array_equal(a.diagonal().to_numpy(), base_np.diagonal())
    np.testing.assert_allclose(a.trace().to_numpy(), base_np.trace())

    # ravel / flatten ("C" and "F")
    assert a.ravel()._storage_buffer is a._storage_buffer
    np.testing.assert_array_equal(a.ravel("F").to_numpy(), base_np.ravel("F"))
    fl_c = a.flatten("C")
    assert fl_c.base is None and fl_c._storage_buffer is not a._storage_buffer
    np.testing.assert_array_equal(fl_c.to_numpy(), base_np.flatten("C"))
    np.testing.assert_array_equal(a.flatten("F").to_numpy(), base_np.flatten("F"))

    # clip, round, take, put, repeat, compress, nonzero, dot, conjugate, tolist, item, fill
    np.testing.assert_array_equal(a.clip(1.5, 4.0).to_numpy(), np.clip(base_np, 1.5, 4.0))
    np.testing.assert_array_equal(a.clip(min=2.0).to_numpy(), np.clip(base_np, 2.0, None))
    np.testing.assert_array_equal(pahoe.asarray([1.23, 2.67], device=dev).round(1).to_numpy(), np.round(np.array([1.23, 2.67], dtype=np.float32), 1))
    np.testing.assert_array_equal(a.take([0, 2], axis=1).to_numpy(), base_np.take([0, 2], axis=1))
    np.testing.assert_array_equal(a.repeat(2, axis=1).to_numpy(), base_np.repeat(2, axis=1))
    np.testing.assert_array_equal(a.compress([True, False, True], axis=1).to_numpy(), base_np.compress([True, False, True], axis=1))
    nz_g = a.nonzero()
    nz_r = base_np.nonzero()
    for g, r in zip(nz_g, nz_r):
        np.testing.assert_array_equal(g.to_numpy(), r)
    np.testing.assert_allclose(a.dot(a.T).to_numpy(), base_np.dot(base_np.T), rtol=1e-5)
    c_np = np.array([1.0 + 2.0j, 3.0 - 4.0j], dtype=np.complex64)
    np.testing.assert_array_equal(pahoe.asarray(c_np, device=dev).conjugate().to_numpy(), c_np.conjugate())
    assert a.tolist() == base_np.tolist()
    assert a.item(4) == pytest.approx(base_np.item(4))
    assert a.item(-1) == pytest.approx(base_np.item(-1))
    assert a.item(1, 2) == pytest.approx(base_np.item(1, 2))
    assert pahoe.asarray(np.float32(7.5), device=dev).item() == pytest.approx(7.5)
    with pytest.raises(ValueError):
        a.item()
    with pytest.raises(IndexError):
        a.item(99)

    p = a.copy()
    p.put([0, 5], [9.0, 8.0])
    p_np = base_np.copy()
    p_np.put([0, 5], [9.0, 8.0])
    np.testing.assert_array_equal(p.to_numpy(), p_np)
    p.fill(4.0)
    assert np.all(p.to_numpy() == 4.0)
    with pytest.raises(ValueError, match="read-only"):
        a.diagonal().fill(0.0)

    # In-place sort() & partition() + view mutation + read-only rejection + order= rejection
    s = pahoe.asarray(base_np.copy(), device=dev)
    s_np = base_np.copy()
    assert s.sort(axis=1) is None
    s_np.sort(axis=1)
    np.testing.assert_array_equal(s.to_numpy(), s_np)
    sv_base = pahoe.asarray(base_np.copy(), device=dev)
    sv_view = sv_base.T
    assert sv_view.sort(axis=0) is None
    sb_np = base_np.copy()
    sb_np.T.sort(axis=0)
    np.testing.assert_array_equal(sv_base.to_numpy(), sb_np)
    with pytest.raises(ValueError, match="read-only"):
        a.diagonal().sort()
    with pytest.raises(NotImplementedError):
        s.sort(order="x")

    pt = pahoe.asarray(np.array([4.0, 1.0, 3.0, 2.0], dtype=np.float32), device=dev)
    assert pt.partition(2) is None
    pt_np = pt.to_numpy()
    assert pt_np[2] == 3.0 and np.all(pt_np[:2] <= 3.0) and np.all(pt_np[3:] >= 3.0)
    ap = pahoe.asarray(np.array([4.0, 1.0, 3.0, 2.0], dtype=np.float32), device=dev).argpartition(1)
    assert ap.shape == (4,)

    # Reduction out= & var/std ddof=
    out_sum = pahoe.zeros((2,), dtype=pahoe.float32, device=dev)
    assert a.sum(axis=1, out=out_sum) is out_sum
    np.testing.assert_allclose(out_sum.to_numpy(), base_np.sum(axis=1), rtol=1e-5)
    np.testing.assert_allclose(a.var(axis=1, ddof=1).to_numpy(), base_np.var(axis=1, ddof=1), rtol=1e-5)
    np.testing.assert_allclose(a.std(axis=1, ddof=1).to_numpy(), base_np.std(axis=1, ddof=1), rtol=1e-5)

    # flat iterator (contiguous & transposed view + read-only rejection)
    f_arr = pahoe.asarray(base_np.copy(), device=dev)
    f_np = base_np.copy()
    assert len(f_arr.flat) == 6
    assert f_arr.flat[4] == f_np.flat[4]
    np.testing.assert_array_equal(list(f_arr.flat), list(f_np.flat))
    f_arr.flat[2] = 77.0
    f_np.flat[2] = 77.0
    np.testing.assert_array_equal(f_arr.to_numpy(), f_np)
    f_arr.T.flat[1] = 88.0
    f_np.T.flat[1] = 88.0
    np.testing.assert_array_equal(f_arr.to_numpy(), f_np)
    with pytest.raises(ValueError, match="read-only"):
        f_arr.diagonal().flat[0] = 1.0

    # Chained view indexing & self-aliasing out= on views
    ch = pahoe.asarray(base_np.copy(), device=dev)
    ch[0][0] = 99.0
    assert ch.to_numpy()[0, 0] == 99.0
    np.add(ch, 1.0, out=ch)
    np.add(ch[:, ::2], 1.0, out=ch[:, ::2])
    sq2 = pahoe.asarray(np.arange(4, dtype=np.float32).reshape(2, 2), device=dev)
    sq2_np = np.arange(4, dtype=np.float32).reshape(2, 2)
    np.negative(sq2.T, out=sq2)
    np.negative(sq2_np.T, out=sq2_np)
    np.testing.assert_array_equal(sq2.to_numpy(), sq2_np)


def test_ufunc_reduce_initial_where_at_reduceat(dev):
    a_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    w_np = np.array([True, False, True, False], dtype=np.bool_)
    a = pahoe.asarray(a_np, device=dev)
    w = pahoe.asarray(w_np, device=dev)

    # reduce with initial= and where=
    np.testing.assert_allclose(np.add.reduce(a, initial=10.0).to_numpy(), np.add.reduce(a_np, initial=10.0))
    np.testing.assert_allclose(np.multiply.reduce(a, initial=2.0).to_numpy(), np.multiply.reduce(a_np, initial=2.0))
    np.testing.assert_allclose(np.add.reduce(a, where=w).to_numpy(), np.add.reduce(a_np, where=w_np))
    np.testing.assert_allclose(np.add.reduce(a, where=w, initial=5.0).to_numpy(), np.add.reduce(a_np, where=w_np, initial=5.0))
    np.testing.assert_allclose(np.maximum.reduce(a, where=w, initial=-1.0).to_numpy(), np.maximum.reduce(a_np, where=w_np, initial=-1.0))
    with pytest.raises(ValueError, match="identity"):
        np.maximum.reduce(a, where=w)
    emp = pahoe.zeros((0, 3), dtype=pahoe.float32, device=dev)
    np.testing.assert_array_equal(np.add.reduce(emp, axis=0, initial=7.0).to_numpy(), np.add.reduce(np.zeros((0, 3), dtype=np.float32), axis=0, initial=7.0))

    # where= without out= on __call__ (deterministic zero-fill at False positions)
    res_w = np.add(a, 10.0, where=w)
    expected_w = np.where(w_np, a_np + 10.0, 0.0)
    np.testing.assert_array_equal(res_w.to_numpy(), expected_w)

    # ufunc.at (unbuffered duplicate indices + unary + view + read-only rejection)
    t_np = np.zeros(4, dtype=np.float32)
    t = pahoe.asarray(t_np, device=dev)
    np.add.at(t, [0, 0, 2], 1.0)
    np.add.at(t_np, [0, 0, 2], 1.0)
    np.testing.assert_array_equal(t.to_numpy(), t_np)
    np.negative.at(t, [0, 2])
    np.negative.at(t_np, [0, 2])
    np.testing.assert_array_equal(t.to_numpy(), t_np)
    with pytest.raises(ValueError, match="read-only"):
        np.add.at(pahoe.broadcast_to(pahoe.ones((1,), device=dev), (4,)), [0], 1.0)

    # ufunc.reduceat (including indices[i] >= indices[i+1], OOB, out=, dtype=)
    r_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    r = pahoe.asarray(r_np, device=dev)
    idx = [0, 3, 2, 4]
    np.testing.assert_allclose(np.add.reduceat(r, idx).to_numpy(), np.add.reduceat(r_np, idx))
    r_out = pahoe.zeros((4,), dtype=pahoe.float32, device=dev)
    assert np.add.reduceat(r, idx, out=r_out) is r_out
    np.testing.assert_allclose(r_out.to_numpy(), np.add.reduceat(r_np, idx))
    with pytest.raises(IndexError):
        np.add.reduceat(r, [0, 99])


def test_staged_ops_and_cpu_fallback(dev, monkeypatch):
    a_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b_np = np.array([1.0, 2.0], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # Pure GPU path keeps staged_ops == 0 and leaves DeviceStats.__str__ unchanged.
    dev.reset_stats()
    _ = a + a
    _ = np.sin(a)
    st_gpu = dev.stats()
    assert st_gpu.staged_ops == 0
    assert "staged_ops" not in str(st_gpu)
    assert "staged_ops" in st_gpu.summary(color=False)

    # Host-staged ops increment staged_ops and surface in advised() + DeviceStats.__str__.
    dev.reset_stats()
    with pahoe.advised("staged", device=dev, quiet=True) as rep:
        _ = np.gcd(pahoe.asarray([12, 18], dtype=pahoe.int32, device=dev), pahoe.asarray([8, 24], dtype=pahoe.int32, device=dev))
        _ = np.convolve(a, b)
    st_staged = dev.stats()
    assert st_staged.staged_ops >= 2
    assert f"staged_ops={st_staged.staged_ops}" in str(st_staged)
    assert rep.staged_ops >= 2
    assert "staged op" in rep.summary()

    # Nested cpu_fallback(False) restores fail-loud default for out-of-scope calls.
    with pytest.raises(TypeError):
        np.array2string(a)
    with pahoe.cpu_fallback():
        assert np.array2string(a) == "[1. 2. 3. 4.]"
        with pahoe.cpu_fallback(False):
            with pytest.raises(TypeError):
                np.array2string(a)
    # tensorinv is now a regular staged handler (no fallback needed to dispatch).
    m4 = pahoe.asarray(np.eye(4, dtype=np.float32).reshape(2, 2, 2, 2), device=dev)
    got = np.linalg.tensorinv(m4)
    assert isinstance(got, pahoe.Array)

    # Foreign deferral MUST still win inside cpu_fallback().
    foreign = _ForeignUfuncObj()
    ma = np.ma.array(a_np, mask=[True, False, False, False])
    with pahoe.cpu_fallback():
        assert np.add(a, foreign) == ("handled", "foreign", "add", "__call__")
        assert a.__array_ufunc__(np.add, "__call__", a, ma) is NotImplemented
        assert isinstance(a + ma, np.ma.MaskedArray)

    # Monkeypatched has_float64=False: fails loudly outside cpu_fallback(), stages cleanly inside.
    orig_info = dev.info
    no_f64_info = orig_info()
    import dataclasses
    fake_info = dataclasses.replace(no_f64_info, has_float64=False)
    monkeypatch.setattr(dev, "info", lambda: fake_info)

    f64_np = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    with pytest.raises(RuntimeError, match="shaderFloat64"):
        pahoe.asarray(f64_np, device=dev)

    dev.reset_stats()
    with pahoe.cpu_fallback():
        x64 = pahoe.asarray(f64_np, device=dev)
        y64 = x64 + x64
        s64 = np.sin(x64)
        sum64 = np.sum(x64)
        c32 = x64.astype(pahoe.float32)
        assert x64.dtype == np.float64 and y64.dtype == np.float64 and s64.dtype == np.float64
        np.testing.assert_allclose(y64.to_numpy(), f64_np + f64_np)
        np.testing.assert_allclose(s64.to_numpy(), np.sin(f64_np))
        np.testing.assert_allclose(sum64.to_numpy(), np.sum(f64_np))
        np.testing.assert_allclose(c32.to_numpy(), f64_np.astype(np.float32))
    assert dev.stats().staged_ops >= 4


def test_reduction_where_initial_dtype_parity(dev):
    x_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    w_np = np.array([[True, False, True], [False, False, False]], dtype=np.bool_)
    wb_np = np.array([True, False, True], dtype=np.bool_)
    x = pahoe.asarray(x_np, device=dev)
    w = pahoe.asarray(w_np, device=dev)
    wb = pahoe.asarray(wb_np, device=dev)

    dev.reset_stats()
    np.testing.assert_allclose(np.sum(x, where=w).to_numpy(), np.sum(x_np, where=w_np))
    np.testing.assert_allclose(np.sum(x, axis=1, where=wb, initial=10.0).to_numpy(), np.sum(x_np, axis=1, where=wb_np, initial=10.0))
    np.testing.assert_allclose(np.prod(x, axis=1, where=wb, initial=2.0).to_numpy(), np.prod(x_np, axis=1, where=wb_np, initial=2.0))
    np.testing.assert_allclose(np.max(x, where=w, initial=-1.0).to_numpy(), np.max(x_np, where=w_np, initial=-1.0))
    np.testing.assert_allclose(np.min(x, where=w, initial=99.0).to_numpy(), np.min(x_np, where=w_np, initial=99.0))
    np.testing.assert_allclose(np.mean(x, axis=1, where=w).to_numpy(), np.mean(x_np, axis=1, where=w_np), equal_nan=True)
    np.testing.assert_allclose(np.var(x, axis=1, where=w).to_numpy(), np.var(x_np, axis=1, where=w_np), equal_nan=True)
    np.testing.assert_allclose(np.std(x, axis=1, ddof=1, where=wb).to_numpy(), np.std(x_np, axis=1, ddof=1, where=wb_np), rtol=1e-5, equal_nan=True)
    assert np.all(x > 0, where=w).to_numpy().item() is True
    assert np.any(x > 5, where=w).to_numpy().item() is False

    # Array method parity
    np.testing.assert_allclose(x.sum(where=w, initial=5.0).to_numpy(), x_np.sum(where=w_np, initial=5.0))
    np.testing.assert_allclose(x.prod(where=wb, initial=2.0).to_numpy(), x_np.prod(where=wb_np, initial=2.0))
    np.testing.assert_allclose(x.max(initial=10.0).to_numpy(), x_np.max(initial=10.0))
    np.testing.assert_allclose(x.min(initial=-5.0).to_numpy(), x_np.min(initial=-5.0))
    np.testing.assert_allclose(x.mean(axis=1, where=wb).to_numpy(), x_np.mean(axis=1, where=wb_np))
    np.testing.assert_allclose(x.var(axis=1, ddof=1, where=wb).to_numpy(), x_np.var(axis=1, ddof=1, where=wb_np), rtol=1e-5)
    np.testing.assert_allclose(x.std(axis=1, ddof=1, where=wb).to_numpy(), x_np.std(axis=1, ddof=1, where=wb_np), rtol=1e-5)
    assert x.all(where=w).to_numpy().item() is True
    assert x.any(where=w).to_numpy().item() is True

    # Zero host transfers on GPU float32 reduction paths
    st = dev.stats()
    assert st.uploads == 0 and st.staged_ops == 0

    # Empty-axis initial= and missing-identity ValueError
    emp = pahoe.zeros((0, 3), dtype=pahoe.float32, device=dev)
    np.testing.assert_array_equal(np.sum(emp, axis=0, initial=7.0).to_numpy(), np.sum(np.zeros((0, 3), dtype=np.float32), axis=0, initial=7.0))
    with pytest.raises(ValueError, match="no identity"):
        np.max(x, where=w)
    with pytest.raises(ValueError, match="no identity"):
        np.min(x, where=w)

    # var/std dtype= (cast before variance) + mean= + out=
    if dev.info().has_float64:
        v64 = np.var(x, dtype=np.float64, ddof=1)
        assert v64.dtype == np.float64
        np.testing.assert_allclose(v64.to_numpy(), np.var(x_np, dtype=np.float64, ddof=1), rtol=1e-12)
        s64 = x.std(dtype=np.float64, ddof=1)
        assert s64.dtype == np.float64
        np.testing.assert_allclose(s64.to_numpy(), x_np.std(dtype=np.float64, ddof=1), rtol=1e-12)
    mu = np.mean(x, axis=1, keepdims=True)
    out_v = pahoe.zeros((2,), dtype=pahoe.float32, device=dev)
    assert np.var(x, axis=1, mean=mu, out=out_v) is out_v
    np.testing.assert_allclose(out_v.to_numpy(), np.var(x_np, axis=1, mean=np.mean(x_np, axis=1, keepdims=True)), rtol=1e-5)


def test_python_protocol_contains_eq_divmod_format_pickle(dev):
    import copy as py_copy
    import pickle

    a_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    a = pahoe.asarray(a_np, device=dev)

    # __contains__
    assert (3.0 in a) is True
    assert (99.0 in a) is False
    assert (None in a) is False
    assert ("x" in a) is False
    assert (1.0 in pahoe.zeros((0,), dtype=pahoe.float32, device=dev)) is False

    # == None / != None / incomparable objects, while preserving foreign deferral
    assert (a == None) is False  # noqa: E711
    assert (a != None) is True  # noqa: E711
    assert (a == "x") is False
    assert (a != "x") is True
    assert (a == object()) is False
    assert (a != object()) is True
    foreign = _ForeignUfuncObj()
    assert a.__eq__(foreign) is NotImplemented
    assert a.__ne__(foreign) is NotImplemented

    # __divmod__ / __rdivmod__ + foreign deferral
    q, r = divmod(a, 2.0)
    qr, rr = divmod(a_np, 2.0)
    np.testing.assert_allclose(q.to_numpy(), qr)
    np.testing.assert_allclose(r.to_numpy(), rr)
    q2, r2 = divmod(10.0, a)
    q2r, r2r = divmod(10.0, a_np)
    np.testing.assert_allclose(q2.to_numpy(), q2r)
    np.testing.assert_allclose(r2.to_numpy(), r2r)
    assert a.__divmod__(foreign) is NotImplemented
    assert a.__rdivmod__(foreign) is NotImplemented

    # __format__ (0-d and empty spec)
    assert f"{a[0, 0]:.2f}" == f"{a_np[0, 0]:.2f}"
    assert f"{a}" == str(a)
    with pytest.raises(TypeError):
        _ = f"{a:.2f}"

    # copy.copy / copy.deepcopy stay GPU-resident (zero host transfers)
    dev.reset_stats()
    c1 = py_copy.copy(a)
    c2 = py_copy.deepcopy(a)
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0
    assert c1._storage_buffer is not a._storage_buffer and c2._storage_buffer is not a._storage_buffer
    np.testing.assert_array_equal(c1.to_numpy(), a_np)
    np.testing.assert_array_equal(c2.to_numpy(), a_np)

    # pickle roundtrip preserves dtype, values, and writeable flag under use_device
    with pahoe.use_device(dev):
        rt = pickle.loads(pickle.dumps(a))
        assert isinstance(rt, pahoe.Array) and rt.dtype == a.dtype and rt.writeable is True
        np.testing.assert_array_equal(rt.to_numpy(), a_np)
        ro = pahoe.broadcast_to(a[0], (2, 3))
        rt_ro = pickle.loads(pickle.dumps(ro))
        assert isinstance(rt_ro, pahoe.Array) and rt_ro.writeable is False
        np.testing.assert_array_equal(rt_ro.to_numpy(), np.broadcast_to(a_np[0], (2, 3)))


def test_sliding_window_view_and_array_flags(dev):
    swv = np.lib.stride_tricks.sliding_window_view
    a_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = pahoe.asarray(a_np, device=dev)

    # O(1) zero-copy sliding_window_view: 2D, 1D axis=, negative axis=, repeated axes
    dev.reset_stats()
    w2 = swv(a, (2, 2))
    w1 = swv(a, 3, axis=1)
    wn = swv(a, 2, axis=-1)
    wr = swv(a, (2, 2), axis=(1, 1))
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0

    for got, ref in (
        (w2, swv(a_np, (2, 2))),
        (w1, swv(a_np, 3, axis=1)),
        (wn, swv(a_np, 2, axis=-1)),
        (wr, swv(a_np, (2, 2), axis=(1, 1))),
    ):
        assert isinstance(got, pahoe.Array)
        assert got._storage_buffer is a._storage_buffer and got.base is a
        assert got.shape == ref.shape and got.strides == ref.strides
        assert got.flags.writeable is False
        np.testing.assert_array_equal(got.to_numpy(), ref)

    # writeable=True mutates base; default read-only refuses write and flags.writeable=True
    with pytest.raises(ValueError, match="WRITEABLE"):
        w2.flags.writeable = True
    w_rw = swv(a, 2, axis=1, writeable=True)
    assert w_rw.flags.writeable is True
    w_rw[0, 0, 1] = 99.0
    assert a.to_numpy()[0, 1] == 99.0

    # Validation errors
    with pytest.raises(ValueError, match="larger"):
        swv(a, (5, 2))
    with pytest.raises(ValueError, match="negative"):
        swv(a, (-1, 2))

    # Array.flags & setflags
    b = pahoe.asarray(a_np, device=dev)
    assert b.flags.c_contiguous is True and b.flags.f_contiguous is False
    assert b.flags.owndata is True and b.flags.writeable is True
    assert b.flags["C"] is True and b.flags["W"] is True and b.flags["O"] is True
    assert b.T.flags.c_contiguous is False and b.T.flags.f_contiguous is True
    assert b.T.flags.owndata is False and b.T.flags["FNC"] is True
    assert "C_CONTIGUOUS" in repr(b.flags)

    b.setflags(write=False)
    assert b.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        b[0, 0] = 1.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        b[0:].flags.writeable = True
    b.setflags(write=True)
    b[0, 0] = 42.0
    assert b.to_numpy()[0, 0] == 42.0

    with pytest.raises(ValueError, match="WRITEABLE"):
        pahoe.broadcast_to(b[0], (3, 4)).flags.writeable = True
    with pytest.raises(ValueError, match="WRITEABLE"):
        b.diagonal().flags.writeable = True


def test_astype_reshape_copy_tobytes_choose_parity(dev):
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = pahoe.asarray(a_np, device=dev)

    # astype casting= & order="C" copy=False materialization on non-contiguous view
    with pytest.raises(TypeError, match="Cannot cast"):
        a.astype(np.int32, casting="safe")
    if dev.info().has_float64:
        a64 = a.astype(np.float64, casting="safe")
        assert a64.dtype == np.float64
        np.testing.assert_array_equal(a64.to_numpy(), a_np.astype(np.float64))
    tc = a.T.astype(np.float32, order="C", copy=False)
    assert tc.flags.c_contiguous is True
    np.testing.assert_array_equal(tc.to_numpy(), a_np.T)
    assert a.astype(np.float32, copy=False) is a

    # Fortran-order reshape (GPU zero-transfer) via method & np.reshape
    dev.reset_stats()
    rf1 = a.reshape((3, 2), order="F")
    rf2 = np.reshape(a, (3, 2), order="F")
    rf3 = a.reshape((-1, 2), order="F")
    st = dev.stats()
    assert st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
    ref_f = a_np.reshape((3, 2), order="F")
    for got in (rf1, rf2, rf3):
        np.testing.assert_array_equal(got.to_numpy(), ref_f)

    # copy(order=) & tobytes(order=)
    np.testing.assert_array_equal(a.copy(order="F").to_numpy(), a_np.copy(order="F"))
    assert a.tobytes("C") == a_np.tobytes("C")
    assert a.tobytes("F") == a_np.tobytes("F")
    with pytest.raises(ValueError):
        a.tobytes("Z")

    # choose() method (with and without out=)
    idx_np = np.array([0, 1, 0, 1], dtype=np.int32)
    x_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    y_np = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    idx = pahoe.asarray(idx_np, device=dev)
    x = pahoe.asarray(x_np, device=dev)
    y = pahoe.asarray(y_np, device=dev)
    np.testing.assert_array_equal(idx.choose([x, y]).to_numpy(), idx_np.choose([x_np, y_np]))
    dst = pahoe.zeros((4,), dtype=pahoe.float32, device=dev)
    assert idx.choose([x, y], out=dst) is dst
    np.testing.assert_array_equal(dst.to_numpy(), idx_np.choose([x_np, y_np]))


def test_numpy_differences_contract(dev):
    """Pin documented intentional differences and GPU exception rules."""
    # 1. Non-ndarray & NumPy 2.0 __array__(copy=False)
    a = pahoe.asarray([1.0, 2.0, 3.0], device=dev)
    assert not isinstance(a, np.ndarray)
    with pytest.raises(ValueError):
        np.array(a, copy=False)

    # 2. Array API literal defaults vs exact ndarray preservation & mixed promotion
    assert pahoe.asarray([1.0], device=dev).dtype == np.float32
    assert pahoe.asarray([1], device=dev).dtype == np.int32
    if dev.info().has_float64:
        assert pahoe.asarray(np.array([1.0], dtype=np.float64), device=dev).dtype == np.float64
    i32 = pahoe.asarray(np.array([1], dtype=np.int32), device=dev)
    f32 = pahoe.asarray(np.array([1.0], dtype=np.float32), device=dev)
    assert (i32 + f32).dtype == np.float32

    # 3. 0-d pahoe.Array returns instead of host NumPy scalars
    v = pahoe.asarray(np.array([10.0, 20.0], dtype=np.float32), device=dev)
    v0 = v[0]
    s = np.sum(v)
    assert isinstance(v0, pahoe.Array) and v0.shape == ()
    assert isinstance(s, pahoe.Array) and s.shape == ()
    assert isinstance(v0.item(), float) and v0.item() == 10.0

    # 4. Array API 2025.12 floor_divide(+-inf, finite) -> +-inf
    xf = pahoe.asarray(np.array([np.inf, -np.inf], dtype=np.float32), device=dev)
    yf = pahoe.asarray(np.array([2.0, 2.0], dtype=np.float32), device=dev)
    fd = (xf // yf).to_numpy()
    assert np.isposinf(fd[0]) and np.isneginf(fd[1])

    # 5. np.errstate(all="raise") is ignored on GPU; yields IEEE inf/nan
    zf = pahoe.asarray(np.array([1.0, -1.0], dtype=np.float32), device=dev)
    zeros_f = pahoe.asarray(np.array([0.0, 0.0], dtype=np.float32), device=dev)
    with np.errstate(all="raise"):
        div_res = (zf / zeros_f).to_numpy()
        sqrt_res = np.sqrt(zf).to_numpy()
    assert np.isposinf(div_res[0]) and np.isneginf(div_res[1])
    assert sqrt_res[0] == 1.0 and np.isnan(sqrt_res[1])

    # 6. Integer // 0, % 0, INT_MIN // -1, INT_MIN % -1 match NumPy values
    xi_np = np.array([5, -5, 0, -2147483648], dtype=np.int32)
    yi_np = np.array([0, 0, 0, -1], dtype=np.int32)
    xi = pahoe.asarray(xi_np, device=dev)
    yi = pahoe.asarray(yi_np, device=dev)
    np.testing.assert_array_equal((xi // yi).to_numpy(), np.array([0, 0, 0, -2147483648], dtype=np.int32))
    np.testing.assert_array_equal((xi % yi).to_numpy(), np.array([0, 0, 0, 0], dtype=np.int32))

    # 7. Float -> int cast: finite values match exactly; NaN/+-inf succeed cleanly
    fin_np = np.array([-3.9, -0.0, 0.0, 4.7, 100.0], dtype=np.float32)
    fin = pahoe.asarray(fin_np, device=dev)
    np.testing.assert_array_equal(fin.astype(pahoe.int32).to_numpy(), fin_np.astype(np.int32))
    sp = pahoe.asarray(np.array([np.nan, np.inf, -np.inf], dtype=np.float32), device=dev)
    assert sp.astype(pahoe.int32).to_numpy().shape == (3,)
    assert sp.astype(pahoe.uint32).to_numpy().shape == (3,)

    # 8. Out-of-bounds GPU-array fancy indexing raises IndexError cleanly
    b = pahoe.asarray(np.arange(5, dtype=np.float32), device=dev)
    for bad in ([10], [-6]):
        bad_idx = pahoe.asarray(np.array(bad, dtype=np.int32), device=dev)
        with pytest.raises(IndexError):
            _ = b[bad_idx]
        with pytest.raises(IndexError):
            b[bad_idx] = 99.0
    b2 = pahoe.asarray(np.arange(6, dtype=np.float32).reshape(2, 3), device=dev)
    with pytest.raises(IndexError):
        _ = b2[
            pahoe.asarray(np.array([5], dtype=np.int32), device=dev),
            pahoe.asarray(np.array([0], dtype=np.int32), device=dev),
        ]

    # 9. Singular linalg.inv/solve and non-PD linalg.cholesky raise LinAlgError
    sing = pahoe.asarray(np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float32), device=dev)
    rhs = pahoe.asarray(np.array([1.0, 2.0], dtype=np.float32), device=dev)
    not_pd = pahoe.asarray(np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32), device=dev)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(sing)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(sing, rhs)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(not_pd)

    # 10. Duplicate-index accumulation: np.add.at is deterministic; buffered += writes once
    acc = pahoe.zeros(4, dtype=pahoe.float32, device=dev)
    big_idx = pahoe.asarray(np.zeros(256, dtype=np.int32), device=dev)
    np.add.at(acc, big_idx, 1.0)
    assert acc[0].item() == 256.0
    dup = pahoe.zeros(4, dtype=pahoe.float32, device=dev)
    dup[pahoe.asarray(np.array([0, 0], dtype=np.int32), device=dev)] += 1.0
    assert dup[0].item() == 1.0

    # 11. Out-of-scope np.isnat raises TypeError by default
    with pytest.raises(TypeError):
        np.isnat(a)

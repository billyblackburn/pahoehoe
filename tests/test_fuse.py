"""Tests for explicit @pahoe.fuse elementwise chains and fused terminal reductions."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_fused_elementwise_chain_fusion_and_parity(dev):
    @pahoe.fuse
    def chain(a, b, c):
        return a + b * c + np.sin(a)

    rng = np.random.default_rng(0)
    an = rng.normal(size=1000).astype(np.float32)
    bn = rng.normal(size=1000).astype(np.float32)
    cn = rng.normal(size=1000).astype(np.float32)
    a = pahoe.asarray(an, device=dev)
    b = pahoe.asarray(bn, device=dev)
    c = pahoe.asarray(cn, device=dev)
    dev.sync()
    dev.reset_stats()
    out = chain(a, b, c)
    st = dev.stats()
    assert st.dispatches == 1
    assert st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
    np.testing.assert_allclose(out.to_numpy(), an + bn * cn + np.sin(an), rtol=1e-5, atol=1e-5)


def test_fused_trig_exp_log_accuracy_uses_hardened_helpers(dev):
    @pahoe.fuse
    def f(x):
        return np.sin(x) + np.exp(x) * 0.25 + np.log(np.abs(x) + 1.0)

    x_np = np.concatenate(
        [
            np.linspace(-10.0, 10.0, 513, dtype=np.float32),
            np.array([1e4, -1e4, 12345.678, 1e-7, -1e-7], dtype=np.float32),
        ]
    )
    x = pahoe.asarray(x_np, device=dev)
    got = f(x).to_numpy()
    ref = np.sin(x_np) + np.exp(x_np) * 0.25 + np.log(np.abs(x_np) + 1.0)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
    # Hardened codegen must match eager pahoe's helper results rather than raw driver builtins.
    eager = pahoe.sin(x) + pahoe.exp(x) * 0.25 + pahoe.log(pahoe.abs(x) + 1.0)
    np.testing.assert_allclose(got, eager.to_numpy(), rtol=1e-6, atol=1e-6)
    src = f.inspect_slang(x)
    assert "u_sincos" in src and "unary" not in src.split("interface IUnaryOp", 1)[0]


def test_fused_scalar_push_constants_and_cache_reuse(dev):
    @pahoe.fuse
    def affine(x, scale, bias):
        return x * scale + bias

    rng = np.random.default_rng(1)
    x_np = rng.normal(size=256).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    dev.sync()
    dev.reset_stats()
    y1 = affine(x, 2.5, -1.0)
    k1 = affine.last_kernel
    assert affine.last_kernel is k1
    st = dev.stats()
    assert st.dispatches == 1 and st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
    y2 = affine(x, -3.0, 0.25)
    assert affine.last_kernel is k1  # scalar values changed, no recompile
    np.testing.assert_allclose(y1.to_numpy(), x_np * 2.5 - 1.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y2.to_numpy(), x_np * -3.0 + 0.25, rtol=1e-6, atol=1e-6)
    # Scalar type change is a distinct specialization.
    y3 = affine(x, 3, 1)
    assert affine.last_kernel is not k1
    np.testing.assert_allclose(y3.to_numpy(), x_np * 3.0 + 1.0, rtol=1e-6, atol=1e-6)


def test_fused_float64_int32_bool_parity(dev):
    rng = np.random.default_rng(2)
    @pahoe.fuse
    def int_op(x, y):
        return (x + y) * 2 - (x // y) + (x % y)

    xi_np = np.array([10, 20, -7, 9, 100], dtype=np.int32)
    yi_np = np.array([3, 6, 4, 2, -7], dtype=np.int32)
    xi = pahoe.asarray(xi_np, device=dev)
    yi = pahoe.asarray(yi_np, device=dev)
    got = int_op(xi, yi)
    assert got.dtype == pahoe.int32
    np.testing.assert_array_equal(got.to_numpy(), (xi_np + yi_np) * 2 - (xi_np // yi_np) + (xi_np % yi_np))

    @pahoe.fuse
    def bool_op(x, y):
        return (x & y) | (~x ^ y)

    xb_np = np.array([True, False, True, False], dtype=np.bool_)
    yb_np = np.array([True, True, False, False], dtype=np.bool_)
    xb = pahoe.asarray(xb_np, device=dev)
    yb = pahoe.asarray(yb_np, device=dev)
    gotb = bool_op(xb, yb)
    assert gotb.dtype == pahoe.bool_
    np.testing.assert_array_equal(gotb.to_numpy(), (xb_np & yb_np) | (~xb_np ^ yb_np))

    if not dev.info().has_float64:
        pytest.skip("Device lacks shaderFloat64")
    @pahoe.fuse
    def f64_op(x, y, scale):
        return np.sin(x) * scale + np.exp(y) + np.floor(x)

    xf_np = rng.normal(size=128).astype(np.float64)
    yf_np = rng.normal(size=128).astype(np.float64)
    xf = pahoe.asarray(xf_np, device=dev)
    yf = pahoe.asarray(yf_np, device=dev)
    gotf = f64_op(xf, yf, 0.1)
    assert gotf.dtype == pahoe.float64
    ref = np.sin(xf_np) * 0.1 + np.exp(yf_np) + np.floor(xf_np)
    np.testing.assert_allclose(gotf.to_numpy(), ref, rtol=1e-12, atol=1e-12)


def test_fused_where_clip_and_nan_propagation(dev):
    @pahoe.fuse
    def branch(x, lo, hi):
        return np.where(x > 0.0, np.clip(x, lo, hi), 0.2 * (np.exp(x) - 1.0))

    x_np = np.array([-3.0, -0.5, 0.0, 0.25, 1.0, 4.0, np.nan], dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    got = branch(x, 0.5, 2.0).to_numpy()
    ref = np.where(x_np > 0.0, np.clip(x_np, 0.5, 2.0), 0.2 * (np.exp(x_np) - 1.0))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

    @pahoe.fuse
    def clip_nan(x, lo, hi):
        return np.clip(x, lo, hi)

    lo = pahoe.asarray(np.array([0.0, np.nan, 0.0], np.float32), device=dev)
    hi = pahoe.asarray(np.array([1.0, 1.0, np.nan], np.float32), device=dev)
    xa = pahoe.asarray(np.array([np.nan, 0.5, 0.5], np.float32), device=dev)
    got = clip_nan(xa, lo, hi).to_numpy()
    assert np.isnan(got).all()

    @pahoe.fuse
    def one_sided(x, hi):
        return np.clip(x, None, hi)

    xs = pahoe.asarray(np.array([-5.0, 0.5, 5.0, np.nan], np.float32), device=dev)
    got = one_sided(xs, 1.0).to_numpy()
    np.testing.assert_allclose(got, np.clip(xs.to_numpy(), None, 1.0), equal_nan=True)


def test_fused_multi_output_and_out_argument(dev):
    @pahoe.fuse
    def two(x, y):
        return x + y, x * y - 1.0

    rng = np.random.default_rng(4)
    xn = rng.normal(size=64).astype(np.float32)
    yn = rng.normal(size=64).astype(np.float32)
    x = pahoe.asarray(xn, device=dev)
    y = pahoe.asarray(yn, device=dev)
    dev.sync()
    dev.reset_stats()
    a, b = two(x, y)
    assert dev.stats().dispatches == 1
    np.testing.assert_allclose(a.to_numpy(), xn + yn, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b.to_numpy(), xn * yn - 1.0, rtol=1e-6, atol=1e-6)

    @pahoe.fuse
    def single(x):
        return x * 2.0 + 1.0

    out = pahoe.empty((64,), dtype=pahoe.float32, device=dev)
    ret = single(x, out=out)
    assert ret is out
    np.testing.assert_allclose(out.to_numpy(), xn * 2.0 + 1.0, rtol=1e-6, atol=1e-6)
    with pytest.raises(pahoe.FuseError, match="single-output"):
        two(x, y, out=out)
    with pytest.raises(pahoe.FuseError, match="shape"):
        single(x, out=pahoe.empty((32,), dtype=pahoe.float32, device=dev))


def test_fused_broadcasting_1d_to_4d_and_views(dev):
    @pahoe.fuse
    def bcast(a, b, c):
        return a * 2.0 + b - c

    rng = np.random.default_rng(5)
    an = rng.normal(size=(3, 4, 5, 6)).astype(np.float32)
    bn = rng.normal(size=(4, 1, 6)).astype(np.float32)
    cn = rng.normal(size=(5, 1)).astype(np.float32)
    a = pahoe.asarray(an, device=dev)
    b = pahoe.asarray(bn, device=dev)
    c = pahoe.asarray(cn, device=dev)
    got = bcast(a, b, c).to_numpy()
    np.testing.assert_allclose(got, an * 2.0 + bn - cn, rtol=1e-5, atol=1e-5)

    # Non-exact-flat view input is materialized via .contiguous() before the fused kernel.
    big_np = rng.normal(size=(7, 20)).astype(np.float32)
    big = pahoe.asarray(big_np, device=dev)
    view = big[:, ::2]
    got_v = bcast(view, pahoe.asarray(np.ones((1, 10), np.float32), device=dev), 0.5).to_numpy()
    ref_v = big_np[:, ::2] * 2.0 + 1.0 - 0.5
    np.testing.assert_allclose(got_v, ref_v, rtol=1e-5, atol=1e-5)

    # Transposed view
    trans = big.T
    @pahoe.fuse
    def add1(x):
        return x + 1.0
    np.testing.assert_allclose(add1(trans).to_numpy(), big_np.T + 1.0, rtol=1e-6, atol=1e-6)


def test_fused_reductions_axis_none_and_last(dev):
    rng = np.random.default_rng(6)
    arr_np = rng.normal(size=(3, 17)).astype(np.float32)
    x = pahoe.asarray(arr_np, device=dev)

    reducers = [
        ("sum", np.sum),
        ("mean", np.mean),
        ("max", np.max),
        ("min", np.min),
        ("prod", np.prod),
        ("any", np.any),
        ("all", np.all),
    ]
    for name, npf in reducers:
        def make_fn(npf=npf, name=name):
            @pahoe.fuse
            def fn(v):
                return npf(v, axis=-1, keepdims=True)
            return fn

        fn = make_fn()
        dev.sync()
        dev.reset_stats()
        got = fn(x)
        st = dev.stats()
        assert st.dispatches == 1 and st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
        ref = npf(arr_np, axis=-1, keepdims=True).astype(got.to_numpy().dtype, copy=False)
        np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=name)

        def make_full(npf=npf):
            @pahoe.fuse
            def fn_full(v):
                return npf(v, axis=None)
            return fn_full

        fn_full = make_full()
        got_full = fn_full(x)
        ref_full = npf(arr_np).astype(got_full.to_numpy().dtype, copy=False)
        np.testing.assert_allclose(
            got_full.to_numpy(), ref_full, rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=name + " full"
        )


def test_fused_reduction_with_broadcast_and_scalar(dev):
    @pahoe.fuse
    def weighted_mse(a, b, scale):
        return np.mean(((a - b) * scale) ** 2)

    rng = np.random.default_rng(7)
    an = rng.normal(size=(4, 31)).astype(np.float32)
    bn = rng.normal(size=(31,)).astype(np.float32)
    a = pahoe.asarray(an, device=dev)
    b = pahoe.asarray(bn, device=dev)
    got = weighted_mse(a, b, 0.5)
    ref = np.mean(((an - bn) * 0.5) ** 2)
    np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-5, atol=1e-5)

    @pahoe.fuse
    def row_sums(a, b):
        return np.sum(a + b, axis=-1)

    got2 = row_sums(a, b).to_numpy()
    np.testing.assert_allclose(got2, np.sum(an + bn, axis=-1), rtol=1e-5, atol=1e-5)


def test_fused_large_reductions_two_stage_and_neumaier_accuracy(dev):
    @pahoe.fuse
    def total(x):
        return np.sum(x)

    @pahoe.fuse
    def avg(x):
        return np.mean(x)

    n = 200_000
    arr_np = np.full(n, 1e-7, dtype=np.float32)
    arr_np[:1000] = 1.0
    x = pahoe.asarray(arr_np, device=dev)
    dev.sync()

    dev.reset_stats()
    s = total(x)
    st = dev.stats()
    assert st.dispatches <= 2
    assert st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
    got_s = float(s.to_numpy())
    exact_s = float(np.sum(arr_np.astype(np.float64)))
    np_sum = float(np.sum(arr_np))
    assert abs(got_s - exact_s) <= max(abs(np_sum - exact_s), 1e-5)
    assert abs(got_s - exact_s) < 1e-3

    dev.reset_stats()
    m = avg(x)
    st = dev.stats()
    assert st.dispatches <= 2
    assert st.uploads == 0 and st.downloads == 0 and st.staged_ops == 0
    got_m = float(m.to_numpy())
    exact_m = exact_s / n
    assert abs(got_m - exact_m) < 1e-8

    # Large full bool reductions also use the two-stage path.
    @pahoe.fuse
    def all_pos(x):
        return np.all(x > 0.0)

    @pahoe.fuse
    def any_neg(x):
        return np.any(x < 0.0)

    y = pahoe.asarray(np.ones(n, dtype=np.float32), device=dev)
    assert bool(all_pos(y).to_numpy()) is True
    assert bool(any_neg(y).to_numpy()) is False


def test_fused_reduction_dtypes_and_keepdims(dev):
    rng = np.random.default_rng(8)
    an = rng.integers(-4, 5, size=(2, 13), dtype=np.int32)
    a = pahoe.asarray(an, device=dev)
    @pahoe.fuse
    def isum(x):
        return x.sum(axis=-1)
    got = isum(a)
    assert got.dtype == pahoe.int32
    np.testing.assert_array_equal(got.to_numpy(), an.sum(axis=-1))

    bn = rng.normal(size=(2, 13)) > 0
    b = pahoe.asarray(bn, device=dev)
    @pahoe.fuse
    def bsum(x):
        return x.sum(axis=-1, keepdims=True)
    gotb = bsum(b)
    assert gotb.dtype == pahoe.int32
    np.testing.assert_array_equal(gotb.to_numpy(), bn.sum(axis=-1, keepdims=True))

    @pahoe.fuse
    def full_keep(x):
        return np.sum(x, keepdims=True)
    gotk = full_keep(pahoe.asarray(an.astype(np.float32), device=dev))
    assert gotk.shape == (1, 1)
    np.testing.assert_allclose(gotk.to_numpy(), an.astype(np.float32).sum(keepdims=True), rtol=1e-5, atol=1e-5)


def test_fused_loud_errors(dev):
    x = pahoe.asarray(np.arange(8, dtype=np.float32), device=dev)

    @pahoe.fuse
    def unsupported_sort(a):
        return np.sort(a)

    with pytest.raises(pahoe.FuseError, match="sort"):
        unsupported_sort(x)

    @pahoe.fuse
    def branch(a):
        if a:
            return a + 1.0
        return a

    with pytest.raises(pahoe.FuseError, match="branch"):
        branch(x)

    @pahoe.fuse
    def matmul(a):
        return a @ a

    with pytest.raises(pahoe.FuseError, match="matmul"):
        matmul(x)

    @pahoe.fuse
    def fft(a):
        return np.fft.fft(a)

    with pytest.raises(pahoe.FuseError):
        fft(x)

    @pahoe.fuse
    def fancy(a):
        return a[np.arange(8)]

    with pytest.raises(pahoe.FuseError, match="Indexing|indexing"):
        fancy(x)

    @pahoe.fuse
    def reduce_then_add(a):
        return a.sum() + 1.0

    with pytest.raises(pahoe.FuseError, match="reduction|Reduction"):
        reduce_then_add(x)

    if pahoe.Device.count() > 1:
        with pahoe.Device(1) as dev2:
            y = pahoe.asarray(np.ones(8, dtype=np.float32), device=dev2)

            @pahoe.fuse
            def add(a, b):
                return a + b

            with pytest.raises(pahoe.FuseError, match="Mixed"):
                add(x, y)
    else:
        # Even with one global device, mismatched contexts are rejected if available.
        pass


def test_fused_inspect_slang_and_kwargs_defaults(dev):
    @pahoe.fuse(name="named_fused", optimize="high")
    def affine(x, scale=2.0, bias=1.0):
        return x * scale + bias

    x_np = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    out = affine(x)
    np.testing.assert_allclose(out.to_numpy(), x_np * 2.0 + 1.0, rtol=1e-6, atol=1e-6)
    assert affine.__name__ == "named_fused"
    assert affine.last_kernel is not None
    src = affine.inspect_slang(x, scale=3.0, bias=-0.5)
    assert "fuse_main" in src and "FusePC" in src
    out2 = affine(x, scale=3.0, bias=-0.5)
    np.testing.assert_allclose(out2.to_numpy(), x_np * 3.0 - 0.5, rtol=1e-6, atol=1e-6)


def test_fused_large_reduction_broadcast_and_scalar(dev):
    @pahoe.fuse
    def scale_mean(a, b, s):
        return np.mean((a + b) * s)

    rng = np.random.default_rng(9)
    an = rng.normal(size=300_000).astype(np.float32)
    a = pahoe.asarray(an, device=dev)
    b = pahoe.asarray(np.array(0.25, dtype=np.float32), device=dev)
    got = scale_mean(a, b, 1.5)
    ref = np.mean((an + 0.25) * 1.5)
    np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-5, atol=1e-5)

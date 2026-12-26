"""GPU residency and exact-semantics tests for non-int32 integer kernels and basic slice __setitem__."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

NON_I32_INT_DTYPES = [
    np.dtype(np.int8),
    np.dtype(np.uint8),
    np.dtype(np.int16),
    np.dtype(np.uint16),
    np.dtype(np.uint32),
    np.dtype(np.int64),
    np.dtype(np.uint64),
]

SLICE_SET_DTYPES = [
    np.dtype(np.float32),
    np.dtype(np.int32),
    np.dtype(np.uint32),
    np.dtype(np.bool_),
    np.dtype(np.float64),
    np.dtype(np.complex64),
    np.dtype(np.int64),
    np.dtype(np.uint64),
    np.dtype(np.complex128),
]


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _require_caps(dev: pahoe.Device, dt: np.dtype) -> None:
    info = dev.info()
    if dt in (np.int64, np.uint64) and not info.has_int64:
        pytest.skip("device lacks shaderInt64")
    if dt in (np.float64, np.complex128) and not info.has_float64:
        pytest.skip("device lacks shaderFloat64")


@pytest.mark.parametrize("dt", NON_I32_INT_DTYPES)
def test_int_fill_copy_unary_predicates_gpu_resident(dev: pahoe.Device, dt: np.dtype) -> None:
    _require_caps(dev, dt)
    info = np.iinfo(dt)
    vals_list = [0, 1, 2, 3, 7, 15, info.max]
    if np.issubdtype(dt, np.signedinteger):
        vals_list = [info.min, info.min + 1, -7, -1, 0, 1, 7, info.max]
    vals = np.array(vals_list, dtype=dt)

    s0 = dev.stats()
    z = pahoe.zeros((17,), dtype=dt, device=dev)
    o = pahoe.ones((17,), dtype=dt, device=dev)
    f = pahoe.full((17,), 5, dtype=dt, device=dev)
    c = pahoe.copy(f)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads and s1.dispatches > s0.dispatches
    np.testing.assert_array_equal(z.to_numpy(), np.zeros((17,), dtype=dt))
    np.testing.assert_array_equal(o.to_numpy(), np.ones((17,), dtype=dt))
    np.testing.assert_array_equal(f.to_numpy(), np.full((17,), 5, dtype=dt))
    np.testing.assert_array_equal(c.to_numpy(), np.full((17,), 5, dtype=dt))

    x = pahoe.asarray(vals, dtype=dt, device=dev)
    s0 = dev.stats()
    with np.errstate(all="ignore"):
        ops = [
            (-x, -vals, dt),
            (pahoe.abs(x), np.abs(vals), dt),
            (pahoe.square(x), np.square(vals), dt),
            (pahoe.sign(x), np.sign(vals), dt),
            (~x, np.invert(vals), dt),
            (pahoe.logical_not(x), np.logical_not(vals), np.dtype(np.bool_)),
            (pahoe.isnan(x), np.zeros(vals.shape, dtype=np.bool_), np.dtype(np.bool_)),
            (pahoe.isinf(x), np.zeros(vals.shape, dtype=np.bool_), np.dtype(np.bool_)),
            (pahoe.isfinite(x), np.ones(vals.shape, dtype=np.bool_), np.dtype(np.bool_)),
            (pahoe.signbit(x), np.signbit(vals), np.dtype(np.bool_)),
        ]
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads
    for got, exp, exp_dt in ops:
        assert got.dtype == exp_dt
        np.testing.assert_array_equal(got.to_numpy(), exp)


@pytest.mark.parametrize("dt", NON_I32_INT_DTYPES)
@pytest.mark.parametrize("length", [1, 2, 3, 5, 7, 15, 17, 33, 257])
def test_int_binary_odd_lengths_and_edge_ops(dev: pahoe.Device, dt: np.dtype, length: int) -> None:
    _require_caps(dev, dt)
    rng = np.random.default_rng(100 + length)
    if np.issubdtype(dt, np.signedinteger):
        a_np = rng.integers(-20, 21, size=(length,), dtype=dt)
        b_np = rng.integers(-5, 6, size=(length,), dtype=dt)
        b_np = np.where(b_np == 0, dt.type(2), b_np)
    else:
        a_np = rng.integers(0, 40, size=(length,), dtype=dt)
        b_np = rng.integers(1, 7, size=(length,), dtype=dt)

    a = pahoe.asarray(a_np, dtype=dt, device=dev)
    b = pahoe.asarray(b_np, dtype=dt, device=dev)
    sh_b_np = np.clip(b_np, 0, np.iinfo(dt).bits - 1).astype(dt)
    sh_b = pahoe.asarray(sh_b_np, dtype=dt, device=dev)
    pw_b_np = np.clip(np.abs(b_np), 0, 3).astype(dt)
    pw_b = pahoe.asarray(pw_b_np, dtype=dt, device=dev)

    s0 = dev.stats()
    with np.errstate(all="ignore"):
        checks = [
            (a + b, a_np + b_np),
            (a - b, a_np - b_np),
            (a * b, a_np * b_np),
            (a // b, a_np // b_np),
            (a % b, a_np % b_np),
            (pahoe.fmod(a, b), np.fmod(a_np, b_np)),
            (a ** pw_b, a_np ** pw_b_np),
            (pahoe.maximum(a, b), np.maximum(a_np, b_np)),
            (pahoe.minimum(a, b), np.minimum(a_np, b_np)),
            (a & b, a_np & b_np),
            (a | b, a_np | b_np),
            (a ^ b, a_np ^ b_np),
            (a << sh_b, np.left_shift(a_np, sh_b_np)),
            (a >> sh_b, np.right_shift(a_np, sh_b_np)),
            (a == b, a_np == b_np),
            (a != b, a_np != b_np),
            (a < b, a_np < b_np),
            (a <= b, a_np <= b_np),
            (a > b, a_np > b_np),
            (a >= b, a_np >= b_np),
            (a + 3, a_np + dt.type(3)),
            (3 - a, dt.type(3) - a_np),
        ]
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads
    for got, exp in checks:
        assert got.dtype == exp.dtype
        np.testing.assert_array_equal(got.to_numpy(), exp)


@pytest.mark.parametrize("dt", NON_I32_INT_DTYPES)
def test_int_broadcast_4d_reductions_where_and_casts(dev: pahoe.Device, dt: np.dtype) -> None:
    _require_caps(dev, dt)
    info = np.iinfo(dt)
    a_np = np.arange(1, 25, dtype=np.int32).reshape(2, 3, 2, 2).astype(dt)
    b_np = np.array([1, 2], dtype=dt).reshape(1, 1, 1, 2)
    a = pahoe.asarray(a_np, dtype=dt, device=dev)
    b = pahoe.asarray(b_np, dtype=dt, device=dev)
    cond_np = (a_np % dt.type(2)) == dt.type(0)
    cond = pahoe.asarray(cond_np, dtype=np.bool_, device=dev)

    s0 = dev.stats()
    bc_add = a + b
    perm = pahoe.permute_dims(a, (2, 0, 3, 1))
    sel = pahoe.where(cond, a, b)
    s_all = pahoe.sum(a)
    s_ax = pahoe.sum(a, axis=1, keepdims=True)
    p_ax = pahoe.prod(a, axis=2)
    mn = pahoe.min(a, axis=0)
    mx = pahoe.max(a, axis=-1)
    al = pahoe.all(a, axis=1)
    an = pahoe.any(a, axis=0)
    c_f32 = pahoe.astype(a, np.float32)
    c_bool = pahoe.astype(a, np.bool_)
    c_i32 = pahoe.astype(a, np.int32)
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads

    np.testing.assert_array_equal(bc_add.to_numpy(), a_np + b_np)
    np.testing.assert_array_equal(perm.to_numpy(), np.transpose(a_np, (2, 0, 3, 1)))
    np.testing.assert_array_equal(sel.to_numpy(), np.where(cond_np, a_np, b_np))
    acc_dt = np.dtype(dt if info.bits == 64 else (np.uint32 if np.issubdtype(dt, np.unsignedinteger) else np.int32))
    assert s_all.dtype == acc_dt
    np.testing.assert_array_equal(s_all.to_numpy(), np.sum(a_np, dtype=acc_dt))
    np.testing.assert_array_equal(s_ax.to_numpy(), np.sum(a_np, axis=1, keepdims=True, dtype=acc_dt))
    np.testing.assert_array_equal(p_ax.to_numpy(), np.prod(a_np, axis=2, dtype=acc_dt))
    assert mn.dtype == dt and mx.dtype == dt
    np.testing.assert_array_equal(mn.to_numpy(), np.min(a_np, axis=0))
    np.testing.assert_array_equal(mx.to_numpy(), np.max(a_np, axis=-1))
    np.testing.assert_array_equal(al.to_numpy(), np.all(a_np, axis=1))
    np.testing.assert_array_equal(an.to_numpy(), np.any(a_np, axis=0))
    np.testing.assert_array_equal(c_f32.to_numpy(), a_np.astype(np.float32))
    np.testing.assert_array_equal(c_bool.to_numpy(), a_np.astype(np.bool_))
    np.testing.assert_array_equal(c_i32.to_numpy(), a_np.astype(np.int32))

    # Signed/unsigned width-edge floor_div / remainder / shift-by-width
    if np.issubdtype(dt, np.signedinteger):
        edge_a = np.array([info.min, info.min, -7, 7], dtype=dt)
        edge_b = np.array([-1, 2, 3, -3], dtype=dt)
        ea = pahoe.asarray(edge_a, dtype=dt, device=dev)
        eb = pahoe.asarray(edge_b, dtype=dt, device=dev)
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal((ea // eb).to_numpy(), edge_a // edge_b)
            np.testing.assert_array_equal((ea % eb).to_numpy(), edge_a % edge_b)
            np.testing.assert_array_equal(pahoe.fmod(ea, eb).to_numpy(), np.fmod(edge_a, edge_b))
    else:
        assert pahoe.astype(a, np.uint8).dtype == np.uint8
        np.testing.assert_array_equal(pahoe.astype(a, np.uint8).to_numpy(), a_np.astype(np.uint8))

    if dev.info().has_float64:
        c_f64 = pahoe.astype(a, np.float64)
        np.testing.assert_array_equal(c_f64.to_numpy(), a_np.astype(np.float64))
        back = pahoe.astype(c_f64, dt)
        np.testing.assert_array_equal(back.to_numpy(), a_np.astype(np.float64).astype(dt))

    if dt in (np.uint32, np.int64, np.uint64):
        sl = a[::-1, 1:, :, ::2]
        np.testing.assert_array_equal(sl.to_numpy(), a_np[::-1, 1:, :, ::2])


@pytest.mark.parametrize("dt", SLICE_SET_DTYPES)
def test_basic_slice_setitem_gpu_resident_and_self_aliasing(dev: pahoe.Device, dt: np.dtype) -> None:
    _require_caps(dev, dt)

    def _make(shape, start=1):
        n = int(np.prod(shape))
        if dt == np.bool_:
            return (np.arange(start, start + n) % 2 == 0).reshape(shape)
        if np.issubdtype(dt, np.complexfloating):
            return (np.arange(start, start + n) + 1j * np.arange(start, start + n) * 0.5).astype(dt).reshape(shape)
        return np.arange(start, start + n, dtype=dt).reshape(shape)

    # 1D contiguous, strided, negative-step, scalar, empty, and self-aliasing
    base_np = _make((12,), 1)
    x = pahoe.asarray(base_np, dtype=dt, device=dev)
    rhs_np = _make((4,), 20)
    rhs = pahoe.asarray(rhs_np, dtype=dt, device=dev)
    sc_val = True if dt == np.bool_ else (complex(3, -1) if np.issubdtype(dt, np.complexfloating) else dt.type(9))
    sc = pahoe.asarray(sc_val, dtype=dt, device=dev)

    s0 = dev.stats()
    # Contiguous slice
    x[2:6] = rhs
    base_np[2:6] = rhs_np
    # Strided + negative step
    x[1:9:2] = rhs
    base_np[1:9:2] = rhs_np
    x[10:2:-2] = rhs
    base_np[10:2:-2] = rhs_np
    # Scalar RHS (GPU Array -> 0 uploads)
    x[0:3] = sc
    base_np[0:3] = sc_val
    # Single integer index
    x[-1] = sc
    base_np[-1] = sc_val
    # Empty slice (no-op)
    x[5:5] = sc
    base_np[5:5] = sc_val
    # Self-aliasing overlap & reverse
    x[1:] = x[:-1]
    base_np[1:] = base_np[:-1]
    x[:] = x[::-1]
    base_np[:] = base_np[::-1]
    s1 = dev.stats()
    assert s1.downloads == s0.downloads, f"{dt} slice __setitem__ downloaded to host"
    assert s1.uploads == s0.uploads, f"{dt} slice __setitem__ uploaded from host"
    np.testing.assert_array_equal(x.to_numpy(), base_np)

    # 3D with Ellipsis, newaxis, broadcast RHS, and integer index
    arr3_np = _make((3, 4, 5), 1)
    arr3 = pahoe.asarray(arr3_np, dtype=dt, device=dev)
    row_np = _make((1, 5), 50)
    row = pahoe.asarray(row_np, dtype=dt, device=dev)
    s0 = dev.stats()
    arr3[1, ::2, :] = row
    arr3_np[1, ::2, :] = row_np
    arr3[..., 0] = sc
    arr3_np[..., 0] = sc_val
    s1 = dev.stats()
    assert s1.downloads == s0.downloads and s1.uploads == s0.uploads
    np.testing.assert_array_equal(arr3.to_numpy(), arr3_np)

"""Array API 2025.12 namespace extensions and conformance helpers."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_array_api_namespace_info_and_extensions(dev):
    xp = pahoe.array_api
    assert xp.__name__ == "pahoe"
    assert xp.__array_api_version__ == "2025.12"
    assert xp is pahoe.asarray([1.0], device=dev).__array_namespace__("2025.12")

    assert hasattr(xp, "linalg") and hasattr(xp, "fft")
    assert hasattr(xp, "tensordot")
    assert hasattr(xp, "broadcast_shapes")
    assert xp.broadcast_shapes((2, 1), (3,)) == (2, 3)
    assert xp.broadcast_shapes() == ()
    with pytest.raises(ValueError):
        xp.broadcast_shapes((2,), (3,))

    a = pahoe.asarray([1.0, 2.0], device=dev)
    assert isinstance(xp.broadcast_arrays(a, a), tuple)
    assert isinstance(xp.meshgrid(a, a), tuple)

    info = xp.__array_namespace_info__()
    assert info.capabilities() == {
        "boolean indexing": True,
        "data-dependent shapes": True,
        "max dimensions": None,
    }
    assert isinstance(info.default_device(), pahoe.Device)
    assert isinstance(info.devices(), tuple) and info.default_device() in info.devices()
    assert info.default_dtypes()["indexing"] == np.int32
    assert "float32" in info.dtypes()
    assert "bool" in info.dtypes(kind="bool")
    assert set(info.dtypes(kind="integral")) == {
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    }
    assert set(info.dtypes(kind="signed integer")) == {"int8", "int16", "int32", "int64"}
    assert set(info.dtypes(kind="unsigned integer")) == {"uint8", "uint16", "uint32", "uint64"}

    fi = xp.finfo(xp.float32)
    assert isinstance(fi.bits, int) and fi.bits == 32
    assert isinstance(fi.eps, float) and fi.eps > 0.0
    assert all(isinstance(getattr(fi, k), float) for k in ("max", "min", "smallest_normal"))
    assert fi.dtype == np.float32


def test_array_api_linalg_extensions(dev):
    xp = pahoe.array_api

    a_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b_np = np.arange(40, dtype=np.float32).reshape(4, 2, 5)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)
    got = xp.linalg.tensordot(a, b, axes=([2], [0]))
    assert isinstance(got, pahoe.Array)
    np.testing.assert_allclose(got.to_numpy(), np.tensordot(a_np, b_np, axes=([2], [0])), rtol=1e-5, atol=1e-6)

    v1_np = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2_np = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    cross = xp.linalg.cross(pahoe.asarray(v1_np, device=dev), pahoe.asarray(v2_np, device=dev))
    assert isinstance(cross, pahoe.Array)
    np.testing.assert_allclose(cross.to_numpy(), np.cross(v1_np, v2_np), rtol=1e-6, atol=1e-6)

    # Broadcasting cross and complex vecdot conjugation match the Array API standard.
    b1_np = np.arange(12, dtype=np.float32).reshape(4, 3)
    b2_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    cross_b = xp.linalg.cross(pahoe.asarray(b1_np, device=dev), pahoe.asarray(b2_np, device=dev))
    np.testing.assert_allclose(cross_b.to_numpy(), np.cross(b1_np, b2_np), rtol=1e-5, atol=1e-5)
    c1 = xp.asarray([1j, 2j, 3j], dtype=xp.complex64)
    c2 = xp.asarray([1, 2j, 3], dtype=xp.complex64)
    got_dot = complex(xp.linalg.vecdot(c1, c2).to_numpy())
    assert abs(got_dot - complex(4, -10)) < 1e-5

    m_np = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    m = pahoe.asarray(m_np, device=dev)
    for exponent in (0, 2, 3, -2):
        got_pow = xp.linalg.matrix_power(m, exponent)
        assert isinstance(got_pow, pahoe.Array)
        np.testing.assert_allclose(
            got_pow.to_numpy(), np.linalg.matrix_power(m_np, exponent), rtol=1e-5, atol=1e-5
        )

    batch_np = np.broadcast_to(m_np, (2, 2, 2)).copy()
    batch = pahoe.asarray(batch_np, device=dev)
    got_batch = xp.linalg.matrix_power(batch, 0)
    assert isinstance(got_batch, pahoe.Array)
    np.testing.assert_allclose(got_batch.to_numpy(), np.linalg.matrix_power(batch_np, 0), rtol=1e-6)

    # Core linalg functions route through the namespace extension.
    cholesky = xp.linalg.cholesky(pahoe.asarray(np.eye(3, dtype=np.float32) * 4, device=dev))
    np.testing.assert_allclose(cholesky.to_numpy(), np.eye(3, dtype=np.float32) * 2, rtol=1e-5, atol=1e-6)
    vec = pahoe.asarray([3.0, 4.0], dtype=np.float32, device=dev)
    assert float(xp.linalg.vector_norm(vec).to_numpy()) == pytest.approx(5.0)

    eig = xp.linalg.eig(pahoe.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), device=dev))
    assert eig.eigenvalues.dtype == xp.complex64 and eig.eigenvalues.shape == (2,)
    assert eig.eigenvectors.dtype == xp.complex64 and eig.eigenvectors.shape == (2, 2)
    ev = xp.linalg.eigvals(pahoe.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), device=dev))
    assert ev.dtype == xp.complex64 and ev.shape == (2,)


def test_array_api_fft_extension(dev):
    xp = pahoe.array_api
    x_np = np.arange(8, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)

    out = xp.fft.fft(x)
    assert isinstance(out, pahoe.Array)
    np.testing.assert_allclose(out.to_numpy(), np.fft.fft(x_np), rtol=1e-5, atol=1e-5)

    rout = xp.fft.rfft(x)
    assert isinstance(rout, pahoe.Array)
    np.testing.assert_allclose(rout.to_numpy(), np.fft.rfft(x_np), rtol=1e-5, atol=1e-5)

    freq = xp.fft.rfftfreq(8, d=0.5)
    assert isinstance(freq, pahoe.Array)
    np.testing.assert_allclose(freq.to_numpy(), np.fft.rfftfreq(8, d=0.5), rtol=1e-6, atol=1e-6)

    shifted = xp.fft.fftshift(x)
    assert isinstance(shifted, pahoe.Array)
    np.testing.assert_allclose(shifted.to_numpy(), np.fft.fftshift(x_np))


def test_array_api_scalar_methods_and_helpers(dev):
    xp = pahoe.array_api

    assert complex(pahoe.asarray(np.array(2 + 3j, dtype=np.complex64), device=dev)) == complex(2, 3)
    assert pahoe.asarray(np.array(7, dtype=np.int32), device=dev).__index__() == 7
    with pytest.raises(TypeError):
        pahoe.asarray(np.array(1.5, dtype=np.float32), device=dev).__index__()

    g = pahoe.asarray(np.arange(6, dtype=np.float32), device=dev)
    assert g.to_device(dev) is g
    with pytest.raises(TypeError):
        g.to_device("cuda")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        g.to_device(dev, stream=0)

    # reshape copy semantics and astype/from_dlpack signature extras.
    r = xp.reshape(g, (2, 3))
    assert r.buffer is g.buffer
    rc = xp.reshape(g, (2, 3), copy=True)
    assert rc.buffer is not g.buffer
    g32 = xp.astype(g, xp.float32, copy=False, device=dev)
    assert isinstance(g32, pahoe.Array) and g32.dtype == np.float32
    dl = xp.from_dlpack(g, copy=True, device=dev)
    assert isinstance(dl, pahoe.Array) and dl.buffer is not g.buffer

    # linspace endpoint kwarg.
    ls = xp.linspace(0.0, 1.0, 5, endpoint=False)
    np.testing.assert_allclose(ls.to_numpy(), np.linspace(0.0, 1.0, 5, endpoint=False), rtol=1e-6, atol=1e-6)
    ls_kw = pahoe.linspace(0.0, 1.0, num=5)
    np.testing.assert_allclose(ls_kw.to_numpy(), np.linspace(0.0, 1.0, 5), rtol=1e-6, atol=1e-6)

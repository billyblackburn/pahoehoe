"""Parity tests for complex64, float64/complex128, pahoe.fft, np.fft NEP-18, DCT/DST, fftconvolve, and STFT/ISTFT."""

from __future__ import annotations

import types

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _ref_dct(x: np.ndarray, kind: int, norm: str | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[-1]
    n = np.arange(N, dtype=np.float64)
    k = n[:, None]
    if kind == 1:
        M = np.cos(np.pi * k * n / (N - 1))
        w = np.ones(N)
        w[0] = 0.5
        w[-1] = 0.5
        y = 2.0 * (x * w) @ M.T
        eff = 2.0 * (N - 1)
    elif kind == 2:
        M = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * N))
        y = 2.0 * x @ M.T
        if norm == "ortho":
            y[..., 0] /= np.sqrt(4.0 * N)
            y[..., 1:] /= np.sqrt(2.0 * N)
            return y
        eff = 2.0 * N
    elif kind == 3:
        if norm == "ortho":
            sc = np.full(N, np.sqrt(2.0 / N))
            sc[0] = np.sqrt(1.0 / N)
            M = np.cos(np.pi * n[None, :] * (2.0 * k + 1.0) / (2.0 * N))
            return (x * sc) @ M.T
        M = np.cos(np.pi * n[None, :] * (2.0 * k + 1.0) / (2.0 * N))
        xs = 2.0 * x
        xs[..., 0] = x[..., 0]
        y = xs @ M.T
        eff = 2.0 * N
    elif kind == 4:
        M = np.cos(np.pi * (2.0 * k + 1.0) * (2.0 * n + 1.0) / (4.0 * N))
        y = 2.0 * x @ M.T
        eff = 2.0 * N
    else:
        raise ValueError(kind)
    if norm == "ortho":
        return y / np.sqrt(eff)
    if norm == "forward":
        return y / eff
    return y


def _ref_dst(x: np.ndarray, kind: int, norm: str | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[-1]
    n = np.arange(N, dtype=np.float64)
    k = n[:, None]
    if kind == 1:
        M = np.sin(np.pi * (k + 1.0) * (n + 1.0) / (N + 1.0))
        y = 2.0 * x @ M.T
        eff = 2.0 * (N + 1)
    elif kind == 2:
        M = np.sin(np.pi * (k + 1.0) * (2.0 * n + 1.0) / (2.0 * N))
        y = 2.0 * x @ M.T
        if norm == "ortho":
            y[..., -1] /= np.sqrt(4.0 * N)
            y[..., :-1] /= np.sqrt(2.0 * N)
            return y
        eff = 2.0 * N
    elif kind == 3:
        if norm == "ortho":
            sc = np.full(N, np.sqrt(2.0 / N))
            sc[-1] = np.sqrt(1.0 / N)
            M = np.sin(np.pi * (n[None, :] + 1.0) * (2.0 * k + 1.0) / (2.0 * N))
            return (x * sc) @ M.T
        M = np.sin(np.pi * (n[None, :] + 1.0) * (2.0 * k + 1.0) / (2.0 * N))
        xs = 2.0 * x
        xs[..., -1] = x[..., -1]
        y = xs @ M.T
        eff = 2.0 * N
    elif kind == 4:
        M = np.sin(np.pi * (2.0 * k + 1.0) * (2.0 * n + 1.0) / (4.0 * N))
        y = 2.0 * x @ M.T
        eff = 2.0 * N
    else:
        raise ValueError(kind)
    if norm == "ortho":
        return y / np.sqrt(eff)
    if norm == "forward":
        return y / eff
    return y


def test_complex64_array_ops_and_interop(dev):
    rng = np.random.default_rng(201)
    a_np = (rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))).astype(np.complex64)
    b_np = (rng.normal(size=(1, 3, 4)) + 1j * rng.normal(size=(1, 3, 4))).astype(np.complex64)
    r_np = rng.normal(size=(2, 3, 4)).astype(np.float32)

    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)
    r = pahoe.asarray(r_np, device=dev)
    assert a.dtype == np.complex64

    np.testing.assert_allclose(a.real.to_numpy(), a_np.real, atol=1e-6)
    np.testing.assert_allclose(a.imag.to_numpy(), a_np.imag, atol=1e-6)
    np.testing.assert_allclose(a.conj().to_numpy(), a_np.conj(), atol=1e-6)
    np.testing.assert_allclose(np.conj(a).to_numpy(), np.conj(a_np), atol=1e-6)
    np.testing.assert_allclose(np.real(a).to_numpy(), np.real(a_np), atol=1e-6)
    np.testing.assert_allclose(np.imag(a).to_numpy(), np.imag(a_np), atol=1e-6)
    np.testing.assert_allclose(np.abs(a).to_numpy(), np.abs(a_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.angle(a).to_numpy(), np.angle(a_np), rtol=1e-5, atol=1e-5)

    # Broadcast + real/complex promotion + Smith complex division
    np.testing.assert_allclose((a + b).to_numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a - r).to_numpy(), a_np - r_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a * b).to_numpy(), a_np * b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a / (b + 2.0)).to_numpy(), a_np / (b_np + 2.0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose((a * (2.0 - 1.5j)).to_numpy(), a_np * np.complex64(2.0 - 1.5j), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((-a).to_numpy(), -a_np, atol=1e-6)
    np.testing.assert_array_equal((a == a).to_numpy(), np.ones_like(a_np, dtype=bool))

    # Smith division overflow safety
    big_num = pahoe.asarray([1e20 + 1e20j], dtype=pahoe.complex64, device=dev)
    big_den = pahoe.asarray([1e25 + 1e25j], dtype=pahoe.complex64, device=dev)
    np.testing.assert_allclose((big_num / big_den).to_numpy(), np.array([1e-5 + 0j], np.complex64), rtol=1e-5)

    # Reductions, slice, transpose, roll, flip, concat, stack, DLPack
    np.testing.assert_allclose(a.sum(axis=-1).to_numpy(), a_np.sum(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(a.mean(axis=0).to_numpy(), a_np.mean(axis=0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(a[:, ::-1, ::2].to_numpy(), a_np[:, ::-1, ::2], atol=1e-6)
    np.testing.assert_allclose(np.transpose(a, (2, 0, 1)).to_numpy(), np.transpose(a_np, (2, 0, 1)), atol=1e-6)
    np.testing.assert_allclose(np.roll(a, -1, axis=2).to_numpy(), np.roll(a_np, -1, axis=2), atol=1e-6)
    np.testing.assert_allclose(np.flip(a, axis=1).to_numpy(), np.flip(a_np, axis=1), atol=1e-6)
    np.testing.assert_allclose(np.concatenate([a, a], axis=1).to_numpy(), np.concatenate([a_np, a_np], axis=1), atol=1e-6)
    np.testing.assert_allclose(np.stack([a, a], axis=0).to_numpy(), np.stack([a_np, a_np], axis=0), atol=1e-6)
    np.testing.assert_allclose(np.from_dlpack(a), a_np, atol=1e-6)

    # Complex transcendentals are supported for complex64 (host-staged fallback).
    np.testing.assert_allclose(pahoe.exp(a).to_numpy(), np.exp(a_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.sqrt(a).to_numpy(), np.sqrt(a_np), rtol=1e-4, atol=1e-4)


def test_fft_1d_all_tiers_parity(dev):
    rng = np.random.default_rng(202)
    sizes = [
        # Tier 1: fft_shared_256
        1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 24, 30, 64, 100, 128, 240, 256,
        # Tier 1: fft_shared_1024
        300, 384, 512, 768, 1000, 1024,
        # Tier 2: Four-Step Cooley-Tukey
        2048, 4096, 6000, 16384,
        # Tier 4: Bluestein primes & non-5-smooth
        7, 11, 13, 17, 31, 63, 97, 257, 1009, 2003,
    ]
    for n in sizes:
        b = 1 if n >= 4096 else 3
        x_np = (rng.normal(size=(b, n)) + 1j * rng.normal(size=(b, n))).astype(np.complex64)
        x = pahoe.asarray(x_np, device=dev)
        tol = 5e-3 if n >= 4096 else 1e-3
        for norm in ("backward", "ortho", "forward"):
            got = pahoe.fft.fft(x, norm=norm).to_numpy()
            ref = np.fft.fft(x_np, norm=norm).astype(np.complex64)
            np.testing.assert_allclose(got, ref, rtol=tol, atol=tol, err_msg=f"fft n={n} norm={norm}")

            ig = pahoe.fft.ifft(pahoe.asarray(got, device=dev), norm=norm).to_numpy()
            np.testing.assert_allclose(ig, x_np, rtol=tol, atol=tol, err_msg=f"ifft roundtrip n={n} norm={norm}")

    # Large Four-Step 65536
    x65_np = (rng.normal(size=(65536,)) + 1j * rng.normal(size=(65536,))).astype(np.complex64)
    x65 = pahoe.asarray(x65_np, device=dev)
    got65 = pahoe.fft.fft(x65).to_numpy()
    ref65 = np.fft.fft(x65_np.astype(np.complex128)).astype(np.complex64)
    np.testing.assert_allclose(got65, ref65, rtol=5e-3, atol=5e-3)

    # Zero-padding, cropping, and non-last axis
    m_np = (rng.normal(size=(4, 15, 7)) + 1j * rng.normal(size=(4, 15, 7))).astype(np.complex64)
    m = pahoe.asarray(m_np, device=dev)
    np.testing.assert_allclose(pahoe.fft.fft(m, n=32, axis=1).to_numpy(), np.fft.fft(m_np, n=32, axis=1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.fft(m, n=8, axis=0).to_numpy(), np.fft.fft(m_np, n=8, axis=0), rtol=1e-4, atol=1e-4)


def test_rfft_irfft_hfft_even_odd_and_nd(dev):
    rng = np.random.default_rng(203)
    for n in (2, 4, 8, 256, 1024, 4096, 1, 5, 9, 15, 31, 97, 255):
        b = 1 if n >= 4096 else 3
        x_np = rng.normal(size=(b, n)).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)
        tol = 5e-3 if n >= 1024 else 1e-3
        for norm in ("backward", "ortho", "forward"):
            spec = pahoe.fft.rfft(x, norm=norm)
            ref = np.fft.rfft(x_np, norm=norm).astype(np.complex64)
            np.testing.assert_allclose(spec.to_numpy(), ref, rtol=tol, atol=tol, err_msg=f"rfft n={n} norm={norm}")
            rec = pahoe.fft.irfft(spec, n=n, norm=norm)
            assert rec.dtype == np.float32
            np.testing.assert_allclose(rec.to_numpy(), x_np, rtol=tol, atol=tol, err_msg=f"irfft n={n} norm={norm}")

    # 2D & 3D transforms with s= and axes=
    a3_np = rng.normal(size=(4, 12, 16)).astype(np.float32)
    a3 = pahoe.asarray(a3_np, device=dev)
    np.testing.assert_allclose(pahoe.fft.rfft2(a3).to_numpy(), np.fft.rfft2(a3_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.irfft2(pahoe.fft.rfft2(a3)).to_numpy(), a3_np, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.rfftn(a3, s=(6, 15, 10), axes=(0, 1, 2)).to_numpy(), np.fft.rfftn(a3_np, s=(6, 15, 10), axes=(0, 1, 2)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.irfftn(pahoe.fft.rfftn(a3), s=a3_np.shape).to_numpy(), a3_np, rtol=1e-4, atol=1e-4)
    c3 = a3.astype(pahoe.complex64)
    np.testing.assert_allclose(pahoe.fft.fftn(c3, axes=(0, 2)).to_numpy(), np.fft.fftn(a3_np, axes=(0, 2)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.ifftn(pahoe.fft.fftn(c3)).to_numpy(), a3_np, rtol=1e-4, atol=1e-4)

    # hfft / ihfft / freq / shift / next_fast_len
    h_np = rng.normal(size=(16,)).astype(np.float32)
    h = pahoe.asarray(h_np, device=dev)
    np.testing.assert_allclose(pahoe.fft.ihfft(h).to_numpy(), np.fft.ihfft(h_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.hfft(pahoe.fft.ihfft(h)).to_numpy(), h_np, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.fftfreq(13, d=0.25, device=dev).to_numpy(), np.fft.fftfreq(13, d=0.25).astype(np.float32))
    np.testing.assert_allclose(pahoe.fft.rfftfreq(13, d=0.25, device=dev).to_numpy(), np.fft.rfftfreq(13, d=0.25).astype(np.float32))
    np.testing.assert_allclose(pahoe.fft.fftshift(a3).to_numpy(), np.fft.fftshift(a3_np))
    np.testing.assert_allclose(pahoe.fft.ifftshift(pahoe.fft.fftshift(a3)).to_numpy(), a3_np)
    assert pahoe.fft.next_fast_len(97) == 100
    assert pahoe.fft.next_fast_len(1009) == 1024


def test_numpy_fft_nep18_and_array_api(dev):
    rng = np.random.default_rng(204)
    x_np = rng.normal(size=(6, 10)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)
    xc = x.astype(pahoe.complex64)

    for fn in (np.fft.fft, np.fft.ifft, np.fft.fft2, np.fft.ifft2, np.fft.fftn, np.fft.ifftn):
        got = fn(xc)
        assert isinstance(got, pahoe.Array), fn.__name__
        np.testing.assert_allclose(got.to_numpy(), fn(x_np), rtol=1e-4, atol=1e-4)

    for fn in (np.fft.rfft, np.fft.rfft2, np.fft.rfftn, np.fft.ihfft, np.fft.fftshift, np.fft.ifftshift):
        got = fn(x)
        assert isinstance(got, pahoe.Array), fn.__name__
        np.testing.assert_allclose(got.to_numpy(), fn(x_np), rtol=1e-4, atol=1e-4)

    rf = np.fft.rfft2(x)
    assert isinstance(np.fft.irfft2(rf), pahoe.Array)
    np.testing.assert_allclose(np.fft.irfft2(rf).to_numpy(), x_np, rtol=1e-4, atol=1e-4)
    assert isinstance(np.fft.hfft(np.fft.ihfft(x)), pahoe.Array)

    xp = x.__array_namespace__("2023.12")
    assert hasattr(xp, "fft")
    np.testing.assert_allclose(xp.fft.rfft(x).to_numpy(), np.fft.rfft(x_np), rtol=1e-4, atol=1e-4)


def test_fft_float64_complex128_and_capability_gate(dev, monkeypatch):
    if dev.info().has_float64:
        rng = np.random.default_rng(205)
        for n in (64, 512, 2048, 97):
            x_np = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
            x = pahoe.asarray(x_np, dtype=pahoe.complex128, device=dev)
            got = pahoe.fft.fft(x).to_numpy()
            ref = np.fft.fft(x_np)
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11, err_msg=f"c128 fft n={n}")
            ig = pahoe.fft.ifft(pahoe.fft.fft(x)).to_numpy()
            np.testing.assert_allclose(ig, x_np, rtol=1e-11, atol=1e-11, err_msg=f"c128 ifft n={n}")

        r_np = rng.normal(size=(8, 16))
        r = pahoe.asarray(r_np, dtype=pahoe.float64, device=dev)
        np.testing.assert_allclose(pahoe.fft.rfft(r).to_numpy(), np.fft.rfft(r_np), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pahoe.fft.irfft(pahoe.fft.rfft(r)).to_numpy(), r_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pahoe.fft.fft2(r).to_numpy(), np.fft.fft2(r_np), rtol=1e-11, atol=1e-11)

    # Capability gate must raise RuntimeError when shaderFloat64 is unavailable
    real_info = dev.info
    fake_info = types.SimpleNamespace(**{**real_info().__dict__, "has_float64": False})
    monkeypatch.setattr(dev, "info", lambda: fake_info)
    with pytest.raises(RuntimeError, match="shaderFloat64"):
        pahoe.asarray([1.0, 2.0], dtype=pahoe.float64, device=dev)


def test_dct_dst_types_1_to_4_and_nd(dev):
    rng = np.random.default_rng(206)
    for n in (8, 9, 16, 15):
        x_np = rng.normal(size=(3, n)).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)
        for kind in (1, 2, 3, 4):
            for norm in (None, "ortho"):
                got_c = pahoe.fft.dct(x, type=kind, norm=norm).to_numpy()
                ref_c = _ref_dct(x_np, kind, norm)
                np.testing.assert_allclose(got_c, ref_c, rtol=1e-3, atol=1e-3, err_msg=f"dct t={kind} n={n} norm={norm}")
                rec_c = pahoe.fft.idct(pahoe.fft.dct(x, type=kind, norm=norm), type=kind, norm=norm).to_numpy()
                np.testing.assert_allclose(rec_c, x_np, rtol=1e-3, atol=1e-3, err_msg=f"idct t={kind} n={n} norm={norm}")

                got_s = pahoe.fft.dst(x, type=kind, norm=norm).to_numpy()
                ref_s = _ref_dst(x_np, kind, norm)
                np.testing.assert_allclose(got_s, ref_s, rtol=1e-3, atol=1e-3, err_msg=f"dst t={kind} n={n} norm={norm}")
                rec_s = pahoe.fft.idst(pahoe.fft.dst(x, type=kind, norm=norm), type=kind, norm=norm).to_numpy()
                np.testing.assert_allclose(rec_s, x_np, rtol=1e-3, atol=1e-3, err_msg=f"idst t={kind} n={n} norm={norm}")

    x2_np = rng.normal(size=(6, 10)).astype(np.float32)
    x2 = pahoe.asarray(x2_np, device=dev)
    np.testing.assert_allclose(pahoe.fft.idctn(pahoe.fft.dctn(x2, norm="ortho"), norm="ortho").to_numpy(), x2_np, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pahoe.fft.idstn(pahoe.fft.dstn(x2, norm="ortho"), norm="ortho").to_numpy(), x2_np, rtol=1e-4, atol=1e-4)

    with pytest.raises(ValueError, match="length >= 2"):
        pahoe.fft.dct(pahoe.asarray([1.0], device=dev), type=1)


def test_fftconvolve_and_stft_istft(dev):
    rng = np.random.default_rng(207)
    # 1D real & complex fftconvolve
    a1_np = rng.normal(size=(53,)).astype(np.float32)
    b1_np = rng.normal(size=(19,)).astype(np.float32)
    a1, b1 = pahoe.asarray(a1_np, device=dev), pahoe.asarray(b1_np, device=dev)
    for mode in ("full", "same", "valid"):
        got = pahoe.fft.fftconvolve(a1, b1, mode=mode).to_numpy()
        ref = np.convolve(a1_np, b1_np, mode=mode)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

    # 2D fftconvolve against direct sum
    a2_np = rng.normal(size=(12, 10)).astype(np.float32)
    b2_np = rng.normal(size=(5, 4)).astype(np.float32)
    ref2 = np.zeros((16, 13), dtype=np.float32)
    for i in range(a2_np.shape[0]):
        for j in range(a2_np.shape[1]):
            ref2[i : i + b2_np.shape[0], j : j + b2_np.shape[1]] += a2_np[i, j] * b2_np
    got2 = pahoe.fft.fftconvolve(pahoe.asarray(a2_np, device=dev), pahoe.asarray(b2_np, device=dev), mode="full").to_numpy()
    np.testing.assert_allclose(got2, ref2, rtol=1e-4, atol=1e-4)

    # STFT -> ISTFT roundtrip + spectral peak check
    fs = 1024.0
    t = np.arange(2048, dtype=np.float32) / fs
    sig_np = np.sin(2.0 * np.pi * 128.0 * t).astype(np.float32)
    sig = pahoe.asarray(sig_np, device=dev)
    freqs, times, zxx = pahoe.fft.stft(sig, fs=fs, window="hann", nperseg=128, noverlap=64)
    assert zxx.shape[0] == 65
    peak_bin = int(np.argmax(np.abs(zxx.to_numpy()[:, zxx.shape[1] // 2])))
    assert abs(float(freqs.to_numpy()[peak_bin]) - 128.0) <= fs / 128.0

    _, rec = pahoe.fft.istft(zxx, fs=fs, window="hann", nperseg=128, noverlap=64)
    np.testing.assert_allclose(rec.to_numpy()[: len(sig_np)], sig_np, atol=1e-4)


def test_scipy_fft_uarray_backend_contract(dev):
    backend = pahoe.fft.scipy_backend(device=dev)
    assert backend.__ua_domain__ == "numpy.scipy.fft"

    rng = np.random.default_rng(208)
    x_np = rng.normal(size=(16,)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    fake_rfft = types.SimpleNamespace(__name__="rfft")
    out_gpu = backend.__ua_function__(fake_rfft, (x,), {"workers": -1, "overwrite_x": True})
    assert isinstance(out_gpu, pahoe.Array)
    np.testing.assert_allclose(out_gpu.to_numpy(), np.fft.rfft(x_np), rtol=1e-4, atol=1e-4)

    out_np = backend.__ua_function__(fake_rfft, (x_np,), {"workers": 2})
    assert isinstance(out_np, np.ndarray)
    np.testing.assert_allclose(out_np, np.fft.rfft(x_np), rtol=1e-4, atol=1e-4)

    fake_unknown = types.SimpleNamespace(__name__="nonexistent_fft_op")
    assert backend.__ua_function__(fake_unknown, (x,), {}) is NotImplemented

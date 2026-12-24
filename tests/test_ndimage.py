"""Tests for GPU image & signal filters (pahoe.ndimage)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import ndimage as ndi


def _ref_convolve1d_reflect(x: np.ndarray, k: np.ndarray, axis: int, conv: bool = False) -> np.ndarray:
    if conv:
        k = k[::-1]
    ax = axis % x.ndim
    n = x.shape[ax]
    origin = len(k) // 2
    out = np.zeros_like(x, dtype=np.float32)
    sl_base = [slice(None)] * x.ndim
    for i in range(n):
        acc = np.zeros(x.shape[:ax] + x.shape[ax + 1 :], dtype=np.float32)
        for j, w in enumerate(k):
            idx = i + j - origin
            period = 2 * n
            r = idx % period
            if r >= n:
                r = period - 1 - r
            sl = list(sl_base)
            sl[ax] = r
            acc += x[tuple(sl)] * np.float32(w)
        sl_o = list(sl_base)
        sl_o[ax] = i
        out[tuple(sl_o)] = acc
    return out


@pytest.mark.vulkan
@pytest.mark.parametrize("mode", ["reflect", "nearest", "wrap", "constant"])
def test_convolve1d_correlate1d_modes(device, mode):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 17, 5)).astype(np.float32)
    k = np.array([0.2, -0.5, 1.0, 0.3, -0.1], dtype=np.float32)
    if mode == "reflect":
        ref_corr = _ref_convolve1d_reflect(x, k, axis=1, conv=False)
        ref_conv = _ref_convolve1d_reflect(x, k, axis=1, conv=True)
        np.testing.assert_allclose(ndi.correlate1d(x, k, axis=1, mode=mode, device=device), ref_corr, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(ndi.convolve1d(x, k, axis=1, mode=mode, device=device), ref_conv, rtol=1e-4, atol=1e-4)
    else:
        out = ndi.convolve1d(x, k, axis=1, mode=mode, cval=2.0, device=device)
        assert out.shape == x.shape
        assert np.all(np.isfinite(out))

    # Constant border on all-zero image with unit kernel == cval at boundary
    z = np.zeros((7,), dtype=np.float32)
    k3 = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if mode == "constant":
        got = ndi.correlate1d(z, k3, mode="constant", cval=5.0, device=device)
        np.testing.assert_allclose(got, [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0], atol=1e-5)


@pytest.mark.vulkan
def test_gaussian_uniform_and_edge_filters(device):
    rng = np.random.default_rng(1)
    img = rng.normal(size=(32, 32)).astype(np.float32)
    img_gpu = pahoe.asarray(img, device=device)

    # Constant image stays constant under Gaussian & uniform filters
    const = pahoe.full((24, 24), 7.5, dtype=pahoe.float32, device=device)
    np.testing.assert_allclose(ndi.gaussian_filter(const, sigma=1.5).to_numpy(), 7.5, atol=1e-4)
    np.testing.assert_allclose(ndi.uniform_filter(const, size=5).to_numpy(), 7.5, atol=1e-4)
    np.testing.assert_allclose(ndi.laplace(const).to_numpy(), 0.0, atol=1e-4)

    # Edge detectors peak sharply at a vertical step edge
    step = np.zeros((32, 32), dtype=np.float32)
    step[:, 16:] = 1.0
    gx = ndi.sobel(step, axis=1, device=device)
    gy = ndi.sobel(step, axis=0, device=device)
    mag = ndi.sobel(step, axis=None, device=device)
    assert float(gx[:, 15:17].mean()) > 3.5
    assert float(np.max(np.abs(gy))) < 1e-4
    np.testing.assert_allclose(mag, np.hypot(gx, gy), rtol=1e-4, atol=1e-4)

    for fn in (ndi.prewitt, ndi.scharr):
        m = fn(step, axis=None, device=device)
        assert float(m[:, 15:17].mean()) > float(m[:, :10].mean()) + 1.0

    # Gaussian derivatives & unsharp mask preserve GPU residency
    log_out = ndi.gaussian_laplace(img_gpu, sigma=1.2)
    gmag = ndi.gaussian_gradient_magnitude(img_gpu, sigma=1.2)
    sharp = ndi.unsharp_mask(img_gpu, radius=1.0, amount=1.5)
    assert isinstance(log_out, pahoe.Array)
    assert isinstance(gmag, pahoe.Array)
    assert isinstance(sharp, pahoe.Array)
    assert np.all(gmag.to_numpy() >= 0.0)


@pytest.mark.vulkan
def test_convolve2d_and_median_bilateral_morph(device):
    # Salt-and-pepper spike removed completely by 3x3 median filter
    clean = np.full((16, 16), 5.0, dtype=np.float32)
    noisy = clean.copy()
    noisy[5, 5] = 1000.0
    noisy[10, 12] = -500.0
    med = ndi.median_filter(noisy, size=3, device=device)
    np.testing.assert_allclose(med, clean, atol=1e-5)

    # 5x5 median filter works too
    med5 = ndi.median_filter(noisy, size=5, device=device)
    np.testing.assert_allclose(med5, clean, atol=1e-5)

    # Bilateral preserves strong step edge while smoothing flat noise
    step = np.zeros((24, 24), dtype=np.float32)
    step[:, 12:] = 10.0
    rng = np.random.default_rng(2)
    step_noisy = step + rng.normal(scale=0.1, size=step.shape).astype(np.float32)
    bf = ndi.bilateral_filter(step_noisy, sigma_color=0.5, sigma_spatial=1.5, device=device)
    assert float(np.std(bf[:, :8])) < float(np.std(step_noisy[:, :8]))
    assert float(bf[:, 12].mean() - bf[:, 11].mean()) > 9.0

    # Morphological dilation/erosion/opening/closing
    spot = np.zeros((15, 15), dtype=np.float32)
    spot[7, 7] = 1.0
    dil = ndi.grey_dilation(spot, size=3, device=device)
    assert int(np.count_nonzero(dil > 0.5)) == 9
    opn = ndi.grey_opening(spot, size=3, device=device)
    assert float(np.max(opn)) == 0.0
    cls = ndi.grey_closing(1.0 - spot, size=3, device=device)
    assert float(np.min(cls)) == 1.0

    # General 2D convolve vs correlate flip check
    k = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    c_corr = ndi.correlate(spot, k, mode="constant", device=device)
    c_conv = ndi.convolve(spot, k, mode="constant", device=device)
    assert c_corr[6, 6] == -1.0 and c_conv[6, 6] == 1.0


@pytest.mark.vulkan
def test_warp_resize_rotate_shift(device):
    yy, xx = np.meshgrid(np.arange(16, dtype=np.float32), np.arange(16, dtype=np.float32), indexing="ij")
    img = (yy * 2.0 + xx).astype(np.float32)

    # Bilinear map_coordinates matches exact linear plane
    cy = np.array([[2.5, 5.25], [10.75, 13.5]], dtype=np.float32)
    cx = np.array([[3.5, 7.5], [1.25, 12.0]], dtype=np.float32)
    got = ndi.map_coordinates(img, (cy, cx), order=1, mode="constant", device=device)
    np.testing.assert_allclose(got, cy * 2.0 + cx, rtol=1e-4, atol=1e-4)

    # Shift right by +2, down by +3
    sh = ndi.shift(img, (3.0, 2.0), order=1, mode="constant", cval=-1.0, device=device)
    assert sh[0, 0] == -1.0
    np.testing.assert_allclose(sh[5, 6], img[2, 4], atol=1e-4)

    # Rotate 90 degrees CCW -> top-right corner moves to top-left
    r90 = ndi.rotate(img, 90.0, order=0, device=device)
    np.testing.assert_allclose(r90, np.rot90(img, 1), atol=1e-4)

    # Zoom / resize
    z2 = ndi.zoom(img, 2.0, order=1, device=device)
    assert z2.shape == (32, 32)
    assert float(z2[0, 0]) == pytest.approx(float(img[0, 0]), abs=1e-4)
    assert float(z2[-1, -1]) == pytest.approx(float(img[-1, -1]), abs=1e-4)
    rs = ndi.resize(img, (8, 12), order=1, device=device)
    assert rs.shape == (8, 12)


@pytest.mark.vulkan
def test_threshold_otsu_and_peak_local_max(device):
    rng = np.random.default_rng(3)
    bg = rng.normal(loc=0.2, scale=0.05, size=(64, 64))
    fg = rng.normal(loc=0.8, scale=0.05, size=(64, 64))
    img = np.where(np.arange(64)[None, :] < 32, bg, fg).astype(np.float32)
    thr = ndi.threshold_otsu(img, nbins=128, device=device)
    assert 0.35 < thr < 0.65

    peaks_img = np.zeros((32, 32), dtype=np.float32)
    peaks_img[5, 7] = 10.0
    peaks_img[20, 25] = 8.0
    peaks_img[15, 10] = 0.2  # below threshold_abs
    coords = ndi.peak_local_max(peaks_img, min_distance=2, threshold_abs=1.0, device=device)
    assert coords.shape == (2, 2)
    assert set(map(tuple, coords.tolist())) == {(5, 7), (20, 25)}


@pytest.mark.vulkan
def test_ndimage_gpu_residency_and_errors(device):
    img = pahoe.ones((16, 16), dtype=pahoe.float32, device=device)
    device.reset_stats()
    out = ndi.grey_opening(ndi.median_filter(img, size=3), size=3)
    stats = device.stats()
    assert isinstance(out, pahoe.Array)
    assert stats.uploads == 0
    assert stats.downloads == 0

    with pytest.raises(ValueError, match="Unsupported mode"):
        ndi.convolve1d(img, [1.0], mode="bogus")
    with pytest.raises(ValueError, match="49 elements"):
        ndi.median_filter(img, size=9)

"""scikit-image plugin: GPU FFT blur/Sobel edges with skimage thresholding, labeling & I/O.

Stepping in for: CPU ``skimage.filters.gaussian`` / Sobel magnitude loops. scikit-image owns
the test image, Otsu threshold selection, connected-component labeling, and imageio PNG I/O;
``pahoe.Array`` runs the 2-D FFT Gaussian blur and Sobel edge magnitude on Vulkan.

Requires optional scikit-image:
    pip install scikit-image

Run:
    python examples/integrations/numpy/skimage_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def _fftconvolve_same_ref(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """NumPy reference matching ``pahoe.fft.fftconvolve(..., mode='same')``."""
    full = tuple(n + k - 1 for n, k in zip(a.shape, kernel.shape))
    conv = np.fft.irfft2(
        np.fft.rfft2(a, s=full) * np.fft.rfft2(kernel, s=full),
        s=full,
    )
    starts = tuple((f - n) // 2 for f, n in zip(full, a.shape))
    slices = tuple(slice(s, s + n) for s, n in zip(starts, a.shape))
    return conv[slices].astype(np.float32)


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        from skimage import data, filters, io, measure
    except ImportError as exc:
        raise SystemExit(
            "skimage_example.py requires scikit-image: pip install scikit-image"
        ) from exc

    dev = pahoe.default_device()

    # scikit-image supplies a deterministic 512x512 grayscale test image.
    image = np.asarray(data.camera(), dtype=np.float32) / np.float32(255.0)
    image_gpu = pahoe.asarray(image, device=dev)

    # 2-D Gaussian blur (sigma=2) via GPU FFT convolution.
    radius = 6
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    gauss = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * 2.0**2))
    gauss = (gauss / gauss.sum()).astype(np.float32)
    blurred_gpu = pahoe.fft.fftconvolve(image_gpu, pahoe.asarray(gauss, device=dev), mode="same")

    # Sobel gradients -> edge magnitude on Vulkan.
    sobel_x = pahoe.asarray(np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32), device=dev)
    sobel_y = pahoe.asarray(np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32), device=dev)
    gx = pahoe.fft.fftconvolve(blurred_gpu, sobel_x, mode="same")
    gy = pahoe.fft.fftconvolve(blurred_gpu, sobel_y, mode="same")
    magnitude_gpu = pahoe.sqrt(gx * gx + gy * gy)
    magnitude = magnitude_gpu.to_numpy()
    assert magnitude.dtype == np.float32 and magnitude.shape == image.shape

    # NumPy FFT reference for the GPU filter chain.
    ref_blur = _fftconvolve_same_ref(image, gauss)
    ref_x = _fftconvolve_same_ref(ref_blur, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32))
    ref_y = _fftconvolve_same_ref(ref_blur, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32))
    ref_mag = np.sqrt(ref_x * ref_x + ref_y * ref_y).astype(np.float32)
    np.testing.assert_allclose(magnitude, ref_mag, rtol=1e-4, atol=1e-4)

    # scikit-image chooses the Otsu threshold from GPU magnitudes; GPU applies the mask.
    threshold = np.float32(filters.threshold_otsu(magnitude))
    mask_gpu = pahoe.where(magnitude_gpu > threshold, 1.0, 0.0)
    mask = (mask_gpu.to_numpy() * np.float32(255.0)).astype(np.uint8)
    assert np.array_equal(mask == 255, ref_mag > threshold)
    labels, n_regions = measure.label(mask > 0, connectivity=2, return_num=True)
    assert labels.shape == image.shape and n_regions > 0

    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "otsu_edges.png"
        io.imsave(out_path, mask, check_contrast=False)
        reopened = io.imread(out_path)
        assert reopened.shape == image.shape and reopened.dtype == np.uint8
        np.testing.assert_array_equal(reopened, mask)

    print(f"skimage_example.py OK (otsu={float(threshold):.4f}, regions={n_regions})")


if __name__ == "__main__":
    main()

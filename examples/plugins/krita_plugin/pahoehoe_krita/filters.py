"""Pure NumPy/pahoehoe pixel filters used by the Krita Python plugin.

Krita hands us packed BGRA ``U8`` pixels for the active paint layer (channel
order blue, green, red, alpha). These helpers convert RGB to float32, upload
each channel to Vulkan for FFT Gaussian convolution / unsharp masking, and
return the same BGRA byte layout with alpha preserved. Keeping this module free
of Qt/Krita imports lets it be tested headlessly with ordinary NumPy arrays.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _gaussian_kernel(sigma: float) -> np.ndarray:
    """Return a normalized 2-D float32 Gaussian convolution kernel."""
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be a positive finite number, got {sigma!r}")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(
        -(coords[:, None] ** 2 + coords[None, :] ** 2) / (np.float32(2.0) * np.float32(sigma) ** 2)
    )
    return (kernel / np.float32(kernel.sum())).astype(np.float32)


def _float_rgb_from_bgra(pixels: np.ndarray) -> np.ndarray:
    # Krita U8 RGBA pixel data is packed BGRA; convert to straight RGB in [0, 1].
    return (pixels[..., [2, 1, 0]].astype(np.float32) / np.float32(255.0)).copy()


def _bgra_from_float_rgb(rgb: np.ndarray, source_bgra: np.ndarray) -> np.ndarray:
    out = source_bgra.copy()
    scaled = np.clip(rgb, 0.0, 1.0)
    out[..., 0] = np.rint(scaled[..., 2] * np.float32(255.0)).astype(np.uint8)
    out[..., 1] = np.rint(scaled[..., 1] * np.float32(255.0)).astype(np.uint8)
    out[..., 2] = np.rint(scaled[..., 0] * np.float32(255.0)).astype(np.uint8)
    # Alpha channel is deliberately preserved for every filter.
    return out


def _run_channel_filter(
    rgb: np.ndarray,
    *,
    sigma: float,
    mode: str,
    amount: float,
    device: Optional[object],
) -> np.ndarray:
    import pahoe

    dev = device or pahoe.default_device()
    kernel_gpu = pahoe.asarray(_gaussian_kernel(sigma), device=dev)
    out = np.empty_like(rgb, dtype=np.float32)
    for channel in range(3):
        x_gpu = pahoe.asarray(np.ascontiguousarray(rgb[..., channel]), device=dev)
        blurred_gpu = pahoe.fft.fftconvolve(x_gpu, kernel_gpu, mode="same")
        if mode == "blur":
            result_gpu = blurred_gpu
        elif mode == "unsharp":
            result_gpu = pahoe.clip(
                x_gpu + (x_gpu - blurred_gpu) * np.float32(amount), 0.0, 1.0
            )
        else:
            raise ValueError(f"Unknown pahoehoe Krita filter mode {mode!r}")
        out[..., channel] = result_gpu.to_numpy()
    return out


def gaussian_blur_bgra(
    pixels_bgra: np.ndarray, *, sigma: float = 2.0, device: Optional[object] = None
) -> np.ndarray:
    """Blur RGB with a GPU FFT Gaussian kernel; preserve alpha and BGRA order."""
    arr = np.asarray(pixels_bgra)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("Krita pixels must have shape (H, W, 4) and dtype uint8")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.copy()
    rgb = _float_rgb_from_bgra(arr)
    filtered = _run_channel_filter(rgb, sigma=sigma, mode="blur", amount=0.0, device=device)
    return _bgra_from_float_rgb(filtered, arr)


def unsharp_mask_bgra(
    pixels_bgra: np.ndarray,
    *,
    sigma: float = 1.2,
    amount: float = 1.0,
    device: Optional[object] = None,
) -> np.ndarray:
    """Sharpen RGB with a GPU Gaussian unsharp mask; preserve alpha and BGRA order."""
    arr = np.asarray(pixels_bgra)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("Krita pixels must have shape (H, W, 4) and dtype uint8")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.copy()
    rgb = _float_rgb_from_bgra(arr)
    filtered = _run_channel_filter(
        rgb, sigma=sigma, mode="unsharp", amount=float(amount), device=device
    )
    return _bgra_from_float_rgb(filtered, arr)


def apply_filter(
    pixels_bgra: np.ndarray, filter_name: str, *, device: Optional[object] = None
) -> np.ndarray:
    """Dispatch a named filter used by the Krita plugin actions."""
    if filter_name == "blur":
        return gaussian_blur_bgra(pixels_bgra, sigma=2.0, device=device)
    if filter_name == "sharpen":
        return unsharp_mask_bgra(pixels_bgra, sigma=1.2, amount=1.0, device=device)
    raise ValueError(f"Unknown pahoehoe Krita filter {filter_name!r}")

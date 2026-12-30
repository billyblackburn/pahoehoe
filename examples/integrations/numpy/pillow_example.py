"""Pillow plugin: load an image, run GPU filters on Vulkan, and save it back out.

Stepping in for: CPU NumPy float pixel loops and image filters after Pillow decodes an
image (here RGB -> luminance, Gaussian blur via FFT, and Sobel edge magnitude). Pillow keeps
ownership of PNG/JPEG codecs, color modes, and image metadata; ``pahoe.Array`` receives
one float32 image buffer and runs the filtering kernels on Vulkan before Pillow encodes the
result.

Requires optional Pillow:
    pip install pillow

Run:
    python examples/integrations/numpy/pillow_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def _fftconvolve_same_ref(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """NumPy reference for 2-D FFT convolution matching ``fftconvolve(..., mode='same')``."""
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
        from PIL import Image, ImageDraw, PngImagePlugin
    except ImportError as exc:
        raise SystemExit("pillow_example.py requires Pillow: pip install pillow") from exc

    dev = pahoe.default_device()
    width, height = 256, 192

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "scene.png"
        dst_path = Path(td) / "edges.png"

        # Pillow draws and encodes a synthetic RGB scene with sharp object boundaries.
        scene = Image.new("RGB", (width, height), (18, 28, 48))
        draw = ImageDraw.Draw(scene)
        draw.ellipse((32, 24, 144, 136), fill=(230, 120, 60))
        draw.rectangle((160, 64, 228, 152), fill=(70, 200, 230))
        draw.line((0, height - 1, width, 0), fill=(240, 240, 240), width=4)
        scene.save(src_path, format="PNG")

        # Reopen through Pillow's decoder, normalize RGB pixels to float32, upload once.
        with Image.open(src_path) as decoded:
            rgb_image = decoded.convert("RGB")
        rgb_np = np.asarray(rgb_image, dtype=np.float32) / np.float32(255.0)
        rgb_gpu = pahoe.asarray(rgb_np, device=dev)

        # GPU luminance: weighted RGB channels dispatch through pahoe.Array elementwise kernels.
        gray_gpu = (
            np.float32(0.2126) * rgb_gpu[..., 0]
            + np.float32(0.7152) * rgb_gpu[..., 1]
            + np.float32(0.0722) * rgb_gpu[..., 2]
        )

        # Separable 2-D Gaussian kernel (sigma=1.6) blurred with GPU FFT convolution.
        radius = 4
        coords = np.arange(-radius, radius + 1, dtype=np.float32)
        gauss_np = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * 1.6**2))
        gauss_np = (gauss_np / gauss_np.sum()).astype(np.float32)
        blurred_gpu = pahoe.fft.fftconvolve(
            gray_gpu, pahoe.asarray(gauss_np, device=dev), mode="same"
        )

        # 3x3 Sobel gradients -> edge magnitude, computed entirely on Vulkan.
        sobel_x_np = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_y_np = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        sobel_x = pahoe.asarray(sobel_x_np, device=dev)
        sobel_y = pahoe.asarray(sobel_y_np, device=dev)
        gx_gpu = pahoe.fft.fftconvolve(blurred_gpu, sobel_x, mode="same")
        gy_gpu = pahoe.fft.fftconvolve(blurred_gpu, sobel_y, mode="same")
        edges_gpu = pahoe.clip(
            pahoe.sqrt(gx_gpu * gx_gpu + gy_gpu * gy_gpu) * np.float32(3.0), 0.0, 1.0
        )
        edges_np = edges_gpu.to_numpy()

        # Quantize once on host and let Pillow encode an 8-bit grayscale PNG with metadata.
        edges_u8 = np.rint(edges_np * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        info = PngImagePlugin.PngInfo()
        info.add_text("Software", "pahoehoe + Pillow")
        Image.fromarray(edges_u8).save(dst_path, format="PNG", pnginfo=info)

        # NumPy reference: identical luminance, Gaussian blur, Sobel, and clipping.
        ref_gray = (
            np.float32(0.2126) * rgb_np[..., 0]
            + np.float32(0.7152) * rgb_np[..., 1]
            + np.float32(0.0722) * rgb_np[..., 2]
        ).astype(np.float32)
        ref_blur = _fftconvolve_same_ref(ref_gray, gauss_np)
        ref_gx = _fftconvolve_same_ref(ref_blur, sobel_x_np)
        ref_gy = _fftconvolve_same_ref(ref_blur, sobel_y_np)
        ref_edges = np.sqrt(ref_gx * ref_gx + ref_gy * ref_gy) * np.float32(3.0)
        ref_edges = np.clip(ref_edges, np.float32(0.0), np.float32(1.0)).astype(np.float32)
        np.testing.assert_allclose(edges_np, ref_edges, rtol=1e-4, atol=5e-4)

        # Pillow reopens the saved PNG: lossless pixels, grayscale mode, and text metadata.
        with Image.open(dst_path) as saved:
            assert saved.size == (width, height)
            assert saved.mode == "L"
            assert saved.info.get("Software") == "pahoehoe + Pillow"
            saved_np = np.asarray(saved)
        np.testing.assert_array_equal(saved_np, edges_u8)
        ref_u8 = np.rint(ref_edges * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        assert int(np.max(np.abs(saved_np.astype(np.int16) - ref_u8.astype(np.int16)))) <= 1

    print("pillow_example.py OK")


if __name__ == "__main__":
    main()

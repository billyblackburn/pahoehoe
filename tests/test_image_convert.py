"""Tests for M2 GPU image conversion kernels (NV12↔RGBA, formats, resize/blit)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

_ALL_USAGE = ("transfer_src", "transfer_dst", "sampled", "storage")


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _require_image_support(device):
    caps = device.external_memory_caps()
    if not (caps.get("has_vkinterop") and caps.get("external_memory_fd")):
        pytest.skip("External image handles require VK_KHR_external_memory_fd + vkinterop")


def _create_compute_image(device, width, height, format="rgba8", usage=("transfer_src", "transfer_dst", "sampled")):
    for tiling, handle_type in (("auto", "auto"), ("linear", "opaque_fd"), ("optimal", "opaque_fd")):
        if device.image_capabilities(
            width=width,
            height=height,
            format=format,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
        ).supported:
            return device.create_image(
                width, height, format=format, usage=usage, tiling=tiling, handle_type=handle_type
            )
    pytest.skip(f"No external image configuration supports format={format} usage={usage}")


def _yuv_coeffs(matrix: str):
    if matrix == "bt601":
        return 0.299, 0.587, 0.114
    return 0.2126, 0.7152, 0.0722


def _rgb_to_yuv_ref(rgb: np.ndarray, matrix: str = "bt601", range_mode: str = "full") -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    kr, kg, kb = _yuv_coeffs(matrix)
    y = kr * rgb[..., 0] + kg * rgb[..., 1] + kb * rgb[..., 2]
    cb = (rgb[..., 2] - y) / (2.0 * (1.0 - kb))
    cr = (rgb[..., 0] - y) / (2.0 * (1.0 - kr))
    if range_mode == "limited":
        y = (16.0 + 219.0 * y) / 255.0
        cb = (128.0 / 255.0) + (224.0 / 255.0) * cb
        cr = (128.0 / 255.0) + (224.0 / 255.0) * cr
    else:
        cb = (128.0 / 255.0) + cb
        cr = (128.0 / 255.0) + cr
    return np.clip(np.stack([y, cb, cr], axis=-1), 0.0, 1.0)


def _yuv_to_rgb_ref(y: np.ndarray, u: np.ndarray, v: np.ndarray, matrix: str = "bt601", range_mode: str = "full") -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    kr, kg, kb = _yuv_coeffs(matrix)
    if range_mode == "limited":
        yl = (y * 255.0 - 16.0) / 219.0
        cb = (u * 255.0 - 128.0) / 224.0
        cr = (v * 255.0 - 128.0) / 224.0
    else:
        yl = y
        cb = u - (128.0 / 255.0)
        cr = v - (128.0 / 255.0)
    r = yl + 2.0 * (1.0 - kr) * cr
    b = yl + 2.0 * (1.0 - kb) * cb
    g = (yl - kr * r - kb * b) / kg
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def _quantize_u8(x: np.ndarray) -> np.ndarray:
    return np.floor(np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _srgb_encode_ref(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-30), 1.0 / 2.4) - 0.055)


def _bilinear_ref(a: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    sh, sw, ch = a.shape
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) * sh / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) * sw / out_w - 0.5
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    y1 = np.clip(y0 + 1, 0, sh - 1)
    x1 = np.clip(x0 + 1, 0, sw - 1)
    y0c = np.clip(y0, 0, sh - 1)
    x0c = np.clip(x0, 0, sw - 1)
    return (
        a[y0c][:, x0c] * (1 - fy) * (1 - fx)
        + a[y0c][:, x1] * (1 - fy) * fx
        + a[y1][:, x0c] * fy * (1 - fx)
        + a[y1][:, x1] * fy * fx
    )


@pytest.mark.parametrize("matrix", ["bt601", "bt709"])
@pytest.mark.parametrize("range_mode", ["full", "limited"])
def test_nv12_to_rgba8_array_parity(dev, matrix, range_mode):
    _require_image_support(dev)
    rng = np.random.default_rng(21)
    w, h = 8, 6
    y = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    uv = rng.integers(0, 256, size=(h // 2, w // 2, 2), dtype=np.uint8)
    nv12 = _create_compute_image(dev, w, h, "nv12")
    try:
        nv12.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
        dev.reset_stats()
        arr = nv12.to_array(dtype=pahoe.uint8, matrix=matrix, range=range_mode)
        assert arr.shape == (h, w, 4) and arr.dtype == np.uint8
        stats = dev.stats()
        assert stats.uploads == 0 and stats.downloads == 0
        assert stats.dispatches > 0
        got = arr.to_numpy()
        yf = y.astype(np.float64) / 255.0
        uf = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1).astype(np.float64) / 255.0
        vf = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1).astype(np.float64) / 255.0
        rgb = _yuv_to_rgb_ref(yf, uf, vf, matrix, range_mode)
        exp = np.concatenate([_quantize_u8(rgb), np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        diff = np.abs(got.astype(int) - exp.astype(int))
        assert diff.max() <= 1, (matrix, range_mode, diff.max())
        np.testing.assert_array_equal(got[..., 3], 255)
        # float32 normalized conversion parity as well
        arrf = nv12.to_array(dtype=pahoe.float32, matrix=matrix, range=range_mode)
        assert arrf.shape == (h, w, 4) and arrf.dtype == np.float32
        np.testing.assert_allclose(arrf.to_numpy()[..., :3], rgb, rtol=1e-5, atol=1e-5)
        # to_numpy forwards conversion kwargs
        np.testing.assert_allclose(
            nv12.to_numpy(dtype=pahoe.float32, matrix=matrix, range=range_mode), arrf.to_numpy()
        )
        # raw plane copies still work unchanged
        np.testing.assert_array_equal(nv12.to_array(plane=0).to_numpy(), y)
        np.testing.assert_array_equal(nv12.to_numpy(plane=1), uv)
        arrf.buffer.close()
    finally:
        nv12.close()


@pytest.mark.parametrize("matrix", ["bt601", "bt709"])
@pytest.mark.parametrize("range_mode", ["full", "limited"])
def test_rgba8_to_nv12_image_parity_and_roundtrip(dev, matrix, range_mode):
    _require_image_support(dev)
    rng = np.random.default_rng(31)
    w, h = 8, 6
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    src = _create_compute_image(dev, w, h, "rgba8")
    try:
        src.from_numpy(rgba)
        dev.reset_stats()
        nv12 = src.convert("nv12", matrix=matrix, range=range_mode)
        assert nv12.format == "nv12" and (nv12.width, nv12.height) == (w, h)
        assert "sampled" in nv12.usage
        stats = dev.stats()
        assert stats.uploads == 0 and stats.downloads == 0 and stats.dispatches >= 2
        y_got = nv12.to_numpy(plane=0)
        uv_got = nv12.to_numpy(plane=1)
        assert y_got.shape == (h, w) and uv_got.shape == (h // 2, w // 2, 2)

        rgbf = rgba[..., :3].astype(np.float64) / 255.0
        yuv = _rgb_to_yuv_ref(rgbf, matrix, range_mode)
        exp_y = _quantize_u8(yuv[..., 0])
        exp_u = np.zeros((h // 2, w // 2), dtype=np.uint8)
        exp_v = np.zeros((h // 2, w // 2), dtype=np.uint8)
        for by in range(h // 2):
            for bx in range(w // 2):
                block = rgbf[2 * by : 2 * by + 2, 2 * bx : 2 * bx + 2].reshape(-1, 3).mean(axis=0)
                cuv = _rgb_to_yuv_ref(block, matrix, range_mode)
                exp_u[by, bx] = _quantize_u8(cuv[1])
                exp_v[by, bx] = _quantize_u8(cuv[2])
        assert np.abs(y_got.astype(int) - exp_y.astype(int)).max() <= 1
        assert np.abs(uv_got[..., 0].astype(int) - exp_u.astype(int)).max() <= 1
        assert np.abs(uv_got[..., 1].astype(int) - exp_v.astype(int)).max() <= 1

        # NV12 -> RGBA8 -> NV12 GPU graph roundtrip (no host transfers).
        back = nv12.convert("rgba8", matrix=matrix, range=range_mode)
        assert back.format == "rgba8"
        back_arr = back.to_numpy()
        assert back_arr.shape == (h, w, 4)
        # Flat 2x2 chroma blocks preserve color; check pipeline parity with reference.
        exp_rgb = _quantize_u8(_yuv_to_rgb_ref(
            y_got.astype(np.float64) / 255.0,
            np.repeat(np.repeat(uv_got[..., 0].astype(np.float64) / 255.0, 2, axis=0), 2, axis=1),
            np.repeat(np.repeat(uv_got[..., 1].astype(np.float64) / 255.0, 2, axis=0), 2, axis=1),
            matrix,
            range_mode,
        ))
        assert np.abs(back_arr[..., :3].astype(int) - exp_rgb.astype(int)).max() <= 1
        np.testing.assert_array_equal(back_arr[..., 3], 255)
        nv_round = back.convert("nv12", matrix=matrix, range=range_mode)
        y_round = nv_round.to_numpy(plane=0)
        uv_round = nv_round.to_numpy(plane=1)
        # Re-encoding the RGBA8 intermediate is within 1 LSB of the original NV12 planes
        # (random chroma blocks have 8-bit RGB quantization noise).
        assert np.abs(y_round.astype(int) - y_got.astype(int)).max() <= 1
        assert np.abs(uv_round.astype(int) - uv_got.astype(int)).max() <= 1
        for obj in (nv12, back, nv_round):
            obj.close()
    finally:
        src.close()


def test_nv12_roundtrip_flat_colors_bit_exact(dev):
    _require_image_support(dev)
    w, h = 8, 8
    y = np.full((h, w), 128, dtype=np.uint8)
    uv = np.zeros((h // 2, w // 2, 2), dtype=np.uint8)
    uv[..., 0] = 128
    uv[..., 1] = 128
    nv12 = _create_compute_image(dev, w, h, "nv12")
    try:
        nv12.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
        for matrix in ("bt601", "bt709"):
            rgba = nv12.convert("rgba8", matrix=matrix, range="full")
            back = rgba.convert("nv12", matrix=matrix, range="full")
            np.testing.assert_array_equal(back.to_numpy(plane=0), y)
            np.testing.assert_array_equal(back.to_numpy(plane=1), uv)
            rgba.close()
            back.close()
    finally:
        nv12.close()


def test_single_plane_format_conversions(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(41)
    w, h = 5, 4
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    src = _create_compute_image(dev, w, h, "rgba8")
    r_img = dev.create_image(w, h, format="r8")
    r_vals = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    try:
        src.from_numpy(rgba)
        r_img.from_numpy(r_vals)
        dev.reset_stats()
        # normalized float32 array conversion
        farr = src.to_array(dtype=pahoe.float32)
        assert farr.shape == (h, w, 4) and farr.dtype == np.float32
        np.testing.assert_allclose(farr.to_numpy(), rgba.astype(np.float32) / 255.0, rtol=1e-6, atol=1e-6)
        # r8 / rg8 truncation
        r8 = src.to_array(format="r8")
        assert r8.shape == (h, w) and r8.dtype == np.uint8
        np.testing.assert_array_equal(r8.to_numpy(), rgba[..., 0])
        rg8 = src.convert("rg8")
        assert rg8.format == "rg8"
        np.testing.assert_array_equal(rg8.to_numpy(), rgba[..., :2])
        # BGRA byte reorder
        bgra = src.convert("bgra8")
        arr_bgra = bgra.to_numpy()
        np.testing.assert_array_equal(arr_bgra[..., :3], rgba[..., [2, 1, 0]])
        np.testing.assert_array_equal(arr_bgra[..., 3], rgba[..., 3])
        # sRGB encode of linear rgba8 values (alpha linear)
        srgb = src.convert("rgba8_srgb")
        exp_srgb = _quantize_u8(_srgb_encode_ref(rgba[..., :3].astype(np.float64) / 255.0))
        got_srgb = srgb.to_numpy()
        assert np.abs(got_srgb[..., :3].astype(int) - exp_srgb.astype(int)).max() <= 1
        np.testing.assert_array_equal(got_srgb[..., 3], rgba[..., 3])
        # rgba16f raw half bits match numpy float16 of normalized values
        half_img = src.convert("rgba16f")
        raw16 = half_img.to_numpy()
        assert raw16.dtype == np.uint16 and raw16.shape == (h, w, 4)
        exp16 = (rgba.astype(np.float32) / 255.0).astype(np.float16).view(np.uint16)
        # float32 rounding path in GPU and NumPy float16 conversion should agree bit-for-bit
        np.testing.assert_array_equal(raw16, exp16)
        back32 = half_img.convert("rgba32f").to_numpy()
        np.testing.assert_allclose(
            back32, exp16.view(np.float16).astype(np.float32), rtol=1e-6, atol=1e-6
        )
        # r32f target from 4-channel source uses R channel
        r32 = src.convert("r32f").to_numpy()
        np.testing.assert_allclose(r32, rgba[..., 0].astype(np.float32) / 255.0, rtol=1e-6, atol=1e-6)
        # grayscale expansion r8 -> rgba8
        gray = r_img.convert("rgba8").to_numpy()
        np.testing.assert_array_equal(gray[..., 0], r_vals)
        np.testing.assert_array_equal(gray[..., 1], r_vals)
        np.testing.assert_array_equal(gray[..., 2], r_vals)
        np.testing.assert_array_equal(gray[..., 3], 255)
        # same-format conversion is an exact GPU copy preserving sRGB bytes
        srgb_copy = srgb.convert("rgba8_srgb")
        np.testing.assert_array_equal(srgb_copy.to_numpy(), got_srgb)
        stats = dev.stats()
        assert stats.uploads == 0 and stats.downloads > 0  # only explicit .to_numpy() downloads
        for obj in (rg8, bgra, srgb, half_img, r_img, srgb_copy):
            obj.close()
        for arr_out in (farr, r8):
            arr_out.buffer.close()
    finally:
        src.close()


def test_default_usage_source_temp_copy_and_zero_host_pipeline(dev):
    _require_image_support(dev)
    w, h = 8, 8
    # Images created with default usage (transfer only) have no 'sampled' usage; conversion
    # transparently stages through a GPU copy of an internal sampled image (no host transfer).
    src = dev.create_image(w, h, format="rgba8")
    nv = dev.create_image(w, h, format="nv12")
    try:
        pixels = np.zeros((h, w, 4), dtype=np.uint8)
        pixels[..., 0] = 64
        pixels[..., 1] = 128
        pixels[..., 2] = 192
        pixels[..., 3] = 255
        src.from_numpy(pixels)
        y8 = np.full((h, w), 96, dtype=np.uint8)
        uv8 = np.zeros((h // 2, w // 2, 2), dtype=np.uint8)
        uv8[..., 0] = 128
        uv8[..., 1] = 128
        nv.from_arrays([pahoe.asarray(y8, device=dev), pahoe.asarray(uv8, device=dev)])
        dev.reset_stats()
        out = src.convert("rgba32f")
        arr = out.to_array(dtype=pahoe.uint8, format="r8")
        nv12_from_src = src.convert("nv12")
        rgba_from_nv12 = nv12_from_src.to_array(dtype=pahoe.uint8)
        # Default-usage NV12 source must also convert through the internal sampled copy.
        rgba_default_nv = nv.convert("rgba8")
        assert rgba_default_nv.format == "rgba8"
        # Pipeline chaining without host roundtrip: nv12 -> rgba8 image -> rgba32f image.
        rgba_img = nv12_from_src.convert("rgba8")
        f32_img = rgba_img.convert("rgba32f")
        stats = dev.stats()
        assert stats.uploads == 0 and stats.downloads == 0
        assert stats.dispatches > 0
        np.testing.assert_allclose(out.to_numpy()[0, 0], pixels[0, 0] / 255.0, atol=1e-6)
        np.testing.assert_array_equal(arr.to_numpy(), np.full((h, w), 64, dtype=np.uint8))
        assert rgba_from_nv12.shape == (h, w, 4)
        assert np.abs(f32_img.to_numpy()[0, 0] - pixels[0, 0] / 255.0).max() <= 0.02
        for obj in (src, nv, out, nv12_from_src, rgba_img, f32_img, rgba_default_nv):
            obj.close()
        arr.buffer.close()
        rgba_from_nv12.buffer.close()
    finally:
        try:
            src.close()
            nv.close()
        except Exception:
            pass


def test_resize_blit_nearest_and_linear(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(51)
    # RGBA8 nearest upsample/downsample exact pixels
    a = rng.integers(0, 256, size=(4, 4, 4), dtype=np.uint8)
    src = _create_compute_image(dev, 4, 4, "rgba8")
    src.from_numpy(a)
    try:
        up = src.resize(8, 8, filter="nearest")
        np.testing.assert_array_equal(up.to_numpy(), np.repeat(np.repeat(a, 2, axis=0), 2, axis=1))
        down = src.convert("rgba8", width=2, height=2, filter="nearest")
        np.testing.assert_array_equal(down.to_numpy(), a[::2, ::2])
        # Linear resize parity against a clamp-to-edge bilinear reference.
        f = rng.random((4, 4, 4)).astype(np.float32)
        fsrc = _create_compute_image(dev, 4, 4, "rgba32f")
        fsrc.from_numpy(f)
        lin = fsrc.resize(7, 5, filter="linear").to_numpy()
        ref = _bilinear_ref(f, 7, 5).astype(np.float32)
        # Hardware linear filtering quantizes subtexel weights (Vulkan 8-bit minimum).
        np.testing.assert_allclose(lin, ref, rtol=3e-3, atol=3e-3)
        arr8 = src.resize(7, 5, filter="linear").to_numpy()
        ref8 = _quantize_u8(_bilinear_ref(a.astype(np.float64) / 255.0, 7, 5))
        assert np.abs(arr8.astype(int) - ref8.astype(int)).max() <= 1
        # Constant image stays constant through resize.
        const = _create_compute_image(dev, 4, 4, "rgba32f")
        cvals = np.full((4, 4, 4), [0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        const.from_numpy(cvals)
        const_small = const.resize(2, 2, filter="linear")
        np.testing.assert_allclose(
            const_small.to_numpy(), np.broadcast_to(cvals[0, 0], (2, 2, 4)), rtol=1e-6, atol=1e-6
        )
        for obj in (src, up, down, fsrc, const, const_small):
            obj.close()
    finally:
        src.close()


def test_nv12_resize_and_nv12_to_single_plane_resize(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(61)
    w, h = 16, 12
    y = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    uv = rng.integers(0, 256, size=(h // 2, w // 2, 2), dtype=np.uint8)
    nv12 = _create_compute_image(dev, w, h, "nv12")
    try:
        nv12.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
        # Direct NV12 -> NV12 nearest resize preserves top-left sampled planes.
        small = nv12.resize(8, 6, filter="nearest")
        assert small.format == "nv12" and (small.width, small.height) == (8, 6)
        np.testing.assert_array_equal(small.to_numpy(plane=0), y[::2, ::2])
        np.testing.assert_array_equal(small.to_numpy(plane=1), uv[::2, ::2])
        big = nv12.resize(32, 24, filter="nearest")
        np.testing.assert_array_equal(big.to_numpy(plane=0), np.repeat(np.repeat(y, 2, 0), 2, 1))
        np.testing.assert_array_equal(big.to_numpy(plane=1), np.repeat(np.repeat(uv, 2, 0), 2, 1))
        # Constant chroma/Y linear NV12 resize remains constant.
        cy = np.full((h, w), 100, dtype=np.uint8)
        cuv = np.zeros((h // 2, w // 2, 2), dtype=np.uint8)
        cuv[..., 0] = 128
        cuv[..., 1] = 128
        cnv = _create_compute_image(dev, w, h, "nv12")
        cnv.from_arrays([pahoe.asarray(cy, device=dev), pahoe.asarray(cuv, device=dev)])
        csmall = cnv.resize(8, 6, filter="linear")
        np.testing.assert_array_equal(csmall.to_numpy(plane=0), np.full((6, 8), 100, dtype=np.uint8))
        np.testing.assert_array_equal(csmall.to_numpy(plane=1), np.full((3, 4, 2), 128, dtype=np.uint8))
        # NV12 -> RGBA resize via to_array conversion args
        rgba_small = nv12.to_array(dtype=pahoe.uint8, width=8, height=6, filter="nearest")
        got_small = rgba_small.to_numpy()
        for oy in range(6):
            sy = (oy * h) // 6
            for ox in range(8):
                sx = (ox * w) // 8
                exp_px = _quantize_u8(_yuv_to_rgb_ref(
                    y[sy, sx] / 255.0,
                    uv[sy // 2, sx // 2, 0] / 255.0,
                    uv[sy // 2, sx // 2, 1] / 255.0,
                ))
                assert np.abs(got_small[oy, ox, :3].astype(int) - exp_px.astype(int)).max() <= 1
        for obj in (nv12, small, big, cnv, csmall):
            obj.close()
        rgba_small.buffer.close()
    finally:
        nv12.close()


def test_conversion_validation_errors(dev):
    _require_image_support(dev)
    src = _create_compute_image(dev, 8, 8, "rgba8")
    nv = _create_compute_image(dev, 8, 8, "nv12")
    try:
        with pytest.raises(ValueError, match="Unsupported image format"):
            src.convert("rgb24")
        with pytest.raises(ValueError, match="Unsupported resize filter"):
            src.resize(8, 8, filter="cubic")
        with pytest.raises(ValueError, match="Unsupported YUV matrix"):
            src.convert("nv12", matrix="bt2020")
        with pytest.raises(ValueError, match="Unsupported YUV range"):
            src.convert("nv12", range="tv")
        with pytest.raises(ValueError, match="even"):
            src.convert("nv12", width=7, height=8)
        with pytest.raises(ValueError, match="positive"):
            src.resize(0, 8)
        with pytest.raises(ValueError, match="cannot return an NV12 target"):
            src.to_array(format="nv12")
        with pytest.raises(ValueError, match="plane=0"):
            nv.to_array(plane=1, dtype=pahoe.uint8)
        with pytest.raises(ValueError, match="No 2-channel float32"):
            src.convert("rg8").to_array(dtype=pahoe.float32)
        with pytest.raises(ValueError, match="uint16 conversion is only supported"):
            src.convert("r8").to_array(dtype=pahoe.uint16)
        with pytest.raises((ValueError, NotImplementedError), match="dtype|Unsupported"):
            src.to_array(dtype=np.float16)
        src.close()
        with pytest.raises(RuntimeError, match="closed"):
            src.convert("rgba32f")
        with pytest.raises(RuntimeError, match="closed"):
            src.resize(4, 4)
    finally:
        src.close()
        nv.close()

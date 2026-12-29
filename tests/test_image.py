"""Tests for ``pahoe.Image`` M0: external 2D images, handles, and GPU copies."""

from __future__ import annotations

import fcntl
import gc
import os
import subprocess
import sys

import numpy as np
import pahoe
import pytest
from pahoe import ExternalImageHandle, Image, ImageCapabilities, ImagePlaneLayout, dlpack

pytestmark = pytest.mark.vulkan

SINGLE_PLANE_FORMATS = (
    "rgba8",
    "rgba8_srgb",
    "bgra8",
    "r8",
    "rg8",
    "rgba16f",
    "r32f",
    "rgba32f",
)
ALL_FORMATS = SINGLE_PLANE_FORMATS + ("nv12",)

_CHANNELS = {
    "rgba8": 4,
    "rgba8_srgb": 4,
    "bgra8": 4,
    "r8": 1,
    "rg8": 2,
    "rgba16f": 4,
    "r32f": 1,
    "rgba32f": 4,
}


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _require_image_support(device):
    caps = device.external_memory_caps()
    if not (caps.get("has_vkinterop") and caps.get("external_memory_fd")):
        pytest.skip("External image handles require VK_KHR_external_memory_fd + vkinterop")


def _random_plane(rng, fmt: str, width: int, height: int, plane: int = 0) -> np.ndarray:
    if fmt == "nv12":
        if plane == 0:
            return rng.integers(0, 256, size=(height, width), dtype=np.uint8)
        return rng.integers(0, 256, size=(height // 2, width // 2, 2), dtype=np.uint8)
    channels = _CHANNELS[fmt]
    shape = (height, width) if channels == 1 else (height, width, channels)
    if fmt in ("rgba8", "rgba8_srgb", "bgra8", "r8", "rg8"):
        return rng.integers(0, 256, size=shape, dtype=np.uint8)
    if fmt == "rgba16f":
        return rng.integers(0, 65536, size=shape, dtype=np.uint16)
    return rng.standard_normal(shape).astype(np.float32)


def test_public_exports_and_lazy_loading():
    assert pahoe.Image is Image
    assert pahoe.ExternalImageHandle is ExternalImageHandle
    assert pahoe.ImageCapabilities is ImageCapabilities
    assert pahoe.ImagePlaneLayout is ImagePlaneLayout

    code = (
        "import sys, pahoe; "
        "assert 'pahoe.image' not in sys.modules; "
        "assert pahoe.Image.__name__ == 'Image'; "
        "assert 'pahoe.image' in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    assert not ImageCapabilities(False)
    assert ImageCapabilities(True, True, True, "dma_buf", "drm_modifier", 7, 2)
    layout = ImagePlaneLayout(offset=0, size=64, row_pitch=32)
    with ExternalImageHandle(
        fd=-1,
        width=4,
        height=4,
        format="rgba8",
        usage=("transfer_src", "transfer_dst"),
        handle_type="dma_buf",
        tiling="drm_modifier",
        drm_modifier=7,
        allocation_size=64,
        plane_count=1,
        plane_layouts=(layout,),
        device_uuid=b"\0" * 16,
    ) as handle:
        assert handle.fd == -1
        assert handle.modifier == 7
    assert handle.close() is None
    assert handle.fd == -1


def test_capabilities_and_auto_resolution(dev):
    _require_image_support(dev)
    ext = dev.external_memory_caps()
    caps = dev.image_capabilities(width=64, height=64, format="rgba8")
    assert caps.supported and caps.exportable and caps.importable
    assert caps.handle_type in ("dma_buf", "opaque_fd")
    assert caps.tiling in ("linear", "optimal", "drm_modifier")
    if ext.get("external_memory_dma_buf") and ext.get("image_drm_format_modifier"):
        assert caps.handle_type == "dma_buf"
        assert caps.tiling == "drm_modifier"
        assert caps.drm_modifier not in (0, (1 << 64) - 1)
        assert caps.plane_count == 1
    else:
        assert caps.handle_type == "opaque_fd"
        assert not dev.image_capabilities(
            width=64, height=64, format="rgba8", tiling="drm_modifier", handle_type="dma_buf"
        ).supported

    nv12 = dev.image_capabilities(width=64, height=48, format="nv12")
    assert nv12.supported and nv12.plane_count >= 1
    if nv12.tiling == "drm_modifier":
        assert nv12.plane_count == 2
        assert not dev.image_capabilities(
            width=64,
            height=48,
            format="nv12",
            tiling="drm_modifier",
            modifier=0xDEADBEEF,
        ).supported
    with pytest.raises(ValueError, match="requires tiling"):
        dev.image_capabilities(width=64, height=48, format="nv12", modifier=12)


def test_invalid_configuration_and_validation_errors(dev):
    _require_image_support(dev)
    with pytest.raises(ValueError, match="Unsupported image format"):
        dev.create_image(8, 8, format="rgb24")
    with pytest.raises(ValueError, match="Unsupported image usage"):
        dev.create_image(8, 8, usage="vertex")
    with pytest.raises(ValueError, match="usage cannot be empty"):
        dev.create_image(8, 8, usage=())
    with pytest.raises(ValueError, match="Invalid image usage bitmask"):
        dev.create_image(8, 8, usage=0xF0)
    with pytest.raises(ValueError, match="Unsupported image tiling"):
        dev.create_image(8, 8, tiling="tiled")
    with pytest.raises(ValueError, match="Unsupported image handle_type"):
        dev.create_image(8, 8, handle_type="sync_fd")
    with pytest.raises(ValueError, match="drm_modifier/modifier requires tiling"):
        dev.create_image(8, 8, tiling="linear", modifier=5)
    with pytest.raises(ValueError, match="conflicting drm_modifier"):
        dev.create_image(8, 8, tiling="drm_modifier", drm_modifier=1, modifier=2)
    with pytest.raises(ValueError, match="non-negative"):
        dev.create_image(8, 8, tiling="drm_modifier", modifier=-1)
    with pytest.raises(RuntimeError, match="width and height must be > 0"):
        dev.create_image(0, 8)
    with pytest.raises(RuntimeError, match="NV12 image width and height must be even"):
        dev.create_image(7, 8, format="nv12")
    optimal_dma = dev.image_capabilities(
        width=8, height=8, format="rgba8", tiling="optimal", handle_type="dma_buf"
    )
    if not optimal_dma.supported:
        with pytest.raises(RuntimeError, match="no supported external image configuration"):
            dev.create_image(8, 8, tiling="optimal", handle_type="dma_buf")

    with dev.create_image(8, 8, format="rgba8", tiling="linear") as img:
        with pytest.raises(ValueError, match="single-plane"):
            img.to_array(plane=1)
        with pytest.raises(ValueError, match="shape"):
            img.from_numpy(np.zeros((8, 8), dtype=np.uint8))
        with pytest.raises(ValueError, match="dtype"):
            img.from_numpy(np.zeros((8, 8, 4), dtype=np.float32))
        with pytest.raises(TypeError, match="pahoe.Array"):
            img.from_array(dev.from_numpy(np.zeros((8, 8, 4), dtype=np.uint8)))
        with pytest.raises(TypeError, match="pahoe.Buffer"):
            img.from_buffer(object())
        with pytest.raises(ValueError, match="exceeds buffer size"):
            img.from_buffer(dev.buffer((16,), np.uint8))
        with pytest.raises(ValueError, match="buffer_offset 1 must be a multiple of 4 bytes"):
            img.from_buffer(dev.buffer((256,), np.uint8), buffer_offset=1)
        with pytest.raises(ValueError, match="buffer_offset 2 must be a multiple of 4 bytes"):
            img.to_buffer(buffer=dev.buffer((256,), np.uint8), buffer_offset=2)
        with pytest.raises(ValueError, match="buffer_offset must be non-negative"):
            img.from_buffer(dev.buffer((256,), np.uint8), buffer_offset=-4)
        with pytest.raises(ValueError, match="requires an explicit buffer"):
            img.to_buffer(buffer_offset=4)
        arr = pahoe.asarray(np.zeros((8, 8, 4), dtype=np.uint8), device=dev)
        with pytest.raises(ValueError, match="does not match"):
            img.from_array(pahoe.asarray(np.zeros((8, 9, 4), dtype=np.uint8), device=dev))
        with pytest.raises(ValueError, match="dtype"):
            img.from_array(pahoe.asarray(np.zeros((8, 8, 4), dtype=np.uint8).astype(np.float32), device=dev))
        b = img.to_buffer()
        assert b.nbytes == 8 * 8 * 4
        b.upload(np.full((8, 8, 4), 3, dtype=np.uint8))
        img.from_buffer(b)
        np.testing.assert_array_equal(img.to_numpy(), np.full((8, 8, 4), 3, dtype=np.uint8))
        del arr

    # usage enforcement + closed handles
    src_only = dev.create_image(8, 8, format="rgba8", usage="transfer_src", tiling="linear")
    with pytest.raises(RuntimeError, match="transfer_dst"):
        src_only.from_buffer(dev.buffer((8 * 8 * 4,), np.uint8))
    dst_only = dev.create_image(8, 8, format="rgba8", usage="transfer_dst", tiling="linear")
    with pytest.raises(RuntimeError, match="transfer_src"):
        dst_only.to_array()
    src_only.close()
    dst_only.close()
    with pytest.raises(RuntimeError, match="closed"):
        src_only.to_array()

    # raw FD import requires complete metadata
    with dev.create_image(8, 8, format="rgba8", tiling="linear") as img:
        handle = img.export_image()
        with pytest.raises(ValueError, match="requires width="):
            dev.import_image(handle.fd, width=8, height=8)
        with pytest.raises(ValueError, match="explicit tiling"):
            dev.import_image(handle.fd, width=8, height=8, format="rgba8")
        with pytest.raises(ValueError, match="explicit tiling"):
            dev.import_image(handle.fd, width=8, height=8, format="rgba8", tiling="auto")
        handle.close()
        with pytest.raises(ValueError, match="closed"):
            dev.import_image(handle)


def test_format_roundtrip_and_zero_host_transfer_copies(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(1234)
    for fmt in ALL_FORMATS:
        height, width = 24, 32
        with dev.create_image(width, height, format=fmt) as img:
            assert img.width == width and img.height == height
            assert img.format == fmt
            expected = _random_plane(rng, fmt, width, height, 0)
            arrays = {0: pahoe.asarray(expected, device=dev)}
            img.from_array(arrays[0], plane=0)
            np.testing.assert_array_equal(img.to_array(plane=0).to_numpy(), expected)
            np.testing.assert_array_equal(img.to_numpy(plane=0), expected)
            assert "Image" in img.summary()

            dev.reset_stats()
            gpu_out = img.to_array(plane=0)
            gpu_copy = dev.create_image(width, height, format=fmt)
            gpu_copy.from_array(gpu_out, plane=0)
            gpu_bytes = gpu_copy.to_buffer(plane=0)
            gpu_back = dev.create_image(width, height, format=fmt)
            gpu_back.from_buffer(gpu_bytes, plane=0)
            stats = dev.stats()
            assert stats.uploads == 0 and stats.downloads == 0
            assert stats.upload_bytes == 0 and stats.download_bytes == 0
            np.testing.assert_array_equal(gpu_back.to_numpy(plane=0), expected)
            np.testing.assert_array_equal(gpu_bytes.to_bytes(), expected.tobytes())
            gpu_back.close()
            gpu_copy.close()

            dev.reset_stats()
            nbytes = int(expected.nbytes)
            buf = dev.buffer((nbytes + 16,), np.uint8)
            img.to_buffer(plane=0, buffer=buf, buffer_offset=16)
            assert buf.to_bytes()[16 : 16 + nbytes] == expected.tobytes()
            img.from_buffer(buf, plane=0, buffer_offset=16)
            np.testing.assert_array_equal(img.to_numpy(plane=0), expected)
            stats = dev.stats()
            # to_bytes/from_numpy count as explicit downloads; GPU copies do not.
            assert stats.uploads == 0
            assert stats.downloads >= 2 and stats.download_bytes >= 2 * nbytes

            dev.reset_stats()
            img.from_numpy(expected, plane=0)
            assert dev.stats().uploads == 1 and dev.stats().upload_bytes == nbytes
            np.testing.assert_array_equal(img.to_numpy(plane=0), expected)

    # NV12 multi-plane parity + GPU-only helpers
    height, width = 24, 32
    with dev.create_image(width, height, format="nv12") as img:
        assert img.plane_count == 2
        assert img.plane_nbytes(0) == width * height
        assert img.plane_nbytes(1) == width * height // 2
        assert img.nbytes == width * height * 3 // 2
        y = _random_plane(rng, "nv12", width, height, 0)
        uv = _random_plane(rng, "nv12", width, height, 1)
        img.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
        dev.reset_stats()
        outs = img.to_arrays()
        assert len(outs) == 2 and dev.stats().downloads == 0
        np.testing.assert_array_equal(outs[0].to_numpy(), y)
        np.testing.assert_array_equal(outs[1].to_numpy(), uv)
        buffers = img.to_buffers()
        assert [b.nbytes for b in buffers] == [width * height, width * height // 2]
        assert dev.stats().uploads == 0
        with dev.create_image(width, height, format="nv12") as other:
            other.from_buffers(buffers)
            np.testing.assert_array_equal(other.to_numpy(plane=0), y)
            np.testing.assert_array_equal(other.to_numpy(plane=1), uv)
        with pytest.raises(ValueError, match="expected 2 arrays"):
            img.from_arrays([outs[0]])
        with pytest.raises(ValueError, match="expected 2 buffers"):
            img.from_buffers([buffers[0]])


def test_export_import_handles_and_fd_ownership(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(7)
    ext = dev.external_memory_caps()
    info = dev.info()
    # Mesa 25.2.8 RADV GFX1201 (RDNA 4) miscomputes surface tiling/pitch metadata
    # in radv_BindImageMemory when importing a dedicated OPAQUE_FD image with
    # VK_IMAGE_TILING_LINEAR (reinterpreting it as GFX12 micro-tiled). Linear
    # external images work bit-for-bit via DMA_BUF + DRM_FORMAT_MOD_LINEAR (0).
    is_radv_gfx12_mesa25 = "RADV GFX12" in info.name and "Mesa 25." in info.driver_info
    scenarios = [("auto", "auto", None)]
    if not is_radv_gfx12_mesa25:
        scenarios.append(("linear", "opaque_fd", None))
    scenarios.append(("optimal", "opaque_fd", None))
    if ext.get("external_memory_dma_buf"):
        scenarios.append(("drm_modifier", "auto", None))
        if ext.get("image_drm_format_modifier"):
            scenarios.append(("drm_modifier", "dma_buf", 0))
    for tiling, handle_type, modifier in scenarios:
        if not dev.image_capabilities(
            width=32, height=24, format="rgba8", tiling=tiling, handle_type=handle_type, modifier=modifier
        ).supported:
            continue
        with dev.create_image(
            32, 24, format="rgba8", tiling=tiling, handle_type=handle_type, modifier=modifier
        ) as img:
            pixels = _random_plane(rng, "rgba8", 32, 24)
            img.from_numpy(pixels)
            handle = img.export_image()
            assert handle.fd >= 0
            assert fcntl.fcntl(handle.fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
            assert handle.width == 32 and handle.height == 24 and handle.format == "rgba8"
            assert handle.modifier == handle.drm_modifier == img.modifier == img.drm_modifier
            assert len(handle.device_uuid) == 16
            assert handle.allocation_size >= 32 * 24 * 4
            if handle.tiling == "optimal":
                assert handle.plane_count == 0 and handle.plane_layouts == ()
                assert img.plane_layouts == ()
            else:
                assert handle.plane_count == 1 and len(handle.plane_layouts) == 1
                assert handle.plane_layouts[0].size > 0
                assert handle.plane_layouts[0].row_pitch >= 32 * 4
            if handle.handle_type == "dma_buf":
                with pytest.raises(RuntimeError, match="handle type"):
                    img.export_image(handle_type="opaque_fd")

            # Import via value handle; caller can close handle without invalidating the image.
            imported = dev.import_image(handle)
            handle.close()
            assert handle.fd == -1 and handle.close() is None
            np.testing.assert_array_equal(imported.to_numpy(), pixels)
            imported.close()

            # Raw fd import keeps caller ownership and duplicates FD_CLOEXEC internally.
            handle2 = img.export_image()
            raw = dev.import_image(
                handle2.fd,
                width=handle2.width,
                height=handle2.height,
                format=handle2.format,
                usage=handle2.usage,
                tiling=handle2.tiling,
                handle_type=handle2.handle_type,
                modifier=handle2.modifier,
                plane_layouts=handle2.plane_layouts,
            )
            handle2.close()
            np.testing.assert_array_equal(raw.to_numpy(), pixels)
            raw.close()

            # Cross logical device import on the same physical GPU.
            with pahoe.Device(0) as dev_b:
                handle3 = img.export_image()
                imported_b = dev_b.import_image(handle3)
                handle3.close()
                np.testing.assert_array_equal(imported_b.to_numpy(), pixels)
                modified = pixels ^ np.uint8(0x5A)
                imported_b.from_numpy(modified)
                # Import is zero-copy: A observes writes made through B's shared image.
                np.testing.assert_array_equal(img.to_numpy(), modified)
                renewed = dev.import_image(imported_b.export_image())
                np.testing.assert_array_equal(renewed.to_numpy(), modified)
                renewed.close()
                imported_b.close()

    # Selected handle type must match the image's resolved external handle type.
    with dev.create_image(16, 16, format="rgba8", tiling="linear", handle_type="opaque_fd") as img:
        with pytest.raises(RuntimeError, match="handle type"):
            img.export_image(handle_type="dma_buf")


def test_nv12_multplane_external_handles(dev):
    _require_image_support(dev)
    rng = np.random.default_rng(99)
    width, height = 32, 24
    ext = dev.external_memory_caps()
    scenarios = [("auto", "auto"), ("linear", "opaque_fd"), ("optimal", "opaque_fd")]
    if ext.get("external_memory_dma_buf"):
        scenarios += [("linear", "dma_buf"), ("drm_modifier", "auto"), ("drm_modifier", "dma_buf")]
    tested = 0
    for tiling, handle_type in scenarios:
        caps = dev.image_capabilities(
            width=width, height=height, format="nv12", tiling=tiling, handle_type=handle_type
        )
        if not caps.supported:
            continue
        tested += 1
        with dev.create_image(width, height, format="nv12", tiling=tiling, handle_type=handle_type) as img:
            y = _random_plane(rng, "nv12", width, height, 0)
            uv = _random_plane(rng, "nv12", width, height, 1)
            expected = [y, uv]
            img.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
            for plane in range(2):
                np.testing.assert_array_equal(img.to_numpy(plane=plane), expected[plane])

            handle = img.export_image()
            assert handle.format == "nv12"
            if handle.tiling == "drm_modifier":
                assert handle.handle_type == "dma_buf"
                assert handle.drm_modifier != 0
                assert handle.plane_count >= 1
                assert len(handle.plane_layouts) == handle.plane_count
                assert handle.plane_layouts == img.plane_layouts
                if handle.plane_count == 2:
                    assert handle.plane_layouts[0].offset != handle.plane_layouts[1].offset
                    assert handle.plane_layouts[0].row_pitch >= width
                    assert handle.plane_layouts[1].row_pitch >= width
                    with pytest.raises(RuntimeError):
                        dev.import_image(
                            handle.fd,
                            width=width,
                            height=height,
                            format="nv12",
                            usage=handle.usage,
                            tiling="drm_modifier",
                            handle_type=handle.handle_type,
                            drm_modifier=handle.drm_modifier,
                            plane_layouts=(),
                        )
                imported = dev.import_image(handle)
                for plane in range(2):
                    np.testing.assert_array_equal(imported.to_numpy(plane=plane), expected[plane])
                imported.close()
                raw = dev.import_image(
                    handle.fd,
                    width=width,
                    height=height,
                    format="nv12",
                    usage=handle.usage,
                    tiling="drm_modifier",
                    handle_type=handle.handle_type,
                    drm_modifier=handle.drm_modifier,
                    plane_layouts=handle.plane_layouts,
                )
                for plane in range(2):
                    np.testing.assert_array_equal(raw.to_numpy(plane=plane), expected[plane])
                raw.close()
                with pytest.raises(ValueError, match="explicit drm_modifier"):
                    dev.import_image(
                        handle.fd,
                        width=width,
                        height=height,
                        format="nv12",
                        tiling="drm_modifier",
                        handle_type=handle.handle_type,
                        plane_layouts=handle.plane_layouts,
                    )
            elif handle.tiling == "linear":
                assert handle.plane_count == 2
                assert handle.plane_layouts == img.plane_layouts
                assert len(handle.plane_layouts) == 2
                imported = dev.import_image(handle)
                for plane in range(2):
                    np.testing.assert_array_equal(imported.to_numpy(plane=plane), expected[plane])
                imported.close()
            else:
                assert handle.plane_count == 0 and handle.plane_layouts == ()
                imported = dev.import_image(handle)
                for plane in range(2):
                    np.testing.assert_array_equal(imported.to_numpy(plane=plane), expected[plane])
                imported.close()
            handle.close()
    assert tested >= 2


def test_nv12_odd_dimensions_and_uuid_mismatch(dev):
    _require_image_support(dev)
    with pytest.raises(RuntimeError, match="NV12 image width and height must be even"):
        dev.create_image(31, 24, format="nv12")
    with dev.create_image(16, 12, format="nv12") as img:
        with pytest.raises(ValueError, match="does not match nv12 plane shape"):
            img.from_numpy(np.zeros((12, 15), dtype=np.uint8), plane=0)
        with pytest.raises(ValueError, match="NV12 has 2 planes"):
            img.from_numpy(np.zeros((12, 16), dtype=np.uint8), plane=2)

    target_uuid = bytes(dev.external_memory_caps().get("device_uuid", b""))
    if len(target_uuid) != 16 or target_uuid == b"\0" * 16:
        pytest.skip("Device does not report a non-zero physical device UUID")
    with dev.create_image(8, 8, format="rgba8", tiling="linear") as img:
        real = img.export_image()
        dup_fd = os.dup(real.fd)
        bad = ExternalImageHandle(
            fd=dup_fd,
            width=real.width,
            height=real.height,
            format=real.format,
            usage=real.usage,
            handle_type=real.handle_type,
            tiling=real.tiling,
            drm_modifier=real.drm_modifier,
            allocation_size=real.allocation_size,
            plane_count=real.plane_count,
            plane_layouts=real.plane_layouts,
            device_uuid=b"\x11" * 16,
        )
        try:
            with pytest.raises(ValueError, match="different Vulkan device"):
                dev.import_image(bad)
        finally:
            bad.close()
            real.close()


def test_external_semaphore_sync_handoff(dev):
    _require_image_support(dev)
    caps = dlpack.capabilities(dev)
    if not caps.semaphore_sync_fd:
        pytest.skip("External SYNC_FD semaphores not supported on this device")
    rng = np.random.default_rng(2026)
    pixels = _random_plane(rng, "rgba8", 32, 24)
    with pahoe.Device(0) as dev_b:
        with (
            dev.create_image(32, 24, format="rgba8") as img_a,
            dlpack.export_semaphore(dev, handle_type="sync_fd") as sem_a,
            dlpack.export_semaphore(dev_b, handle_type="sync_fd") as sem_b,
            dlpack.import_semaphore(-1, device=dev_b, handle_type="sync_fd") as wait_b,
            dlpack.import_semaphore(-1, device=dev, handle_type="sync_fd") as wait_a,
        ):
            img_a.from_numpy(pixels)
            handle = img_a.export_image()
            try:
                with dev_b.import_image(handle) as img_b:
                    # Producer A signals SYNC_FD after writing; consumer B waits explicitly.
                    dev.flush_sync(signal_sem=sem_a)
                    fd_ab = sem_a.export_sync_fd()
                    try:
                        wait_b.import_sync_fd(fd_ab)
                    finally:
                        if fd_ab >= 0:
                            os.close(fd_ab)
                    dev_b.flush_sync(wait_sem=wait_b)
                    np.testing.assert_array_equal(img_b.to_numpy(), pixels)

                    # Consumer B writes and hands the frame back to A.
                    updated = pixels ^ np.uint8(0xA5)
                    img_b.from_numpy(updated)
                    dev_b.flush_sync(signal_sem=sem_b)
                    fd_ba = sem_b.export_sync_fd()
                    try:
                        wait_a.import_sync_fd(fd_ba)
                    finally:
                        if fd_ba >= 0:
                            os.close(fd_ba)
                    dev.flush_sync(wait_sem=wait_a)
                    np.testing.assert_array_equal(img_a.to_numpy(), updated)
            finally:
                handle.close()


def test_device_close_closes_live_images(dev):
    _require_image_support(dev)
    with pahoe.Device(0) as temp_dev:
        img = temp_dev.create_image(8, 8, format="rgba8", tiling="linear")
        arr = pahoe.asarray(np.ones((8, 8, 4), dtype=np.uint8), device=temp_dev)
        img.from_array(arr)
        assert img.to_array().to_numpy().shape == (8, 8, 4)
        temp_dev.close()
        assert img._ptr == 0
        with pytest.raises(RuntimeError, match="closed"):
            img.to_array()
    # Keep a graceful __del__ path without explicit close.
    img2 = dev.create_image(8, 8, format="rgba8", tiling="linear")
    del img2
    gc.collect()

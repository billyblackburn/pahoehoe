"""DLPack & vkshare protocol conformance tests (CPU-staged default + kDLVulkan GPU path)."""

from __future__ import annotations

import gc
import os

import numpy as np
import pahoe
import pytest
from pahoe import dlpack

pytestmark = pytest.mark.vulkan


def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_dlpack_device_reports_cpu_staging(dev):
    x = pahoe.asarray([1.0, 2.0, 3.0], dtype=np.float32, device=dev)
    assert x.__dlpack_device__() == (dlpack.DLPACK_DEVICE_CPU, 0)
    assert x.__dlpack_device__() == (1, 0)
    assert dlpack.DLPACK_DEVICE_VULKAN == 7


def test_dlpack_roundtrip_pahoe_to_numpy(dev):
    for src in (
        np.array([[1.5, -2.25], [3.0, 4.75]], dtype=np.float32),
        np.array([10, -20, 30, 40], dtype=np.int32),
        np.array([True, False, True], dtype=np.bool_),
        np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64),
    ):
        gpu_arr = pahoe.asarray(src, device=dev)
        back = np.from_dlpack(gpu_arr)
        assert isinstance(back, np.ndarray)
        assert back.shape == src.shape
        assert back.dtype == src.dtype
        np.testing.assert_array_equal(back, src)


def test_dlpack_import_numpy_and_copy_semantics(dev):
    src = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    gpu_arr = pahoe.from_dlpack(src, device=dev)
    assert isinstance(gpu_arr, pahoe.Array)
    np.testing.assert_array_equal(gpu_arr.to_numpy(), src)

    # copy=True must produce a distinct GPU buffer; default may alias a pahoe.Array source.
    copied = pahoe.from_dlpack(gpu_arr, copy=True, device=dev)
    assert isinstance(copied, pahoe.Array) and copied.buffer is not gpu_arr.buffer
    np.testing.assert_array_equal(copied.to_numpy(), src)

    same = pahoe.from_dlpack(gpu_arr, device=dev)
    assert same.buffer is gpu_arr.buffer


def test_dlpack_rejects_unsupported_target_device(dev):
    x = pahoe.asarray([1.0, 2.0], device=dev)
    with pytest.raises(BufferError, match="CPU dl_device"):
        x.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="device index"):
        x.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, 99))


def test_dlpack_capabilities_are_honest(dev):
    caps = dlpack.capabilities(dev)
    assert caps.cpu_staged_export is True
    assert isinstance(caps.vulkan_device_export, bool)
    assert isinstance(caps.vulkan_external_memory, bool)
    assert isinstance(caps.opaque_fd_buffer, bool)
    assert isinstance(caps.dma_buf_buffer, bool)
    assert isinstance(caps.external_semaphore_fd, bool)
    assert isinstance(caps.timeline_semaphore, bool)
    assert isinstance(caps.native_hooks, tuple)
    assert set(caps.native_hooks) == {
        "pahoe_buf_export_vulkan_dlpack",
        "pahoe_buf_import_vulkan_dlpack",
    }
    assert len(caps.device_uuid) == 16
    assert caps.vulkan_device_export == caps.vulkan_external_memory
    if caps.vulkan_external_memory:
        assert caps.opaque_fd_buffer or caps.dma_buf_buffer
        assert caps.default_handle_type in ("opaque_fd", "dma_buf")
    else:
        assert caps.default_handle_type is None
        x = pahoe.asarray([1.0, 2.0], device=dev)
        with pytest.raises(NotImplementedError, match="Vulkan GPU DLPack"):
            dlpack.export_vulkan_dlpack(x)
        with pytest.raises(NotImplementedError, match="Vulkan GPU DLPack"):
            dlpack.import_vulkan_dlpack(object(), device=dev)


def test_vulkan_dlpack_roundtrip_v1_and_legacy(dev):
    caps = dlpack.capabilities(dev)
    if not caps.vulkan_external_memory:
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    cases = [
        np.array([[1.5, -2.25, 3.0, 4.75], [5.0, -6.5, 7.25, 8.0]], dtype=np.float32),
        np.array([10, -20, 30, 40, -50], dtype=np.int32),
        np.array([1, -2, 3000000000000], dtype=np.int64),
        np.array([0, 1, 127, 255], dtype=np.uint8),
        np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64),
        np.array(42.5, dtype=np.float32),  # 0-D scalar
        np.empty((0, 4), dtype=np.float32),  # empty array
    ]
    if dev.info().has_float64:
        cases.append(np.array([1.23456789012345, -9.87654321098765], dtype=np.float64))

    with pahoe.Device(0) as dev_b:
        for max_ver in ((1, 0), (0, 8)):
            for src in cases:
                x = pahoe.asarray(src, dtype=src.dtype, device=dev)
                dev.reset_stats()
                dev_b.reset_stats()

                cap = (
                    x.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev.index), max_version=max_ver)
                    if max_ver >= (1, 0)
                    else dlpack.export_vulkan_dlpack(x, max_version=max_ver)
                )
                assert type(cap).__name__ == "PyCapsule"
                imported = dlpack.import_vulkan_dlpack(cap, device=dev_b)

                # Zero host transfers between dev and dev_b.
                assert dev.stats().downloads == 0
                assert dev_b.stats().uploads == 0
                assert imported.device is dev_b
                assert imported.shape == src.shape
                assert imported.dtype == src.dtype
                assert imported.buffer.is_external is True
                np.testing.assert_array_equal(imported.to_numpy(), src)


def test_vulkan_dlpack_true_zero_copy_aliasing_and_copy_flags(dev):
    if not dlpack.vulkan_dlpack_supported(dev):
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    kern_src = """
    [[vk::binding(0, 0)]] RWStructuredBuffer<float> buf;
    struct P { uint n; float add; };
    [[vk::push_constant]] ConstantBuffer<P> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void bump(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) buf[tid.x] += pc.add;
    }
    """
    with pahoe.Device(0) as dev_b:
        # Non-shareable pooled buffer rejects copy=False loudly.
        regular = pahoe.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32, device=dev)
        assert regular.buffer.is_external is False
        with pytest.raises(BufferError, match="copy=False"):
            dlpack.export_vulkan_dlpack(regular, copy=False)
        with pytest.raises(BufferError, match="copy=False"):
            regular.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev.index), copy=False)

        # Shareable buffer supports copy=False and aliases the exact same GPU memory.
        shared = dlpack.empty_shareable((4,), np.float32, device=dev)
        assert shared.buffer.is_external is True
        shared.buffer.upload(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

        dev.reset_stats()
        dev_b.reset_stats()
        cap_alias = dlpack.export_vulkan_dlpack(shared, copy=False)
        alias_b = dlpack.import_vulkan_dlpack(cap_alias, device=dev_b)
        assert dev.stats().downloads == 0
        assert dev_b.stats().uploads == 0

        # Mutate via Slang compute shader on dev_b and observe directly on dev.
        kern_b = pahoe.compile_kernel(kern_src, device=dev_b)
        kern_b(buf=alias_b, add=10.0)
        dev_b.sync()
        np.testing.assert_allclose(shared.to_numpy(), [11.0, 12.0, 13.0, 14.0])

        # copy=True on a shareable buffer produces an independent snapshot.
        cap_snap = dlpack.export_vulkan_dlpack(shared, copy=True)
        snap_b = dlpack.import_vulkan_dlpack(cap_snap, device=dev_b)
        kern_b(buf=snap_b, add=100.0)
        dev_b.sync()
        np.testing.assert_allclose(snap_b.to_numpy(), [111.0, 112.0, 113.0, 114.0])
        np.testing.assert_allclose(shared.to_numpy(), [11.0, 12.0, 13.0, 14.0])


def test_vulkan_dlpack_lifetime_fd_hygiene_and_errors(dev):
    if not dlpack.vulkan_dlpack_supported(dev):
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    src = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.6], dtype=np.float32)

    # Capsule stays valid even after source array AND source Device are closed.
    dev_tmp = pahoe.Device(0)
    x = pahoe.asarray(src, device=dev_tmp)
    cap = dlpack.export_vulkan_dlpack(x)
    del x
    gc.collect()
    dev_tmp.close()

    imported = dlpack.import_vulkan_dlpack(cap, device=dev)
    np.testing.assert_array_equal(imported.to_numpy(), src)

    # Double consumption raises BufferError.
    with pytest.raises(BufferError, match="already been consumed"):
        dlpack.import_vulkan_dlpack(cap, device=dev)

    # Dropping unconsumed capsules must leak zero file descriptors.
    y = pahoe.asarray(src, device=dev)
    gc.collect()
    before_fds = _fd_count()
    for _ in range(50):
        c = dlpack.export_vulkan_dlpack(y)
        del c
    gc.collect()
    after_fds = _fd_count()
    assert after_fds == before_fds, f"FD leak detected: before={before_fds}, after={after_fds}"

    # bool_ is rejected loudly due to 32-bit SSBO storage vs 8-bit kDLBool.
    b = pahoe.asarray([True, False], dtype=np.bool_, device=dev)
    with pytest.raises(NotImplementedError, match="bool_"):
        dlpack.export_vulkan_dlpack(b)


def test_from_dlpack_cross_device_zero_cpu_transfers(dev):
    if not dlpack.vulkan_dlpack_supported(dev):
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    src = np.arange(16, dtype=np.float32).reshape(4, 4)
    with pahoe.Device(0) as dev_b:
        x = pahoe.asarray(src, device=dev)
        dev.reset_stats()
        dev_b.reset_stats()
        y = pahoe.from_dlpack(x, device=dev_b)
        assert dev.stats().downloads == 0
        assert dev_b.stats().uploads == 0
        assert y.device is dev_b
        np.testing.assert_array_equal(y.to_numpy(), src)


def test_external_buffer_export_import_opaque_and_dmabuf(dev):
    caps = dlpack.capabilities(dev)
    if not caps.vulkan_external_memory:
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    src = np.linspace(-5.0, 5.0, 32, dtype=np.float32)
    x = pahoe.asarray(src, device=dev)
    handle_types = []
    if caps.opaque_fd_buffer:
        handle_types.append("opaque_fd")
    if caps.dma_buf_buffer:
        handle_types.append("dma_buf")
    assert handle_types

    with pahoe.Device(0) as dev_b:
        for ht in handle_types:
            with dlpack.export_external_buffer(x, handle_type=ht) as ext:
                assert ext.fd >= 0
                assert ext.handle_type == ht
                assert ext.is_copied is True
                assert ext.allocation_size >= ext.size == src.nbytes

                # Import via ExternalBufferHandle.
                arr_b = dlpack.import_external_buffer(ext, device=dev_b)
                np.testing.assert_array_equal(arr_b.to_numpy(), src)

                # Import via raw FD (caller keeps ownership of ext.fd).
                arr_raw = dlpack.import_external_buffer(
                    ext.fd,
                    src.shape,
                    src.dtype,
                    device=dev_b,
                    handle_type=ht,
                )
                np.testing.assert_array_equal(arr_raw.to_numpy(), src)


def test_external_timeline_semaphore_gpu_ping_pong(dev):
    caps = dlpack.capabilities(dev)
    if not (caps.vulkan_external_memory and caps.external_semaphore_fd and caps.timeline_semaphore):
        pytest.skip("External OPAQUE_FD timeline semaphores not supported on this device")

    kern_src = """
    [[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
    struct P { uint n; uint mult; uint add; };
    [[vk::push_constant]] ConstantBuffer<P> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void affine(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
    }
    """
    n = 16
    init = np.arange(n, dtype=np.uint32)
    with pahoe.Device(0) as dev_b:
        shared_a = dlpack.empty_shareable((n,), np.uint32, device=dev)
        shared_a.buffer.upload(init)
        cap = dlpack.export_vulkan_dlpack(shared_a, copy=False)
        shared_b = dlpack.import_vulkan_dlpack(cap, device=dev_b)

        with dlpack.export_semaphore(dev, timeline=True, initial_value=0) as sem_a:
            with dlpack.import_semaphore(sem_a.fd, device=dev_b, timeline=True) as sem_b:
                kern_a = pahoe.compile_kernel(kern_src, device=dev)
                kern_b = pahoe.compile_kernel(kern_src, device=dev_b)

                # Pass 1 (dev): x -> 2*x + 1, signal timeline=1
                kern_a(buf=shared_a, mult=2, add=1)
                dev.flush_sync(signal_sem=sem_a, signal_value=1)

                # Pass 2 (dev_b): wait timeline=1, x -> 3*x + 5, signal timeline=2
                kern_b(buf=shared_b, mult=3, add=5)
                dev_b.flush_sync(wait_sem=sem_b, wait_value=1, signal_sem=sem_b, signal_value=2)

                # Pass 3 (dev): wait timeline=2, x -> x + 100
                kern_a(buf=shared_a, mult=1, add=100)
                dev.flush_sync(wait_sem=sem_a, wait_value=2)

                expected = (init * np.uint32(2) + np.uint32(1)) * np.uint32(3) + np.uint32(5) + np.uint32(100)
                np.testing.assert_array_equal(shared_a.to_numpy(), expected)

"""DLPack & vkinterop protocol conformance tests (CPU-staged default + kDLVulkan GPU path)."""

from __future__ import annotations

import fcntl
import gc
import os
import select
import subprocess
import sys
from pathlib import Path

import numpy as np
import pahoe
import pytest
from pahoe import dlpack

pytestmark = pytest.mark.vulkan


def _fd_count() -> int:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(fd_dir))
        except OSError:
            continue
    raise RuntimeError("cannot count open file descriptors: neither /proc/self/fd nor /dev/fd is available")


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
    assert isinstance(caps.opaque_fd_buffer_export, bool)
    assert isinstance(caps.opaque_fd_buffer_import, bool)
    assert isinstance(caps.dma_buf_buffer_export, bool)
    assert isinstance(caps.dma_buf_buffer_import, bool)
    assert isinstance(caps.semaphore_opaque_fd, bool)
    assert isinstance(caps.semaphore_opaque_fd_export, bool)
    assert isinstance(caps.semaphore_opaque_fd_import, bool)
    assert isinstance(caps.semaphore_sync_fd, bool)
    assert isinstance(caps.semaphore_sync_fd_export, bool)
    assert isinstance(caps.semaphore_sync_fd_import, bool)
    assert isinstance(caps.image_drm_format_modifier, bool)
    assert isinstance(caps.supported_buffer_handles, tuple)
    assert isinstance(caps.supported_semaphore_handles, tuple)
    assert caps.opaque_fd_buffer == (caps.opaque_fd_buffer_export and caps.opaque_fd_buffer_import)
    assert caps.dma_buf_buffer == (caps.dma_buf_buffer_export and caps.dma_buf_buffer_import)
    assert caps.semaphore_opaque_fd == (caps.semaphore_opaque_fd_export and caps.semaphore_opaque_fd_import)
    assert caps.semaphore_sync_fd == (caps.semaphore_sync_fd_export and caps.semaphore_sync_fd_import)
    assert caps.external_semaphore_fd == (caps.semaphore_opaque_fd or caps.semaphore_sync_fd)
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
    if not (caps.vulkan_external_memory and caps.semaphore_opaque_fd and caps.timeline_semaphore):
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


def test_external_sync_fd_semaphore_ping_pong_and_reuse(dev):
    caps = dlpack.capabilities(dev)
    if not (caps.vulkan_external_memory and caps.semaphore_sync_fd):
        pytest.skip("External SYNC_FD binary semaphores not supported on this device")

    # Reject invalid timeline / handle_type / fd combinations loudly.
    with pytest.raises(ValueError, match="binary"):
        dlpack.export_semaphore(dev, timeline=True, handle_type="sync_fd")
    with pytest.raises(ValueError, match="binary"):
        dlpack.import_semaphore(-1, device=dev, timeline=True, handle_type="sync_fd")
    with pytest.raises(ValueError, match="handle_type"):
        dlpack.export_semaphore(dev, handle_type="dma_buf")
    if caps.semaphore_opaque_fd:
        with dlpack.export_semaphore(dev, timeline=False, handle_type="opaque_fd") as op_sem:
            with pytest.raises(ValueError, match="sync_fd"):
                op_sem.export_sync_fd()
        with dlpack.export_semaphore(dev, timeline=True, handle_type="opaque_fd") as tl_sem:
            with pytest.raises(ValueError, match="binary"):
                tl_sem.import_sync_fd(-1)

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
        kern_a = pahoe.compile_kernel(kern_src, device=dev)
        kern_b = pahoe.compile_kernel(kern_src, device=dev_b)

        # Verify fd == -1 already-signaled import via both entry points and reject fd < -1.
        with dlpack.import_semaphore(-1, device=dev_b, handle_type="sync_fd") as sig_sem:
            assert sig_sem.handle_type == "sync_fd"
            assert sig_sem.timeline is False
            assert sig_sem.fd == -1
            dev_b.flush_sync(wait_sem=sig_sem)
            sig_sem.import_sync_fd(-1)
            dev_b.flush_sync(wait_sem=sig_sem)
            with pytest.raises(ValueError, match="SYNC_FD fd"):
                sig_sem.import_sync_fd(-2)

        gc.collect()
        before_fds = _fd_count()
        with (
            dlpack.export_semaphore(dev, handle_type="sync_fd") as sem_a,
            dlpack.export_semaphore(dev_b, handle_type="sync_fd") as sem_b,
            dlpack.import_semaphore(-1, device=dev_b, handle_type="sync_fd") as wait_b,
            dlpack.import_semaphore(-1, device=dev, handle_type="sync_fd") as wait_a,
        ):
            assert sem_a.handle_type == "sync_fd"
            assert sem_a.timeline is False
            assert sem_a.fd == -1

            expected = init.copy()
            for p in range(4):
                # Pass A -> B
                kern_a(buf=shared_a, mult=2, add=p + 1)
                dev.flush_sync(signal_sem=sem_a)
                expected = expected * np.uint32(2) + np.uint32(p + 1)
                fd_ab = sem_a.export_sync_fd()
                try:
                    if fd_ab >= 0:
                        assert (fcntl.fcntl(fd_ab, fcntl.F_GETFD) & fcntl.FD_CLOEXEC) != 0
                        poller = select.poll()
                        poller.register(fd_ab, select.POLLIN)
                        events = poller.poll(5000)
                        assert events and (events[0][1] & select.POLLIN)
                    wait_b.import_sync_fd(fd_ab)
                finally:
                    if fd_ab >= 0:
                        os.close(fd_ab)

                # Pass B -> A
                kern_b(buf=shared_b, mult=3, add=p + 5)
                dev_b.flush_sync(wait_sem=wait_b, signal_sem=sem_b)
                expected = expected * np.uint32(3) + np.uint32(p + 5)
                fd_ba = sem_b.export_sync_fd()
                try:
                    if fd_ba >= 0:
                        poller = select.poll()
                        poller.register(fd_ba, select.POLLIN)
                        events = poller.poll(5000)
                        assert events and (events[0][1] & select.POLLIN)
                    wait_a.import_sync_fd(fd_ba)
                finally:
                    if fd_ba >= 0:
                        os.close(fd_ba)

                kern_a(buf=shared_a, mult=1, add=0)
                dev.flush_sync(wait_sem=wait_a)

            np.testing.assert_array_equal(shared_a.to_numpy(), expected)

        gc.collect()
        after_fds = _fd_count()
        assert after_fds == before_fds, f"SYNC_FD leak detected: before={before_fds}, after={after_fds}"


def test_cross_process_ipc_zero_copy_example(dev):
    if not dlpack.vulkan_dlpack_supported(dev):
        pytest.skip("Vulkan external memory buffer interop not supported on this device")

    example = Path(__file__).resolve().parents[3] / "examples" / "cross_process_ipc.py"
    proc = subprocess.run(
        [sys.executable, str(example)],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "cross-process zero-copy IPC verified" in proc.stdout


def test_async_flush_sync_pipelined_timeline_and_backpressure(dev):
    kern_src = """
    [[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
    struct P { uint n; uint mult; uint add; };
    [[vk::push_constant]] ConstantBuffer<P> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void affine(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
    }
    """
    n = 32
    init = np.arange(n, dtype=np.uint32)
    kern_a = pahoe.compile_kernel(kern_src, device=dev)

    # 1. Single-device ring wraparound backpressure (8 submits > PAHOE_MAX_INFLIGHT=4)
    #    plus deferred buffer destruction while async submits are in flight.
    acc = pahoe.asarray(init, dtype=np.uint32, device=dev)
    dev.reset_stats()
    expected = init.copy()
    for i in range(8):
        _tmp = pahoe.asarray(np.full(n, i, dtype=np.uint32), device=dev)
        kern_a(buf=acc, mult=1, add=i + 1)
        dev.flush_sync(wait=False)
        del _tmp
        expected = expected + np.uint32(i + 1)
    assert dev.stats().syncs == 0
    np.testing.assert_array_equal(acc.to_numpy(), expected)

    # 2. Pipelined cross-device OPAQUE_FD timeline ping-pong with wait=False on every pass.
    caps = dlpack.capabilities(dev)
    if not (caps.vulkan_external_memory and caps.semaphore_opaque_fd and caps.timeline_semaphore):
        return

    with pahoe.Device(0) as dev_b:
        shared_a = dlpack.empty_shareable((n,), np.uint32, device=dev)
        shared_a.buffer.upload(init)
        cap = dlpack.export_vulkan_dlpack(shared_a, copy=False)
        shared_b = dlpack.import_vulkan_dlpack(cap, device=dev_b)
        kern_b = pahoe.compile_kernel(kern_src, device=dev_b)

        with (
            dlpack.export_semaphore(dev, timeline=True, initial_value=0) as sem_a,
            dlpack.import_semaphore(sem_a.fd, device=dev_b, timeline=True) as sem_b,
        ):
            dev.reset_stats()
            dev_b.reset_stats()
            expected_pp = init.copy()
            val = 0
            for p in range(4):
                kern_a(buf=shared_a, mult=2, add=p + 1)
                dev.flush_sync(
                    wait_sem=sem_a if val > 0 else None,
                    wait_value=val,
                    signal_sem=sem_a,
                    signal_value=val + 1,
                    wait=False,
                )
                val += 1
                expected_pp = expected_pp * np.uint32(2) + np.uint32(p + 1)

                kern_b(buf=shared_b, mult=3, add=p + 5)
                dev_b.flush_sync(
                    wait_sem=sem_b,
                    wait_value=val,
                    signal_sem=sem_b,
                    signal_value=val + 1,
                    wait=False,
                )
                val += 1
                expected_pp = expected_pp * np.uint32(3) + np.uint32(p + 5)

            assert dev.stats().syncs == 0
            assert dev_b.stats().syncs == 0
            kern_a(buf=shared_a, mult=1, add=0)
            dev.flush_sync(wait_sem=sem_a, wait_value=val, wait=True)
            dev_b.sync()
            np.testing.assert_array_equal(shared_a.to_numpy(), expected_pp)


def test_async_flush_sync_pipelined_sync_fd(dev):
    caps = dlpack.capabilities(dev)
    if not (caps.vulkan_external_memory and caps.semaphore_sync_fd):
        pytest.skip("External SYNC_FD binary semaphores not supported on this device")

    kern_src = """
    [[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
    struct P { uint n; uint mult; uint add; };
    [[vk::push_constant]] ConstantBuffer<P> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void affine(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
    }
    """
    n = 32
    init = np.arange(n, dtype=np.uint32)
    with pahoe.Device(0) as dev_b:
        shared_a = dlpack.empty_shareable((n,), np.uint32, device=dev)
        shared_a.buffer.upload(init)
        cap = dlpack.export_vulkan_dlpack(shared_a, copy=False)
        shared_b = dlpack.import_vulkan_dlpack(cap, device=dev_b)
        kern_a = pahoe.compile_kernel(kern_src, device=dev)
        kern_b = pahoe.compile_kernel(kern_src, device=dev_b)

        gc.collect()
        before_fds = _fd_count()
        keep_sems = []
        try:
            dev.reset_stats()
            dev_b.reset_stats()
            expected = init.copy()
            wait_a = None
            for p in range(4):
                sig_a = dlpack.export_semaphore(dev, handle_type="sync_fd")
                keep_sems.append(sig_a)
                kern_a(buf=shared_a, mult=2, add=p + 1)
                dev.flush_sync(wait_sem=wait_a, signal_sem=sig_a, wait=False)
                expected = expected * np.uint32(2) + np.uint32(p + 1)
                fd_ab = sig_a.export_sync_fd()
                try:
                    wait_b = dlpack.import_semaphore(fd_ab, device=dev_b, handle_type="sync_fd")
                    keep_sems.append(wait_b)
                finally:
                    if fd_ab >= 0:
                        os.close(fd_ab)

                sig_b = dlpack.export_semaphore(dev_b, handle_type="sync_fd")
                keep_sems.append(sig_b)
                kern_b(buf=shared_b, mult=3, add=p + 5)
                dev_b.flush_sync(wait_sem=wait_b, signal_sem=sig_b, wait=False)
                expected = expected * np.uint32(3) + np.uint32(p + 5)
                fd_ba = sig_b.export_sync_fd()
                try:
                    wait_a = dlpack.import_semaphore(fd_ba, device=dev, handle_type="sync_fd")
                    keep_sems.append(wait_a)
                finally:
                    if fd_ba >= 0:
                        os.close(fd_ba)

            assert dev.stats().syncs == 0
            assert dev_b.stats().syncs == 0
            kern_a(buf=shared_a, mult=1, add=0)
            dev.flush_sync(wait_sem=wait_a, wait=True)
            dev_b.sync()
            np.testing.assert_array_equal(shared_a.to_numpy(), expected)
        finally:
            for sem in keep_sems:
                sem.close()

        gc.collect()
        after_fds = _fd_count()
        assert after_fds == before_fds, f"Async SYNC_FD leak detected: before={before_fds}, after={after_fds}"


def test_dlpack_and_arrow_cdata_pycapsule_ctypes_import_order():
    # ctypes.pythonapi caches one function object per symbol; importing pahoe.arrow.cdata
    # after pahoe.dlpack must not overwrite dlpack's PyCapsule_New argtypes.
    code = """
import numpy as np
import pahoe
from pahoe import dlpack
from pahoe.arrow import Column, cdata  # noqa: F401 - import order regression

with pahoe.Device(0) as dev:
    arr = dlpack.empty_shareable((4,), np.float32, device=dev)
    arr.buffer.upload(np.arange(4, dtype=np.float32))
    cap = dlpack.export_vulkan_dlpack(arr, copy=False)
    out = dlpack.import_vulkan_dlpack(cap, device=dev)
    np.testing.assert_array_equal(out.to_numpy(), np.arange(4, dtype=np.float32))
col = Column.from_numpy(np.array([1, 2, 3], dtype=np.int32))
schema_cap, array_cap = col.__arrow_c_array__()
assert type(schema_cap).__name__ == "PyCapsule"
assert type(array_cap).__name__ == "PyCapsule"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_dlpack_dtype_code_manifest_and_flags(dev):
    """Exhaustive DLPack dtype-code matrix, rejection contracts, stream=, and read-only flags."""
    caps = dlpack.capabilities(dev)
    has_f64 = dev.info().has_float64

    # 1. All 12 supported DLPack dtype codes (kDLInt, kDLUInt, kDLFloat, kDLComplex).
    supported_dtypes = [
        np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float32, np.complex64,
    ]
    if has_f64:
        supported_dtypes.extend([np.float64, np.complex128])

    for np_dt in supported_dtypes:
        dt = np.dtype(np_dt)
        if np.issubdtype(dt, np.complexfloating):
            vals = np.array([1 + 2j, -3 + 4j, 5 - 6j, 0 + 0j], dtype=dt)
        elif np.issubdtype(dt, np.floating):
            vals = np.array([1.5, -2.25, 0.0, 3.75], dtype=dt)
        elif np.issubdtype(dt, np.unsignedinteger):
            vals = np.array([0, 1, 7, 42], dtype=dt)
        else:
            vals = np.array([-7, 0, 1, 42], dtype=dt)

        # CPU-staged __dlpack__() <-> np.from_dlpack roundtrip
        gpu_cpu = pahoe.asarray(vals, dtype=dt, device=dev)
        np.testing.assert_array_equal(np.from_dlpack(gpu_cpu), vals)
        assert np.from_dlpack(gpu_cpu).dtype == dt

        # Zero-copy kDLVulkan v1.0 & legacy v0.8 roundtrip
        if caps.vulkan_external_memory:
            shared = dlpack.empty_shareable(vals.shape, dt, device=dev)
            shared.buffer.upload(vals)
            for max_ver in ((1, 0), (0, 8)):
                dev.reset_stats()
                cap = dlpack.export_vulkan_dlpack(shared, max_version=max_ver, copy=False)
                imp = dlpack.import_vulkan_dlpack(cap, device=dev)
                st = dev.stats()
                assert st.uploads == 0 and st.downloads == 0, f"{dt} {max_ver}: {st}"
                assert imp.dtype == dt and imp.shape == vals.shape
                np.testing.assert_array_equal(imp.to_numpy(), vals)

    # 2. Explicit rejections: bool_ (kDLBool) on Vulkan zero-copy; float16 everywhere.
    b_np = np.array([True, False, True, False], dtype=np.bool_)
    b_gpu = pahoe.asarray(b_np, dtype=np.bool_, device=dev)
    np.testing.assert_array_equal(np.from_dlpack(b_gpu), b_np)  # CPU-staged works
    with pytest.raises(NotImplementedError, match="bool_"):
        dlpack.export_vulkan_dlpack(b_gpu)
    with pytest.raises(NotImplementedError, match="bool_"):
        dlpack.empty_shareable((4,), np.bool_, device=dev)
    with pytest.raises(NotImplementedError, match="bool_"):
        dlpack.export_external_buffer(b_gpu)

    f16_np = np.array([1.0, 2.0], dtype=np.float16)
    with pytest.raises(NotImplementedError):
        pahoe.from_dlpack(f16_np, device=dev)
    with pytest.raises(NotImplementedError):
        dlpack.empty_shareable((2,), np.float16, device=dev)

    # 3. stream= contract (CPU-staged and kDLVulkan).
    f32 = dlpack.empty_shareable((4,), np.float32, device=dev)
    f32.buffer.upload(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert type(f32.__dlpack__(stream=None)).__name__ == "PyCapsule"
    with pytest.raises(ValueError, match="stream"):
        f32.__dlpack__(stream=1)
    if caps.vulkan_external_memory:
        for ok_stream in (None, -1):
            cap_s = dlpack.export_vulkan_dlpack(f32, stream=ok_stream, copy=False)
            assert dlpack.import_vulkan_dlpack(cap_s, device=dev).shape == (4,)
        with pytest.raises(BufferError, match="stream"):
            dlpack.export_vulkan_dlpack(f32, stream=1, copy=False)

    # 4. Read-only tensor handling (CPU NumPy read-only & kDLVulkan DLPACK_FLAG_BITMASK_READ_ONLY).
    ro_np = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    ro_np.flags.writeable = False
    np.testing.assert_array_equal(pahoe.from_dlpack(ro_np, device=dev).to_numpy(), ro_np)

    if caps.vulkan_external_memory:
        import ctypes

        def _make_readonly_cap():
            cap = dlpack.export_vulkan_dlpack(f32, max_version=(1, 0), copy=False)
            ptr = dlpack._PyCapsule_GetPointer(cap, b"dltensor_versioned")
            # DLManagedTensorVersioned: version(8B) + manager_ctx(8B) + deleter(8B) + flags(uint64 at +24)
            flags_ptr = ctypes.c_uint64.from_address(ptr + 24)
            assert flags_ptr.value == 0
            flags_ptr.value = 1  # DLPACK_FLAG_BITMASK_READ_ONLY
            return cap

        cap_ro_fail = _make_readonly_cap()
        with pytest.raises(BufferError, match="read-only"):
            dlpack.import_vulkan_dlpack(cap_ro_fail, device=dev, copy=False)
        # Capsule remains unconsumed & cleans up cleanly on drop.
        del cap_ro_fail

        cap_ro_ok = _make_readonly_cap()
        ro_imp = dlpack.import_vulkan_dlpack(cap_ro_ok, device=dev, copy=None)
        np.testing.assert_array_equal(ro_imp.to_numpy(), f32.to_numpy())
        # Mutating the imported copy must NOT mutate the read-only source buffer.
        ro_imp.buffer.upload(np.array([9.0, 9.0, 9.0, 9.0], dtype=np.float32))
        np.testing.assert_array_equal(f32.to_numpy(), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

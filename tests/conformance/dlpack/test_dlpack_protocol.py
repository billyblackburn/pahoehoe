"""DLPack protocol conformance tests (CPU-staged path + Vulkan GPU scaffold)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import dlpack

pytestmark = pytest.mark.vulkan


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
    with pytest.raises(BufferError, match="Vulkan zero-copy DLPack"):
        x.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, 0))


def test_dlpack_vulkan_gpu_scaffold_is_honest(dev):
    caps = dlpack.capabilities(dev)
    assert caps.cpu_staged_export is True
    assert isinstance(caps.vulkan_device_export, bool)
    assert isinstance(caps.vulkan_external_memory, bool)
    assert isinstance(caps.native_hooks, tuple)
    assert all(isinstance(name, str) for name in caps.native_hooks)

    if not dlpack.vulkan_dlpack_supported(dev):
        assert caps.vulkan_device_export is False
        assert caps.vulkan_external_memory is False
        x = pahoe.asarray([1.0, 2.0], device=dev)
        with pytest.raises(NotImplementedError, match="Vulkan GPU DLPack"):
            dlpack.export_vulkan_dlpack(x)
        with pytest.raises(NotImplementedError, match="Vulkan GPU DLPack"):
            dlpack.import_vulkan_dlpack(object(), device=dev)

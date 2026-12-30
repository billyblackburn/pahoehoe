"""Zero-copy ``pahoe.Array`` <-> CUDA (Driver API / CuPy / PyTorch) via ``OPAQUE_FD``.

Stepping in for: host-staged DLPack copies across mismatched backends
(``kDLVulkan = 7`` <-> ``kDLCUDA = 2``). Standard DLPack has no Linux external
memory FD or semaphore fields, so ``torch.from_dlpack(vulkan_arr)`` cannot
share GPU memory directly. Here ``pahoe`` exports a Linux ``OPAQUE_FD`` buffer
and timeline semaphore via vendored ``vkinterop``, and CUDA imports both into a
``CUdeviceptr`` with zero host copies and GPU-side timeline synchronization.

No vendor SDK is imported by ``pahoehoe`` core — this standalone example lazily
loads ``libcuda.so.1`` via ``ctypes``. If a matching NVIDIA GPU UUID is not
present, it prints ``[skip]`` and exits ``0``.

Optional PyTorch / CuPy zero-copy wrapping of the imported ``CUdeviceptr``:
    - CuPy: ``mem = cp.cuda.UnownedMemory(cu_dptr, nbytes, owner); cp.ndarray(shape, dtype, cp.cuda.MemoryPointer(mem, 0))``
    - PyTorch: wrap a small ``__cuda_array_interface__`` dict pointing at ``cu_dptr`` and call ``torch.as_tensor(obj, device="cuda")``.

Run:
    python examples/integrations/dlpack/cuda_opaque_fd_example.py
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np
import pahoe
from pahoe import dlpack

CUDA_SUCCESS = 0
CU_STREAM_NON_BLOCKING = 1
CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1
CUDA_EXTERNAL_MEMORY_DEDICATED = 1
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD = 9

AFFINE_SHADER = """
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
struct P { uint n; uint mult; uint add; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void affine(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
}
"""


class _CUuuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


class _CudaExtMemHandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32_handle", ctypes.c_void_p * 2),
        ("nvSciBufObject", ctypes.c_void_p),
    ]


class _CUDA_EXTERNAL_MEMORY_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _CudaExtMemHandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _CUDA_EXTERNAL_MEMORY_BUFFER_DESC(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _CudaExtSemHandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32_handle", ctypes.c_void_p * 2),
        ("nvSciSyncObj", ctypes.c_void_p),
    ]


class _CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _CudaExtSemHandleUnion),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _FenceParams(ctypes.Structure):
    _fields_ = [("value", ctypes.c_ulonglong)]


class _KeyedMutexParams(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_ulonglong),
        ("timeoutMs", ctypes.c_uint),
    ]


class _ExtSemParamsUnion(ctypes.Structure):
    _fields_ = [
        ("fence", _FenceParams),
        ("nvSciSync", ctypes.c_void_p),
        ("keyedMutex", _KeyedMutexParams),
        ("reserved", ctypes.c_uint * 12),
    ]


class _CUDA_EXTERNAL_SEMAPHORE_PARAMS(ctypes.Structure):
    _fields_ = [
        ("params", _ExtSemParamsUnion),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


def _load_cuda():
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.cuGetErrorName.restype = ctypes.c_int
    lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cuDeviceGetCount.restype = ctypes.c_int
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGet.restype = ctypes.c_int
    lib.cuDeviceGetUuid.argtypes = [ctypes.POINTER(_CUuuid), ctypes.c_int]
    lib.cuDeviceGetUuid.restype = ctypes.c_int
    lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
    lib.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
    lib.cuDevicePrimaryCtxRelease.restype = ctypes.c_int
    lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
    lib.cuCtxSetCurrent.restype = ctypes.c_int
    lib.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cuStreamCreate.restype = ctypes.c_int
    # Use the 64-bit CUdeviceptr ABI entry points (the unversioned legacy
    # symbols predate the 64-bit CUdeviceptr ABI and return INVALID_CONTEXT
    # with a primary context on modern drivers).
    lib.cuStreamDestroy = getattr(lib, "cuStreamDestroy_v2", lib.cuStreamDestroy)
    lib.cuStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cuStreamDestroy.restype = ctypes.c_int
    lib.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cuStreamSynchronize.restype = ctypes.c_int
    lib.cuImportExternalMemory.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_MEMORY_HANDLE_DESC),
    ]
    lib.cuImportExternalMemory.restype = ctypes.c_int
    lib.cuDestroyExternalMemory.argtypes = [ctypes.c_void_p]
    lib.cuDestroyExternalMemory.restype = ctypes.c_int
    lib.cuExternalMemoryGetMappedBuffer.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_void_p,
        ctypes.POINTER(_CUDA_EXTERNAL_MEMORY_BUFFER_DESC),
    ]
    lib.cuExternalMemoryGetMappedBuffer.restype = ctypes.c_int
    lib.cuMemFree = getattr(lib, "cuMemFree_v2", lib.cuMemFree)
    lib.cuMemFree.argtypes = [ctypes.c_ulonglong]
    lib.cuMemFree.restype = ctypes.c_int
    lib.cuImportExternalSemaphore.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC),
    ]
    lib.cuImportExternalSemaphore.restype = ctypes.c_int
    lib.cuDestroyExternalSemaphore.argtypes = [ctypes.c_void_p]
    lib.cuDestroyExternalSemaphore.restype = ctypes.c_int
    lib.cuWaitExternalSemaphoresAsync.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_PARAMS),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    lib.cuWaitExternalSemaphoresAsync.restype = ctypes.c_int
    lib.cuSignalExternalSemaphoresAsync.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_PARAMS),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    lib.cuSignalExternalSemaphoresAsync.restype = ctypes.c_int
    lib.cuMemcpyDtoHAsync = getattr(lib, "cuMemcpyDtoHAsync_v2", lib.cuMemcpyDtoHAsync)
    lib.cuMemcpyDtoHAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.cuMemcpyDtoHAsync.restype = ctypes.c_int
    lib.cuMemcpyHtoDAsync = getattr(lib, "cuMemcpyHtoDAsync_v2", lib.cuMemcpyHtoDAsync)
    lib.cuMemcpyHtoDAsync.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.cuMemcpyHtoDAsync.restype = ctypes.c_int
    return lib


def _check_cu(lib, rc: int, what: str) -> None:
    if rc == CUDA_SUCCESS:
        return
    name = ctypes.c_char_p()
    lib.cuGetErrorName(rc, ctypes.byref(name))
    label = name.value.decode("ascii", errors="replace") if name.value else str(rc)
    raise RuntimeError(f"CUDA error in {what}: {label} ({rc})")


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` view over an imported ``CUdeviceptr``."""

    def __init__(self, ptr: int, shape: tuple[int, ...], dtype: np.dtype):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": np.dtype(dtype).str,
            "data": (int(ptr), False),
            "version": 3,
        }


def main() -> int:
    cuda = _load_cuda()
    if cuda is None:
        print("[skip] libcuda.so.1 not available")
        return 0
    if cuda.cuInit(0) != CUDA_SUCCESS:
        print("[skip] cuInit(0) failed (no usable NVIDIA CUDA driver)")
        return 0
    cu_count = ctypes.c_int(0)
    if cuda.cuDeviceGetCount(ctypes.byref(cu_count)) != CUDA_SUCCESS or cu_count.value < 1:
        print("[skip] no CUDA devices found")
        return 0

    n = 16384
    init = np.arange(n, dtype=np.uint32)
    pass1_expected = init * np.uint32(2) + np.uint32(1)
    cu_write = (np.arange(n, dtype=np.uint32) * np.uint32(40503)) ^ np.uint32(0x5A3C96E1)
    pass2_expected = cu_write + np.uint32(100)

    cu_dev = None
    cu_ctx = ctypes.c_void_p()
    cu_stream = ctypes.c_void_p()
    cu_ext_mem = ctypes.c_void_p()
    cu_ext_sem = ctypes.c_void_p()
    cu_dptr = ctypes.c_ulonglong(0)
    buf_fd = -1
    sem_fd = -1

    with pahoe.Device(0) as dev:
        caps = dlpack.capabilities(dev)
        if not (caps.opaque_fd_buffer and caps.semaphore_opaque_fd and caps.timeline_semaphore):
            print(
                f"[skip] device {dev.name!r} lacks OPAQUE_FD buffer/timeline semaphore interop "
                f"(buf={caps.supported_buffer_handles}, sem={caps.supported_semaphore_handles})"
            )
            return 0

        for idx in range(cu_count.value):
            cand = ctypes.c_int(0)
            uuid = _CUuuid()
            if (
                cuda.cuDeviceGet(ctypes.byref(cand), idx) == CUDA_SUCCESS
                and cuda.cuDeviceGetUuid(ctypes.byref(uuid), cand.value) == CUDA_SUCCESS
                and bytes(uuid.bytes) == caps.device_uuid
            ):
                cu_dev = cand.value
                break

        if cu_dev is None:
            print(f"[skip] no CUDA device matches Vulkan deviceUUID for {dev.name!r}")
            return 0

        print(f"[info] matched Vulkan {dev.name!r} <-> CUDA device {cu_dev} by 16-byte deviceUUID")

        try:
            _check_cu(cuda, cuda.cuDevicePrimaryCtxRetain(ctypes.byref(cu_ctx), cu_dev), "cuDevicePrimaryCtxRetain")
            _check_cu(cuda, cuda.cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent")
            _check_cu(cuda, cuda.cuStreamCreate(ctypes.byref(cu_stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate")

            shared = dlpack.empty_shareable((n,), np.uint32, device=dev, handle_type="opaque_fd")
            shared.buffer.upload(init)
            kern = pahoe.compile_kernel(AFFINE_SHADER, device=dev)

            ext_buf = dlpack.export_external_buffer(shared, handle_type="opaque_fd", copy=False)
            sem = dlpack.export_semaphore(dev, timeline=True, initial_value=0, handle_type="opaque_fd")
            try:
                # Duplicate fds because cuImportExternal* takes ownership on success.
                buf_fd = os.dup(ext_buf.fd)
                sem_fd = os.dup(sem.fd)

                mem_desc = _CUDA_EXTERNAL_MEMORY_HANDLE_DESC()
                mem_desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
                mem_desc.handle.fd = buf_fd
                mem_desc.size = ext_buf.allocation_size
                mem_desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED if ext_buf.dedicated_allocation else 0
                _check_cu(
                    cuda,
                    cuda.cuImportExternalMemory(ctypes.byref(cu_ext_mem), ctypes.byref(mem_desc)),
                    "cuImportExternalMemory",
                )
                buf_fd = -1  # CUDA owns the fd now.

                map_desc = _CUDA_EXTERNAL_MEMORY_BUFFER_DESC()
                map_desc.offset = 0
                map_desc.size = ext_buf.size
                _check_cu(
                    cuda,
                    cuda.cuExternalMemoryGetMappedBuffer(ctypes.byref(cu_dptr), cu_ext_mem, ctypes.byref(map_desc)),
                    "cuExternalMemoryGetMappedBuffer",
                )

                sem_desc = _CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC()
                sem_desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
                sem_desc.handle.fd = sem_fd
                _check_cu(
                    cuda,
                    cuda.cuImportExternalSemaphore(ctypes.byref(cu_ext_sem), ctypes.byref(sem_desc)),
                    "cuImportExternalSemaphore",
                )
                sem_fd = -1  # CUDA owns the fd now.

                ext_buf.close()
                print(
                    f"[ok] CUDA imported pahoe.Array zero-copy "
                    f"(CUdeviceptr=0x{cu_dptr.value:x}, alloc={ext_buf.allocation_size}, "
                    f"dedicated={ext_buf.dedicated_allocation})"
                )

                # Expose __cuda_array_interface__ view (directly consumable by CuPy / PyTorch when installed).
                cai_view = _CudaArrayView(cu_dptr.value, shared.shape, shared.dtype)
                assert cai_view.__cuda_array_interface__["data"][0] == cu_dptr.value

                # Pass 1 (Vulkan -> CUDA): compute on pahoe, signal timeline=1 without blocking host.
                kern(buf=shared, mult=2, add=1)
                dev.flush_sync(signal_sem=sem, signal_value=1, wait=False)

                wait_params = _CUDA_EXTERNAL_SEMAPHORE_PARAMS()
                wait_params.params.fence.value = 1
                cu_readback = np.empty_like(init)
                _check_cu(
                    cuda,
                    cuda.cuWaitExternalSemaphoresAsync(
                        ctypes.byref(cu_ext_sem), ctypes.byref(wait_params), 1, cu_stream
                    ),
                    "cuWaitExternalSemaphoresAsync(1)",
                )
                _check_cu(
                    cuda,
                    cuda.cuMemcpyDtoHAsync(
                        cu_readback.ctypes.data_as(ctypes.c_void_p),
                        cu_dptr,
                        cu_readback.nbytes,
                        cu_stream,
                    ),
                    "cuMemcpyDtoHAsync",
                )
                _check_cu(cuda, cuda.cuStreamSynchronize(cu_stream), "cuStreamSynchronize(Pass 1)")
                np.testing.assert_array_equal(cu_readback, pass1_expected)
                print(f"[ok] Pass 1 (pahoe -> CUDA): {n} uint32 verified bit-for-bit via timeline=1")

                # Pass 2 (CUDA -> Vulkan): write directly into CUdeviceptr, signal timeline=2.
                sig_params = _CUDA_EXTERNAL_SEMAPHORE_PARAMS()
                sig_params.params.fence.value = 2
                _check_cu(
                    cuda,
                    cuda.cuMemcpyHtoDAsync(
                        cu_dptr,
                        cu_write.ctypes.data_as(ctypes.c_void_p),
                        cu_write.nbytes,
                        cu_stream,
                    ),
                    "cuMemcpyHtoDAsync",
                )
                _check_cu(
                    cuda,
                    cuda.cuSignalExternalSemaphoresAsync(
                        ctypes.byref(cu_ext_sem), ctypes.byref(sig_params), 1, cu_stream
                    ),
                    "cuSignalExternalSemaphoresAsync(2)",
                )

                kern(buf=shared, mult=1, add=100)
                dev.flush_sync(wait_sem=sem, wait_value=2)
                _check_cu(cuda, cuda.cuStreamSynchronize(cu_stream), "cuStreamSynchronize(Pass 2)")
                np.testing.assert_array_equal(shared.to_numpy(), pass2_expected)
                print(f"[ok] Pass 2 (CUDA -> pahoe): {n} uint32 verified bit-for-bit via timeline=2")
            finally:
                ext_buf.close()
                sem.close()
        finally:
            if buf_fd >= 0:
                os.close(buf_fd)
            if sem_fd >= 0:
                os.close(sem_fd)
            if cu_dptr.value:
                cuda.cuMemFree(cu_dptr)
            if cu_ext_sem.value:
                cuda.cuDestroyExternalSemaphore(cu_ext_sem)
            if cu_ext_mem.value:
                cuda.cuDestroyExternalMemory(cu_ext_mem)
            if cu_stream.value:
                cuda.cuStreamDestroy(cu_stream)
            if cu_dev is not None and cu_ctx.value:
                cuda.cuDevicePrimaryCtxRelease(cu_dev)

    print("cuda_opaque_fd_example.py OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

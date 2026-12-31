"""DLPack & vkinterop external-memory protocol surface for ``pahoe.Array``.

Two interoperable layers sit on the same Vulkan runtime (``csrc/pahoe_runtime.c``
with vendored ``vkinterop``):

1. **CPU-staged default (``__dlpack_device__`` → ``(kDLCPU, 0)``):**
   Preserves seamless compatibility with NumPy, SciPy, and Array API 2025.12 consumers
   that expect CPU memory pointers.
2. **Zero-copy Vulkan GPU sharing (``kDLVulkan = 7`` + ``vkinterop`` FD/semaphore):**
   - ``export_vulkan_dlpack(arr)`` / ``import_vulkan_dlpack(cap)`` and
     ``arr.__dlpack__(dl_device=(7, dev_idx))`` exchange standard DLPack v1.0
     (``dltensor_versioned``) and legacy v0.8 (``dltensor``) PyCapsules carrying a
     ``PahoeVulkanDLPackHandle`` payload (Linux ``OPAQUE_FD`` / ``DMA_BUF`` FD,
     allocation size, dedicated flag, and GPU UUID).
   - ``empty_shareable``, ``export_external_buffer``, ``import_external_buffer``,
     ``export_semaphore``, and ``import_semaphore`` expose the underlying ``vkinterop``
     primitives directly for cross-process Vulkan and Vulkan ↔ CUDA/ROCm interop.

See ``docs/standards/dlpack.md`` for the full contract.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

# DLPack DLDeviceType values from dlpack.h.
DLPACK_DEVICE_CPU = 1      # kDLCPU
DLPACK_DEVICE_VULKAN = 7   # kDLVulkan

# DLPack DLDataTypeCode values from dlpack.h.
_DL_INT = 0
_DL_UINT = 1
_DL_FLOAT = 2
_DL_COMPLEX = 5

# DLPack v1.0 DLManagedTensorVersioned flags bitmask (dlpack.h).
_DLPACK_FLAG_READ_ONLY = 1 << 0

_NATIVE_VULKAN_EXPORT_SYMBOL = "pahoe_buf_export_vulkan_dlpack"
_NATIVE_VULKAN_IMPORT_SYMBOL = "pahoe_buf_import_vulkan_dlpack"

_NUMPY_TO_DLPACK: dict[np.dtype, Tuple[int, int, int]] = {
    np.dtype(np.int8): (_DL_INT, 8, 1),
    np.dtype(np.int16): (_DL_INT, 16, 1),
    np.dtype(np.int32): (_DL_INT, 32, 1),
    np.dtype(np.int64): (_DL_INT, 64, 1),
    np.dtype(np.uint8): (_DL_UINT, 8, 1),
    np.dtype(np.uint16): (_DL_UINT, 16, 1),
    np.dtype(np.uint32): (_DL_UINT, 32, 1),
    np.dtype(np.uint64): (_DL_UINT, 64, 1),
    np.dtype(np.float32): (_DL_FLOAT, 32, 1),
    np.dtype(np.float64): (_DL_FLOAT, 64, 1),
    np.dtype(np.complex64): (_DL_COMPLEX, 64, 1),
    np.dtype(np.complex128): (_DL_COMPLEX, 128, 1),
}
_DLPACK_TO_NUMPY: dict[Tuple[int, int, int], np.dtype] = {v: k for k, v in _NUMPY_TO_DLPACK.items()}

_PYCAPSULE_API_READY = False
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_GetName = ctypes.pythonapi.PyCapsule_GetName
_PyCapsule_GetName.argtypes = [ctypes.py_object]
_PyCapsule_GetName.restype = ctypes.c_char_p
_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
_PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_SetName.restype = ctypes.c_int


def _ensure_capsule_api() -> int:
    global _PYCAPSULE_API_READY
    from .runtime import _lib

    lib = _lib()
    if not _PYCAPSULE_API_READY:
        get_name_addr = ctypes.cast(ctypes.pythonapi.PyCapsule_GetName, ctypes.c_void_p).value
        get_ptr_addr = ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer, ctypes.c_void_p).value
        lib.pahoe_dlpack_set_capsule_api(get_name_addr, get_ptr_addr)
        _PYCAPSULE_API_READY = True
    return int(lib.pahoe_dlpack_capsule_destructor_ptr())


def _handle_type_name(code: int) -> str:
    if code == 0:
        return "dma_buf"
    if code == 1:
        return "opaque_fd"
    if code == 2:
        return "sync_fd"
    return f"unknown({code})"


def _row_major_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _check_vulkan_dtype(dtype: np.dtype, op: str) -> Tuple[int, int, int]:
    dt = np.dtype(dtype)
    if dt == np.dtype(np.bool_):
        raise NotImplementedError(
            f"Vulkan zero-copy {op} does not support bool_ because pahoe stores bool_ as 32-bit int32 "
            "in Vulkan SSBOs (differing from 8-bit DLPack kDLBool). Cast to uint8/int32 for zero-copy "
            "Vulkan sharing, or use CPU-staged __dlpack__()."
        )
    spec = _NUMPY_TO_DLPACK.get(dt)
    if spec is None:
        raise NotImplementedError(f"Unsupported dtype {dt} for Vulkan zero-copy {op}.")
    return spec


def _resolve_device(device: Any = None):
    if device is not None:
        return device
    from .array import default_device

    return default_device()


@dataclass(frozen=True)
class DLPackCapabilities:
    """Report what the current runtime can honestly do for DLPack & vkinterop handoff."""

    cpu_staged_export: bool
    vulkan_device_export: bool
    vulkan_external_memory: bool
    native_hooks: Tuple[str, ...] = ()
    opaque_fd_buffer: bool = False
    dma_buf_buffer: bool = False
    external_semaphore_fd: bool = False
    timeline_semaphore: bool = False
    default_handle_type: Optional[str] = None
    device_uuid: bytes = b""
    opaque_fd_buffer_export: bool = False
    opaque_fd_buffer_import: bool = False
    dma_buf_buffer_export: bool = False
    dma_buf_buffer_import: bool = False
    semaphore_opaque_fd: bool = False
    semaphore_opaque_fd_export: bool = False
    semaphore_opaque_fd_import: bool = False
    semaphore_sync_fd: bool = False
    semaphore_sync_fd_export: bool = False
    semaphore_sync_fd_import: bool = False
    image_drm_format_modifier: bool = False
    supported_buffer_handles: Tuple[str, ...] = ()
    supported_semaphore_handles: Tuple[str, ...] = ()


class ExternalBufferHandle:
    """Owned Linux external-memory FD + metadata exported from a ``pahoe.Array``.

    Closes the underlying ``FD_CLOEXEC`` file descriptor deterministically via
    ``close()``, context manager exit, or GC finalization.
    """

    def __init__(
        self,
        *,
        fd: int,
        shape: Tuple[int, ...],
        dtype: np.dtype,
        size: int,
        allocation_size: int,
        handle_type: str,
        dedicated_allocation: bool,
        is_copied: bool,
        device_uuid: bytes,
    ):
        self._fd = int(fd)
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self.size = int(size)
        self.allocation_size = int(allocation_size)
        self.handle_type = str(handle_type)
        self.dedicated_allocation = bool(dedicated_allocation)
        self.is_copied = bool(is_copied)
        self.device_uuid = bytes(device_uuid)

    @property
    def fd(self) -> int:
        return self._fd

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __enter__(self) -> "ExternalBufferHandle":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"ExternalBufferHandle(fd={self._fd}, shape={self.shape}, dtype={self.dtype}, "
            f"size={self.size}, allocation_size={self.allocation_size}, "
            f"handle_type={self.handle_type!r}, dedicated={self.dedicated_allocation}, "
            f"is_copied={self.is_copied})"
        )


def _runtime_has_symbol(name: str) -> bool:
    try:
        from .runtime import _lib
    except Exception:
        return False
    try:
        return hasattr(_lib(), name)
    except Exception:
        return False


def capabilities(device: Any = None) -> DLPackCapabilities:
    """Return honest DLPack & vkinterop external-memory capabilities for ``device``."""
    hooks = tuple(
        name
        for name in (_NATIVE_VULKAN_EXPORT_SYMBOL, _NATIVE_VULKAN_IMPORT_SYMBOL)
        if _runtime_has_symbol(name)
    )
    if device is None:
        try:
            device = _resolve_device(None)
        except Exception:
            return DLPackCapabilities(
                cpu_staged_export=True,
                vulkan_device_export=False,
                vulkan_external_memory=False,
                native_hooks=hooks,
            )

    raw_caps: dict[str, object] = {}
    if getattr(device, "_ptr", 0):
        try:
            raw_caps = device.external_memory_caps()
        except Exception:
            raw_caps = {}

    opaque_exp = bool(raw_caps.get("opaque_fd_buffer_export"))
    opaque_imp = bool(raw_caps.get("opaque_fd_buffer_import"))
    dmabuf_exp = bool(raw_caps.get("dma_buf_buffer_export"))
    dmabuf_imp = bool(raw_caps.get("dma_buf_buffer_import"))
    opaque_ok = opaque_exp and opaque_imp
    dmabuf_ok = dmabuf_exp and dmabuf_imp

    ext_sem = bool(raw_caps.get("external_semaphore_fd"))
    sem_opaque_exp = bool(ext_sem and raw_caps.get("semaphore_opaque_fd_export"))
    sem_opaque_imp = bool(ext_sem and raw_caps.get("semaphore_opaque_fd_import"))
    sem_opaque_ok = sem_opaque_exp and sem_opaque_imp
    sem_sync_exp = bool(ext_sem and raw_caps.get("semaphore_sync_fd_export"))
    sem_sync_imp = bool(ext_sem and raw_caps.get("semaphore_sync_fd_import"))
    sem_sync_ok = sem_sync_exp and sem_sync_imp
    sem_ok = sem_opaque_ok or sem_sync_ok

    buf_handles: list[str] = []
    if opaque_ok:
        buf_handles.append("opaque_fd")
    if dmabuf_ok:
        buf_handles.append("dma_buf")
    sem_handles: list[str] = []
    if sem_opaque_ok:
        sem_handles.append("opaque_fd")
    if sem_sync_ok:
        sem_handles.append("sync_fd")

    timeline_ok = bool(raw_caps.get("timeline_semaphore"))
    drm_mod_ok = bool(raw_caps.get("image_drm_format_modifier"))
    hooks_ok = len(hooks) == 2
    vk_ok = bool(raw_caps.get("has_vkinterop") and hooks_ok and (opaque_ok or dmabuf_ok))
    default_ht = raw_caps.get("default_handle_type")
    uuid_bytes = raw_caps.get("device_uuid")

    return DLPackCapabilities(
        cpu_staged_export=True,
        vulkan_device_export=vk_ok,
        vulkan_external_memory=vk_ok,
        native_hooks=hooks,
        opaque_fd_buffer=opaque_ok,
        dma_buf_buffer=dmabuf_ok,
        external_semaphore_fd=sem_ok,
        timeline_semaphore=timeline_ok,
        default_handle_type=str(default_ht) if isinstance(default_ht, str) else None,
        device_uuid=bytes(uuid_bytes) if isinstance(uuid_bytes, (bytes, bytearray)) else b"",
        opaque_fd_buffer_export=opaque_exp,
        opaque_fd_buffer_import=opaque_imp,
        dma_buf_buffer_export=dmabuf_exp,
        dma_buf_buffer_import=dmabuf_imp,
        semaphore_opaque_fd=sem_opaque_ok,
        semaphore_opaque_fd_export=sem_opaque_exp,
        semaphore_opaque_fd_import=sem_opaque_imp,
        semaphore_sync_fd=sem_sync_ok,
        semaphore_sync_fd_export=sem_sync_exp,
        semaphore_sync_fd_import=sem_sync_imp,
        image_drm_format_modifier=drm_mod_ok,
        supported_buffer_handles=tuple(buf_handles),
        supported_semaphore_handles=tuple(sem_handles),
    )


def dlpack_device(array: Any) -> Tuple[int, int]:
    """Return the default DLPack ``(device_type, device_id)`` (``kDLCPU = 1, 0``).

    Default ``__dlpack__()`` stays CPU-staged so NumPy/SciPy/Array API consumers keep
    working out of the box. Use ``export_vulkan_dlpack(array)`` or
    ``array.__dlpack__(dl_device=(7, array.device.index))`` for zero-copy ``kDLVulkan``.
    """
    del array
    return (DLPACK_DEVICE_CPU, 0)


def export_dlpack(
    array: Any,
    *,
    stream: Optional[int] = None,
    max_version: Optional[Tuple[int, int]] = None,
    dl_device: Optional[Tuple[int, int]] = None,
    copy: Optional[bool] = None,
):
    """Export a DLPack capsule (CPU-staged by default; ``kDLVulkan`` when ``dl_device=(7, idx)``)."""
    if dl_device is not None:
        target = tuple(dl_device)
        if target[0] == DLPACK_DEVICE_VULKAN:
            dev = array.device
            if target[1] != dev.index:
                raise BufferError(
                    f"Requested Vulkan dl_device={target!r}, but array resides on device index {dev.index}."
                )
            if not vulkan_dlpack_supported(dev):
                raise BufferError(
                    f"pahoe.Array.__dlpack__ exports to CPU dl_device=(1, 0); got unsupported dl_device={dl_device!r}. "
                    f"Vulkan zero-copy DLPack is not available on device {dev.name!r}; see docs/standards/dlpack.md."
                )
            return export_vulkan_dlpack(
                array,
                stream=stream,
                max_version=max_version,
                copy=copy,
            )
        if target != (DLPACK_DEVICE_CPU, 0):
            raise BufferError(
                f"pahoe.Array.__dlpack__ exports to CPU dl_device=(1, 0) or Vulkan "
                f"dl_device=({DLPACK_DEVICE_VULKAN}, {array.device.index}); got unsupported dl_device={dl_device!r}."
            )

    if stream is not None:
        raise ValueError(f"CPU DLPack export only supports stream=None (got stream={stream!r})")

    arr = np.ascontiguousarray(array.to_numpy())
    kwargs: dict[str, Any] = {}
    if max_version is not None:
        kwargs["max_version"] = max_version
    if dl_device is not None:
        kwargs["dl_device"] = dl_device
    if copy is not None:
        kwargs["copy"] = copy
    return arr.__dlpack__(**kwargs)


def import_dlpack(
    obj: Any,
    *,
    device: Any = None,
    copy: Optional[bool] = None,
):
    """Import a DLPack provider (``kDLVulkan`` zero-copy when compatible, else host-staged)."""
    from .array import Array, asarray

    if type(obj).__name__ == "PyCapsule":
        return import_vulkan_dlpack(obj, device=device, copy=copy)

    if isinstance(obj, Array):
        if device is None or obj.device is device:
            return obj.copy() if copy is True else obj
        caps_src = capabilities(obj.device)
        caps_dst = capabilities(device)
        if (
            caps_src.vulkan_external_memory
            and caps_dst.vulkan_external_memory
            and caps_src.device_uuid
            and caps_src.device_uuid == caps_dst.device_uuid
            and obj.dtype != np.dtype(np.bool_)
        ):
            if copy is False and (not obj._is_exact_flat or not obj._storage_buffer.is_external):
                raise BufferError(
                    "Cannot import a non-shareable or non-contiguous pahoe.Array across devices with copy=False. "
                    "Allocate with pahoe.dlpack.empty_shareable(...) for zero-copy sharing."
                )
            cap = export_vulkan_dlpack(obj, copy=True if copy is True else None)
            return import_vulkan_dlpack(cap, device=device)
        return asarray(obj.to_numpy(), dtype=obj.dtype, device=device)

    if hasattr(obj, "__dlpack_device__"):
        try:
            dev_type = int(obj.__dlpack_device__()[0])
        except Exception:
            dev_type = -1
        if dev_type == DLPACK_DEVICE_VULKAN:
            dev = _resolve_device(device)
            cap = obj.__dlpack__(dl_device=(DLPACK_DEVICE_VULKAN, dev.index), copy=copy)
            return import_vulkan_dlpack(cap, device=dev)

    arr = np.from_dlpack(obj)
    if copy is True:
        arr = np.array(arr, copy=True)
    return asarray(arr, device=device)


def vulkan_dlpack_supported(device: Any = None) -> bool:
    """Whether zero-copy ``kDLVulkan`` DLPack export/import is available for ``device``."""
    return capabilities(device).vulkan_external_memory


def export_vulkan_dlpack(
    array: Any,
    *,
    stream: Optional[int] = None,
    max_version: Optional[Tuple[int, int]] = (1, 0),
    handle_type: str = "auto",
    copy: Optional[bool] = None,
):
    """Export a ``kDLVulkan`` (device type 7) DLPack PyCapsule backed by ``vkinterop``.

    - For shareable buffers (``empty_shareable(...)`` / ``dev.buffer(..., shareable=True)``),
      ``copy=None`` or ``copy=False`` shares the backing memory FD directly with zero copy.
    - For normal pooled buffers, ``copy=None`` or ``copy=True`` performs a GPU-side
      device-to-device copy into an exportable buffer; ``copy=False`` raises ``BufferError``.
    - Supports DLPack v1.0 (``"dltensor_versioned"``) when ``max_version`` is ``None`` or
      ``>= (1, 0)``, and legacy v0.8 (``"dltensor"``) when ``max_version < (1, 0)``.
    """
    if stream is not None and stream != -1:
        raise BufferError(
            f"kDLVulkan DLPack export flushes Vulkan work before export and does not accept stream={stream!r}. "
            "Pass stream=None or stream=-1, or use pahoe.dlpack.export_semaphore() for async GPU synchronization."
        )
    from .runtime import _err, _lib, _normalize_handle_type_code

    dev = array.device
    if not vulkan_dlpack_supported(dev):
        raise NotImplementedError(
            f"Vulkan GPU DLPack export is not available on device {dev.name!r}: "
            "VK_KHR_external_memory_fd / vkinterop buffer support is missing. "
            "Use array.__dlpack__() for CPU-staged handoff."
        )
    code, bits, lanes = _check_vulkan_dtype(array.dtype, "DLPack export")
    if not getattr(array, "_is_exact_flat", True):
        if copy is False:
            raise BufferError(
                "Cannot zero-copy export a strided or offset view with copy=False. "
                "Pass copy=None or copy=True to materialize a contiguous buffer first."
            )
        array = array.contiguous()
    if copy is False and not array.buffer.is_external:
        raise BufferError(
            "Cannot export a non-shareable pahoe.Array with copy=False. "
            "Allocate with pahoe.dlpack.empty_shareable(...) or allow copy=None/True for a GPU D2D copy."
        )

    dtor_ptr = _ensure_capsule_api()
    versioned = 1 if (max_version is None or tuple(max_version) >= (1, 0)) else 0
    ht_code = _normalize_handle_type_code(handle_type)
    force_copy = 1 if copy is True else 0

    shape = tuple(int(d) for d in array.shape)
    strides = _row_major_strides(shape)
    ndim = len(shape)
    if ndim > 0:
        shape_c = (ctypes.c_int64 * ndim)(*shape)
        strides_c = (ctypes.c_int64 * ndim)(*strides)
    else:
        shape_c = None
        strides_c = None

    with dev._lock:
        ptr = _lib().pahoe_buf_export_vulkan_dlpack(
            dev._ptr,
            array.buffer._ptr,
            ndim,
            shape_c,
            strides_c,
            code,
            bits,
            lanes,
            versioned,
            ht_code,
            force_copy,
        )
    if not ptr:
        raise RuntimeError(f"pahoe_buf_export_vulkan_dlpack failed: {_err()}")

    cap_name = b"dltensor_versioned" if versioned else b"dltensor"
    return _PyCapsule_New(ptr, cap_name, dtor_ptr)


def import_vulkan_dlpack(capsule: Any, *, device: Any = None, copy: Optional[bool] = None):
    """Import a ``kDLVulkan`` (device type 7) DLPack PyCapsule into a ``pahoe.Array``."""
    from .array import Array, _pad_buffer_shape
    from .runtime import Buffer, _err, _lib, _PahoeDLPackImportMetaC

    if type(capsule).__name__ != "PyCapsule":
        raise BufferError(f"Expected a DLPack PyCapsule, got {type(capsule).__name__}.")

    name = _PyCapsule_GetName(capsule)
    if name == b"dltensor_versioned":
        versioned = 1
        used_name = b"used_dltensor_versioned"
    elif name == b"dltensor":
        versioned = 0
        used_name = b"used_dltensor"
    elif name is not None and name.startswith(b"used_"):
        raise BufferError(f"DLPack capsule {name.decode('ascii', errors='replace')!r} has already been consumed.")
    else:
        raise BufferError(
            f"Expected DLPack PyCapsule named 'dltensor_versioned' or 'dltensor', got {name!r}."
        )

    dev = _resolve_device(device)
    if not vulkan_dlpack_supported(dev):
        raise NotImplementedError(
            f"Vulkan GPU DLPack import is not available on device {dev.name!r}: "
            "VK_KHR_external_memory_fd / vkinterop buffer support is missing. "
            "Use pahoe.from_dlpack() for CPU-staged handoff."
        )

    ptr = _PyCapsule_GetPointer(capsule, name)
    if not ptr:
        raise BufferError("DLPack PyCapsule contains a NULL pointer.")

    meta = _PahoeDLPackImportMetaC()
    lib = _lib()
    with dev._lock:
        buf_ptr = lib.pahoe_buf_import_vulkan_dlpack(dev._ptr, ptr, versioned, ctypes.byref(meta))
        if not buf_ptr:
            raise RuntimeError(f"pahoe_buf_import_vulkan_dlpack failed: {_err()}")
        spec = (int(meta.dtype_code), int(meta.dtype_bits), int(meta.dtype_lanes))
        dtype = _DLPACK_TO_NUMPY.get(spec)
        if dtype is None:
            lib.pahoe_buf_destroy(dev._ptr, buf_ptr)
            raise NotImplementedError(f"Unsupported DLPack dtype tuple (code, bits, lanes)={spec}.")

        is_read_only = bool(int(meta.flags) & _DLPACK_FLAG_READ_ONLY)
        if is_read_only and copy is False:
            lib.pahoe_buf_destroy(dev._ptr, buf_ptr)
            raise BufferError(
                "Cannot zero-copy import a read-only kDLVulkan DLPack tensor with copy=False. "
                "Pass copy=None or copy=True to copy into a writable Vulkan buffer."
            )

        if _PyCapsule_SetName(capsule, used_name) != 0:
            lib.pahoe_buf_destroy(dev._ptr, buf_ptr)
            raise RuntimeError("Failed to mark DLPack capsule as consumed.")
        lib.pahoe_dlpack_release(ptr, versioned)

        shape = tuple(int(meta.shape[i]) for i in range(int(meta.ndim)))
        buf = Buffer(dev, _pad_buffer_shape(shape), dtype, buf_ptr)
        dev._live_buffers.add(buf)
    arr = Array(buf, shape=shape, dtype=dtype)
    if is_read_only or copy is True:
        return arr.copy()
    return arr


def empty_shareable(
    shape: Union[int, Sequence[int]],
    dtype: object = np.float32,
    *,
    device: Any = None,
    handle_type: str = "auto",
):
    """Allocate a zero-copy shareable Vulkan ``pahoe.Array`` backed by ``vkinterop``."""
    from .array import Array, _normalize_dtype, _normalize_shape, _pad_buffer_shape

    dt = _normalize_dtype(dtype)
    _check_vulkan_dtype(dt, "external buffer allocation")
    shp = _normalize_shape(shape)
    dev = _resolve_device(device)
    buf = dev.buffer(_pad_buffer_shape(shp), dt, shareable=True, handle_type=handle_type)
    return Array(buf, shape=shp, dtype=dt)


def export_external_buffer(
    array: Any,
    *,
    handle_type: str = "auto",
    copy: Optional[bool] = None,
) -> ExternalBufferHandle:
    """Export an ``FD_CLOEXEC`` external-memory buffer handle (via ``vkinterop``)."""
    from .runtime import _err, _lib, _normalize_handle_type_code, _PahoeExternalBufferDescC

    dev = array.device
    if not vulkan_dlpack_supported(dev):
        raise NotImplementedError(
            f"External buffer export is not available on device {dev.name!r}: "
            "VK_KHR_external_memory_fd / vkinterop buffer support is missing."
        )
    _check_vulkan_dtype(array.dtype, "external buffer export")
    if not getattr(array, "_is_exact_flat", True):
        if copy is False:
            raise BufferError(
                "Cannot zero-copy export a strided or offset view with copy=False. "
                "Pass copy=None or copy=True to materialize a contiguous buffer first."
            )
        array = array.contiguous()
    if copy is False and not array.buffer.is_external:
        raise BufferError(
            "Cannot export a non-shareable pahoe.Array with copy=False. "
            "Allocate with pahoe.dlpack.empty_shareable(...) or pass copy=None/True."
        )
    ht_code = _normalize_handle_type_code(handle_type)
    force_copy = 1 if copy is True else 0
    desc = _PahoeExternalBufferDescC()
    with dev._lock:
        rc = _lib().pahoe_buf_export_external(
            dev._ptr,
            array.buffer._ptr,
            ht_code,
            force_copy,
            ctypes.byref(desc),
        )
    if rc != 0:
        raise RuntimeError(f"pahoe_buf_export_external failed: {_err()}")
    return ExternalBufferHandle(
        fd=int(desc.fd),
        shape=array.shape,
        dtype=array.dtype,
        size=int(desc.size),
        allocation_size=int(desc.allocation_size),
        handle_type=_handle_type_name(int(desc.handle_type)),
        dedicated_allocation=bool(desc.dedicated_allocation),
        is_copied=bool(desc.is_copied),
        device_uuid=bytes(desc.device_uuid),
    )


def import_external_buffer(
    handle_or_fd: Union[ExternalBufferHandle, int],
    shape: Optional[Union[int, Sequence[int]]] = None,
    dtype: object = None,
    *,
    device: Any = None,
    handle_type: Optional[str] = None,
):
    """Import an ``ExternalBufferHandle`` or raw Linux FD into a ``pahoe.Array`` via ``vkinterop``.

    The FD is duplicated internally with ``FD_CLOEXEC``; the caller retains ownership of
    ``handle_or_fd`` / raw ``fd``.
    """
    from .array import Array, _normalize_dtype, _normalize_shape, _pad_buffer_shape, _prod
    from .runtime import Buffer, _err, _lib, _normalize_handle_type_code

    dev = _resolve_device(device)
    if not vulkan_dlpack_supported(dev):
        raise NotImplementedError(
            f"External buffer import is not available on device {dev.name!r}: "
            "VK_KHR_external_memory_fd / vkinterop buffer support is missing."
        )

    if isinstance(handle_or_fd, ExternalBufferHandle):
        fd = handle_or_fd.fd
        shp = handle_or_fd.shape if shape is None else _normalize_shape(shape)
        dt = handle_or_fd.dtype if dtype is None else _normalize_dtype(dtype)
        ht = handle_or_fd.handle_type if handle_type is None else handle_type
        nbytes = handle_or_fd.size
    else:
        if shape is None or dtype is None:
            raise ValueError("shape and dtype are required when importing a raw file descriptor")
        fd = int(handle_or_fd)
        shp = _normalize_shape(shape)
        dt = _normalize_dtype(dtype)
        ht = "auto" if handle_type is None else handle_type
        nbytes = _prod(shp) * dt.itemsize

    _check_vulkan_dtype(dt, "external buffer import")
    ht_code = _normalize_handle_type_code(ht)
    with dev._lock:
        buf_ptr = _lib().pahoe_buf_import_external(dev._ptr, fd, int(nbytes), ht_code)
        if not buf_ptr:
            raise RuntimeError(f"pahoe_buf_import_external failed: {_err()}")
        buf = Buffer(dev, _pad_buffer_shape(shp), dt, buf_ptr)
        dev._live_buffers.add(buf)
    return Array(buf, shape=shp, dtype=dt)


def export_semaphore(
    device: Any = None,
    *,
    timeline: Optional[bool] = None,
    initial_value: int = 0,
    handle_type: str = "opaque_fd",
):
    """Create an exportable external semaphore (``opaque_fd`` or binary ``sync_fd``) via ``vkinterop``."""
    return _resolve_device(device).create_external_semaphore(
        timeline=timeline,
        initial_value=initial_value,
        handle_type=handle_type,
    )


def import_semaphore(
    fd: int,
    device: Any = None,
    *,
    timeline: Optional[bool] = None,
    handle_type: str = "opaque_fd",
):
    """Import an external semaphore (``opaque_fd`` or binary ``sync_fd``) via ``vkinterop``."""
    return _resolve_device(device).import_external_semaphore(
        fd,
        timeline=timeline,
        handle_type=handle_type,
    )

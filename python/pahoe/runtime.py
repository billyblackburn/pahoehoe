"""Thin ctypes wrapper around the slim C11 Vulkan runtime (libpahoe.so)."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import struct
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np

from ._pretty import fmt_bytes, render_box
from .cache import (
    PRECOMPILED_STATS,
    CompileResult,
    compile_slang,
    precompiled_lookup_explicit_text,
    precompiled_lookup_source_text,
    repo_root,
    shader_dir,
    shader_path,
)
from .slang_rt import (
    _PUSH_FMT_MAP,
    Reflection,
    RuntimeCompileResult,
    _normalize_opt_level,
    _parse_reflection,
    _spv_uses_image_or_sampler,
    compile_source_inprocess,
    compile_source_slangc,
    is_inprocess_slang_available,
)


class _PahoeDeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("api_version", ctypes.c_uint32),
        ("subgroup_size", ctypes.c_uint32),
        ("max_workgroup_size", ctypes.c_uint32 * 3),
        ("max_push_constant_size", ctypes.c_uint32),
        ("has_unified_memory", ctypes.c_int32),
        ("force_staging", ctypes.c_int32),
        ("validation_enabled", ctypes.c_int32),
        ("has_float64", ctypes.c_int32),
        ("has_int64", ctypes.c_int32),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("driver_version", ctypes.c_uint32),
        ("driver_name", ctypes.c_char * 128),
        ("driver_info", ctypes.c_char * 128),
    ]


@dataclass(frozen=True)
class DeviceInfo:
    """Structured capabilities and runtime mode of a Vulkan compute Device."""

    name: str
    api_version: str
    subgroup_size: int
    max_workgroup_size: Tuple[int, int, int]
    max_push_constant_size: int
    has_unified_memory: bool
    force_staging: bool
    validation_enabled: bool
    has_float64: bool
    has_int64: bool
    vendor_id: int
    device_id: int
    driver_version: int
    driver_name: str
    driver_info: str

    @property
    def memory_mode(self) -> str:
        return "unified_zero_copy" if (self.has_unified_memory and not self.force_staging) else "discrete_staging"

    def __str__(self) -> str:
        parts = [f"{self.name}", f"Vulkan {self.api_version}", f"subgroup {self.subgroup_size}", self.memory_mode]
        if self.has_float64:
            parts.append("fp64")
        if self.has_int64:
            parts.append("i64")
        return " · ".join(parts)

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted Unicode box describing this Vulkan device's capabilities."""
        driver_desc = " ".join(part for part in (self.driver_name, self.driver_info) if part) or "n/a"
        rows = [
            ("name", self.name),
            ("vulkan_api", self.api_version),
            ("driver", driver_desc),
            ("pci_ids", f"vendor=0x{self.vendor_id:04x} device=0x{self.device_id:04x}"),
            ("subgroup_size", str(self.subgroup_size)),
            ("max_wg_size", str(self.max_workgroup_size)),
            ("max_push_const", f"{self.max_push_constant_size} B"),
            ("memory_mode", self.memory_mode),
            ("float64 / int64", f"{self.has_float64} / {self.has_int64}"),
            ("validation", str(self.validation_enabled)),
        ]
        return render_box(f"DeviceInfo · {self.name}", [(None, rows)], color=color)


class _PahoeMemoryInfoC(ctypes.Structure):
    _fields_ = [
        ("allocated_bytes", ctypes.c_uint64),
        ("reserved_bytes", ctypes.c_uint64),
        ("pool_bytes", ctypes.c_uint64),
        ("pending_bytes", ctypes.c_uint64),
        ("staging_bytes", ctypes.c_uint64),
        ("peak_bytes", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("free_bytes", ctypes.c_uint64),
        ("heap_budget_bytes", ctypes.c_uint64),
        ("heap_usage_bytes", ctypes.c_uint64),
        ("live_buffers", ctypes.c_uint64),
        ("total_allocs", ctypes.c_uint64),
        ("total_frees", ctypes.c_uint64),
        ("has_memory_budget", ctypes.c_int32),
    ]


class _PahoeExternalMemoryCapsC(ctypes.Structure):
    _fields_ = [
        ("has_vkinterop", ctypes.c_int32),
        ("external_memory_fd", ctypes.c_int32),
        ("external_memory_dma_buf", ctypes.c_int32),
        ("external_semaphore_fd", ctypes.c_int32),
        ("opaque_fd_buffer_export", ctypes.c_int32),
        ("opaque_fd_buffer_import", ctypes.c_int32),
        ("dma_buf_buffer_export", ctypes.c_int32),
        ("dma_buf_buffer_import", ctypes.c_int32),
        ("semaphore_opaque_fd_export", ctypes.c_int32),
        ("semaphore_opaque_fd_import", ctypes.c_int32),
        ("timeline_semaphore", ctypes.c_int32),
        ("semaphore_sync_fd_export", ctypes.c_int32),
        ("semaphore_sync_fd_import", ctypes.c_int32),
        ("image_drm_format_modifier", ctypes.c_int32),
        ("default_handle_type", ctypes.c_int32),
        ("device_uuid", ctypes.c_uint8 * 16),
    ]


class _PahoeExternalBufferDescC(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("handle_type", ctypes.c_int32),
        ("dedicated_allocation", ctypes.c_int32),
        ("is_copied", ctypes.c_int32),
        ("size", ctypes.c_uint64),
        ("allocation_size", ctypes.c_uint64),
        ("device_uuid", ctypes.c_uint8 * 16),
    ]


class _PahoeKernelResourceDescC(ctypes.Structure):
    _fields_ = [
        ("binding", ctypes.c_uint32),
        ("set", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class _PahoeKernelArgC(ctypes.Structure):
    _fields_ = [
        ("resource", ctypes.c_void_p),
        ("image_plane", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("sampler", ctypes.c_void_p),
    ]


class _PahoeDLPackImportMetaC(ctypes.Structure):
    _fields_ = [
        ("ndim", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("dtype_code", ctypes.c_uint8),
        ("dtype_bits", ctypes.c_uint8),
        ("dtype_lanes", ctypes.c_uint16),
        ("handle_type", ctypes.c_int32),
        ("dedicated_allocation", ctypes.c_int32),
        ("flags", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("allocation_size", ctypes.c_uint64),
        ("shape", ctypes.c_int64 * 16),
        ("strides", ctypes.c_int64 * 16),
        ("device_uuid", ctypes.c_uint8 * 16),
    ]


def _normalize_handle_type_code(handle_type: Optional[str | int]) -> int:
    if handle_type is None or handle_type == "auto" or handle_type == -1:
        return -1
    if isinstance(handle_type, int):
        if handle_type in (0, 1):
            return handle_type
        raise ValueError(f"Invalid external handle_type code {handle_type!r}; expected 0 ('dma_buf') or 1 ('opaque_fd')")
    low = str(handle_type).strip().lower()
    if low == "dma_buf":
        return 0
    if low == "opaque_fd":
        return 1
    raise ValueError(f"Invalid external handle_type {handle_type!r}; expected 'auto', 'opaque_fd', or 'dma_buf'")


def _normalize_semaphore_handle_type_code(handle_type: Optional[str | int]) -> Tuple[int, str]:
    if handle_type is None:
        return 1, "opaque_fd"
    if isinstance(handle_type, int):
        if handle_type == 1:
            return 1, "opaque_fd"
        if handle_type == 2:
            return 2, "sync_fd"
        raise ValueError(
            f"Invalid semaphore handle_type code {handle_type!r}; expected 1 ('opaque_fd') or 2 ('sync_fd')"
        )
    low = str(handle_type).strip().lower()
    if low == "opaque_fd":
        return 1, "opaque_fd"
    if low == "sync_fd":
        return 2, "sync_fd"
    raise ValueError(f"Invalid semaphore handle_type {handle_type!r}; expected 'opaque_fd' or 'sync_fd'")


@dataclass(frozen=True)
class DeviceStats:
    """Counters for host<->device transfers and compute dispatches on a Device."""

    dispatches: int = 0
    uploads: int = 0
    upload_bytes: int = 0
    downloads: int = 0
    download_bytes: int = 0
    syncs: int = 0
    staged_ops: int = 0

    def __str__(self) -> str:
        s = (
            f"dispatches={self.dispatches} | "
            f"uploads={self.uploads} ({fmt_bytes(self.upload_bytes)}) | "
            f"downloads={self.downloads} ({fmt_bytes(self.download_bytes)}) | "
            f"syncs={self.syncs}"
        )
        if self.staged_ops > 0:
            s += f" | staged_ops={self.staged_ops}"
        return s

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted Unicode box of dispatch and transfer counters."""
        rows = [
            ("dispatches", f"{self.dispatches:,}"),
            ("uploads", f"{self.uploads:,} ({fmt_bytes(self.upload_bytes)})"),
            ("downloads", f"{self.downloads:,} ({fmt_bytes(self.download_bytes)})"),
            ("syncs", f"{self.syncs:,}"),
            ("staged_ops", f"{self.staged_ops:,}"),
        ]
        return render_box("DeviceStats", [(None, rows)], color=color)


def _find_lib() -> Path:
    env_lib = os.environ.get("PAHOE_LIB")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    here = Path(__file__).resolve().parent
    for cand in (
        here / "libpahoe.so",
        repo_root() / "build" / "libpahoe.so",
        repo_root() / "csrc" / "build" / "libpahoe.so",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "libpahoe.so not found. Build it with cmake in csrc/ (see README.md)."
    )


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_find_lib()))
    lib.pahoe_last_error.argtypes = []
    lib.pahoe_last_error.restype = ctypes.c_char_p

    lib.pahoe_device_count.argtypes = []
    lib.pahoe_device_count.restype = ctypes.c_int32
    lib.pahoe_ctx_create.argtypes = [ctypes.c_int32]
    lib.pahoe_ctx_create.restype = ctypes.c_void_p
    lib.pahoe_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.pahoe_ctx_destroy.restype = None
    lib.pahoe_trim_pool.argtypes = [ctypes.c_void_p]
    lib.pahoe_trim_pool.restype = None
    lib.pahoe_device_name.argtypes = [ctypes.c_void_p]
    lib.pahoe_device_name.restype = ctypes.c_char_p
    lib.pahoe_device_api_version.argtypes = [ctypes.c_void_p]
    lib.pahoe_device_api_version.restype = ctypes.c_uint32
    lib.pahoe_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PahoeDeviceInfoC)]
    lib.pahoe_device_info.restype = ctypes.c_int32
    lib.pahoe_device_memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PahoeMemoryInfoC)]
    lib.pahoe_device_memory_info.restype = ctypes.c_int32
    lib.pahoe_reset_peak_memory.argtypes = [ctypes.c_void_p]
    lib.pahoe_reset_peak_memory.restype = None

    lib.pahoe_buf_create.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.pahoe_buf_create.restype = ctypes.c_void_p
    lib.pahoe_buf_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.pahoe_buf_destroy.restype = None
    lib.pahoe_buf_size.argtypes = [ctypes.c_void_p]
    lib.pahoe_buf_size.restype = ctypes.c_uint64
    lib.pahoe_buf_is_device_local.argtypes = [ctypes.c_void_p]
    lib.pahoe_buf_is_device_local.restype = ctypes.c_int32
    lib.pahoe_buf_upload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.pahoe_buf_upload.restype = ctypes.c_int32
    lib.pahoe_buf_download.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.pahoe_buf_download.restype = ctypes.c_int32

    lib.pahoe_kernel_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.pahoe_kernel_create.restype = ctypes.c_void_p
    lib.pahoe_kernel_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.pahoe_kernel_destroy.restype = None
    lib.pahoe_kernel_create_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.POINTER(_PahoeKernelResourceDescC),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.pahoe_kernel_create_ex.restype = ctypes.c_void_p
    lib.pahoe_dispatch_resources.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_PahoeKernelArgC),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.pahoe_dispatch_resources.restype = ctypes.c_int32

    lib.pahoe_flush.argtypes = [ctypes.c_void_p]
    lib.pahoe_flush.restype = ctypes.c_int32

    lib.pahoe_dispatch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.pahoe_dispatch.restype = ctypes.c_int32

    # External memory (vkinterop), external semaphores & zero-copy Vulkan DLPack hooks
    lib.pahoe_device_external_memory_caps.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PahoeExternalMemoryCapsC),
    ]
    lib.pahoe_device_external_memory_caps.restype = ctypes.c_int32

    lib.pahoe_buf_create_external.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.pahoe_buf_create_external.restype = ctypes.c_void_p
    lib.pahoe_buf_is_external.argtypes = [ctypes.c_void_p]
    lib.pahoe_buf_is_external.restype = ctypes.c_int32
    lib.pahoe_buf_export_external.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_PahoeExternalBufferDescC),
    ]
    lib.pahoe_buf_export_external.restype = ctypes.c_int32
    lib.pahoe_buf_import_external.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.pahoe_buf_import_external.restype = ctypes.c_void_p

    lib.pahoe_sem_create_external.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.pahoe_sem_create_external.restype = ctypes.c_void_p
    lib.pahoe_sem_import_external.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.pahoe_sem_import_external.restype = ctypes.c_void_p
    lib.pahoe_sem_export_sync_fd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.pahoe_sem_export_sync_fd.restype = ctypes.c_int32
    lib.pahoe_sem_import_sync_fd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.pahoe_sem_import_sync_fd.restype = ctypes.c_int32
    lib.pahoe_sem_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.pahoe_sem_destroy.restype = None
    lib.pahoe_flush_sync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.pahoe_flush_sync.restype = ctypes.c_int32

    lib.pahoe_dlpack_set_capsule_api.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.pahoe_dlpack_set_capsule_api.restype = None
    lib.pahoe_dlpack_capsule_destructor_ptr.argtypes = []
    lib.pahoe_dlpack_capsule_destructor_ptr.restype = ctypes.c_void_p
    lib.pahoe_dlpack_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.pahoe_dlpack_release.restype = None
    lib.pahoe_buf_export_vulkan_dlpack.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint16,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.pahoe_buf_export_vulkan_dlpack.restype = ctypes.c_void_p
    lib.pahoe_buf_import_vulkan_dlpack.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_PahoeDLPackImportMetaC),
    ]
    lib.pahoe_buf_import_vulkan_dlpack.restype = ctypes.c_void_p

    _LIB = lib
    return lib


def _err() -> str:
    msg = _lib().pahoe_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown error"


def _trace_enabled() -> bool:
    val = os.environ.get("PAHOE_TRACE")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


class Buffer:
    """Vulkan storage buffer backed by ``PahoeBuffer``."""

    def __init__(self, device: "Device", shape: Tuple[int, ...], dtype: np.dtype, ptr: int):
        self._device = device
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self._ptr = ptr

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize if self.shape else self.dtype.itemsize

    @property
    def is_device_local(self) -> bool:
        return bool(self._ptr and _lib().pahoe_buf_is_device_local(self._ptr))

    @property
    def is_external(self) -> bool:
        return bool(self._ptr and _lib().pahoe_buf_is_external(self._ptr))

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a zero-transfer Unicode box summary of this Vulkan Buffer."""
        state = "live" if self._ptr else "closed"
        rows = [
            ("shape", str(self.shape)),
            ("dtype", str(self.dtype)),
            ("size", fmt_bytes(self.nbytes)),
            ("device", self._device.name if self._device._ptr else "closed"),
            ("device_local", str(self.is_device_local) if self._ptr else "n/a"),
            ("external", str(self.is_external) if self._ptr else "n/a"),
            ("state", state),
        ]
        return render_box("Buffer", [(None, rows)], color=color)

    def upload(self, arr: np.ndarray) -> None:
        if not self._ptr:
            raise RuntimeError("Cannot upload to a closed Buffer")
        c = np.ascontiguousarray(arr, dtype=self.dtype)
        with self._device._lock:
            rc = _lib().pahoe_buf_upload(self._device._ptr, self._ptr, c.ctypes.data, c.nbytes)
            if rc == 0:
                self._device._record("uploads", c.nbytes, f"upload bytes={c.nbytes} shape={self.shape} dtype={self.dtype}")
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_upload failed: {_err()}")

    def upload_bytes(self, data: bytes | bytearray | memoryview) -> None:
        if not self._ptr:
            raise RuntimeError("Cannot upload to a closed Buffer")
        arr = np.frombuffer(memoryview(data).cast("B"), dtype=np.uint8)
        if arr.nbytes == 0:
            return
        with self._device._lock:
            rc = _lib().pahoe_buf_upload(self._device._ptr, self._ptr, arr.ctypes.data, arr.nbytes)
            if rc == 0:
                self._device._record("uploads", arr.nbytes, f"upload bytes={arr.nbytes} shape={self.shape} dtype={self.dtype}")
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_upload failed: {_err()}")

    def to_bytes(self, nbytes: Optional[int] = None) -> bytes:
        if not self._ptr:
            raise RuntimeError("Cannot download from a closed Buffer")
        nb = self.nbytes if nbytes is None else int(nbytes)
        if nb == 0:
            return b""
        out = np.empty((nb,), dtype=np.uint8)
        with self._device._lock:
            rc = _lib().pahoe_buf_download(self._device._ptr, self._ptr, out.ctypes.data, nb)
            if rc == 0:
                self._device._record("downloads", nb, f"download bytes={nb} shape={self.shape} dtype={self.dtype}")
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_download failed: {_err()}")
        return out.tobytes()

    def to_numpy(self) -> np.ndarray:
        if not self._ptr:
            raise RuntimeError("Cannot download from a closed Buffer")
        out = np.empty(self.shape, dtype=self.dtype)
        with self._device._lock:
            rc = _lib().pahoe_buf_download(self._device._ptr, self._ptr, out.ctypes.data, out.nbytes)
            if rc == 0:
                self._device._record("downloads", out.nbytes, f"download bytes={out.nbytes} shape={self.shape} dtype={self.dtype}")
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_download failed: {_err()}")
        return out

    def close(self) -> None:
        if self._ptr and self._device._ptr:
            with self._device._lock:
                if self._ptr and self._device._ptr:
                    _lib().pahoe_buf_destroy(self._device._ptr, self._ptr)
                    self._ptr = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ExternalSemaphore:
    """Exported or imported Vulkan external semaphore (``OPAQUE_FD`` or ``SYNC_FD``).

    - ``OPAQUE_FD`` (binary or timeline): when created via
      ``Device.create_external_semaphore()``, ``self.fd`` exposes the owned
      ``FD_CLOEXEC`` file descriptor until ``close()``. When imported via
      ``Device.import_external_semaphore(fd)``, ``vkinterop`` duplicates ``fd``
      internally (caller retains ownership of ``fd``) and ``self.fd`` is ``-1``.
    - ``SYNC_FD`` (binary one-shot Linux ``sync_file``): created with
      ``self.fd == -1``; call ``export_sync_fd()`` after ``flush_sync(signal_sem=...)``
      to receive an owned ``FD_CLOEXEC`` fd (or ``-1`` if already signaled). Import
      temporarily with ``import_external_semaphore(fd, handle_type="sync_fd")`` or
      reuse with ``import_sync_fd(fd)`` (``fd == -1`` is valid for already signaled).
    """

    def __init__(
        self,
        device: "Device",
        ptr: int,
        *,
        timeline: bool,
        fd: int = -1,
        handle_type: str = "opaque_fd",
    ):
        self._device = device
        self._ptr = ptr
        self._timeline = bool(timeline)
        self._fd = int(fd)
        self._handle_type = str(handle_type)

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def timeline(self) -> bool:
        return self._timeline

    @property
    def handle_type(self) -> str:
        return self._handle_type

    @property
    def device(self) -> "Device":
        return self._device

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted Unicode box summary of this ExternalSemaphore."""
        state = "live" if (self._ptr and self._device._ptr) else "closed"
        rows = [
            ("handle_type", self._handle_type),
            ("mode", "timeline" if self._timeline else "binary"),
            ("fd", str(self._fd)),
            ("device", self._device.name if self._device._ptr else "closed"),
            ("state", state),
        ]
        return render_box("ExternalSemaphore", [(None, rows)], color=color)

    def export_sync_fd(self) -> int:
        """Export a one-shot ``sync_file`` fd (``FD_CLOEXEC`` or ``-1`` if already signaled).

        Must be called after submitting work that signals this binary ``SYNC_FD``
        semaphore (e.g. ``device.flush_sync(signal_sem=sem)``). Caller owns the
        returned fd when ``>= 0``.
        """
        if not self._ptr or not self._device._ptr:
            raise RuntimeError("ExternalSemaphore is closed")
        if self._timeline or self._handle_type != "sync_fd":
            raise ValueError("export_sync_fd() requires a binary handle_type='sync_fd' semaphore")
        out_fd = ctypes.c_int32(-1)
        with self._device._lock:
            rc = _lib().pahoe_sem_export_sync_fd(self._device._ptr, self._ptr, ctypes.byref(out_fd))
        if rc != 0:
            raise RuntimeError(f"pahoe_sem_export_sync_fd failed: {_err()}")
        return int(out_fd.value)

    def import_sync_fd(self, fd: int) -> None:
        """Temporarily import a ``SYNC_FD`` (``>= 0`` or ``-1`` already signaled) into this binary semaphore.

        ``vkinterop`` duplicates ``fd`` internally when ``>= 0``; caller retains ownership of ``fd``.
        Per Vulkan VUID ``01142``, do not call this on a semaphore still referenced by an
        uncompleted ``flush_sync(..., wait=False)`` submit (use distinct semaphores per
        in-flight pass or call ``device.sync()`` first).
        """
        if not self._ptr or not self._device._ptr:
            raise RuntimeError("ExternalSemaphore is closed")
        if self._timeline:
            raise ValueError("import_sync_fd() requires a binary semaphore (timeline=False)")
        fd_i = int(fd)
        if fd_i < -1:
            raise ValueError(f"Invalid SYNC_FD fd {fd_i!r}; expected >= 0 or -1 for already signaled")
        with self._device._lock:
            rc = _lib().pahoe_sem_import_sync_fd(self._device._ptr, self._ptr, fd_i)
        if rc != 0:
            raise RuntimeError(f"pahoe_sem_import_sync_fd failed: {_err()}")

    def close(self) -> None:
        if self._ptr and self._device._ptr:
            with self._device._lock:
                if self._ptr and self._device._ptr:
                    _lib().pahoe_sem_destroy(self._device._ptr, self._ptr)
                    self._ptr = 0
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __enter__(self) -> "ExternalSemaphore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_KERNEL_RES_STORAGE_BUFFER = 0
_KERNEL_RES_SAMPLED_IMAGE = 1
_KERNEL_RES_STORAGE_IMAGE = 2
_KERNEL_RES_SAMPLER = 3
_KERNEL_RES_COMBINED_IMAGE_SAMPLER = 4
_KERNEL_RES_UNUSED_FLAG = 1
_MAX_KERNEL_RESOURCES = 16


def _iter_reflection_resources(refl: Reflection) -> tuple[tuple[int, object], ...]:
    entries: list[tuple[int, object]] = []
    for bb in refl.buffers:
        entries.append((_KERNEL_RES_STORAGE_BUFFER, bb))
    for im in refl.images:
        kind = _KERNEL_RES_STORAGE_IMAGE if im.writable else _KERNEL_RES_SAMPLED_IMAGE
        entries.append((kind, im))
    for sb in refl.samplers:
        entries.append((_KERNEL_RES_SAMPLER, sb))
    entries.sort(key=lambda item: item[1].binding)
    return tuple(entries)


def _precompiled_search_paths_ok(search_paths: Optional[Iterable[str | Path]]) -> bool:
    """Precompiled built-in records are valid only for the built-in include search path."""
    if not search_paths:
        return True
    try:
        root = shader_dir().resolve()
    except OSError:
        return False
    for inc in search_paths:
        try:
            Path(inc).resolve().relative_to(root)
        except (OSError, ValueError):
            return False
    return True


def _validate_m1_resources(
    refl: Reflection,
    *,
    module_name: str,
    entry: str,
    spv: bytes,
) -> Optional[tuple[tuple[int, object], ...]]:
    if refl.unsupported:
        details = ", ".join(
            f"{u.name!r} (shape={u.shape}, type_kind={u.type_kind}, binding={u.binding})"
            for u in refl.unsupported
        )
        raise ValueError(
            f"Kernel {module_name}:{entry} declares unsupported descriptor resource(s): {details}. "
            "M1 supports StructuredBuffer/ByteAddressBuffer, non-array 2D Texture2D/RWTexture2D, "
            "and SamplerState resources on set 0."
        )
    if not refl.images and not refl.samplers:
        if _spv_uses_image_or_sampler(spv):
            raise RuntimeError(
                f"Kernel {module_name}:{entry} uses image/sampler descriptors, but reflection did not "
                "report image/sampler bindings. Image kernels require the in-process Slang compiler "
                "(libpahoe_slang.so) for descriptor-kind reflection."
            )
        return None
    for im in refl.images:
        if im.combined:
            raise ValueError(
                f"Image binding {im.name!r} (binding {im.binding}) is a Slang combined Sampler2D, which "
                "is not supported by the Python M1 dispatch surface; declare Texture2D + SamplerState "
                "as separate bindings instead."
            )
        if im.shape != "2d" or im.is_array or im.multisample or im.shadow:
            raise ValueError(
                f"Image binding {im.name!r} (binding {im.binding}) has shape={im.shape!r}, "
                f"array={im.is_array}, multisample={im.multisample}, shadow={im.shadow}; "
                "M1 supports only non-array, non-multisample 2D textures."
            )
    entries = _iter_reflection_resources(refl)
    if not entries or len(entries) > _MAX_KERNEL_RESOURCES:
        raise ValueError(
            f"Kernel {module_name}:{entry} declares {len(entries)} descriptor resources; "
            f"M1 supports 1..{_MAX_KERNEL_RESOURCES}."
        )
    if len(refl.buffers) > 8:
        raise ValueError(
            f"Kernel {module_name}:{entry} declares {len(refl.buffers)} storage buffers; "
            "pahoehoe allows at most 8 SSBOs."
        )
    seen: set[int] = set()
    for _kind, obj in entries:
        if obj.set != 0:
            raise ValueError(
                f"Kernel {module_name}:{entry} descriptor {obj.name!r} uses descriptor set {obj.set}; "
                "pahoehoe M1 requires set 0 for all resources."
            )
        if obj.binding in seen:
            raise ValueError(
                f"Kernel {module_name}:{entry} declares duplicate descriptor binding {obj.binding} "
                f"({obj.name!r})."
            )
        seen.add(obj.binding)
    return entries


class Kernel:
    """Compiled Vulkan compute pipeline loaded from Slang SPIR-V."""

    def __init__(
        self,
        device: "Device",
        ptr: int,
        num_buffers: int,
        push_bytes: int,
        compile_info: Optional[CompileResult] = None,
        reflection: Optional[Reflection] = None,
        runtime_compile_info: Optional[RuntimeCompileResult] = None,
        entry: str = "main",
        source: str = "",
        slang_source: Optional[str] = None,
        versioned: bool = False,
    ):
        self._device = device
        self._ptr = ptr
        self.num_buffers = int(num_buffers)
        self.push_bytes = int(push_bytes)
        self.compile_info = compile_info
        self.reflection = reflection
        self.runtime_compile_info = runtime_compile_info
        self.entry = entry
        self.source = source
        self.slang_source = slang_source
        self._versioned = bool(versioned)
        self._resource_entries = (
            _iter_reflection_resources(reflection)
            if (self._versioned and reflection is not None)
            else ()
        )
        self._label = f"{Path(source).name}:{entry}" if source else entry

        # Precompute reflected dispatch metadata once; this path is on every array op.
        buffers = reflection.buffers if reflection is not None else ()
        self._push_fields = reflection.push_fields if reflection is not None else ()
        self._push_field_names = frozenset(f.name for f in self._push_fields)
        self._known_names = frozenset(bb.name for bb in buffers) | self._push_field_names
        self._buffer_specs = tuple(
            (bb.name, bool(bb.used), bool(bb.writable), int(bb.binding)) for bb in buffers
        )
        self._push_plan: tuple[tuple[str, int, int, str, Optional[struct.Struct]], ...] = tuple(
            (
                fld.name,
                int(fld.offset),
                int(fld.count),
                fld.dtype,
                (
                    struct.Struct("<" + _PUSH_FMT_MAP[fld.dtype] * int(fld.count))
                    if fld.dtype in _PUSH_FMT_MAP
                    else None
                ),
            )
            for fld in self._push_fields
        )
        if reflection is not None:
            tx, ty, tz = reflection.threadgroup
            self._tx, self._ty, self._tz = max(int(tx), 1), max(int(ty), 1), max(int(tz), 1)
        else:
            self._tx, self._ty, self._tz = 1, 1, 1
        self._buf_ptrs = (ctypes.c_void_p * max(int(num_buffers), 1))()

    def describe(self) -> str:
        """Return a human- and agent-readable signature describing bindings, push fields, and threadgroup."""
        if self.reflection is None:
            return f"Kernel(buffers={self.num_buffers}, push_bytes={self.push_bytes})"
        r = self.reflection
        parts: list[str] = []
        for bb in r.buffers:
            mode = "rw" if bb.writable else "ro"
            unused = "" if bb.used else " (unused)"
            parts.append(f"{bb.name}: {mode}[{bb.binding}]{unused}")
        for ib in getattr(r, "images", ()):
            mode = "rw" if ib.writable else "ro"
            unused = "" if ib.used else " (unused)"
            parts.append(f"{ib.name}: image<{ib.result_type}>[{ib.binding}]{unused}")
        for sb in getattr(r, "samplers", ()):
            unused = "" if sb.used else " (unused)"
            parts.append(f"{sb.name}: sampler[{sb.binding}]{unused}")
        auto_fields = {"n", "width", "height"}
        for pf in r.push_fields:
            tname = pf.dtype if pf.count == 1 else f"{pf.dtype}[{pf.count}]"
            suffix = "=auto" if pf.name in auto_fields else ""
            parts.append(f"{pf.name}: {tname}{suffix}")
        tx, ty, tz = r.threadgroup
        return f"{r.entry}({', '.join(parts)}) [numthreads({tx}, {ty}, {tz})]"

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted multi-line Unicode summary box for this compiled Kernel."""
        if self.reflection is None:
            return render_box(
                f"Kernel · {self.entry}",
                [
                    (
                        None,
                        [
                            ("entry", self.entry),
                            ("buffers", str(self.num_buffers)),
                            ("push_bytes", f"{self.push_bytes} B"),
                        ],
                    )
                ],
                color=color,
            )
        r = self.reflection
        tx, ty, tz = r.threadgroup
        exec_rows: list[tuple[str, str]] = [
            ("threadgroup", f"({tx}, {ty}, {tz})"),
            ("device", self._device.name),
        ]
        if self.runtime_compile_info is not None:
            rc = self.runtime_compile_info
            exec_rows.append(("spirv", f"{len(rc.spv)} B in {rc.compile_ms:.1f} ms"))

        buf_rows: list[tuple[str, str]] = []
        for bb in r.buffers:
            mode = "rw" if bb.writable else "ro"
            val = bb.name if bb.used else f"{bb.name} (unused)"
            buf_rows.append((f"[{bb.binding}] {mode}", val))

        img_rows: list[tuple[str, str]] = []
        for ib in getattr(r, "images", ()):
            mode = "rw" if ib.writable else "ro"
            val = f"{ib.name} <{ib.result_type}>" if ib.used else f"{ib.name} <{ib.result_type}> (unused)"
            img_rows.append((f"[{ib.binding}] {mode}", val))
        smp_rows: list[tuple[str, str]] = []
        for sb in getattr(r, "samplers", ()):
            val = sb.name if sb.used else f"{sb.name} (unused)"
            smp_rows.append((f"[{sb.binding}]", val))

        auto_fields = {"n", "width", "height"}
        push_rows: list[tuple[str, str]] = []
        for pf in r.push_fields:
            tname = pf.dtype if pf.count == 1 else f"{pf.dtype}[{pf.count}]"
            if pf.name in auto_fields:
                tname = f"{tname} (auto)"
            push_rows.append((pf.name, tname))
        push_rows.append(("total", f"{self.push_bytes} B"))

        sections: list[tuple[Optional[str], Sequence[tuple[str, str]]]] = [
            ("Execution", exec_rows),
            ("Buffers", buf_rows),
            ("Push constants", push_rows),
        ]
        if img_rows:
            sections.append(("Images", img_rows))
        if smp_rows:
            sections.append(("Samplers", smp_rows))
        return render_box(f"Kernel · {r.entry}", sections, color=color)

    def __repr__(self) -> str:
        return f"pahoe.Kernel<{self.describe()}>"

    def __call__(
        self,
        *,
        grid: Optional[Tuple[int, int, int]] = None,
        threads: Optional[int | Tuple[int, ...]] = None,
        push: Optional[bytes] = None,
        **kwargs,
    ) -> None:
        """Reflect-driven dispatch: pass buffers/Arrays and push-constant fields by Slang name.

        If ``grid`` is omitted, the dispatch grid is inferred automatically from ``threads``
        (if given) or from the shape of the first writable buffer using the reflected
        ``[numthreads(tx, ty, tz)]`` threadgroup size. Missing ``n``, ``width``, or ``height``
        push-constant fields are also auto-populated from that buffer's shape.

        For push-constant layouts that reflection cannot model as scalar/vector fields
        (arrays, matrices, nested structs), pass ``push=<raw bytes>`` and omit the push-field
        keyword arguments; explicit ``grid``/``threads`` still control the dispatch.
        """
        if self.reflection is None:
            raise RuntimeError("Keyword dispatch requires reflection metadata (use compile_kernel / load_slang_source).")
        if self._versioned:
            self._call_versioned(grid=grid, threads=threads, push=push, kwargs=kwargs)
            return

        push_field_names = self._push_field_names
        unknown = [k for k in kwargs if k not in self._known_names]
        if unknown:
            raise TypeError(
                f"Unexpected keyword argument(s) for kernel {self.reflection.entry!r}: {', '.join(sorted(unknown))}"
            )
        if push is not None:
            supplied_push = sorted(k for k in kwargs if k in push_field_names)
            if supplied_push:
                raise TypeError(
                    f"Cannot pass both raw push= bytes and push-constant keyword argument(s): {', '.join(supplied_push)}"
                )

        bufs: list[object] = []
        target_buf: object | None = None
        for name, used, writable, binding in self._buffer_specs:
            if name not in kwargs:
                if not used:
                    bufs.append(self._device._dummy_buffer())
                    continue
                raise KeyError(f"Missing required buffer argument {name!r} (binding {binding})")
            arg = kwargs[name]
            if hasattr(arg, "_is_exact_flat") and not arg._is_exact_flat:
                if writable:
                    raise ValueError(
                        f"Writable kernel argument {name!r} requires a contiguous exact-flat Array (got view)"
                    )
                arg = arg.contiguous()
            bufs.append(arg)
            if writable and target_buf is None:
                target_buf = arg
        if target_buf is None and bufs:
            target_buf = bufs[0]

        tx, ty, tz = self._tx, self._ty, self._tz
        shape = tuple(getattr(target_buf, "shape", ())) if target_buf is not None else ()
        total = math.prod(shape) if shape else 0

        if grid is None:
            if threads is not None:
                t_seq = (int(threads),) if isinstance(threads, int) else tuple(int(v) for v in threads)
                nx = t_seq[0] if len(t_seq) >= 1 else 1
                ny = t_seq[1] if len(t_seq) >= 2 else 1
                nz = t_seq[2] if len(t_seq) >= 3 else 1
                grid = ((nx + tx - 1) // tx, (ny + ty - 1) // ty, (nz + tz - 1) // tz)
            elif shape:
                if ty > 1 and len(shape) >= 2:
                    w = int(shape[-1])
                    h = int(shape[-2])
                    d = math.prod(shape[:-2]) if len(shape) > 2 else 1
                    grid = ((w + tx - 1) // tx, (h + ty - 1) // ty, (d + tz - 1) // tz)
                else:
                    grid = ((total + tx - 1) // tx, 1, 1)
            else:
                raise ValueError("Cannot infer dispatch grid without `grid`, `threads`, or a shaped buffer.")

        if push is None:
            push_vals = dict(kwargs)
            if shape:
                if "n" in push_field_names and "n" not in push_vals:
                    push_vals["n"] = total
                if len(shape) >= 2:
                    if "width" in push_field_names and "width" not in push_vals:
                        push_vals["width"] = int(shape[-1])
                    if "height" in push_field_names and "height" not in push_vals:
                        push_vals["height"] = int(shape[-2])
            packed_push = self._pack_push_values(push_vals)
        else:
            packed_push = bytes(push)
            if len(packed_push) != self.reflection.push_bytes:
                raise ValueError(
                    f"Raw push= must be exactly {self.reflection.push_bytes} bytes for {self.reflection.entry!r}, got {len(packed_push)}"
                )
        self.dispatch(bufs, grid, push=packed_push)

    def _pack_push_values(self, values: dict[str, Any]) -> bytes:
        """Pack reflected push fields using precomputed offsets and struct packers."""
        if self.push_bytes == 0:
            return b""
        buf = bytearray(self.push_bytes)
        for name, offset, count, dtype, packer in self._push_plan:
            if name not in values:
                raise KeyError(f"Missing required push-constant argument {name!r} ({dtype})")
            if packer is None:
                raise TypeError(
                    f"Push-constant field {name!r} has layout dtype {dtype!r} that reflection "
                    f"cannot pack as a scalar/vector; pass raw push=<{self.push_bytes} bytes> instead"
                )
            val = values[name]
            if count == 1:
                packer.pack_into(buf, offset, val)
            else:
                seq = tuple(val)
                if len(seq) != count:
                    raise ValueError(f"Field {name!r} expects {count} values, got {len(seq)}")
                packer.pack_into(buf, offset, *seq)
        return bytes(buf)

    def _call_versioned(
        self,
        *,
        grid: Optional[Tuple[int, int, int]],
        threads: Optional[int | Tuple[int, ...]],
        push: Optional[bytes],
        kwargs: dict[str, Any],
    ) -> None:
        from .image import Image, ImagePlane
        from .sampler import Sampler

        r = self.reflection
        assert r is not None
        push_field_names = {f.name for f in r.push_fields}
        known_names = (
            {bb.name for bb in r.buffers}
            | {ib.name for ib in r.images}
            | {sb.name for sb in r.samplers}
            | push_field_names
        )
        unknown = [k for k in kwargs if k not in known_names]
        if unknown:
            raise TypeError(
                f"Unexpected keyword argument(s) for kernel {r.entry!r}: {', '.join(sorted(unknown))}"
            )
        if push is not None:
            supplied_push = sorted(k for k in kwargs if k in push_field_names)
            if supplied_push:
                raise TypeError(
                    f"Cannot pass both raw push= bytes and push-constant keyword argument(s): {', '.join(supplied_push)}"
                )

        specs: list[tuple[int, int, int, int, str, bool]] = []
        target_kind: Optional[str] = None
        target_obj: Any = None
        first_candidate: Optional[tuple[str, Any]] = None
        for kind, obj in self._resource_entries:
            name = obj.name
            used = bool(getattr(obj, "used", True))
            if name not in kwargs:
                if not used:
                    specs.append((kind, 0, 0, 0, name, False))
                    continue
                what = (
                    "buffer" if kind == _KERNEL_RES_STORAGE_BUFFER
                    else "image" if kind in (_KERNEL_RES_SAMPLED_IMAGE, _KERNEL_RES_STORAGE_IMAGE)
                    else "sampler"
                )
                raise KeyError(f"Missing required {what} argument {name!r} (binding {obj.binding})")
            val = kwargs[name]
            if kind == _KERNEL_RES_STORAGE_BUFFER:
                if hasattr(val, "_is_exact_flat") and not val._is_exact_flat:
                    if getattr(obj, "writable", False):
                        raise ValueError(
                            f"Writable kernel argument {name!r} requires a contiguous exact-flat Array (got view)"
                        )
                    val = val.contiguous()
                rb = getattr(val, "buffer", val)
                if not getattr(rb, "_ptr", 0):
                    raise RuntimeError(f"Buffer argument {name!r} is closed")
                if getattr(rb, "_device", None) is not self._device:
                    raise ValueError(f"Buffer argument {name!r} belongs to a different Device")
                specs.append((kind, int(rb._ptr), 0, 0, name, True))
                if first_candidate is None:
                    first_candidate = ("buffer", val)
                if getattr(obj, "writable", False) and target_kind is None:
                    target_kind, target_obj = "buffer", val
            elif kind in (_KERNEL_RES_SAMPLED_IMAGE, _KERNEL_RES_STORAGE_IMAGE):
                if isinstance(val, ImagePlane):
                    img, plane = val.image, int(val.plane)
                elif isinstance(val, Image):
                    img, plane = val, 0
                else:
                    raise TypeError(
                        f"Image argument {name!r} expects a pahoe.Image or pahoe.ImagePlane, "
                        f"got {type(val).__name__}"
                    )
                if not isinstance(img, Image):
                    raise TypeError(f"ImagePlane argument {name!r} does not wrap a pahoe.Image")
                if not getattr(img, "_ptr", 0) or not getattr(self._device, "_ptr", 0):
                    raise RuntimeError(f"Image argument {name!r} is closed")
                if img._device is not self._device:
                    raise ValueError(f"Image argument {name!r} belongs to a different Device")
                if plane < 0 or plane >= img.plane_count:
                    raise ValueError(
                        f"Image argument {name!r} plane {plane} is out of range "
                        f"({img.format} has {img.plane_count} logical plane(s))"
                    )
                if kind == _KERNEL_RES_STORAGE_IMAGE:
                    if "storage" not in img.usage:
                        raise ValueError(
                            f"Image argument {name!r} lacks 'storage' usage; create it with usage including 'storage'"
                        )
                    if img.format == "nv12":
                        raise ValueError(
                            f"Image argument {name!r} is NV12; storage images cannot be multi-planar (sample planes instead)"
                        )
                    specs.append((kind, int(img._ptr), plane, 0, name, True))
                    if first_candidate is None:
                        first_candidate = ("image", img)
                    if target_kind is None:
                        target_kind, target_obj = "image", img
                else:
                    if "sampled" not in img.usage:
                        raise ValueError(
                            f"Image argument {name!r} lacks 'sampled' usage; create it with usage including 'sampled'"
                        )
                    specs.append((kind, int(img._ptr), plane, 0, name, True))
                    if first_candidate is None:
                        first_candidate = ("image", img)
            elif kind == _KERNEL_RES_SAMPLER:
                if not isinstance(val, Sampler):
                    raise TypeError(
                        f"Sampler argument {name!r} expects a pahoe.Sampler, got {type(val).__name__}"
                    )
                if not getattr(val, "_ptr", 0):
                    raise RuntimeError(f"Sampler argument {name!r} is closed")
                if val._device is not self._device:
                    raise ValueError(f"Sampler argument {name!r} belongs to a different Device")
                specs.append((kind, int(val._ptr), 0, 0, name, True))
            else:
                raise RuntimeError(
                    f"Resource {name!r} uses unsupported manifest kind {kind} in Python dispatch"
                )

        if target_kind is None and first_candidate is not None:
            target_kind, target_obj = first_candidate

        tx, ty, tz = r.threadgroup
        tx, ty, tz = max(tx, 1), max(ty, 1), max(tz, 1)
        target_shape: tuple[int, ...] = ()
        target_image: Any = None
        if target_kind == "buffer":
            target_shape = tuple(getattr(target_obj, "shape", ()))
        elif target_kind == "image":
            target_image = target_obj

        if grid is None:
            if threads is not None:
                t_seq = (int(threads),) if isinstance(threads, int) else tuple(int(v) for v in threads)
                nx = t_seq[0] if len(t_seq) >= 1 else 1
                ny = t_seq[1] if len(t_seq) >= 2 else 1
                nz = t_seq[2] if len(t_seq) >= 3 else 1
                grid = ((nx + tx - 1) // tx, (ny + ty - 1) // ty, (nz + tz - 1) // tz)
            elif target_shape:
                total = int(np.prod(target_shape)) if target_shape else 0
                if ty > 1 and len(target_shape) >= 2:
                    w = int(target_shape[-1])
                    h = int(target_shape[-2])
                    d = int(np.prod(target_shape[:-2])) if len(target_shape) > 2 else 1
                    grid = ((w + tx - 1) // tx, (h + ty - 1) // ty, (d + tz - 1) // tz)
                else:
                    grid = ((total + tx - 1) // tx, 1, 1)
            elif target_image is not None:
                w, h = int(target_image.width), int(target_image.height)
                if ty > 1:
                    grid = ((w + tx - 1) // tx, (h + ty - 1) // ty, 1)
                else:
                    total = w * h
                    grid = ((total + tx - 1) // tx, 1, 1)
            else:
                raise ValueError("Cannot infer dispatch grid without `grid`, `threads`, or a resource argument.")

        push_vals = dict(kwargs)
        if target_shape:
            if "n" in push_field_names and "n" not in push_vals:
                push_vals["n"] = int(np.prod(target_shape)) if target_shape else 0
            if len(target_shape) >= 2:
                if "width" in push_field_names and "width" not in push_vals:
                    push_vals["width"] = int(target_shape[-1])
                if "height" in push_field_names and "height" not in push_vals:
                    push_vals["height"] = int(target_shape[-2])
        elif target_image is not None:
            if "width" in push_field_names and "width" not in push_vals:
                push_vals["width"] = int(target_image.width)
            if "height" in push_field_names and "height" not in push_vals:
                push_vals["height"] = int(target_image.height)
            if "n" in push_field_names and "n" not in push_vals:
                push_vals["n"] = int(target_image.width) * int(target_image.height)

        if push is None:
            packed_push = r.pack_push(push_vals, strict=True)
        else:
            packed_push = bytes(push)
            if len(packed_push) != r.push_bytes:
                raise ValueError(
                    f"Raw push= must be exactly {r.push_bytes} bytes for {r.entry!r}, got {len(packed_push)}"
                )
        self._dispatch_resources(specs, grid, push=packed_push)

    def _dispatch_resources(
        self,
        specs: Sequence[tuple[int, int, int, int, str, bool]],
        grid: Tuple[int, int, int],
        push: bytes = b"",
    ) -> None:
        if not self._ptr:
            raise RuntimeError("Cannot dispatch a closed Kernel")
        n = len(specs)
        if n != len(self._resource_entries):
            raise RuntimeError(f"Internal resource argument count mismatch ({n} != {len(self._resource_entries)})")
        c_args = (_PahoeKernelArgC * n)()
        for i, (_kind, res_ptr, plane, sampler_ptr, _name, _used) in enumerate(specs):
            c_args[i].resource = res_ptr or None
            c_args[i].image_plane = int(plane)
            c_args[i].reserved = 0
            c_args[i].sampler = sampler_ptr or None
        if push and type(push) is not bytes:
            push = bytes(push)
        with self._device._lock:
            rc = _lib().pahoe_dispatch_resources(
                self._device._ptr,
                self._ptr,
                c_args,
                n,
                push if push else None,
                len(push),
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
            )
            if rc == 0:
                self._device._record_dispatch(
                    self._label, (int(grid[0]), int(grid[1]), int(grid[2])), n, kind="resources"
                )
        if rc != 0:
            raise RuntimeError(f"pahoe_dispatch_resources failed: {_err()}")

    def _dispatch_fast(
        self,
        raw_bufs: Sequence[object],
        gx: int,
        gy: int,
        gz: int,
        push_bytes: bytes = b"",
    ) -> None:
        """Lean dispatch path for already-validated raw Buffers (used by @pahoe.fuse)."""
        if not self._ptr:
            raise RuntimeError("Cannot dispatch a closed Kernel")
        n = len(raw_bufs)
        push = push_bytes
        if push and type(push) is not bytes:
            push = bytes(push)
        device = self._device
        with device._lock:
            ptrs = self._buf_ptrs
            if n > len(ptrs):
                ptrs = (ctypes.c_void_p * n)()
                self._buf_ptrs = ptrs
            for i, rb in enumerate(raw_bufs):
                ptrs[i] = rb._ptr
            rc = _lib().pahoe_dispatch(
                device._ptr,
                self._ptr,
                ptrs,
                n,
                push if push else None,
                len(push),
                int(gx),
                int(gy),
                int(gz),
            )
            if rc == 0:
                device._record_dispatch(self._label, (int(gx), int(gy), int(gz)), n)
        if rc != 0:
            raise RuntimeError(f"pahoe_dispatch failed: {_err()}")

    def dispatch(
        self,
        buffers: Sequence[object],
        grid: Tuple[int, int, int],
        push: bytes = b"",
    ) -> None:
        if not self._ptr:
            raise RuntimeError("Cannot dispatch a closed Kernel")
        if self._versioned:
            raise RuntimeError(
                "This kernel uses M1 image/sampler resources; use keyword dispatch kernel(...) instead of dispatch(buffers=...)."
            )
        raw_bufs = [getattr(b, "buffer", b) for b in buffers]
        for idx, rb in enumerate(raw_bufs):
            if not getattr(rb, "_ptr", 0):
                raise RuntimeError(f"Buffer argument {idx} is closed")
            if getattr(rb, "_device", None) is not self._device:
                raise ValueError(f"Buffer argument {idx} belongs to a different Device")
        self._dispatch_fast(raw_bufs, grid[0], grid[1], grid[2], push)

    def close(self) -> None:
        if self._ptr and self._device._ptr:
            _lib().pahoe_kernel_destroy(self._device._ptr, self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_LIVE_DEVICES: "weakref.WeakSet[Device]" = weakref.WeakSet()


def sync_all_devices() -> None:
    """Flush and synchronize all active Vulkan Device instances."""
    for dev in list(_LIVE_DEVICES):
        if dev._ptr:
            dev.sync()


class Device:
    """Vulkan compute device handle (thread-safe via a per-device RLock)."""

    @staticmethod
    def count() -> int:
        """Return the number of available Vulkan physical devices."""
        return int(_lib().pahoe_device_count())

    def __init__(self, index: int = 0):
        ptr = _lib().pahoe_ctx_create(int(index))
        if not ptr:
            raise RuntimeError(f"pahoe_ctx_create({index}) failed: {_err()}")
        self._ptr = ptr
        self._index = int(index)
        self._lock = threading.RLock()
        self._kernel_cache: dict[tuple, Kernel] = {}
        self._live_buffers: weakref.WeakSet[Buffer] = weakref.WeakSet()
        self._live_semaphores: weakref.WeakSet[ExternalSemaphore] = weakref.WeakSet()
        self._live_images: weakref.WeakSet = weakref.WeakSet()
        self._live_samplers: weakref.WeakSet = weakref.WeakSet()
        self._dummy_buf: Optional[Buffer] = None
        self._stats = {
            "dispatches": 0,
            "uploads": 0,
            "upload_bytes": 0,
            "downloads": 0,
            "download_bytes": 0,
            "syncs": 0,
            "staged_ops": 0,
        }
        _LIVE_DEVICES.add(self)

    def _record(self, key: str, nbytes: int = 0, detail: str = "") -> None:
        self._stats[key] += 1
        if key == "uploads":
            self._stats["upload_bytes"] += int(nbytes)
        elif key == "downloads":
            self._stats["download_bytes"] += int(nbytes)
        if detail and _trace_enabled():
            print(f"[pahoe-trace] {detail}", file=sys.stderr)

    def _record_dispatch(
        self,
        label: str,
        grid: Tuple[int, int, int],
        nresources: int,
        *,
        kind: str = "buffers",
    ) -> None:
        """Increment dispatch counter and format trace output only when tracing is enabled."""
        self._stats["dispatches"] += 1
        if _trace_enabled():
            print(
                f"[pahoe-trace] dispatch {label} grid={grid} {kind}={nresources}",
                file=sys.stderr,
            )

    def _record_staged(self, op: str = "") -> None:
        with self._lock:
            self._stats["staged_ops"] += 1
        if _trace_enabled():
            print(f"[pahoe-trace] staged op={op}", file=sys.stderr)

    def stats(self) -> DeviceStats:
        """Return a snapshot of dispatch and host<->device transfer counters."""
        with self._lock:
            return DeviceStats(**self._stats)

    def reset_stats(self) -> None:
        """Reset dispatch and transfer counters to zero."""
        with self._lock:
            for key in self._stats:
                self._stats[key] = 0

    def memory_info(self) -> dict[str, object]:
        """Return Vulkan buffer/memory accounting and host<->device transfer totals.

        Bytes are capacity-based (power-of-two backing allocations):
        - ``allocated_bytes``: live buffers owned by Python ``Buffer`` objects
        - ``pool_bytes``: buffers parked in the reuse freelist
        - ``pending_bytes``: deferred frees awaiting batch completion
        - ``staging_bytes``: reusable discrete-transfer staging allocation
        - ``reserved_bytes``: all of the above held by the runtime
        - ``peak_bytes``: high-water mark of ``reserved_bytes``
        - ``free_bytes``/``free_mb``: from VK_EXT_memory_budget when available,
          otherwise ``None``.
        - ``total_allocs``/``total_frees``: backing VkBuffer allocations/frees
          (pool reuse hits are not new allocations).
        """
        with self._lock:
            raw = _PahoeMemoryInfoC()
            rc = _lib().pahoe_device_memory_info(self._ptr, ctypes.byref(raw))
            if rc != 0:
                raise RuntimeError(f"pahoe_device_memory_info failed: {_err()}")
            stats = DeviceStats(**self._stats)
        mb = float(1 << 20)
        has_budget = bool(raw.has_memory_budget)
        info: dict[str, object] = {
            "allocated_bytes": int(raw.allocated_bytes),
            "reserved_bytes": int(raw.reserved_bytes),
            "pool_bytes": int(raw.pool_bytes),
            "pending_bytes": int(raw.pending_bytes),
            "staging_bytes": int(raw.staging_bytes),
            "peak_bytes": int(raw.peak_bytes),
            "total_bytes": int(raw.total_bytes),
            "free_bytes": int(raw.free_bytes) if has_budget else None,
            "heap_budget_bytes": int(raw.heap_budget_bytes) if has_budget else None,
            "heap_usage_bytes": int(raw.heap_usage_bytes) if has_budget else None,
            "live_buffers": int(raw.live_buffers),
            "total_allocs": int(raw.total_allocs),
            "total_frees": int(raw.total_frees),
            "upload_bytes": int(stats.upload_bytes),
            "download_bytes": int(stats.download_bytes),
            "dispatches": int(stats.dispatches),
            "has_memory_budget": has_budget,
            "allocated_mb": round(raw.allocated_bytes / mb, 3),
            "reserved_mb": round(raw.reserved_bytes / mb, 3),
            "pool_mb": round(raw.pool_bytes / mb, 3),
            "pending_mb": round(raw.pending_bytes / mb, 3),
            "staging_mb": round(raw.staging_bytes / mb, 3),
            "peak_mb": round(raw.peak_bytes / mb, 3),
            "total_mb": round(raw.total_bytes / mb, 2),
            "free_mb": round(raw.free_bytes / mb, 2) if has_budget else None,
        }
        return info

    def reset_peak_memory(self) -> None:
        """Reset the reserved-memory high-water mark to current reserved bytes."""
        with self._lock:
            if self._ptr:
                _lib().pahoe_reset_peak_memory(self._ptr)

    def memory_summary(self, *, color: Optional[bool] = None) -> str:
        """Return a human-readable Unicode box memory/transfer summary."""
        m = self.memory_info()
        mb = float(1 << 20)
        free = f"{m['free_mb']:.2f} MB" if m["free_mb"] is not None else "n/a (VK_EXT_memory_budget unavailable)"
        rows = [
            ("Live Allocated", f"{m['allocated_mb']:.3f} MB ({m['live_buffers']:,} buffers)"),
            ("Cached (pool)", f"{m['pool_mb']:.3f} MB"),
            ("Reserved", f"{m['reserved_mb']:.3f} MB"),
            ("Peak Reserved", f"{m['peak_mb']:.3f} MB"),
            ("Device Free", f"{free} / {m['total_mb']:.2f} MB heap"),
            ("Alloc / Free", f"{m['total_allocs']:,} / {m['total_frees']:,}"),
            ("H2D / D2H Copy", f"{m['upload_bytes'] / mb:.3f} MB up / {m['download_bytes'] / mb:.3f} MB down"),
        ]
        return render_box(f"Vulkan Memory Summary ({self.name})", [(None, rows)], color=color)

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted Unicode box combining hardware info, stats, and memory usage."""
        if not self._ptr:
            return render_box(f"Device [{self._index}]", [(None, [("state", "closed")])], color=color)
        info = self.info()
        st = self.stats()
        m = self.memory_info()
        driver_desc = " ".join(part for part in (info.driver_name, info.driver_info) if part) or "n/a"
        hw_rows = [
            ("vulkan_api", info.api_version),
            ("driver", driver_desc),
            ("subgroup_size", str(info.subgroup_size)),
            ("memory_mode", info.memory_mode),
            ("float64 / int64", f"{info.has_float64} / {info.has_int64}"),
        ]
        stat_rows = [
            ("dispatches", f"{st.dispatches:,}"),
            ("uploads", f"{st.uploads:,} ({fmt_bytes(st.upload_bytes)})"),
            ("downloads", f"{st.downloads:,} ({fmt_bytes(st.download_bytes)})"),
            ("syncs", f"{st.syncs:,}"),
        ]
        mem_rows = [
            ("live", f"{m['allocated_mb']:.3f} MB ({m['live_buffers']:,} buffers)"),
            ("pool / reserved", f"{m['pool_mb']:.3f} MB / {m['reserved_mb']:.3f} MB"),
            ("peak", f"{m['peak_mb']:.3f} MB"),
        ]
        if m["free_mb"] is not None:
            mem_rows.append(("heap free", f"{m['free_mb']:.2f} MB / {m['total_mb']:.2f} MB"))
        return render_box(
            f"Device [{self._index}] · {info.name}",
            [("Hardware", hw_rows), ("Stats", stat_rows), ("Memory", mem_rows)],
            color=color,
        )

    def _dummy_buffer(self) -> Buffer:
        with self._lock:
            if self._dummy_buf is None or not self._dummy_buf._ptr:
                self._dummy_buf = self.buffer((1,), np.uint32)
            return self._dummy_buf

    def sync(self) -> None:
        """Flush any queued dispatches in the batch command buffer and wait for completion."""
        if self._ptr:
            with self._lock:
                if self._ptr:
                    rc = _lib().pahoe_flush(self._ptr)
                    if rc == 0:
                        self._record("syncs", 0, "sync/flush")
                    if rc != 0:
                        raise RuntimeError(f"pahoe_flush failed: {_err()}")

    def trim_pool(self) -> None:
        """Flush pending work and release all cached buffers from the freelist pool."""
        if self._ptr:
            with self._lock:
                if self._ptr:
                    _lib().pahoe_trim_pool(self._ptr)

    def cached_kernel(
        self,
        source: str | Path,
        *,
        entry: str = "main",
        num_buffers: int,
        push_bytes: int = 0,
    ) -> Kernel:
        """Load and cache a compiled ``.slang`` file kernel on this Device (thread-safe).

        Retained for built-in operators and compatibility; user-authored kernels should use
        :func:`pahoe.slang_kernel` or :func:`pahoe.compile_kernel`.  When reflection is
        available (in-process Slang or the ``slangc`` fallback), the returned :class:`Kernel`
        supports keyword dispatch and ``num_buffers``/``push_bytes`` are informational.
        """
        key = (str(source), entry, int(num_buffers), int(push_bytes))
        with self._lock:
            kern = self._kernel_cache.get(key)
            if kern is None:
                kern = self.load_slang(
                    source, entry=entry, num_buffers=num_buffers, push_bytes=push_bytes
                )
                self._kernel_cache[key] = kern
            return kern

    @property
    def index(self) -> int:
        return self._index

    @property
    def name(self) -> str:
        raw = _lib().pahoe_device_name(self._ptr)
        return raw.decode("utf-8", errors="replace") if raw else ""

    @property
    def api_version(self) -> str:
        v = int(_lib().pahoe_device_api_version(self._ptr))
        return f"{(v >> 22) & 0x7F}.{(v >> 12) & 0x3FF}.{v & 0xFFF}"

    def info(self) -> DeviceInfo:
        """Return structured Vulkan hardware capabilities and runtime mode."""
        raw = _PahoeDeviceInfoC()
        rc = _lib().pahoe_device_info(self._ptr, ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"pahoe_device_info failed: {_err()}")
        return DeviceInfo(
            name=self.name,
            api_version=self.api_version,
            subgroup_size=int(raw.subgroup_size),
            max_workgroup_size=(
                int(raw.max_workgroup_size[0]),
                int(raw.max_workgroup_size[1]),
                int(raw.max_workgroup_size[2]),
            ),
            max_push_constant_size=int(raw.max_push_constant_size),
            has_unified_memory=bool(raw.has_unified_memory),
            force_staging=bool(raw.force_staging),
            validation_enabled=bool(raw.validation_enabled),
            has_float64=bool(raw.has_float64),
            has_int64=bool(raw.has_int64),
            vendor_id=int(raw.vendor_id),
            device_id=int(raw.device_id),
            driver_version=int(raw.driver_version),
            driver_name=raw.driver_name.decode("utf-8", errors="replace"),
            driver_info=raw.driver_info.decode("utf-8", errors="replace"),
        )

    def external_memory_caps(self) -> dict[str, object]:
        """Return Vulkan external-memory and semaphore interop capabilities probed via vkinterop."""
        if not self._ptr:
            raise RuntimeError("Device is closed")
        raw = _PahoeExternalMemoryCapsC()
        with self._lock:
            rc = _lib().pahoe_device_external_memory_caps(self._ptr, ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"pahoe_device_external_memory_caps failed: {_err()}")
        default_ht = (
            "opaque_fd" if raw.default_handle_type == 1 else ("dma_buf" if raw.default_handle_type == 0 else None)
        )
        return {
            "has_vkinterop": bool(raw.has_vkinterop),
            "external_memory_fd": bool(raw.external_memory_fd),
            "external_memory_dma_buf": bool(raw.external_memory_dma_buf),
            "external_semaphore_fd": bool(raw.external_semaphore_fd),
            "opaque_fd_buffer_export": bool(raw.opaque_fd_buffer_export),
            "opaque_fd_buffer_import": bool(raw.opaque_fd_buffer_import),
            "dma_buf_buffer_export": bool(raw.dma_buf_buffer_export),
            "dma_buf_buffer_import": bool(raw.dma_buf_buffer_import),
            "semaphore_opaque_fd_export": bool(raw.semaphore_opaque_fd_export),
            "semaphore_opaque_fd_import": bool(raw.semaphore_opaque_fd_import),
            "timeline_semaphore": bool(raw.timeline_semaphore),
            "semaphore_sync_fd_export": bool(raw.semaphore_sync_fd_export),
            "semaphore_sync_fd_import": bool(raw.semaphore_sync_fd_import),
            "image_drm_format_modifier": bool(raw.image_drm_format_modifier),
            "default_handle_type": default_ht,
            "device_uuid": bytes(raw.device_uuid),
        }

    def create_external_semaphore(
        self,
        *,
        timeline: Optional[bool] = None,
        initial_value: int = 0,
        handle_type: str = "opaque_fd",
    ) -> ExternalSemaphore:
        """Create an exportable external semaphore (``opaque_fd`` binary/timeline or ``sync_fd`` binary)."""
        if not self._ptr:
            raise RuntimeError("Device is closed")
        ht_code, ht_name = _normalize_semaphore_handle_type_code(handle_type)
        use_timeline = (ht_name != "sync_fd") if timeline is None else bool(timeline)
        if ht_name == "sync_fd" and use_timeline:
            raise ValueError("SYNC_FD external semaphores must be binary (timeline=False)")
        fd = ctypes.c_int32(-1)
        with self._lock:
            ptr = _lib().pahoe_sem_create_external(
                self._ptr,
                1 if use_timeline else 0,
                int(initial_value),
                ht_code,
                ctypes.byref(fd),
            )
            if not ptr:
                raise RuntimeError(f"pahoe_sem_create_external failed: {_err()}")
            sem = ExternalSemaphore(
                self,
                ptr,
                timeline=use_timeline,
                fd=int(fd.value),
                handle_type=ht_name,
            )
            self._live_semaphores.add(sem)
        return sem

    def import_external_semaphore(
        self,
        fd: int,
        *,
        timeline: Optional[bool] = None,
        handle_type: str = "opaque_fd",
    ) -> ExternalSemaphore:
        """Import an external semaphore payload (caller retains ownership of ``fd``)."""
        if not self._ptr:
            raise RuntimeError("Device is closed")
        ht_code, ht_name = _normalize_semaphore_handle_type_code(handle_type)
        use_timeline = (ht_name != "sync_fd") if timeline is None else bool(timeline)
        if ht_name == "sync_fd" and use_timeline:
            raise ValueError("SYNC_FD external semaphores must be binary (timeline=False)")
        with self._lock:
            ptr = _lib().pahoe_sem_import_external(
                self._ptr,
                1 if use_timeline else 0,
                ht_code,
                int(fd),
            )
            if not ptr:
                raise RuntimeError(f"pahoe_sem_import_external failed: {_err()}")
            sem = ExternalSemaphore(
                self,
                ptr,
                timeline=use_timeline,
                fd=-1,
                handle_type=ht_name,
            )
            self._live_semaphores.add(sem)
        return sem

    def create_sampler(
        self,
        *,
        mag_filter: Any = "nearest",
        min_filter: Optional[Any] = None,
        mipmap_mode: Any = "nearest",
        address_u: Any = "clamp_to_edge",
        address_v: Optional[Any] = None,
        address_w: Optional[Any] = None,
        min_lod: float = 0.0,
        max_lod: float = 0.0,
        anisotropy: bool = False,
        max_anisotropy: float = 1.0,
    ) -> Any:
        """Create a Vulkan sampler for M1 image/sampler kernels (owned by this Device)."""
        from .sampler import _create_sampler

        return _create_sampler(
            self,
            mag_filter=mag_filter,
            min_filter=min_filter,
            mipmap_mode=mipmap_mode,
            address_u=address_u,
            address_v=address_v,
            address_w=address_w,
            min_lod=min_lod,
            max_lod=max_lod,
            anisotropy=anisotropy,
            max_anisotropy=max_anisotropy,
        )

    def image_capabilities(
        self,
        *,
        width: int = 64,
        height: int = 64,
        format: str = "rgba8",
        usage: Optional[Any] = None,
        tiling: Any = "auto",
        handle_type: Any = "auto",
        drm_modifier: Optional[int] = None,
        modifier: Optional[int] = None,
    ) -> Any:
        """Query whether an external image configuration is exportable/importable on this Device."""
        from .image import _query_image_capabilities

        return _query_image_capabilities(
            self,
            width=width,
            height=height,
            format=format,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
            drm_modifier=drm_modifier,
            modifier=modifier,
        )

    def create_image(
        self,
        width: int,
        height: int,
        *,
        format: str = "rgba8",
        usage: Optional[Any] = None,
        tiling: Any = "auto",
        handle_type: Any = "auto",
        drm_modifier: Optional[int] = None,
        modifier: Optional[int] = None,
    ) -> Any:
        """Create a 2D external-memory image (vkinterop-backed) owned by this Device.

        ``tiling='auto'`` prefers DMA-BUF + DRM format modifier, then linear/optimal
        external memory (``opaque_fd`` on devices without DMA-BUF). ``drm_modifier``
        (alias ``modifier``) overrides modifier selection when ``tiling='drm_modifier'``
        (``None`` resolves the preferred advertised modifier; 0 means DRM linear).
        """
        from .image import _create_image

        return _create_image(
            self,
            width,
            height,
            format=format,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
            drm_modifier=drm_modifier,
            modifier=modifier,
        )

    def import_image(
        self,
        handle_or_fd: Any,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        format: Optional[str] = None,
        usage: Optional[Any] = None,
        tiling: Optional[Any] = None,
        handle_type: Optional[Any] = None,
        drm_modifier: Optional[int] = None,
        modifier: Optional[int] = None,
        plane_layouts: Optional[Sequence[Any]] = None,
    ) -> Any:
        """Import an :class:`pahoe.ExternalImageHandle` or raw Linux FD into a 2D image.

        The caller retains ownership of the FD/handle (the runtime duplicates it with
        ``FD_CLOEXEC`` internally). Raw FD imports require ``width``, ``height``,
        ``format``, explicit ``tiling``, and an explicit ``drm_modifier`` (alias
        ``modifier``) plus producer ``plane_layouts`` for DRM format-modifier images.
        """
        from .image import _import_image

        return _import_image(
            self,
            handle_or_fd,
            width=width,
            height=height,
            format=format,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
            drm_modifier=drm_modifier,
            modifier=modifier,
            plane_layouts=plane_layouts,
        )

    def flush_sync(
        self,
        *,
        wait_sem: Optional[ExternalSemaphore] = None,
        wait_value: int = 0,
        signal_sem: Optional[ExternalSemaphore] = None,
        signal_value: int = 0,
        wait: bool = True,
    ) -> None:
        """Flush queued dispatches with optional external semaphore wait/signal synchronization.

        When ``wait=False``, submits into the 4-slot in-flight ring and returns
        immediately without calling ``vkWaitForFences`` so work can overlap on the GPU
        across devices, processes, or external APIs. Subsequent host transfers
        (``upload`` / ``download`` / ``to_numpy``), ``sync()``, ``export_external_buffer``,
        and closing the device/semaphores automatically wait for all in-flight submits.
        """
        if not self._ptr:
            raise RuntimeError("Device is closed")
        if wait_sem is not None:
            if not wait_sem._ptr:
                raise RuntimeError("wait_sem is closed")
            if wait_sem._device is not self:
                raise ValueError("wait_sem belongs to a different Device")
        if signal_sem is not None:
            if not signal_sem._ptr:
                raise RuntimeError("signal_sem is closed")
            if signal_sem._device is not self:
                raise ValueError("signal_sem belongs to a different Device")
        with self._lock:
            rc = _lib().pahoe_flush_sync(
                self._ptr,
                wait_sem._ptr if wait_sem is not None else None,
                int(wait_value),
                signal_sem._ptr if signal_sem is not None else None,
                int(signal_value),
                1 if wait else 0,
            )
            if rc == 0 and wait:
                self._record("syncs", 0, "flush_sync")
        if rc != 0:
            raise RuntimeError(f"pahoe_flush_sync failed: {_err()}")

    def buffer(
        self,
        shape: Tuple[int, ...],
        dtype: object = np.float32,
        *,
        shareable: bool = False,
        handle_type: str = "auto",
    ) -> Buffer:
        dt = np.dtype(dtype)
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        nbytes = (math.prod(shp) if shp else 1) * dt.itemsize
        with self._lock:
            if shareable:
                ht_code = _normalize_handle_type_code(handle_type)
                ptr = _lib().pahoe_buf_create_external(self._ptr, nbytes, ht_code)
                if not ptr:
                    raise RuntimeError(f"pahoe_buf_create_external({nbytes}) failed: {_err()}")
            else:
                ptr = _lib().pahoe_buf_create(self._ptr, nbytes)
                if not ptr:
                    raise RuntimeError(f"pahoe_buf_create({nbytes}) failed: {_err()}")
            buf = Buffer(self, shp, dt, ptr)
            self._live_buffers.add(buf)
        return buf

    def from_numpy(self, arr: np.ndarray) -> Buffer:
        c = np.ascontiguousarray(arr)
        buf = self.buffer(c.shape, c.dtype)
        buf.upload(c)
        return buf

    def from_bytes(self, data: bytes | bytearray | memoryview, *, pad_to: int = 4) -> Buffer:
        """Allocate a raw byte Buffer (padded to at least `pad_to` bytes for Vulkan SSBO alignment)."""
        mv = memoryview(data).cast("B")
        n = mv.nbytes
        alloc = max(pad_to, ((n + pad_to - 1) // pad_to) * pad_to) if pad_to > 1 else max(1, n)
        buf = self.buffer((alloc,), np.uint8)
        if n > 0:
            if alloc == n:
                buf.upload_bytes(mv)
            else:
                padded = bytearray(alloc)
                padded[:n] = mv
                buf.upload_bytes(padded)
        else:
            buf.upload_bytes(bytes(alloc))
        return buf

    def _create_reflected_kernel(
        self,
        *,
        entry: str,
        module_name: str,
        spv: bytes,
        refl: Reflection,
        runtime_info: RuntimeCompileResult,
        source: str,
        slang_source: Optional[str],
    ) -> Kernel:
        """Validate reflection and create a Vulkan pipeline for reflected SPIR-V."""
        m1_entries = _validate_m1_resources(refl, module_name=module_name, entry=entry, spv=spv)
        if m1_entries is not None:
            manifest = (_PahoeKernelResourceDescC * len(m1_entries))()
            for i, (kind, obj) in enumerate(m1_entries):
                manifest[i].binding = int(obj.binding)
                manifest[i].set = int(obj.set)
                manifest[i].kind = int(kind)
                manifest[i].flags = 0 if getattr(obj, "used", True) else _KERNEL_RES_UNUSED_FLAG
            spv_buf = ctypes.create_string_buffer(spv, len(spv))
            with self._lock:
                ptr = _lib().pahoe_kernel_create_ex(
                    self._ptr,
                    ctypes.addressof(spv_buf),
                    len(spv),
                    entry.encode("utf-8"),
                    manifest,
                    len(m1_entries),
                    refl.push_bytes,
                )
                if not ptr:
                    raise RuntimeError(f"pahoe_kernel_create_ex({entry}) failed: {_err()}")
                return Kernel(
                    self,
                    ptr,
                    len(refl.buffers),
                    refl.push_bytes,
                    reflection=refl,
                    runtime_compile_info=runtime_info,
                    entry=entry,
                    source=source,
                    slang_source=slang_source,
                    versioned=True,
                )
        if len(refl.buffers) == 0:
            raise ValueError(
                f"Kernel {module_name}:{entry} declares 0 storage buffers; pahoehoe requires 1..8 SSBOs on set 0."
            )
        for expected_idx, bb in enumerate(refl.buffers):
            if bb.set != 0 or bb.binding != expected_idx:
                raise ValueError(
                    f"Kernel {module_name}:{entry} violates strict pahoehoe ABI: buffer {bb.name!r} "
                    f"uses (binding={bb.binding}, set={bb.set}), expected contiguous (binding={expected_idx}, set=0)."
                )
        num_buffers = len(refl.buffers)
        spv_buf = ctypes.create_string_buffer(spv, len(spv))
        with self._lock:
            ptr = _lib().pahoe_kernel_create(
                self._ptr,
                ctypes.addressof(spv_buf),
                len(spv),
                entry.encode("utf-8"),
                num_buffers,
                refl.push_bytes,
            )
            if not ptr:
                raise RuntimeError(f"pahoe_kernel_create({entry}) failed: {_err()}")
            return Kernel(
                self,
                ptr,
                num_buffers,
                refl.push_bytes,
                reflection=refl,
                runtime_compile_info=runtime_info,
                entry=entry,
                source=source,
                slang_source=slang_source,
            )

    def _kernel_from_precompiled(
        self,
        rec: dict,
        *,
        entry: str,
        module_name: str,
        source_label: str,
        slang_source: Optional[str] = None,
    ) -> Kernel:
        """Create a Kernel from a precompiled SPIR-V/reflection manifest record."""
        t0 = time.perf_counter()
        spv_bytes = Path(rec["spv_path"]).read_bytes()
        raw_refl = rec.get("reflection")
        if raw_refl is not None:
            refl = _parse_reflection(raw_refl, entry)
            info = RuntimeCompileResult(True, spv_bytes, refl, "", 0.0, True)
            kern = self._create_reflected_kernel(
                entry=entry,
                module_name=module_name,
                spv=spv_bytes,
                refl=refl,
                runtime_info=info,
                source=source_label,
                slang_source=slang_source,
            )
        else:
            num_buffers = int(rec.get("num_buffers", 0))
            push_bytes = int(rec.get("push_bytes", 0))
            spv_buf = ctypes.create_string_buffer(spv_bytes, len(spv_bytes))
            with self._lock:
                ptr = _lib().pahoe_kernel_create(
                    self._ptr,
                    ctypes.addressof(spv_buf),
                    len(spv_bytes),
                    entry.encode("utf-8"),
                    num_buffers,
                    push_bytes,
                )
                if not ptr:
                    raise RuntimeError(f"pahoe_kernel_create({entry}) failed: {_err()}")
            cinfo = CompileResult(
                spv=spv_bytes,
                spv_path=Path(rec["spv_path"]),
                cache_key="precompiled",
                cache_hit=True,
                compile_ms=0.0,
                reflection_json=None,
            )
            kern = Kernel(
                self,
                ptr,
                num_buffers,
                push_bytes,
                compile_info=cinfo,
                entry=entry,
                source=source_label,
            )
        PRECOMPILED_STATS["hits"] += 1
        PRECOMPILED_STATS["kernel_ms"] += (time.perf_counter() - t0) * 1e3
        return kern

    def load_slang(
        self,
        source: str | Path,
        *,
        entry: str = "main",
        num_buffers: int,
        push_bytes: int = 0,
        include_dirs: Optional[Iterable[str | Path]] = None,
        defines: Sequence[str] = (),
        extra_flags: Sequence[str] = (),
        use_cache: bool = True,
    ) -> Kernel:
        """Load a ``.slang`` file kernel through the same compiled/reflected path as inline kernels.

        The file is read and compiled through :meth:`load_slang_source` (in-process Slang with
        ``slangc`` fallback) using the content-addressed source cache and reflection metadata.
        Multi-entry built-in modules whose selected entry uses overlapping or non-contiguous
        bindings fall back to the explicit ``num_buffers`` / ``push_bytes`` ABI; ``defines`` /
        ``extra_flags`` (``slangc``-only) also use the explicit path without reflection.
        """
        if not defines and not extra_flags:
            path = shader_path(source)
            search_paths = [path.parent]
            if include_dirs:
                search_paths.extend(include_dirs)
            source_text = path.read_text(encoding="utf-8")
            compile_error: Optional[BaseException] = None
            try:
                kern = self.load_slang_source(
                    source_text,
                    entry=entry,
                    module_name=path.stem,
                    search_paths=search_paths,
                    use_cache=use_cache,
                )
            except ValueError:
                # Multi-entry built-in modules may reuse bindings across entries or omit a
                # middle binding for a particular entry; fall back to the explicit ABI below.
                kern = None
            except OSError as exc:
                # No usable Slang compiler (missing or non-runnable binary); the explicit
                # precompiled ABI may still serve this built-in kernel.
                compile_error = exc
                kern = None
            if kern is not None:
                if kern.num_buffers == int(num_buffers) and kern.push_bytes == int(push_bytes):
                    return kern
                kern.close()
            if use_cache:
                # Explicit-ABI precompiled fallback (no reflection metadata in the source path).
                prec_explicit = precompiled_lookup_explicit_text(
                    source_text,
                    entry,
                    optimize=0,
                    num_buffers=int(num_buffers),
                    push_bytes=int(push_bytes),
                )
                if prec_explicit is not None:
                    try:
                        return self._kernel_from_precompiled(
                            prec_explicit,
                            entry=entry,
                            module_name=path.stem,
                            source_label=str(source),
                        )
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
            if compile_error is not None:
                raise compile_error
        res = compile_slang(
            source,
            entry=entry,
            include_dirs=include_dirs,
            defines=defines,
            extra_flags=extra_flags,
            use_cache=use_cache,
        )
        spv_buf = ctypes.create_string_buffer(res.spv, len(res.spv))
        with self._lock:
            ptr = _lib().pahoe_kernel_create(
                self._ptr,
                ctypes.addressof(spv_buf),
                len(res.spv),
                entry.encode("utf-8"),
                int(num_buffers),
                int(push_bytes),
            )
            if not ptr:
                raise RuntimeError(f"pahoe_kernel_create({entry}) failed: {_err()}")
            return Kernel(self, ptr, num_buffers, push_bytes, compile_info=res, entry=entry, source=str(source))

    def load_slang_source(
        self,
        source_code: str,
        *,
        entry: str = "main",
        module_name: str = "live_shader",
        search_paths: Optional[Iterable[str | Path]] = None,
        specialize: Optional[Sequence[str]] = None,
        optimize: str | int = "default",
        use_cache: bool = True,
    ) -> Kernel:
        """Compile Slang source with reflection, using the in-process compiler or ``slangc`` fallback.

        The in-process ``libslang-compiler.so`` bridge provides full reflection (including user
        attributes) and link-time specialization.  If it is unavailable, the same source path is
        compiled through ``slangc`` with parsed ``-reflection-json`` metadata (no user attributes
        or ``specialize=``).
        """
        spec_key = tuple(str(s) for s in (specialize or ()))
        opt_key = _normalize_opt_level(optimize)
        if use_cache:
            prec = precompiled_lookup_source_text(
                source_code, entry, optimize=opt_key, specialize=spec_key
            )
            if prec is not None:
                if not _precompiled_search_paths_ok(search_paths):
                    PRECOMPILED_STATS["misses"] += 1
                else:
                    try:
                        return self._kernel_from_precompiled(
                            prec,
                            entry=entry,
                            module_name=module_name,
                            source_label=module_name,
                            slang_source=source_code,
                        )
                    except (OSError, ValueError, KeyError, TypeError):
                        PRECOMPILED_STATS["misses"] += 1
        compile_fn = compile_source_inprocess if is_inprocess_slang_available() else compile_source_slangc
        res = compile_fn(
            source_code,
            entry=entry,
            module_name=module_name,
            search_paths=search_paths,
            specialize=specialize,
            optimize=optimize,
            use_cache=use_cache,
        )
        if not res.ok or res.reflection is None:
            raise RuntimeError(f"Slang compile failed for {module_name}:{entry}:\n{res.diagnostics}")
        return self._create_reflected_kernel(
            entry=entry,
            module_name=module_name,
            spv=res.spv,
            refl=res.reflection,
            runtime_info=res,
            source=module_name,
            slang_source=source_code,
        )

    def cached_specialized_kernel(
        self,
        rel_path: str | Path,
        *,
        entry: str = "main",
        specialize: Sequence[str] = (),
        optimize: str | int = "high",
        use_cache: bool = True,
    ) -> Kernel:
        """Compile and cache a link-time-specialized Slang kernel from a shader file."""
        spec_key = tuple(str(s) for s in specialize)
        opt_key = _normalize_opt_level(optimize)
        key = ("__spec_file__", str(rel_path), entry, spec_key, opt_key)
        if use_cache:
            with self._lock:
                kern = self._kernel_cache.get(key)
                if kern is not None:
                    return kern
        p = Path(rel_path) if Path(rel_path).is_file() else shader_path(str(rel_path))
        kern = self.load_slang_source(
            p.read_text(encoding="utf-8"),
            entry=entry,
            module_name=p.stem,
            search_paths=[p.parent],
            specialize=spec_key,
            optimize=opt_key,
            use_cache=use_cache,
        )
        if use_cache:
            with self._lock:
                self._kernel_cache[key] = kern
        return kern

    def close(self) -> None:
        if self._ptr:
            with self._lock:
                if not self._ptr:
                    return
                if self._dummy_buf is not None:
                    self._dummy_buf.close()
                    self._dummy_buf = None
                for img in list(self._live_images):
                    img.close()
                self._live_images.clear()
                for smp in list(self._live_samplers):
                    smp.close()
                self._live_samplers.clear()
                for buf in list(self._live_buffers):
                    buf.close()
                self._live_buffers.clear()
                for sem in list(self._live_semaphores):
                    sem.close()
                self._live_semaphores.clear()
                for kern in list(self._kernel_cache.values()):
                    kern.close()
                self._kernel_cache.clear()
                _lib().pahoe_ctx_destroy(self._ptr)
                self._ptr = 0

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_COMPUTE_ENTRY_RE = re.compile(
    r'\[shader\("compute"\)\][^{]*?\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(',
    re.DOTALL,
)


def compile_kernel(
    source_code: str,
    *,
    entry: Optional[str] = None,
    device: Optional[Device] = None,
    search_paths: Optional[Iterable[str | Path]] = None,
    specialize: Optional[Sequence[str]] = None,
    optimize: str | int = "default",
    module_name: Optional[str] = None,
    use_cache: bool = True,
) -> Kernel:
    """Compile a Slang compute kernel from source text with reflection and auto-grid dispatch.

    This is the raw, general inline-kernel entry point; :func:`pahoe.slang_kernel` adds a
    boilerplate generator on top of it.  If ``entry`` is omitted, the first
    ``[shader("compute")]`` entry point in ``source_code`` is selected automatically (falling
    back to ``"main"``).  Successful compiles are cached on disk by source/entry/specialization/
    optimization/compiler fingerprint (``use_cache=False`` bypasses it) and on the target
    ``Device``.
    """
    from .array import default_device

    dev = device or default_device()
    if entry is None:
        m = _COMPUTE_ENTRY_RE.search(source_code)
        entry = m.group(1) if m else "main"

    spec_key = tuple(str(s) for s in (specialize or ()))
    opt_key = _normalize_opt_level(optimize)
    src_hash = hashlib.sha256(source_code.encode("utf-8")).hexdigest()[:24]
    mod_name = module_name or f"kern_{src_hash[:12]}"
    cache_key = ("__source__", src_hash, entry, spec_key, opt_key, mod_name)
    if use_cache:
        kern = dev._kernel_cache.get(cache_key)
        if kern is not None:
            return kern
    kern = dev.load_slang_source(
        source_code,
        entry=entry,
        module_name=mod_name,
        search_paths=search_paths,
        specialize=spec_key,
        optimize=opt_key,
        use_cache=use_cache,
    )
    if use_cache:
        dev._kernel_cache[cache_key] = kern
    return kern

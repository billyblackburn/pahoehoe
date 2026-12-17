"""Thin ctypes wrapper around the slim C11 Vulkan runtime (libpahoe.so)."""

from __future__ import annotations

import ctypes
import os
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from .cache import CompileResult, compile_slang, repo_root
from .slang_rt import Reflection, RuntimeCompileResult, compile_source_inprocess


class _PahoeDeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("api_version", ctypes.c_uint32),
        ("subgroup_size", ctypes.c_uint32),
        ("max_workgroup_size", ctypes.c_uint32 * 3),
        ("max_push_constant_size", ctypes.c_uint32),
        ("has_unified_memory", ctypes.c_int32),
        ("force_staging", ctypes.c_int32),
        ("validation_enabled", ctypes.c_int32),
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
    vendor_id: int
    device_id: int
    driver_version: int
    driver_name: str
    driver_info: str

    @property
    def memory_mode(self) -> str:
        return "unified_zero_copy" if (self.has_unified_memory and not self.force_staging) else "discrete_staging"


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

    lib.pahoe_ctx_create.argtypes = [ctypes.c_int32]
    lib.pahoe_ctx_create.restype = ctypes.c_void_p
    lib.pahoe_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.pahoe_ctx_destroy.restype = None
    lib.pahoe_device_name.argtypes = [ctypes.c_void_p]
    lib.pahoe_device_name.restype = ctypes.c_char_p
    lib.pahoe_device_api_version.argtypes = [ctypes.c_void_p]
    lib.pahoe_device_api_version.restype = ctypes.c_uint32
    lib.pahoe_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PahoeDeviceInfoC)]
    lib.pahoe_device_info.restype = ctypes.c_int32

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

    _LIB = lib
    return lib


def _err() -> str:
    msg = _lib().pahoe_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown error"


class Buffer:
    """Vulkan storage buffer backed by ``PahoeBuffer``."""

    def __init__(self, device: "Device", shape: Tuple[int, ...], dtype: np.dtype, ptr: int):
        self._device = device
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self._ptr = ptr

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize if self.shape else self.dtype.itemsize

    @property
    def is_device_local(self) -> bool:
        return bool(self._ptr and _lib().pahoe_buf_is_device_local(self._ptr))

    def upload(self, arr: np.ndarray) -> None:
        c = np.ascontiguousarray(arr, dtype=self.dtype)
        rc = _lib().pahoe_buf_upload(self._device._ptr, self._ptr, c.ctypes.data, c.nbytes)
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_upload failed: {_err()}")

    def to_numpy(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=self.dtype)
        rc = _lib().pahoe_buf_download(self._device._ptr, self._ptr, out.ctypes.data, out.nbytes)
        if rc != 0:
            raise RuntimeError(f"pahoe_buf_download failed: {_err()}")
        return out

    def close(self) -> None:
        if self._ptr and self._device._ptr:
            _lib().pahoe_buf_destroy(self._device._ptr, self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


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
    ):
        self._device = device
        self._ptr = ptr
        self.num_buffers = int(num_buffers)
        self.push_bytes = int(push_bytes)
        self.compile_info = compile_info
        self.reflection = reflection
        self.runtime_compile_info = runtime_compile_info

    def __call__(self, *, grid: Tuple[int, int, int], **kwargs) -> None:
        """Reflect-driven dispatch: pass buffers and push-constant fields by Slang name."""
        if self.reflection is None:
            raise RuntimeError("Keyword dispatch requires reflection metadata (use dev.load_slang_source).")
        bufs: list[Buffer] = []
        for bb in self.reflection.buffers:
            if bb.name not in kwargs:
                raise KeyError(f"Missing required buffer argument {bb.name!r} (binding {bb.binding})")
            bufs.append(kwargs[bb.name])
        push = self.reflection.pack_push(kwargs)
        self.dispatch(bufs, grid, push=push)

    def dispatch(
        self,
        buffers: Sequence[object],
        grid: Tuple[int, int, int],
        push: bytes = b"",
    ) -> None:
        n = len(buffers)
        arr_t = ctypes.c_void_p * n
        buf_ptrs = arr_t(*(getattr(b, "buffer", b)._ptr for b in buffers))
        push_buf = ctypes.create_string_buffer(push, len(push)) if push else None
        rc = _lib().pahoe_dispatch(
            self._device._ptr,
            self._ptr,
            buf_ptrs,
            n,
            ctypes.addressof(push_buf) if push_buf is not None else None,
            len(push),
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
        )
        if rc != 0:
            raise RuntimeError(f"pahoe_dispatch failed: {_err()}")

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
    """Vulkan compute device handle."""

    def __init__(self, index: int = 0):
        ptr = _lib().pahoe_ctx_create(int(index))
        if not ptr:
            raise RuntimeError(f"pahoe_ctx_create({index}) failed: {_err()}")
        self._ptr = ptr
        self._kernel_cache: dict[tuple, Kernel] = {}
        self._live_buffers: weakref.WeakSet[Buffer] = weakref.WeakSet()
        _LIVE_DEVICES.add(self)

    def sync(self) -> None:
        """Flush any queued dispatches in the batch command buffer and wait for completion."""
        if self._ptr:
            rc = _lib().pahoe_flush(self._ptr)
            if rc != 0:
                raise RuntimeError(f"pahoe_flush failed: {_err()}")

    def cached_kernel(
        self,
        source: str | Path,
        *,
        entry: str = "main",
        num_buffers: int,
        push_bytes: int = 0,
    ) -> Kernel:
        """Load and cache a compiled Slang kernel on this Device."""
        key = (str(source), entry, int(num_buffers), int(push_bytes))
        kern = self._kernel_cache.get(key)
        if kern is None:
            kern = self.load_slang(
                source, entry=entry, num_buffers=num_buffers, push_bytes=push_bytes
            )
            self._kernel_cache[key] = kern
        return kern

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
            vendor_id=int(raw.vendor_id),
            device_id=int(raw.device_id),
            driver_version=int(raw.driver_version),
            driver_name=raw.driver_name.decode("utf-8", errors="replace"),
            driver_info=raw.driver_info.decode("utf-8", errors="replace"),
        )

    def buffer(self, shape: Tuple[int, ...], dtype: object = np.float32) -> Buffer:
        dt = np.dtype(dtype)
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        nbytes = (int(np.prod(shp)) if shp else 1) * dt.itemsize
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
        res = compile_slang(
            source,
            entry=entry,
            include_dirs=include_dirs,
            defines=defines,
            extra_flags=extra_flags,
            use_cache=use_cache,
        )
        spv_buf = ctypes.create_string_buffer(res.spv, len(res.spv))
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
        return Kernel(self, ptr, num_buffers, push_bytes, compile_info=res)

    def load_slang_source(
        self,
        source_code: str,
        *,
        entry: str = "main",
        module_name: str = "live_shader",
        search_paths: Optional[Iterable[str | Path]] = None,
    ) -> Kernel:
        """Compile Slang source in-process via libslang-compiler.so with full reflection."""
        res = compile_source_inprocess(
            source_code, entry=entry, module_name=module_name, search_paths=search_paths
        )
        if not res.ok or res.reflection is None:
            raise RuntimeError(f"In-process Slang compile failed for {module_name}:{entry}:\n{res.diagnostics}")
        refl = res.reflection
        num_buffers = max(len(refl.buffers), 1)
        spv_buf = ctypes.create_string_buffer(res.spv, len(res.spv))
        ptr = _lib().pahoe_kernel_create(
            self._ptr,
            ctypes.addressof(spv_buf),
            len(res.spv),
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
            runtime_compile_info=res,
        )

    def close(self) -> None:
        if self._ptr:
            for buf in list(self._live_buffers):
                buf.close()
            self._live_buffers.clear()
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

"""DLPack protocol surface for `pahoe.Array` (CPU-staged today; Vulkan GPU scaffold).

Array API / DLPack consumers currently exchange a **CPU-staged** capsule:
``Array.__dlpack_device__()`` reports ``(kDLCPU, 0)`` and ``Array.__dlpack__``
downloads contiguous bytes to a NumPy capsule. That is a valid DLPack path for
NumPy/PyTorch/JAX host handoff, but it is not zero-copy Vulkan memory sharing.

The GPU scaffold in this module reserves the native runtime hooks
(``pahoe_buf_export_vulkan_dlpack`` / ``pahoe_buf_import_vulkan_dlpack``) and
the Python entry points (``export_vulkan_dlpack`` / ``import_vulkan_dlpack``)
for a future ``kDLVulkan`` (device type 7) zero-copy path built on Vulkan
external memory (``VK_KHR_external_memory_fd`` + DMA_BUF / OPAQUE_FD) and
external semaphore synchronization. See ``docs/standards/dlpack.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

# DLPack DLDeviceType values from dlpack.h.
DLPACK_DEVICE_CPU = 1      # kDLCPU
DLPACK_DEVICE_VULKAN = 7   # kDLVulkan

_NATIVE_VULKAN_EXPORT_SYMBOL = "pahoe_buf_export_vulkan_dlpack"
_NATIVE_VULKAN_IMPORT_SYMBOL = "pahoe_buf_import_vulkan_dlpack"


@dataclass(frozen=True)
class DLPackCapabilities:
    """Report what the current runtime can honestly do for DLPack handoff."""

    cpu_staged_export: bool
    vulkan_device_export: bool
    vulkan_external_memory: bool
    native_hooks: Tuple[str, ...] = ()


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
    """Return DLPack capabilities for ``device`` (currently CPU-staged handoff only)."""
    del device  # reserved for per-device external-memory feature probing
    hooks = tuple(
        name
        for name in (_NATIVE_VULKAN_EXPORT_SYMBOL, _NATIVE_VULKAN_IMPORT_SYMBOL)
        if _runtime_has_symbol(name)
    )
    # The native hooks are only a scaffold signal; zero-copy export also requires
    # a full capsule/lifetime/semaphore implementation before it is advertised.
    return DLPackCapabilities(
        cpu_staged_export=True,
        vulkan_device_export=False,
        vulkan_external_memory=False,
        native_hooks=hooks,
    )


def dlpack_device(array: Any) -> Tuple[int, int]:
    """Return the DLPack ``(device_type, device_id)`` exported by ``array``."""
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
    """Export a CPU-staged DLPack capsule for ``array``."""
    if dl_device is not None and tuple(dl_device) != (DLPACK_DEVICE_CPU, 0):
        raise BufferError(
            f"pahoe.Array.__dlpack__ exports to CPU dl_device=(1, 0); got unsupported dl_device={dl_device!r}. "
            "Vulkan zero-copy DLPack is scaffolded but not implemented yet; see docs/standards/dlpack.md."
        )
    arr = np.ascontiguousarray(array.to_numpy())
    kwargs: dict[str, Any] = {}
    if stream is not None:
        kwargs["stream"] = stream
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
    """Import any DLPack provider into a GPU ``pahoe.Array`` (host-staged today)."""
    from .array import Array, asarray

    if isinstance(obj, Array):
        out = obj.copy() if copy is True else obj
        if device is None or out.device is device:
            return out
        return asarray(out.to_numpy(), dtype=out.dtype, device=device)
    arr = np.from_dlpack(obj)
    if copy is True:
        arr = np.array(arr, copy=True)
    return asarray(arr, device=device)


def vulkan_dlpack_supported(device: Any = None) -> bool:
    """Whether zero-copy ``kDLVulkan`` DLPack export/import is implemented for ``device``."""
    return capabilities(device).vulkan_external_memory


def export_vulkan_dlpack(array: Any, *, stream: Optional[int] = None):
    """Scaffold for zero-copy Vulkan DLPack export (``kDLVulkan``, device type 7).

    Requires native Vulkan external-memory export (``VK_KHR_external_memory_fd``
    with DMA_BUF / OPAQUE_FD) and external semaphore synchronization. Until that
    ships, use ``array.__dlpack__()`` for CPU-staged DLPack handoff.
    """
    del stream
    if not vulkan_dlpack_supported(getattr(array, "device", None)):
        raise NotImplementedError(
            "Vulkan GPU DLPack export is not implemented yet: pahoe.Array currently exports "
            "CPU-staged capsules via __dlpack__(). Zero-copy kDLVulkan export requires "
            "VK_KHR_external_memory_fd (DMA_BUF/OPAQUE_FD) plus external semaphore sync in "
            "the native runtime; see docs/standards/dlpack.md."
        )
    raise NotImplementedError("Vulkan DLPack export native bridge is scaffold-only")


def import_vulkan_dlpack(capsule: Any, *, device: Any = None):
    """Scaffold for importing a zero-copy ``kDLVulkan`` DLPack capsule.

    Requires Vulkan external-memory import into the runtime's device buffers and
    external semaphore wait/signal wiring; not wired yet.
    """
    del capsule, device
    raise NotImplementedError(
        "Vulkan GPU DLPack import is not implemented yet; use pahoe.from_dlpack() for "
        "CPU-staged DLPack import until VK_KHR_external_memory_fd import lands "
        "(see docs/standards/dlpack.md)."
    )

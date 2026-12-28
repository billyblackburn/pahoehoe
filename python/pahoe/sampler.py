"""Vulkan sampler descriptors for ``pahoe.Image`` and M1 image/sampler kernels.

A :class:`pahoe.Sampler` owns one immutable ``VkSampler`` on a single
:class:`pahoe.Device`. Samplers are bound to Slang ``SamplerState`` parameters
(and to combined image-sampler descriptors where exposed) by
:meth:`pahoe.Kernel.__call__`.
"""

from __future__ import annotations

import ctypes
from typing import Any, Optional

from ._pretty import render_box

_FILTERS = {"nearest": 0, "linear": 1}
_FILTER_NAMES = {v: k for k, v in _FILTERS.items()}

_ADDRESS_MODES = {
    "repeat": 0,
    "mirrored_repeat": 1,
    "clamp_to_edge": 2,
    "clamp_to_border": 3,
}
_ADDRESS_NAMES = {v: k for k, v in _ADDRESS_MODES.items()}


class _CSamplerDesc(ctypes.Structure):
    _fields_ = [
        ("mag_filter", ctypes.c_int32),
        ("min_filter", ctypes.c_int32),
        ("mipmap_mode", ctypes.c_int32),
        ("address_u", ctypes.c_int32),
        ("address_v", ctypes.c_int32),
        ("address_w", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("min_lod", ctypes.c_float),
        ("max_lod", ctypes.c_float),
        ("anisotropy_enable", ctypes.c_int32),
        ("max_anisotropy", ctypes.c_float),
    ]


_BOUND_LIB: Any = None


def _lib():
    """Return the runtime CDLL with sampler function signatures configured."""
    global _BOUND_LIB
    from .runtime import _lib as _runtime_lib

    lib = _runtime_lib()
    if _BOUND_LIB is lib:
        return lib
    vp = ctypes.c_void_p
    lib.pahoe_sampler_create.argtypes = [vp, ctypes.POINTER(_CSamplerDesc)]
    lib.pahoe_sampler_create.restype = vp
    lib.pahoe_sampler_destroy.argtypes = [vp, vp]
    lib.pahoe_sampler_destroy.restype = None
    _BOUND_LIB = lib
    return lib


def _normalize_filter(value: Any, *, what: str) -> tuple[int, str]:
    if isinstance(value, int) and not isinstance(value, bool):
        if value in _FILTER_NAMES:
            return int(value), _FILTER_NAMES[int(value)]
        raise ValueError(f"Invalid sampler {what} code {value!r}; expected 0=nearest or 1=linear")
    name = str(value).strip().lower()
    if name not in _FILTERS:
        raise ValueError(
            f"Unsupported sampler {what} {value!r}; expected 'nearest' or 'linear'"
        )
    return _FILTERS[name], name


def _normalize_address(value: Any, *, what: str) -> tuple[int, str]:
    if isinstance(value, int) and not isinstance(value, bool):
        if value in _ADDRESS_NAMES:
            return int(value), _ADDRESS_NAMES[int(value)]
        raise ValueError(
            f"Invalid sampler {what} code {value!r}; expected repeat, mirrored_repeat, clamp_to_edge, or clamp_to_border"
        )
    name = str(value).strip().lower()
    if name not in _ADDRESS_MODES:
        raise ValueError(
            f"Unsupported sampler {what} {value!r}; expected 'repeat', 'mirrored_repeat', "
            "'clamp_to_edge', or 'clamp_to_border'"
        )
    return _ADDRESS_MODES[name], name


class Sampler:
    """Immutable Vulkan sampler owned by one :class:`pahoe.Device`."""

    def __init__(
        self,
        device: Any,
        ptr: int,
        *,
        mag_filter: str,
        min_filter: str,
        mipmap_mode: str,
        address_u: str,
        address_v: str,
        address_w: str,
        min_lod: float,
        max_lod: float,
        anisotropy: bool,
        max_anisotropy: float,
    ):
        self._device = device
        self._ptr = int(ptr)
        self.mag_filter = str(mag_filter)
        self.min_filter = str(min_filter)
        self.mipmap_mode = str(mipmap_mode)
        self.address_u = str(address_u)
        self.address_v = str(address_v)
        self.address_w = str(address_w)
        self.min_lod = float(min_lod)
        self.max_lod = float(max_lod)
        self.anisotropy = bool(anisotropy)
        self.max_anisotropy = float(max_anisotropy)

    def _check_open(self) -> None:
        if not self._ptr or not getattr(self._device, "_ptr", 0):
            raise RuntimeError("Sampler is closed")

    def summary(self, *, color: Optional[bool] = None) -> str:
        state = "live" if self._ptr and getattr(self._device, "_ptr", 0) else "closed"
        rows = [
            ("mag / min", f"{self.mag_filter} / {self.min_filter}"),
            ("mipmap", self.mipmap_mode),
            ("address", f"{self.address_u}, {self.address_v}, {self.address_w}"),
            ("lod", f"[{self.min_lod}, {self.max_lod}]"),
            ("anisotropy", str(self.max_anisotropy) if self.anisotropy else "off"),
            ("device", self._device.name if getattr(self._device, "_ptr", 0) else "closed"),
            ("state", state),
        ]
        return render_box("Sampler", [(None, rows)], color=color)

    def __repr__(self) -> str:
        if not self._ptr:
            return "pahoe.Sampler(closed)"
        return (
            f"pahoe.Sampler(mag={self.mag_filter!r}, min={self.min_filter!r}, "
            f"mipmap={self.mipmap_mode!r}, address={self.address_u!r})"
        )

    def close(self) -> None:
        if self._ptr and getattr(self._device, "_ptr", 0):
            with self._device._lock:
                if self._ptr and self._device._ptr:
                    _lib().pahoe_sampler_destroy(self._device._ptr, self._ptr)
                    self._ptr = 0

    def __enter__(self) -> "Sampler":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _create_sampler(
    device: Any,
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
) -> Sampler:
    if not device._ptr:
        raise RuntimeError("Device is closed")
    from .runtime import _err

    mag_code, mag_name = _normalize_filter(mag_filter, what="mag_filter")
    min_code, min_name = _normalize_filter(
        mag_filter if min_filter is None else min_filter, what="min_filter"
    )
    mip_code, mip_name = _normalize_filter(mipmap_mode, what="mipmap_mode")
    au_code, au_name = _normalize_address(address_u, what="address_u")
    av_code, av_name = _normalize_address(
        address_u if address_v is None else address_v, what="address_v"
    )
    aw_code, aw_name = _normalize_address(
        address_u if address_w is None else address_w, what="address_w"
    )
    min_lod = float(min_lod)
    max_lod = float(max_lod)
    max_anisotropy = float(max_anisotropy)
    if min_lod < 0.0 or max_lod < 0.0 or min_lod > max_lod:
        raise ValueError(f"Invalid sampler LOD range [{min_lod}, {max_lod}]")
    if anisotropy and not (max_anisotropy > 0.0):
        raise ValueError(f"max_anisotropy must be > 0 when anisotropy is enabled, got {max_anisotropy}")

    desc = _CSamplerDesc()
    desc.mag_filter = mag_code
    desc.min_filter = min_code
    desc.mipmap_mode = mip_code
    desc.address_u = au_code
    desc.address_v = av_code
    desc.address_w = aw_code
    desc.min_lod = min_lod
    desc.max_lod = max_lod
    desc.anisotropy_enable = 1 if anisotropy else 0
    desc.max_anisotropy = max_anisotropy if anisotropy else 1.0
    with device._lock:
        ptr = _lib().pahoe_sampler_create(device._ptr, ctypes.byref(desc))
        if not ptr:
            raise RuntimeError(f"pahoe_sampler_create failed: {_err()}")
        sampler = Sampler(
            device,
            ptr,
            mag_filter=mag_name,
            min_filter=min_name,
            mipmap_mode=mip_name,
            address_u=au_name,
            address_v=av_name,
            address_w=aw_name,
            min_lod=min_lod,
            max_lod=max_lod,
            anisotropy=bool(anisotropy),
            max_anisotropy=max_anisotropy,
        )
        device._live_samplers.add(sampler)
    return sampler


__all__ = ["Sampler"]

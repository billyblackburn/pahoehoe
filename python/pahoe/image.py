"""2D external-memory images (M0 surface over vendored ``vkinterop``).

``pahoe.Image`` owns a 2D Vulkan image (single-plane formats or multi-plane NV12) on
one :class:`pahoe.Device`. M0 exposes explicit create/import/export of Linux external
image handles (``DMA_BUF`` / ``OPAQUE_FD`` with DRM format modifiers and plane layouts)
and synchronous GPU copies to/from ``pahoe.Buffer``/``pahoe.Array``. M1 adds image/sampler
kernel bindings (``Texture2D``/``RWTexture2D``/``SamplerState`` + ``Image.plane()``) and
M2 adds GPU conversion/format/resize helpers (``Image.convert()``, ``Image.resize()``,
and conversion arguments on ``to_array()``/``to_numpy()``).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ._pretty import fmt_bytes, render_box

# Format code -> (C code, natural numpy dtype, shape suffix, plane count, Vulkan bytes/texel)
_FORMAT_NAMES = {
    "rgba8": 0,
    "rgba8_srgb": 1,
    "bgra8": 2,
    "r8": 3,
    "rg8": 4,
    "rgba16f": 5,
    "r32f": 6,
    "rgba32f": 7,
    "nv12": 8,
}
_FORMAT_CODE_NAMES = {v: k for k, v in _FORMAT_NAMES.items()}

_USAGE_CODES = {
    "transfer_src": 1,
    "transfer_dst": 2,
    "sampled": 4,
    "storage": 8,
}
_DEFAULT_USAGE = ("transfer_src", "transfer_dst")

_TILING_NAMES = {
    "auto": -1,
    "linear": 0,
    "optimal": 1,
    "drm_modifier": 2,
}
_TILING_CODE_NAMES = {v: k for k, v in _TILING_NAMES.items()}

_HANDLE_NAMES = {
    "auto": -1,
    "dma_buf": 0,
    "opaque_fd": 1,
}
_HANDLE_CODE_NAMES = {v: k for k, v in _HANDLE_NAMES.items()}

_DRM_MODIFIER_AUTO = (1 << 64) - 1
_MAX_PLANES = 4


class _CImagePlaneLayout(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint64), ("size", ctypes.c_uint64), ("row_pitch", ctypes.c_uint64)]


class _CImageDesc(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("format", ctypes.c_int32),
        ("usage", ctypes.c_uint32),
        ("tiling", ctypes.c_int32),
        ("drm_modifier", ctypes.c_uint64),
        ("handle_type", ctypes.c_int32),
        ("plane_count", ctypes.c_uint32),
        ("plane_layouts", _CImagePlaneLayout * _MAX_PLANES),
    ]


class _CExternalImageDesc(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("handle_type", ctypes.c_int32),
        ("format", ctypes.c_int32),
        ("tiling", ctypes.c_int32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("usage", ctypes.c_uint32),
        ("plane_count", ctypes.c_uint32),
        ("drm_modifier", ctypes.c_uint64),
        ("allocation_size", ctypes.c_uint64),
        ("plane_layouts", _CImagePlaneLayout * _MAX_PLANES),
        ("device_uuid", ctypes.c_uint8 * 16),
    ]


class _CImageCaps(ctypes.Structure):
    _fields_ = [
        ("supported", ctypes.c_int32),
        ("exportable", ctypes.c_int32),
        ("importable", ctypes.c_int32),
        ("handle_type", ctypes.c_int32),
        ("tiling", ctypes.c_int32),
        ("drm_modifier", ctypes.c_uint64),
        ("plane_count", ctypes.c_uint32),
    ]


_BOUND_LIB: Any = None


def _lib():
    """Return the runtime CDLL with image function signatures configured."""
    global _BOUND_LIB
    from .runtime import _lib as _runtime_lib

    lib = _runtime_lib()
    if _BOUND_LIB is lib:
        return lib

    P = ctypes.POINTER
    u32, i32, u64 = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64
    vp = ctypes.c_void_p
    lib.pahoe_image_query_support.argtypes = [vp, P(_CImageDesc), P(_CImageCaps)]
    lib.pahoe_image_query_support.restype = i32
    lib.pahoe_image_create.argtypes = [vp, P(_CImageDesc)]
    lib.pahoe_image_create.restype = vp
    lib.pahoe_image_destroy.argtypes = [vp, vp]
    lib.pahoe_image_destroy.restype = None
    lib.pahoe_image_export.argtypes = [vp, vp, i32, P(_CExternalImageDesc)]
    lib.pahoe_image_export.restype = i32
    lib.pahoe_image_import.argtypes = [vp, P(_CExternalImageDesc)]
    lib.pahoe_image_import.restype = vp
    lib.pahoe_image_copy_to_buffer.argtypes = [vp, vp, u32, vp, u64]
    lib.pahoe_image_copy_to_buffer.restype = i32
    lib.pahoe_image_copy_from_buffer.argtypes = [vp, vp, u32, vp, u64]
    lib.pahoe_image_copy_from_buffer.restype = i32
    lib.pahoe_image_plane_count.argtypes = [vp]
    lib.pahoe_image_plane_count.restype = i32
    lib.pahoe_image_plane_nbytes.argtypes = [vp, u32]
    lib.pahoe_image_plane_nbytes.restype = u64
    lib.pahoe_image_plane_layout.argtypes = [vp, u32, P(_CImagePlaneLayout)]
    lib.pahoe_image_plane_layout.restype = i32
    lib.pahoe_image_allocation_size.argtypes = [vp]
    lib.pahoe_image_allocation_size.restype = u64
    lib.pahoe_image_width.argtypes = [vp]
    lib.pahoe_image_width.restype = i32
    lib.pahoe_image_height.argtypes = [vp]
    lib.pahoe_image_height.restype = i32
    lib.pahoe_image_format.argtypes = [vp]
    lib.pahoe_image_format.restype = i32
    lib.pahoe_image_tiling.argtypes = [vp]
    lib.pahoe_image_tiling.restype = i32
    lib.pahoe_image_handle_type.argtypes = [vp]
    lib.pahoe_image_handle_type.restype = i32
    lib.pahoe_image_usage.argtypes = [vp]
    lib.pahoe_image_usage.restype = u32
    lib.pahoe_image_drm_modifier.argtypes = [vp]
    lib.pahoe_image_drm_modifier.restype = u64
    _BOUND_LIB = lib
    return lib


def _normalize_format(format: Any) -> str:
    name = str(format).strip().lower()
    if name not in _FORMAT_NAMES:
        raise ValueError(
            f"Unsupported image format {format!r}; expected one of {', '.join(sorted(_FORMAT_NAMES))}"
        )
    return name


def _normalize_usage(usage: Any) -> int:
    if usage is None:
        usage = _DEFAULT_USAGE
    if isinstance(usage, int):
        if usage < 0 or (usage & ~0xF):
            raise ValueError(f"Invalid image usage bitmask 0x{usage:x}")
        if usage == 0:
            raise ValueError("image usage cannot be empty")
        return usage
    if isinstance(usage, str):
        keys = [usage]
    else:
        keys = [str(u) for u in usage]
    if not keys:
        raise ValueError("image usage cannot be empty")
    bits = 0
    for key in keys:
        k = key.strip().lower()
        if k == "default":
            bits |= _USAGE_CODES["transfer_src"] | _USAGE_CODES["transfer_dst"]
            continue
        if k not in _USAGE_CODES:
            raise ValueError(
                f"Unsupported image usage {key!r}; expected one of {', '.join(_USAGE_CODES)}"
            )
        bits |= _USAGE_CODES[k]
    return bits


def _usage_names(bits: int) -> Tuple[str, ...]:
    names = [name for name, code in _USAGE_CODES.items() if bits & code]
    return tuple(names)


def _normalize_tiling(tiling: Any) -> int:
    if isinstance(tiling, int):
        if tiling in _TILING_CODE_NAMES:
            return int(tiling)
        raise ValueError(f"Invalid image tiling code {tiling!r}")
    name = str(tiling).strip().lower()
    if name not in _TILING_NAMES:
        raise ValueError(
            f"Unsupported image tiling {tiling!r}; expected 'auto', 'linear', 'optimal', or 'drm_modifier'"
        )
    return _TILING_NAMES[name]


def _normalize_handle_type(handle_type: Any) -> int:
    if isinstance(handle_type, int):
        if handle_type in _HANDLE_CODE_NAMES:
            return int(handle_type)
        raise ValueError(f"Invalid image handle_type code {handle_type!r}")
    name = str(handle_type).strip().lower()
    if name not in _HANDLE_NAMES:
        raise ValueError(f"Unsupported image handle_type {handle_type!r}; expected 'auto', 'dma_buf', or 'opaque_fd'")
    return _HANDLE_NAMES[name]


def _resolve_modifier(tiling: int, drm_modifier: Optional[int], modifier: Optional[int]) -> int:
    if drm_modifier is not None and modifier is not None and int(drm_modifier) != int(modifier):
        raise ValueError(f"conflicting drm_modifier={drm_modifier} and modifier={modifier}")
    value = drm_modifier if drm_modifier is not None else modifier
    if value is None:
        return _DRM_MODIFIER_AUTO if tiling == _TILING_NAMES["drm_modifier"] else 0
    value = int(value)
    if value < 0:
        raise ValueError(f"drm_modifier must be non-negative, got {value}")
    if tiling != _TILING_NAMES["drm_modifier"] and value != 0:
        raise ValueError("drm_modifier/modifier requires tiling='drm_modifier'")
    return value


def _check_device_uuid(device: Any, handle: "ExternalImageHandle") -> None:
    uuid = handle.device_uuid
    if len(uuid) != 16 or uuid == b"\x00" * 16:
        return
    caps = device.external_memory_caps()
    target = caps.get("device_uuid") if isinstance(caps, dict) else None
    if (
        isinstance(target, (bytes, bytearray))
        and len(target) == 16
        and bytes(target) != b"\x00" * 16
        and bytes(target) != uuid
    ):
        raise ValueError(
            "ExternalImageHandle was exported by a different Vulkan device "
            f"(handle uuid={uuid.hex()}, target uuid={bytes(target).hex()})"
        )


def _plane_geometry(format: str, width: int, height: int, plane: int) -> Tuple[Tuple[int, ...], np.dtype, int]:
    """Return ``(shape, numpy_dtype, tightly_packed_nbytes)`` for a logical plane."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if format == "nv12":
        if width % 2 or height % 2:
            raise ValueError(f"NV12 image requires even width/height, got {width}x{height}")
        if plane == 0:
            return (height, width), np.dtype(np.uint8), width * height
        if plane == 1:
            pw, ph = width // 2, height // 2
            return (ph, pw, 2), np.dtype(np.uint8), pw * ph * 2
        raise ValueError(f"NV12 has 2 planes (0=Y, 1=UV), got plane {plane}")
    if plane != 0:
        raise ValueError(f"format {format!r} is single-plane, got plane {plane}")
    if format in ("rgba8", "rgba8_srgb", "bgra8"):
        return (height, width, 4), np.dtype(np.uint8), width * height * 4
    if format == "r8":
        return (height, width), np.dtype(np.uint8), width * height
    if format == "rg8":
        return (height, width, 2), np.dtype(np.uint8), width * height * 2
    if format == "rgba16f":
        # M0 exposes raw IEEE-754 half bits as uint16; float16 storage/conversion is M2.
        return (height, width, 4), np.dtype(np.uint16), width * height * 8
    if format == "r32f":
        return (height, width), np.dtype(np.float32), width * height * 4
    if format == "rgba32f":
        return (height, width, 4), np.dtype(np.float32), width * height * 16
    raise AssertionError(f"unhandled image format {format!r}")


@dataclass(frozen=True)
class ImagePlaneLayout:
    """Memory-plane layout for a linear or DRM-format-modifier image."""

    offset: int
    size: int
    row_pitch: int


@dataclass(frozen=True)
class ImagePlane:
    """Logical plane selector passed to image kernel keyword arguments."""

    image: Any
    plane: int = 0


@dataclass(frozen=True)
class ImageCapabilities:
    """Result of querying external image support for a configuration."""

    supported: bool
    exportable: bool = False
    importable: bool = False
    handle_type: Optional[str] = None
    tiling: Optional[str] = None
    drm_modifier: int = 0
    plane_count: int = 0

    def __bool__(self) -> bool:
        return self.supported


class ExternalImageHandle:
    """Owned Linux external-memory FD + metadata exported from a ``pahoe.Image``."""

    def __init__(
        self,
        *,
        fd: int,
        width: int,
        height: int,
        format: str,
        usage: Tuple[str, ...],
        handle_type: str,
        tiling: str,
        drm_modifier: int,
        allocation_size: int,
        plane_count: int,
        plane_layouts: Sequence[ImagePlaneLayout],
        device_uuid: bytes,
    ):
        self._fd = int(fd)
        self.width = int(width)
        self.height = int(height)
        self.format = str(format)
        self.usage = tuple(usage)
        self.handle_type = str(handle_type)
        self.tiling = str(tiling)
        self.drm_modifier = int(drm_modifier)
        self.allocation_size = int(allocation_size)
        self.plane_count = int(plane_count)
        self.plane_layouts = tuple(plane_layouts)
        self.device_uuid = bytes(device_uuid)

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def modifier(self) -> int:
        """Alias for ``drm_modifier`` (0 when tiling is linear/optimal)."""
        return self.drm_modifier

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __enter__(self) -> "ExternalImageHandle":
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
            f"ExternalImageHandle(fd={self._fd}, width={self.width}, height={self.height}, "
            f"format={self.format!r}, handle_type={self.handle_type!r}, tiling={self.tiling!r}, "
            f"modifier=0x{self.drm_modifier:x}, planes={self.plane_count}, "
            f"allocation_size={self.allocation_size})"
        )


class Image:
    """2D Vulkan image with external-memory handles and GPU copy helpers (M0)."""

    def __init__(
        self,
        device: Any,
        ptr: int,
        *,
        width: int,
        height: int,
        format: str,
        usage: Tuple[str, ...],
        tiling: str,
        handle_type: str,
        drm_modifier: int,
        allocation_size: int,
        plane_count: int,
        plane_layouts: Sequence[ImagePlaneLayout],
    ):
        self._device = device
        self._ptr = int(ptr)
        self.width = int(width)
        self.height = int(height)
        self.format = str(format)
        self.usage = tuple(usage)
        self.tiling = str(tiling)
        self.handle_type = str(handle_type)
        self.drm_modifier = int(drm_modifier)
        self.allocation_size = int(allocation_size)
        self.plane_count = int(plane_count)
        self.plane_layouts = tuple(plane_layouts)

    def _check_open(self) -> None:
        if not self._ptr or not getattr(self._device, "_ptr", 0):
            raise RuntimeError("Image is closed")

    def plane_nbytes(self, plane: int = 0) -> int:
        _shape, _dtype, nbytes = _plane_geometry(self.format, self.width, self.height, int(plane))
        return int(nbytes)

    def plane(self, plane: int = 0) -> ImagePlane:
        """Return a logical plane selector for binding this image's plane to a shader image."""
        plane = int(plane)
        if plane < 0 or plane >= self.plane_count:
            raise ValueError(
                f"plane {plane} is out of range; {self.format} has {self.plane_count} logical plane(s)"
            )
        self._check_open()
        return ImagePlane(self, plane)

    @property
    def modifier(self) -> int:
        """Alias for ``drm_modifier`` (0 when tiling is linear/optimal)."""
        return self.drm_modifier

    @property
    def nbytes(self) -> int:
        return sum(self.plane_nbytes(i) for i in range(self.plane_count))

    def summary(self, *, color: Optional[bool] = None) -> str:
        state = "live" if self._ptr and getattr(self._device, "_ptr", 0) else "closed"
        rows = [
            ("size", f"{self.width}x{self.height}"),
            ("format", self.format),
            ("tiling", self.tiling),
            ("handle_type", self.handle_type),
            ("drm_modifier", f"0x{self.drm_modifier:x}"),
            ("planes", str(self.plane_count)),
            ("allocation", fmt_bytes(self.allocation_size)),
            ("usage", ", ".join(self.usage)),
            ("device", self._device.name if getattr(self._device, "_ptr", 0) else "closed"),
            ("state", state),
        ]
        layout_rows = []
        for i, layout in enumerate(self.plane_layouts):
            layout_rows.append(
                (f"plane[{i}]", f"off={layout.offset} size={layout.size} pitch={layout.row_pitch}")
            )
        sections: list[tuple[Optional[str], Any]] = [(None, rows)]
        if layout_rows:
            sections.append(("Memory planes", layout_rows))
        return render_box(f"Image · {self.format} {self.width}x{self.height}", sections, color=color)

    def __repr__(self) -> str:
        state = "closed" if not self._ptr else (
            f"{self.width}x{self.height} {self.format} {self.tiling}/{self.handle_type} "
            f"planes={self.plane_count}"
        )
        return f"pahoe.Image({state})"

    def export_image(self, *, handle_type: Any = "auto") -> ExternalImageHandle:
        """Duplicate an owned FD + metadata for this image (same handle type as created/imported)."""
        self._check_open()
        from .runtime import _err

        ht = _normalize_handle_type(handle_type)
        desc = _CExternalImageDesc()
        with self._device._lock:
            rc = _lib().pahoe_image_export(self._device._ptr, self._ptr, ht, ctypes.byref(desc))
        if rc != 0:
            raise RuntimeError(f"pahoe_image_export failed: {_err()}")
        layouts = tuple(
            ImagePlaneLayout(
                int(desc.plane_layouts[i].offset),
                int(desc.plane_layouts[i].size),
                int(desc.plane_layouts[i].row_pitch),
            )
            for i in range(int(desc.plane_count))
        )
        return ExternalImageHandle(
            fd=int(desc.fd),
            width=int(desc.width),
            height=int(desc.height),
            format=_FORMAT_CODE_NAMES[int(desc.format)],
            usage=_usage_names(int(desc.usage)),
            handle_type=_HANDLE_CODE_NAMES[int(desc.handle_type)],
            tiling=_TILING_CODE_NAMES[int(desc.tiling)],
            drm_modifier=int(desc.drm_modifier),
            allocation_size=int(desc.allocation_size),
            plane_count=int(desc.plane_count),
            plane_layouts=layouts,
            device_uuid=bytes(desc.device_uuid),
        )

    def _resolve_buffer(self, buffer: Any, *, need_size: int, buffer_offset: int) -> Any:
        from .runtime import Buffer

        raw = buffer if isinstance(buffer, Buffer) else getattr(buffer, "buffer", None)
        if not isinstance(raw, Buffer):
            raise TypeError(f"expected a pahoe.Buffer or pahoe.Array, got {type(buffer).__name__}")
        if raw._device is not self._device:
            raise ValueError("buffer belongs to a different Device")
        if not raw._ptr:
            raise RuntimeError("buffer is closed")
        if buffer_offset < 0 or buffer_offset > raw.nbytes - need_size:
            raise ValueError(
                f"buffer range [{buffer_offset}, {buffer_offset + need_size}) exceeds buffer size {raw.nbytes}"
            )
        return raw

    def _check_buffer_offset(self, plane: int, buffer_offset: int) -> None:
        if buffer_offset < 0:
            raise ValueError(f"buffer_offset must be non-negative, got {buffer_offset}")
        shape, dtype, _nbytes = _plane_geometry(self.format, self.width, self.height, plane)
        block_bytes = dtype.itemsize * (shape[-1] if len(shape) == 3 else 1)
        if buffer_offset % block_bytes != 0:
            raise ValueError(
                f"buffer_offset {buffer_offset} must be a multiple of {block_bytes} bytes "
                f"for plane {plane} of format {self.format!r}"
            )

    def to_buffer(self, *, plane: int = 0, buffer: Any = None, buffer_offset: int = 0) -> Any:
        """GPU-copy one image plane into a tightly packed ``pahoe.Buffer`` (no host transfer)."""
        self._check_open()
        from .array import _alloc_out
        from .runtime import _err

        plane = int(plane)
        buffer_offset = int(buffer_offset)
        _shape, _dtype, nbytes = _plane_geometry(self.format, self.width, self.height, plane)
        self._check_buffer_offset(plane, buffer_offset)
        if buffer is None:
            if buffer_offset != 0:
                raise ValueError("buffer_offset requires an explicit buffer=")
            out = _alloc_out(self._device, (nbytes,), np.uint8)
        else:
            out = self._resolve_buffer(buffer, need_size=nbytes, buffer_offset=buffer_offset)
        with self._device._lock:
            rc = _lib().pahoe_image_copy_to_buffer(
                self._device._ptr, self._ptr, plane, out._ptr, buffer_offset
            )
        if rc != 0:
            raise RuntimeError(f"pahoe_image_copy_to_buffer failed: {_err()}")
        return out

    def from_buffer(self, buffer: Any, *, plane: int = 0, buffer_offset: int = 0) -> None:
        """GPU-copy tightly packed bytes from a ``pahoe.Buffer`` (or Array.buffer) into one plane."""
        self._check_open()
        from .runtime import _err

        plane = int(plane)
        buffer_offset = int(buffer_offset)
        _shape, _dtype, nbytes = _plane_geometry(self.format, self.width, self.height, plane)
        self._check_buffer_offset(plane, buffer_offset)
        src = self._resolve_buffer(buffer, need_size=nbytes, buffer_offset=buffer_offset)
        with self._device._lock:
            rc = _lib().pahoe_image_copy_from_buffer(
                self._device._ptr, self._ptr, plane, src._ptr, buffer_offset
            )
        if rc != 0:
            raise RuntimeError(f"pahoe_image_copy_from_buffer failed: {_err()}")

    def to_array(
        self,
        *,
        plane: int = 0,
        dtype: Any = None,
        format: Any = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        filter: str = "nearest",
        matrix: str = "bt601",
        range: str = "full",
    ) -> Any:
        """GPU-copy a plane or GPU-convert the image into a ``pahoe.Array``.

        With no conversion arguments, this is the M0 zero-host-transfer raw plane copy
        (natural shape/dtype). Passing ``dtype``, ``format``, ``width`` or ``height`` runs
        an M2 GPU conversion kernel instead (for example ``nv12.to_array(dtype=pahoe.uint8)``
        returns an ``rgba8`` ``(H, W, 4)`` ``uint8`` array via BT.601 color conversion).
        """
        self._check_open()
        conversion_requested = any(
            v is not None for v in (dtype, format, width, height)
        )
        if conversion_requested:
            from .image_convert import to_array_converted

            if plane != 0:
                raise ValueError(
                    "to_array(plane=...) raw plane copy cannot be combined with dtype/format/resize "
                    "conversion arguments; use plane=0 for conversion"
                )
            return to_array_converted(
                self,
                plane=0,
                dtype=dtype,
                format=format,
                width=width,
                height=height,
                filter=filter,
                matrix=matrix,
                range=range,
            )
        from .array import Array, _alloc_out

        plane = int(plane)
        shape, dtype_nat, nbytes = _plane_geometry(self.format, self.width, self.height, plane)
        buf = _alloc_out(self._device, shape, dtype_nat)
        with self._device._lock:
            from .runtime import _err

            rc = _lib().pahoe_image_copy_to_buffer(
                self._device._ptr, self._ptr, plane, buf._ptr, 0
            )
        if rc != 0:
            raise RuntimeError(f"pahoe_image_copy_to_buffer failed: {_err()}")
        return Array(buf, shape=shape, dtype=dtype_nat)

    def convert(
        self,
        format: Any = None,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        filter: str = "nearest",
        matrix: str = "bt601",
        range: str = "full",
        usage: Any = None,
        tiling: Any = "auto",
        handle_type: Any = "auto",
        drm_modifier: Optional[int] = None,
        modifier: Optional[int] = None,
    ) -> "Image":
        """GPU-convert this image to a new ``pahoe.Image`` (format and/or resize/blit).

        Supports NV12 ↔ RGBA8/RGBA32F/... color conversion (``matrix="bt601"|"bt709"``,
        ``range="full"|"limited"``), channel/format conversions between single-plane
        formats (normalized values; sRGB formats decode on sample and encode on write),
        and nearest/linear resize. No host transfers occur; output images default to
        ``transfer_src|transfer_dst|sampled`` usage so they can be chained into kernels.
        """
        self._check_open()
        from .image_convert import convert_image

        return convert_image(
            self,
            format=format,
            width=width,
            height=height,
            filter=filter,
            matrix=matrix,
            range=range,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
            drm_modifier=drm_modifier,
            modifier=modifier,
        )

    def resize(self, width: int, height: int, *, filter: str = "linear") -> "Image":
        """GPU resize/blit this image to ``(width, height)`` keeping its format."""
        self._check_open()
        from .image_convert import resize_image

        return resize_image(self, int(width), int(height), filter=filter)

    def from_array(self, array: Any, *, plane: int = 0) -> None:
        """GPU-copy a ``pahoe.Array`` (natural shape/dtype) into one image plane."""
        self._check_open()
        from .array import Array

        if not isinstance(array, Array):
            raise TypeError(f"from_array expects a pahoe.Array, got {type(array).__name__}")
        if array.device is not self._device:
            raise ValueError("array belongs to a different Device")
        plane = int(plane)
        shape, dtype, _nbytes = _plane_geometry(self.format, self.width, self.height, plane)
        if tuple(array.shape) != shape:
            raise ValueError(
                f"array shape {tuple(array.shape)} does not match {self.format} plane {plane} shape {shape}"
            )
        if np.dtype(array.dtype) != dtype:
            raise ValueError(
                f"array dtype {array.dtype} does not match {self.format} plane {plane} dtype {dtype}"
            )
        self.from_buffer(array.contiguous().buffer, plane=plane)

    def to_arrays(self) -> Tuple[Any, ...]:
        """GPU-copy all logical planes into a tuple of ``pahoe.Array`` objects."""
        return tuple(self.to_array(plane=i) for i in range(self.plane_count))

    def from_arrays(self, arrays: Sequence[Any]) -> None:
        """GPU-copy one ``pahoe.Array`` per logical plane into this image."""
        seq = tuple(arrays)
        if len(seq) != self.plane_count:
            raise ValueError(f"expected {self.plane_count} arrays for {self.format}, got {len(seq)}")
        for i, arr in enumerate(seq):
            self.from_array(arr, plane=i)

    def to_buffers(self) -> Tuple[Any, ...]:
        """GPU-copy all logical planes into a tuple of tightly packed uint8 ``Buffer``s."""
        return tuple(self.to_buffer(plane=i) for i in range(self.plane_count))

    def from_buffers(self, buffers: Sequence[Any]) -> None:
        """GPU-copy one tightly packed ``Buffer`` (or ``Array.buffer``) per logical plane."""
        seq = tuple(buffers)
        if len(seq) != self.plane_count:
            raise ValueError(f"expected {self.plane_count} buffers for {self.format}, got {len(seq)}")
        for i, buf in enumerate(seq):
            self.from_buffer(buf, plane=i)

    def to_numpy(self, *, plane: int = 0, **kwargs: Any) -> np.ndarray:
        """Explicit host download of one plane (or a GPU-converted array with conversion kwargs)."""
        return self.to_array(plane=plane, **kwargs).to_numpy()

    def from_numpy(self, array: np.ndarray, *, plane: int = 0) -> None:
        """Explicit host upload of one plane (counts as a device upload)."""
        arr = np.ascontiguousarray(array)
        shape, dtype, _nbytes = _plane_geometry(self.format, self.width, self.height, int(plane))
        if arr.shape != shape:
            raise ValueError(f"numpy shape {arr.shape} does not match {self.format} plane shape {shape}")
        if arr.dtype != dtype:
            raise ValueError(
                f"numpy dtype {arr.dtype} does not match {self.format} plane {plane} dtype {dtype}"
            )
        buf = self._device.from_numpy(arr)
        self.from_buffer(buf, plane=int(plane))

    def close(self) -> None:
        if self._ptr and getattr(self._device, "_ptr", 0):
            with self._device._lock:
                if self._ptr and self._device._ptr:
                    _lib().pahoe_image_destroy(self._device._ptr, self._ptr)
                    self._ptr = 0

    def __enter__(self) -> "Image":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _query_image_capabilities(
    device: Any,
    *,
    width: int = 64,
    height: int = 64,
    format: Any = "rgba8",
    usage: Any = None,
    tiling: Any = "auto",
    handle_type: Any = "auto",
    drm_modifier: Optional[int] = None,
    modifier: Optional[int] = None,
) -> ImageCapabilities:
    if not device._ptr:
        raise RuntimeError("Device is closed")
    fmt = _normalize_format(format)
    desc = _CImageDesc()
    desc.width = int(width)
    desc.height = int(height)
    desc.format = _FORMAT_NAMES[fmt]
    desc.usage = _normalize_usage(usage)
    desc.tiling = _normalize_tiling(tiling)
    desc.handle_type = _normalize_handle_type(handle_type)
    desc.drm_modifier = _resolve_modifier(desc.tiling, drm_modifier, modifier)
    caps = _CImageCaps()
    with device._lock:
        rc = _lib().pahoe_image_query_support(device._ptr, ctypes.byref(desc), ctypes.byref(caps))
    if rc != 0 or not caps.supported:
        return ImageCapabilities(supported=False)
    return ImageCapabilities(
        supported=True,
        exportable=bool(caps.exportable),
        importable=bool(caps.importable),
        handle_type=_HANDLE_CODE_NAMES.get(int(caps.handle_type)),
        tiling=_TILING_CODE_NAMES.get(int(caps.tiling)),
        drm_modifier=int(caps.drm_modifier),
        plane_count=int(caps.plane_count),
    )


def _image_from_ptr(device: Any, ptr: int) -> Image:
    lib = _lib()
    plane_count = int(lib.pahoe_image_plane_count(ptr))
    layouts = []
    for i in range(_MAX_PLANES):
        layout = _CImagePlaneLayout()
        rc = lib.pahoe_image_plane_layout(ptr, i, ctypes.byref(layout))
        if rc != 0:
            break
        layouts.append(ImagePlaneLayout(int(layout.offset), int(layout.size), int(layout.row_pitch)))
    return Image(
        device,
        ptr,
        width=int(lib.pahoe_image_width(ptr)),
        height=int(lib.pahoe_image_height(ptr)),
        format=_FORMAT_CODE_NAMES[int(lib.pahoe_image_format(ptr))],
        usage=_usage_names(int(lib.pahoe_image_usage(ptr))),
        tiling=_TILING_CODE_NAMES[int(lib.pahoe_image_tiling(ptr))],
        handle_type=_HANDLE_CODE_NAMES[int(lib.pahoe_image_handle_type(ptr))],
        drm_modifier=int(lib.pahoe_image_drm_modifier(ptr)),
        allocation_size=int(lib.pahoe_image_allocation_size(ptr)),
        plane_count=plane_count,
        plane_layouts=layouts,
    )


def _create_image(
    device: Any,
    width: int,
    height: int,
    *,
    format: Any = "rgba8",
    usage: Any = None,
    tiling: Any = "auto",
    handle_type: Any = "auto",
    drm_modifier: Optional[int] = None,
    modifier: Optional[int] = None,
) -> Image:
    if not device._ptr:
        raise RuntimeError("Device is closed")
    from .runtime import _err

    fmt = _normalize_format(format)
    desc = _CImageDesc()
    desc.width = int(width)
    desc.height = int(height)
    desc.format = _FORMAT_NAMES[fmt]
    desc.usage = _normalize_usage(usage)
    desc.tiling = _normalize_tiling(tiling)
    desc.handle_type = _normalize_handle_type(handle_type)
    desc.drm_modifier = _resolve_modifier(desc.tiling, drm_modifier, modifier)
    with device._lock:
        ptr = _lib().pahoe_image_create(device._ptr, ctypes.byref(desc))
        if not ptr:
            raise RuntimeError(f"pahoe_image_create failed: {_err()}")
        img = _image_from_ptr(device, ptr)
        device._live_images.add(img)
    return img


def _import_image(
    device: Any,
    handle_or_fd: Any,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    format: Any = None,
    usage: Any = None,
    tiling: Any = None,
    handle_type: Any = None,
    drm_modifier: Optional[int] = None,
    modifier: Optional[int] = None,
    plane_layouts: Optional[Sequence[ImagePlaneLayout]] = None,
) -> Image:
    if not device._ptr:
        raise RuntimeError("Device is closed")
    from .runtime import _err

    if drm_modifier is not None and modifier is not None and int(drm_modifier) != int(modifier):
        raise ValueError(f"conflicting drm_modifier={drm_modifier} and modifier={modifier}")
    mod_override = drm_modifier if drm_modifier is not None else modifier

    if isinstance(handle_or_fd, ExternalImageHandle):
        if handle_or_fd.fd < 0:
            raise ValueError("ExternalImageHandle is closed (fd < 0)")
        _check_device_uuid(device, handle_or_fd)
        fd = handle_or_fd.fd
        width = handle_or_fd.width if width is None else int(width)
        height = handle_or_fd.height if height is None else int(height)
        fmt = _normalize_format(handle_or_fd.format if format is None else format)
        usage_bits = _normalize_usage(handle_or_fd.usage if usage is None else usage)
        tiling_code = _normalize_tiling(handle_or_fd.tiling if tiling is None else tiling)
        handle_code = _normalize_handle_type(handle_or_fd.handle_type if handle_type is None else handle_type)
        if mod_override is None:
            modifier_explicit = True
            modifier_value = int(handle_or_fd.drm_modifier)
        else:
            modifier_explicit = True
            modifier_value = int(mod_override)
        layouts = tuple(handle_or_fd.plane_layouts if plane_layouts is None else plane_layouts)
    else:
        if width is None or height is None or format is None:
            raise ValueError("raw fd import requires width=, height=, and format=")
        if tiling is None:
            raise ValueError("raw fd import requires an explicit tiling= ('linear', 'optimal', or 'drm_modifier')")
        fd = int(handle_or_fd)
        width, height = int(width), int(height)
        fmt = _normalize_format(format)
        usage_bits = _normalize_usage(usage)
        tiling_code = _normalize_tiling(tiling)
        if tiling_code == _TILING_NAMES["auto"]:
            raise ValueError("raw fd import requires an explicit tiling (not 'auto')")
        handle_code = _normalize_handle_type("auto" if handle_type is None else handle_type)
        modifier_explicit = mod_override is not None
        modifier_value = int(mod_override) if modifier_explicit else 0
        layouts = tuple(plane_layouts or ())

    if modifier_value < 0:
        raise ValueError(f"drm_modifier must be non-negative, got {modifier_value}")
    if tiling_code == _TILING_NAMES["drm_modifier"]:
        if not modifier_explicit:
            raise ValueError("DRM modifier import requires an explicit drm_modifier= (or modifier=)")
        if modifier_value == _DRM_MODIFIER_AUTO:
            raise ValueError("DRM modifier import requires an explicit modifier (not AUTO)")
    elif modifier_value != 0:
        raise ValueError("drm_modifier/modifier requires tiling='drm_modifier'")

    desc = _CExternalImageDesc()
    desc.fd = fd
    desc.width = width
    desc.height = height
    desc.format = _FORMAT_NAMES[fmt]
    desc.usage = usage_bits
    desc.tiling = tiling_code
    desc.handle_type = handle_code
    # vkinterop derives linear/optimal subresource layouts itself and only accepts
    # explicit producer plane layouts for DRM format modifier tiling.
    if tiling_code == _TILING_NAMES["drm_modifier"]:
        if len(layouts) > _MAX_PLANES:
            raise ValueError(f"plane_layouts supports at most {_MAX_PLANES} planes")
        desc.plane_count = len(layouts)
        for i, layout in enumerate(layouts):
            if not isinstance(layout, ImagePlaneLayout):
                raise TypeError("plane_layouts entries must be ImagePlaneLayout")
            desc.plane_layouts[i].offset = int(layout.offset)
            desc.plane_layouts[i].size = int(layout.size)
            desc.plane_layouts[i].row_pitch = int(layout.row_pitch)
    desc.drm_modifier = int(modifier_value)
    with device._lock:
        ptr = _lib().pahoe_image_import(device._ptr, ctypes.byref(desc))
        if not ptr:
            raise RuntimeError(f"pahoe_image_import failed: {_err()}")
        img = _image_from_ptr(device, ptr)
        device._live_images.add(img)
    return img


__all__ = [
    "ExternalImageHandle",
    "Image",
    "ImageCapabilities",
    "ImagePlane",
    "ImagePlaneLayout",
]

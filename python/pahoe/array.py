"""Thin GPU Array + Python Array API (2025.12) + NEP-13/NEP-18 bridge backed by Slang shaders."""

from __future__ import annotations

import atexit
import builtins
import collections
import contextlib
import math
import struct
import threading
import types
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np

from ._pretty import fmt_bytes, render_box
from .runtime import Buffer, Device

__array_api_version__ = "2025.12"
float32 = np.dtype(np.float32)
float64 = np.dtype(np.float64)
int8 = np.dtype(np.int8)
int16 = np.dtype(np.int16)
int32 = np.dtype(np.int32)
int64 = np.dtype(np.int64)
uint8 = np.dtype(np.uint8)
uint16 = np.dtype(np.uint16)
uint32 = np.dtype(np.uint32)
uint64 = np.dtype(np.uint64)
bool_ = np.dtype(np.bool_)
complex64 = np.dtype(np.complex64)
complex128 = np.dtype(np.complex128)

_SIGNED_INT_DTYPES = (int8, int16, int32, int64)
_UNSIGNED_INT_DTYPES = (uint8, uint16, uint32, uint64)
_ALL_INT_DTYPES = _SIGNED_INT_DTYPES + _UNSIGNED_INT_DTYPES
_INT_BITS = {int8: 8, int16: 16, int32: 32, int64: 64, uint8: 8, uint16: 16, uint32: 32, uint64: 64}
_ALL_DTYPES = (bool_,) + _SIGNED_INT_DTYPES + _UNSIGNED_INT_DTYPES + (float32, float64, complex64, complex128)
# Integer dtypes that use host-staged fallbacks (native GPU kernels cover int32 today).
_HOST_INT_DTYPES = frozenset(dt for dt in _ALL_INT_DTYPES if dt != int32)

# Array API 2025.12 constants
pi = math.pi
e = math.e
inf = math.inf
nan = math.nan
newaxis = None

_DTYPE_CODES = {float32: 0, int32: 1, bool_: 2}
_DTYPE_CODES_64 = {float32: 0, int32: 1, bool_: 2, float64: 3}
_STORAGE_DTYPES = {
    float32: np.dtype(np.float32),
    float64: np.dtype(np.float64),
    bool_: np.dtype(np.int32),
    complex64: np.dtype(np.complex64),
    complex128: np.dtype(np.complex128),
}
for _dt in _ALL_INT_DTYPES:
    _STORAGE_DTYPES[_dt] = _dt
_NO_VALUE: Any = getattr(np, "_NoValue", object())

_DEFAULT_DEVICE: Optional[Device] = None
_ARRAY_FUNCTIONS: Dict[Any, Callable[..., Any]] = {}


def _require_float64(dev: Device, op: str = "float64/complex128") -> None:
    if not dev.info().has_float64:
        raise RuntimeError(
            f"Device {dev.name!r} does not support Vulkan shaderFloat64 required for {op}"
        )


def _has_int64(dev: Device) -> builtins.bool:
    return bool(dev.info().has_int64)


_INT_OP_CODES = {
    int8: 0,
    uint8: 1,
    int16: 2,
    uint16: 3,
    uint32: 4,
    int32: 5,
    bool_: 6,
    float32: 7,
}
_INT64_EXT_CODES = {**_INT_OP_CODES, int64: 8, uint64: 9}
_INT_EPW = {int8: 4, uint8: 4, int16: 2, uint16: 2, uint32: 1, int32: 1, bool_: 1, float32: 1}
_INT_UNARY_OPS = {
    "unary_neg": 0,
    "unary_abs": 1,
    "unary_square": 2,
    "unary_sign": 3,
    "unary_sign_i32": 3,
    "unary_bitwise_invert": 4,
    "unary_logical_not": 5,
    "unary_isnan": 6,
    "unary_isinf": 7,
    "unary_isfinite": 8,
    "unary_signbit": 9,
}
_INT_SUPPORTED_BINARY_OPS = frozenset({
    "add", "subtract", "multiply", "pow", "maximum", "minimum",
    "equal", "less", "less_equal", "greater", "greater_equal", "not_equal",
    "floor_divide", "remainder", "fmod",
    "logical_and", "logical_or", "logical_xor",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift",
})
_INT_REDUCE_OPS = {"sum": 0, "prod": 1, "max": 2, "min": 3, "all": 4, "any": 5}
_SLICE_SET_DTYPES = frozenset({float32, int32, uint32, bool_, float64, complex64, int64, uint64, complex128})


def _is_int64_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (int64, uint64)


def _is_sub32_int_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (int8, uint8, int16, uint16)


def _can_gpu_int(dev: Device, dt: np.dtype) -> builtins.bool:
    if dt in (int8, uint8, int16, uint16, uint32, int32):
        return True
    if dt in (int64, uint64):
        return _has_int64(dev)
    return False


def _int_nwords(n: int, dt: np.dtype) -> int:
    epw = _INT_EPW[dt]
    return (n + epw - 1) // epw


def _int_fill_word(value: object, dt: np.dtype) -> int:
    raw = np.asarray(value, dtype=dt).reshape(1).tobytes()
    if dt in (int8, uint8):
        return raw[0] * 0x01010101
    if dt in (int16, uint16):
        h = int.from_bytes(raw[:2], byteorder="little")
        return h | (h << 16)
    return int.from_bytes(raw[:4], byteorder="little")


def _i64_scalar_words(value: object, dt: np.dtype) -> Tuple[int, int]:
    raw = np.asarray(value, dtype=dt).reshape(1).tobytes()
    return (
        int.from_bytes(raw[0:4], byteorder="little"),
        int.from_bytes(raw[4:8], byteorder="little"),
    )


def _int_dispatch(
    dev: Device,
    entry: str,
    buffers: Sequence[Buffer],
    groups_x: int,
    *,
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    dt_a: int = 0,
    dt_b: int = 0,
    s_bits: int = 0,
    flags: int = 0,
    v0: Tuple[int, int, int, int] = (0, 0, 0, 0),
    v1: Tuple[int, int, int, int] = (0, 0, 0, 0),
    v2: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> None:
    if groups_x <= 0:
        return
    num_bufs = 4 if entry == "int_where" else 3
    kern = dev.cached_kernel("array/int_ops.slang", entry=entry, num_buffers=num_bufs, push_bytes=80)
    push = struct.pack("<8I4I4I4I", p0, p1, p2, p3, dt_a, dt_b, s_bits, flags, *v0, *v1, *v2)
    kern.dispatch(list(buffers), (groups_x, 1, 1), push=push)


def _i64_dispatch(
    dev: Device,
    entry: str,
    buffers: Sequence[Buffer],
    groups_x: int,
    *,
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    dt: int = 0,
    flags: int = 0,
    s_lo: int = 0,
    s_hi: int = 0,
    v0: Tuple[int, int, int, int] = (0, 0, 0, 0),
    v1: Tuple[int, int, int, int] = (0, 0, 0, 0),
    v2: Tuple[int, int, int, int] = (0, 0, 0, 0),
    v3: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> None:
    if groups_x <= 0:
        return
    num_bufs = 4 if entry == "i64_where" else 3
    kern = dev.cached_kernel("array/int64_ops.slang", entry=entry, num_buffers=num_bufs, push_bytes=96)
    push = struct.pack("<8I4I4I4I4i", p0, p1, p2, p3, dt, flags, s_lo, s_hi, *v0, *v1, *v2, *v3)
    kern.dispatch(list(buffers), (groups_x, 1, 1), push=push)


def _int_reduce_step(x: "Array", op_name: str, axis: Optional[int], keepdims: bool, out_dtype: np.dtype) -> "Array":
    outer_d, reduce_len, inner_d, out_shape = _reduction_geometry(x, axis, keepdims)
    dev = x.device
    total_out = outer_d * inner_d
    if total_out == 0:
        return Array(_alloc_out(dev, out_shape, out_dtype), out_shape, dtype=out_dtype)
    if reduce_len == 0:
        return _reduce_empty(op_name, out_shape, out_dtype, dev)
    op_code = _INT_REDUCE_OPS[op_name]
    if _is_int64_dtype(x.dtype):
        out_buf = _alloc_out(dev, out_shape, out_dtype)
        _i64_dispatch(
            dev,
            "i64_reduce",
            [x.buffer, x.buffer, out_buf],
            total_out,
            p0=outer_d,
            p1=reduce_len,
            p2=inner_d,
            p3=op_code,
            dt=0 if x.dtype == int64 else 1,
        )
        return Array(out_buf, out_shape, dtype=out_dtype)
    # Sub-32-bit outputs (min/max or explicit dtype=int8/uint8/int16/uint16 on sum/prod)
    # reduce into 32-bit slots first so parallel workgroups never race on packed words.
    if op_name not in ("all", "any") and _is_sub32_int_dtype(out_dtype):
        tmp_dt = int32 if _is_signed_int_dtype(out_dtype) else uint32
        tmp_buf = _alloc_out(dev, out_shape, tmp_dt)
        _int_dispatch(
            dev,
            "int_reduce",
            [x.buffer, x.buffer, tmp_buf],
            total_out,
            p0=outer_d,
            p1=reduce_len,
            p2=inner_d,
            p3=op_code,
            dt_a=_INT_OP_CODES[x.dtype],
        )
        return _cast(Array(tmp_buf, out_shape, dtype=tmp_dt), out_dtype)
    out_buf = _alloc_out(dev, out_shape, out_dtype)
    _int_dispatch(
        dev,
        "int_reduce",
        [x.buffer, x.buffer, out_buf],
        total_out,
        p0=outer_d,
        p1=reduce_len,
        p2=inner_d,
        p3=op_code,
        dt_a=_INT_OP_CODES[x.dtype],
    )
    return Array(out_buf, out_shape, dtype=out_dtype)


def _is_complex_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (complex64, complex128)


def _is_64bit_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (float64, complex128)


def _is_integer_dtype(dt: np.dtype) -> builtins.bool:
    return dt in _ALL_INT_DTYPES


def _is_signed_int_dtype(dt: np.dtype) -> builtins.bool:
    return dt in _SIGNED_INT_DTYPES


def _is_host_int_dtype(dt: np.dtype) -> builtins.bool:
    return dt in _HOST_INT_DTYPES


def _array_from_numpy(value: Any, dtype: np.dtype, device: Device) -> "Array":
    dt = _normalize_dtype(dtype)
    # Note: np.ascontiguousarray() promotes 0-D values to shape (1,), so use
    # np.array(..., order="C") to preserve scalar shapes.
    arr = np.array(value, dtype=dt, copy=True, order="C")
    return asarray(arr, dtype=dt, device=device)


def _accum_dtype(x_dtype: np.dtype, dtype_kwarg: Optional[object]) -> np.dtype:
    """Array API 2025.12 accumulation result dtype for sum/prod/scans."""
    if dtype_kwarg is not None:
        return _normalize_dtype(dtype_kwarg)
    if x_dtype in _UNSIGNED_INT_DTYPES:
        return uint32 if _INT_BITS[x_dtype] <= 32 else uint64
    if x_dtype in _SIGNED_INT_DTYPES:
        return int32 if _INT_BITS[x_dtype] <= 32 else int64
    return x_dtype


AxisArg = Optional[Union[int, Tuple[int, ...]]]


def _is_foreign_ufunc_operand(x: Any) -> builtins.bool:
    """True for third-party __array_ufunc__ objects and ndarray subclasses (e.g. MaskedArray)."""
    if x is None or isinstance(x, Array) or type(x) is np.ndarray:
        return False
    return isinstance(x, np.ndarray) or hasattr(x, "__array_ufunc__")


def _copy_buffer_gpu(dev: Device, src_buf: Buffer, dst_buf: Buffer, n: int, dtype: np.dtype) -> None:
    if n <= 0:
        return
    if dtype == complex64:
        kern = dev.cached_kernel("array/complex_ops.slang", entry="c64_copy", num_buffers=3, push_bytes=80)
        push = struct.pack("<4I2f2i4I4I4i", n, 0, 0, 0, 0.0, 0.0, 0, 0, *([0] * 12))
        kern.dispatch([src_buf, src_buf, dst_buf], ((n + 255) // 256, 1, 1), push=push)
    elif dtype == float64:
        _require_float64(dev, "float64 copy")
        kern = dev.cached_kernel("fft/fft_f64_real.slang", entry="f64_copy", num_buffers=4, push_bytes=16)
        kern.dispatch([src_buf, dst_buf, dst_buf, dst_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
    elif dtype == complex128:
        _require_float64(dev, "complex128 copy")
        kern = dev.cached_kernel("fft/fft_f64.slang", entry="c128_copy", num_buffers=3, push_bytes=64)
        kern.dispatch([src_buf, src_buf, dst_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<8I2d4i", n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0))
    elif _is_int64_dtype(dtype) and _has_int64(dev):
        _i64_dispatch(dev, "i64_copy", [src_buf, src_buf, dst_buf], (n + 511) // 512, p0=n)
    elif dtype in (int8, uint8, int16, uint16, uint32):
        nwords = _int_nwords(n, dtype)
        _int_dispatch(dev, "int_copy", [src_buf, src_buf, dst_buf], (nwords + 1023) // 1024, p0=nwords)
    else:
        kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_copy", num_buffers=2, push_bytes=80)
        push = struct.pack("<4I4i12I", n, 0, 0, 0, 0, 0, 0, 0, *([0] * 12))
        kern.dispatch([src_buf, dst_buf], ((n + 255) // 256, 1, 1), push=push)


def _write_into(dst: "Array", src: "Array", *, casting: str = "same_kind") -> "Array":
    if dst.device is not src.device:
        raise ValueError("out array must reside on the same Device as the result")
    if src.shape != dst.shape:
        src = broadcast_to(src, dst.shape)
    if src.dtype != dst.dtype:
        if not np.can_cast(src.dtype, dst.dtype, casting=casting):
            raise TypeError(
                f"Cannot cast output from dtype('{src.dtype}') to dtype('{dst.dtype}') "
                f"with casting rule '{casting}'"
            )
        src = _cast(src, dst.dtype)
    if dst.size == 0 or src.buffer is dst.buffer:
        return dst
    if _is_host_int_dtype(dst.dtype) and not _can_gpu_int(dst.device, dst.dtype):
        dst.buffer.upload(
            src.to_numpy().astype(_storage_dtype(dst.dtype), copy=False).reshape(_pad_buffer_shape(dst.shape))
        )
    else:
        _copy_buffer_gpu(dst.device, src.buffer, dst.buffer, dst.size, dst.dtype)
    return dst


def _maybe_out(res: "Array", out: Any, *, casting: str = "same_kind"):
    if out is None:
        return res
    if not isinstance(out, Array):
        return NotImplemented
    return _write_into(out, res, casting=casting)


def _apply_ufunc_out(
    res: Any,
    out_arg: Any,
    *,
    casting: str = "same_kind",
    where_mask: Any = None,
):
    out_tuple = out_arg if isinstance(out_arg, tuple) else (out_arg,)
    is_multi = isinstance(res, tuple)
    res_tuple = res if is_multi else (res,)
    if len(out_tuple) != len(res_tuple):
        raise ValueError(f"Expected {len(res_tuple)} output array(s), got {len(out_tuple)}")
    outs = []
    for r, dst in zip(res_tuple, out_tuple):
        if dst is None:
            outs.append(r)
        elif not isinstance(dst, Array):
            return NotImplemented
        else:
            if where_mask is not None:
                if r.dtype != dst.dtype and not np.can_cast(r.dtype, dst.dtype, casting=casting):
                    raise TypeError(
                        f"Cannot cast output from dtype('{r.dtype}') to dtype('{dst.dtype}') "
                        f"with casting rule '{casting}'"
                    )
                r = where(where_mask, r, dst)
            outs.append(_write_into(dst, r, casting=casting))
    return tuple(outs) if is_multi else outs[0]


def _implements(*np_funcs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a handler in the NEP-18 ``__array_function__`` dispatch table."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        for np_func in np_funcs:
            if np_func is not None:
                _ARRAY_FUNCTIONS[np_func] = func
        return func
    return decorator


_DEVICE_LOCAL = threading.local()


def default_device() -> Device:
    """Return the active scoped Device (from ``use_device``) or lazily create Device(0)."""
    stack = getattr(_DEVICE_LOCAL, "stack", None)
    if stack:
        dev = stack[-1]
        if not dev._ptr:
            raise RuntimeError("Scoped default Device is closed")
        return dev
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is None or _DEFAULT_DEVICE._ptr == 0:
        _DEFAULT_DEVICE = Device(0)
        atexit.register(_close_default_device)
    return _DEFAULT_DEVICE


@contextlib.contextmanager
def use_device(device: Union[Device, int]) -> Iterator[Device]:
    """Temporarily bind ``default_device()`` on the current thread to ``device``.

    Passing an integer device index opens a temporary :class:`Device` and closes it
    when exiting the ``with`` block; passing an existing :class:`Device` leaves its
    lifetime under caller control.
    """
    owned = False
    if isinstance(device, int) and not isinstance(device, bool):
        dev = Device(device)
        owned = True
    elif isinstance(device, Device):
        if not device._ptr:
            raise RuntimeError("Cannot use a closed Device")
        dev = device
    else:
        raise TypeError("use_device() expects a pahoe.Device or integer device index")

    stack = getattr(_DEVICE_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _DEVICE_LOCAL.stack = stack
    stack.append(dev)
    try:
        yield dev
    finally:
        stack.pop()
        if owned:
            dev.close()


def _close_default_device() -> None:
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is not None:
        _DEFAULT_DEVICE.close()
        _DEFAULT_DEVICE = None


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for d in shape:
        p *= int(d)
    return p


def _normalize_shape(shape: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(d) for d in shape)


def _row_major_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _pad4(vals: Sequence[int], pad: int = 1) -> Tuple[int, int, int, int]:
    if len(vals) > 4:
        raise ValueError(f"pahoe.Array supports up to 4D broadcast/transpose/shape ops (got {len(vals)}D)")
    return tuple([pad] * (4 - len(vals)) + [int(v) for v in vals])  # type: ignore[return-value]


def _broadcast_shapes(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    nd = builtins.max(len(a), len(b))
    ap = (1,) * (nd - len(a)) + a
    bp = (1,) * (nd - len(b)) + b
    out = []
    for da, db in zip(ap, bp):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Cannot broadcast shapes {a} and {b}")
    return tuple(out)


def _broadcast_strides(src_shape: Tuple[int, ...], out_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    nd = len(out_shape)
    sp = (1,) * (nd - len(src_shape)) + src_shape
    raw_strides = _row_major_strides(sp)
    eff = [0 if d == 1 else s for d, s in zip(sp, raw_strides)]
    return _pad4(eff, pad=0)


def _normalize_axis(axis: int, ndim: int) -> int:
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if ax < 0 or ax >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    return ax


def _normalize_axes(axis: AxisArg, ndim: int) -> Optional[Tuple[int, ...]]:
    if axis is None:
        return None
    if isinstance(axis, (int, np.integer)):
        return (_normalize_axis(int(axis), ndim),)
    raw = [_normalize_axis(int(a), ndim) for a in axis]
    if len(set(raw)) != len(raw):
        raise ValueError(f"duplicate value in axis {axis!r}")
    return tuple(sorted(raw))


def _is_scalar(x: object) -> bool:
    return isinstance(x, (int, float, bool, complex, np.number, np.bool_))


def _as_gpu(x: Any, device: Optional[Device] = None) -> "Array":
    return x if isinstance(x, Array) else asarray(x, device=device)


def _peer_device(*items: Any) -> Device:
    for x in items:
        if isinstance(x, Array):
            return x.device
    return default_device()


def _normalize_dtype(dtype: object, *, default: Optional[np.dtype] = None) -> np.dtype:
    if dtype is None:
        if default is None:
            raise TypeError("dtype is required")
        return default
    if dtype is builtins.bool or dtype is np.bool_:
        return bool_
    if dtype is builtins.int:
        return int32
    if dtype is builtins.float:
        return float32
    if dtype is builtins.complex:
        return complex64
    if isinstance(dtype, np.dtype) and dtype in _ALL_DTYPES:
        return dtype
    try:
        dt = np.dtype(dtype)
    except TypeError as exc:
        raise TypeError(f"Unsupported pahoe.Array dtype {dtype!r}") from exc
    if dt in _ALL_DTYPES:
        return dt
    raise NotImplementedError(
        "pahoe.Array supports bool, int8/16/32/64, uint8/16/32/64, float32/64, "
        f"complex64/128 dtypes; got {dt}."
    )


def _infer_dtype(arr: np.ndarray, *, preserve_int: builtins.bool = False) -> np.dtype:
    dt = np.dtype(arr.dtype)
    if dt == bool_:
        return bool_
    if np.issubdtype(dt, np.integer):
        if preserve_int and dt in _ALL_INT_DTYPES:
            return dt
        return int32
    if np.issubdtype(dt, np.floating):
        # Preserve backwards-compatible float32 default; pass dtype=pahoe.float64 explicitly.
        return float32
    if np.issubdtype(dt, np.complexfloating):
        # Default complex to complex64; pass dtype=pahoe.complex128 explicitly.
        return complex64
    raise NotImplementedError(
        "pahoe.Array supports bool, int8/16/32/64, uint8/16/32/64, float32/64, "
        f"complex64/128; cannot infer from {dt}"
    )


def _scalar_dtype(value: object) -> np.dtype:
    if isinstance(value, (builtins.bool, np.bool_)):
        return bool_
    if isinstance(value, np.integer):
        dt = np.dtype(value.dtype)
        return dt if dt in _ALL_INT_DTYPES else int32
    if isinstance(value, builtins.int):
        return int32
    if isinstance(value, (builtins.float, np.floating)):
        return float32
    if isinstance(value, (builtins.complex, np.complexfloating)):
        return complex64
    return _normalize_dtype(np.asarray(value).dtype)


def _storage_dtype(dtype: np.dtype) -> np.dtype:
    return _STORAGE_DTYPES[_normalize_dtype(dtype)]


def _dtype_code(dtype: np.dtype) -> int:
    dt = _normalize_dtype(dtype)
    if dt not in _DTYPE_CODES:
        raise NotImplementedError(f"Operation is not implemented for dtype {dt}")
    return _DTYPE_CODES[dt]


def _dtype_code64(dtype: np.dtype) -> int:
    dt = _normalize_dtype(dtype)
    if dt not in _DTYPE_CODES_64:
        raise NotImplementedError(f"64-bit cast is not implemented for dtype {dt}")
    return _DTYPE_CODES_64[dt]


def _promote_int(a: np.dtype, b: np.dtype) -> np.dtype:
    if a == b:
        return a
    if _is_signed_int_dtype(a) and _is_signed_int_dtype(b):
        return a if _INT_BITS[a] >= _INT_BITS[b] else b
    if not _is_signed_int_dtype(a) and not _is_signed_int_dtype(b):
        return a if _INT_BITS[a] >= _INT_BITS[b] else b
    signed = a if _is_signed_int_dtype(a) else b
    unsigned = b if _is_signed_int_dtype(a) else a
    s_bits, u_bits = _INT_BITS[signed], _INT_BITS[unsigned]
    if s_bits > u_bits:
        return signed
    if s_bits == u_bits:
        return int64 if s_bits >= 32 else (int32 if s_bits == 16 else int16)
    # signed is narrower than unsigned: need a signed type holding both ranges
    if u_bits * 2 <= 16:
        return int16
    if u_bits * 2 <= 32:
        return int32
    if u_bits * 2 <= 64:
        return int64
    return float64


def _promote(*dtypes: np.dtype) -> np.dtype:
    dts = [_normalize_dtype(d) for d in dtypes]
    if not dts:
        return bool_
    has_c = builtins.any(d in (complex64, complex128) for d in dts)
    has_f = builtins.any(d in (float32, float64) for d in dts)
    if has_c:
        has_64 = builtins.any(d in (float64, complex128) for d in dts)
        return complex128 if has_64 else complex64
    if has_f:
        has_64 = builtins.any(d == float64 for d in dts)
        return float64 if has_64 else float32
    ints = [d for d in dts if d in _ALL_INT_DTYPES]
    if not ints:
        return bool_
    result = ints[0]
    for dt in ints[1:]:
        result = _promote_int(result, dt)
    return result


def _pad_buffer_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return shape if _prod(shape) > 0 else (1,)


def _alloc_out(dev: Device, shape: Tuple[int, ...], dtype: np.dtype) -> Buffer:
    return dev.buffer(_pad_buffer_shape(shape), _storage_dtype(dtype))


def _fill_bits(value: object, dtype: np.dtype) -> int:
    storage = np.asarray(value, dtype=dtype).astype(_storage_dtype(dtype)).reshape(1)
    raw = storage.tobytes()
    return int.from_bytes(raw[:4].ljust(4, b"\0"), byteorder="little")


def _cast(x: "Array", dtype: object) -> "Array":
    target = _normalize_dtype(dtype)
    if x.dtype == target:
        return x
    dev = x.device
    n = x.size
    if _is_host_int_dtype(x.dtype) or _is_host_int_dtype(target):
        # Native GPU casts across {int8, uint8, int16, uint16, uint32, int32, bool_, float32}
        # and capability-gated {int64, uint64, float64} (fallback to NumPy for complex or missing int64).
        if (
            not _is_complex_dtype(x.dtype)
            and not _is_complex_dtype(target)
            and (not _is_host_int_dtype(x.dtype) or _can_gpu_int(dev, x.dtype))
            and (not _is_host_int_dtype(target) or _can_gpu_int(dev, target))
        ):
            if x.dtype == float64:
                _require_float64(dev, f"cast from float64 to {target}")
                if target == int64:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="f64_to_i64", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                if target == uint64:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="f64_to_u64", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                if target == uint32:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="f64_to_u32", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                return _cast(_cast(x, int32), target)
            if target == float64:
                _require_float64(dev, f"cast from {x.dtype} to float64")
                if x.dtype == int64:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="i64_to_f64", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                if x.dtype == uint64:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="u64_to_f64", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                if x.dtype == uint32:
                    out_buf = _alloc_out(dev, x.shape, target)
                    if n > 0:
                        kern = dev.cached_kernel("array/cast_f64.slang", entry="u32_to_f64", num_buffers=2, push_bytes=16)
                        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
                    return Array(out_buf, x.shape, dtype=target)
                return _cast(_cast(x, int32), float64)
            if _is_int64_dtype(x.dtype) or _is_int64_dtype(target):
                out_buf = _alloc_out(dev, x.shape, target)
                if n > 0:
                    out_words = _int_nwords(n, target) if target in _INT_EPW else n
                    _i64_dispatch(
                        dev,
                        "i64_cast",
                        [x.buffer, x.buffer, out_buf],
                        (out_words + 255) // 256,
                        p0=n,
                        p1=_INT64_EXT_CODES[x.dtype],
                        p2=_INT64_EXT_CODES[target],
                    )
                return Array(out_buf, x.shape, dtype=target)
            out_buf = _alloc_out(dev, x.shape, target)
            if n > 0:
                out_words = _int_nwords(n, target)
                _int_dispatch(
                    dev,
                    "int_cast",
                    [x.buffer, x.buffer, out_buf],
                    (out_words + 255) // 256,
                    p0=n,
                    dt_a=_INT_OP_CODES[x.dtype],
                    dt_b=_INT_OP_CODES[target],
                )
            return Array(out_buf, x.shape, dtype=target)
        res_np = x.to_numpy().astype(target, copy=False)
        return asarray(res_np, dtype=target, device=dev)
    if _is_64bit_dtype(target):
        _require_float64(dev, f"cast to {target}")
    if x.dtype == complex64 and target == float32:
        return real(x)
    if x.dtype == float32 and target == complex64:
        out_buf = _alloc_out(dev, x.shape, complex64)
        if n > 0:
            kern = dev.cached_kernel("array/complex_ops.slang", entry="c64_real_to_c64", num_buffers=3, push_bytes=80)
            push = struct.pack("<4I2f2i4I4I4i", n, 0, 0, 0, 0.0, 0.0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, x.shape, dtype=complex64)
    if x.dtype in (int32, bool_) and target == complex64:
        return _cast(_cast(x, float32), complex64)
    if x.dtype == complex64 and target in (int32, bool_):
        return _cast(real(x), target)
    if _is_64bit_dtype(x.dtype) or _is_64bit_dtype(target):
        _require_float64(dev, f"cast {x.dtype} -> {target}")
        if x.dtype == float64 and target == complex128:
            out_buf = _alloc_out(dev, x.shape, complex128)
            if n > 0:
                kern = dev.cached_kernel("fft/fft_f64_real.slang", entry="f64_to_c128", num_buffers=4, push_bytes=16)
                kern.dispatch([x.buffer, out_buf, out_buf, x.buffer], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", 1, n, n, 0))
            return Array(out_buf, x.shape, dtype=complex128)
        if x.dtype == float64 and target == complex64:
            return _cast(_cast(x, float32), complex64)
        if x.dtype == complex128 and target == float64:
            out_buf = _alloc_out(dev, x.shape, float64)
            if n > 0:
                kern = dev.cached_kernel("fft/fft_f64_real.slang", entry="c128_to_f64_real", num_buffers=4, push_bytes=16)
                kern.dispatch([out_buf, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
            return Array(out_buf, x.shape, dtype=float64)
        real_dtypes = (float32, int32, bool_, float64)
        if x.dtype in real_dtypes and target in real_dtypes:
            out_buf = _alloc_out(dev, x.shape, target)
            if n > 0:
                kern = dev.cached_kernel("array/cast_f64.slang", entry="f64_cast", num_buffers=2, push_bytes=16)
                push = struct.pack("<4I", n, _dtype_code64(x.dtype), _dtype_code64(target), 0)
                kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
            return Array(out_buf, x.shape, dtype=target)
        if x.dtype == complex64 and target == float64:
            return _cast(real(x), float64)
        if x.dtype == complex64 and target == complex128:
            out_buf = _alloc_out(dev, x.shape, complex128)
            if n > 0:
                kern = dev.cached_kernel("array/cast_f64.slang", entry="c64_to_c128", num_buffers=2, push_bytes=16)
                kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
            return Array(out_buf, x.shape, dtype=complex128)
        if target == complex128:
            return _cast(_cast(x, float64), complex128)
        if x.dtype == complex128:
            if target == complex64:
                re = _cast(real(x), float32)
                im = _cast(imag(x), float32)
                out_buf = _alloc_out(dev, x.shape, complex64)
                if n > 0:
                    _c64_dispatch(dev, "c64_from_parts", re.buffer, im.buffer, out_buf, n)
                return Array(out_buf, x.shape, dtype=complex64)
            if target in (float32, int32, bool_):
                return _cast(_cast(x, float64), target)
        raise NotImplementedError(f"cast {x.dtype} -> {target} is not implemented")
    out_buf = _alloc_out(dev, x.shape, target)
    if n > 0:
        kern = dev.cached_kernel("array/typed_cast.slang", entry="typed_cast", num_buffers=2, push_bytes=16)
        push = struct.pack("<IIII", n, _dtype_code(x.dtype), _dtype_code(target), 0)
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=target)


class Array:
    """Thin GPU array wrapping a Vulkan ``pahoe.Buffer`` with Array API 2025.12 semantics."""

    def __init__(self, buffer: Buffer, shape: Optional[Tuple[int, ...]] = None, dtype: Optional[object] = None):
        self._buffer = buffer
        self._shape = tuple(int(d) for d in (buffer.shape if shape is None else shape))
        n = _prod(self._shape)
        buf_n = _prod(buffer.shape)
        # Empty arrays (n == 0) are backed by a 1-element dummy storage buffer for Vulkan SSBO validity.
        if n != buf_n and not (n == 0 and buf_n == 1):
            raise ValueError(f"Buffer size {buf_n} does not match shape {self._shape}")
        sem = _normalize_dtype(dtype) if dtype is not None else _normalize_dtype(buffer.dtype)
        if self._buffer.dtype != _storage_dtype(sem):
            raise ValueError(
                f"Buffer storage dtype {self._buffer.dtype} does not match semantic dtype {sem}"
            )
        self._dtype = sem

    @property
    def buffer(self) -> Buffer:
        return self._buffer

    @property
    def device(self) -> Device:
        return self._buffer._device

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return _prod(self._shape)

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def real(self) -> "Array":
        return real(self)

    @property
    def imag(self) -> "Array":
        return imag(self)

    def conj(self) -> "Array":
        return conj(self)

    @property
    def T(self) -> "Array":
        if self.ndim != 2:
            raise ValueError(f".T requires a 2D array (got {self.ndim}D); use .mT or permute_dims()")
        return permute_dims(self, (1, 0))

    @property
    def mT(self) -> "Array":
        if self.ndim < 2:
            raise ValueError(f".mT requires >= 2D array (got {self.ndim}D)")
        axes = list(range(self.ndim))
        axes[-2], axes[-1] = axes[-1], axes[-2]
        return permute_dims(self, tuple(axes))

    def to_numpy(self) -> np.ndarray:
        if self.size == 0:
            return np.empty(self._shape, dtype=self._dtype)
        raw = self._buffer.to_numpy().reshape(self._shape)
        if self._dtype == bool_:
            return raw.astype(np.bool_, copy=False)
        return raw.astype(self._dtype, copy=False)

    def copy(self) -> "Array":
        return copy(self)

    def astype(self, dtype: object, copy: bool = True) -> "Array":
        target = _normalize_dtype(dtype)
        if self._dtype == target:
            return self.copy() if copy else self
        return _cast(self, target)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if copy is False:
            raise ValueError(
                "Unable to avoid copy while creating a NumPy array from a Vulkan pahoe.Array."
            )
        arr = self.to_numpy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def __array_namespace__(self, api_version: Optional[str] = None):
        if api_version is not None and api_version not in ("2022.12", "2023.12", "2024.12", "2025.12"):
            raise ValueError(f"Unsupported Array API version: {api_version!r}")
        return array_api

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NEP-13 bridge: route standard NumPy ufuncs (np.exp, np.add, np.matmul, ...) to Vulkan/Slang kernels."""
        if builtins.any(_is_foreign_ufunc_operand(x) for x in inputs):
            return NotImplemented
        out_kw = kwargs.get("out")
        if out_kw is not None:
            out_items = out_kw if isinstance(out_kw, tuple) else (out_kw,)
            if builtins.any(_is_foreign_ufunc_operand(o) for o in out_items):
                return NotImplemented
        where_kw = kwargs.get("where", _NO_VALUE)
        if where_kw is not _NO_VALUE and _is_foreign_ufunc_operand(where_kw):
            return NotImplemented

        if method == "reduce":
            if len(inputs) != 1:
                return NotImplemented
            axis = kwargs.pop("axis", 0)
            dtype = kwargs.pop("dtype", None)
            out = kwargs.pop("out", None)
            keepdims = bool(kwargs.pop("keepdims", False))
            initial = kwargs.pop("initial", _NO_VALUE)
            where_arg = kwargs.pop("where", _NO_VALUE)
            if (
                kwargs
                or (initial is not _NO_VALUE and initial is not None)
                or (where_arg is not _NO_VALUE and where_arg is not True and where_arg is not None)
            ):
                return NotImplemented
            if ufunc is np.add:
                res = sum(inputs[0], axis=axis, keepdims=keepdims, dtype=dtype)
            elif ufunc is np.multiply:
                res = prod(inputs[0], axis=axis, keepdims=keepdims, dtype=dtype)
            elif ufunc is np.maximum:
                x = _as_gpu(inputs[0], device=self.device)
                if dtype is not None:
                    x = _cast(x, dtype)
                res = max(x, axis=axis, keepdims=keepdims)
            elif ufunc is np.minimum:
                x = _as_gpu(inputs[0], device=self.device)
                if dtype is not None:
                    x = _cast(x, dtype)
                res = min(x, axis=axis, keepdims=keepdims)
            elif ufunc is np.logical_and:
                if dtype is not None and _normalize_dtype(dtype) != bool_:
                    return NotImplemented
                res = all(inputs[0], axis=axis, keepdims=keepdims)
            elif ufunc is np.logical_or:
                if dtype is not None and _normalize_dtype(dtype) != bool_:
                    return NotImplemented
                res = any(inputs[0], axis=axis, keepdims=keepdims)
            else:
                return NotImplemented
            return _apply_ufunc_out(res, out) if out is not None else res

        if method == "accumulate":
            if len(inputs) != 1:
                return NotImplemented
            axis = kwargs.pop("axis", 0)
            dtype = kwargs.pop("dtype", None)
            out = kwargs.pop("out", None)
            if kwargs:
                return NotImplemented
            if ufunc is np.add:
                res = cumsum(inputs[0], axis=axis, dtype=dtype)
            elif ufunc is np.multiply:
                res = cumprod(inputs[0], axis=axis, dtype=dtype)
            elif ufunc is np.maximum:
                res = cummax(inputs[0], axis=axis, dtype=dtype)
            elif ufunc is np.minimum:
                res = cummin(inputs[0], axis=axis, dtype=dtype)
            else:
                return NotImplemented
            return _apply_ufunc_out(res, out) if out is not None else res

        if method == "outer":
            if len(inputs) != 2:
                return NotImplemented
            bin_fn = _UFUNC_BINARY.get(ufunc)
            if bin_fn is None:
                return NotImplemented
            out = kwargs.pop("out", None)
            casting = kwargs.pop("casting", "same_kind")
            dtype = kwargs.pop("dtype", None)
            if kwargs:
                return NotImplemented
            dev = inputs[0].device if isinstance(inputs[0], Array) else inputs[1].device
            a = _as_gpu(inputs[0], device=dev)
            b = _as_gpu(inputs[1], device=dev)
            if dtype is not None:
                req_dt = _normalize_dtype(dtype)
                if ufunc in _PREDICATE_UFUNCS:
                    if req_dt != bool_:
                        return NotImplemented
                else:
                    a = _cast(a, req_dt)
                    b = _cast(b, req_dt)
            a_exp = a.reshape(a.shape + (1,) * b.ndim)
            b_exp = b.reshape((1,) * a.ndim + b.shape)
            res = bin_fn(a_exp, b_exp)
            return _apply_ufunc_out(res, out, casting=casting) if out is not None else res

        if method != "__call__":
            return NotImplemented

        out = kwargs.pop("out", None)
        casting = kwargs.pop("casting", "same_kind")
        where_arg = kwargs.pop("where", _NO_VALUE)
        dtype = kwargs.pop("dtype", None)

        where_mask = None
        if where_arg is not _NO_VALUE and where_arg is not True:
            if out is None:
                return NotImplemented
            out_items = out if isinstance(out, tuple) else (out,)
            if builtins.any(o is None for o in out_items):
                return NotImplemented
            where_mask = where_arg

        if _NP_VECDEC is not None and ufunc is _NP_VECDEC and len(inputs) == 2:
            if not (set(kwargs) <= {"axis"}):
                return NotImplemented
            res = vecdot(inputs[0], inputs[1], **kwargs)
            return _apply_ufunc_out(res, out, casting=casting, where_mask=where_mask) if out is not None else res

        if kwargs:
            return NotImplemented

        call_inputs = inputs
        if dtype is not None:
            req_dt = _normalize_dtype(dtype)
            if ufunc in _PREDICATE_UFUNCS:
                if req_dt != bool_:
                    return NotImplemented
            else:
                call_inputs = tuple(_cast(_as_gpu(x, device=self.device), req_dt) for x in inputs)

        if ufunc is np.matmul and len(call_inputs) == 2:
            res = matmul(call_inputs[0], call_inputs[1])
        elif _NP_MATVEC is not None and ufunc is _NP_MATVEC and len(call_inputs) == 2:
            a = _as_gpu(call_inputs[0], device=self.device)
            b = _as_gpu(call_inputs[1], device=a.device)
            res = squeeze(matmul(a, expand_dims(b, -1)), axis=-1)
        elif _NP_VECMAT is not None and ufunc is _NP_VECMAT and len(call_inputs) == 2:
            a = _as_gpu(call_inputs[0], device=self.device)
            b = _as_gpu(call_inputs[1], device=a.device)
            a_c = conj(a) if _is_complex_dtype(a.dtype) else a
            res = squeeze(matmul(expand_dims(a_c, -2), b), axis=-2)
        else:
            un_fn = _UFUNC_UNARY.get(ufunc)
            if un_fn is not None and len(call_inputs) == 1:
                res = un_fn(call_inputs[0])
            else:
                bin_fn = _UFUNC_BINARY.get(ufunc)
                if bin_fn is not None and len(call_inputs) == 2:
                    res = bin_fn(call_inputs[0], call_inputs[1])
                else:
                    return NotImplemented

        return _apply_ufunc_out(res, out, casting=casting, where_mask=where_mask) if out is not None else res

    def __array_function__(self, func, types_, args, kwargs):
        """NEP-18 bridge: route NumPy array functions (np.sum, np.where, np.concatenate, ...) to GPU."""
        if not builtins.all(issubclass(t, Array) or t is np.ndarray for t in types_):
            return NotImplemented
        handler = _ARRAY_FUNCTIONS.get(func)
        if handler is None:
            return NotImplemented
        return handler(*args, **kwargs)

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Return DLPack ``(device_type, device_id)`` tuple (`kDLCPU = 1`, `0`)."""
        from .dlpack import dlpack_device

        return dlpack_device(self)

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[Tuple[int, int]] = None,
        dl_device: Optional[Tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ):
        """Export a DLPack capsule (CPU-staged) for zero-boilerplate handoff to NumPy/PyTorch/JAX."""
        from .dlpack import export_dlpack

        return export_dlpack(
            self,
            stream=stream,
            max_version=max_version,
            dl_device=dl_device,
            copy=copy,
        )

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized 0-D Array")
        return self._shape[0]

    def __bool__(self) -> builtins.bool:
        if self.size != 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous")
        return bool(self.to_numpy().reshape(()))

    def __float__(self) -> float:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to Python scalars")
        return float(self.to_numpy().reshape(()))

    def __int__(self) -> int:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to Python scalars")
        return int(self.to_numpy().reshape(()))

    def __complex__(self) -> complex:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to Python scalars")
        return complex(self.to_numpy().reshape(()))

    def __index__(self) -> int:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to Python scalars")
        if self.dtype not in _ALL_INT_DTYPES and self.dtype != bool_:
            raise TypeError("only integer arrays can be converted to a scalar index")
        return int(self.to_numpy().reshape(()))

    def to_device(self, device: Device, /, *, stream: Optional[Any] = None):
        """Return an array on ``device`` (Array API 2025.12 ``to_device``)."""
        if stream is not None:
            raise NotImplementedError("pahoe.Array.to_device does not support stream yet")
        if not isinstance(device, Device):
            raise TypeError(f"device must be a pahoe.Device, got {type(device).__name__}")
        if self.device is device:
            return self
        return asarray(self.to_numpy(), dtype=self.dtype, device=device)

    def __repr__(self) -> str:
        return f"pahoe.Array(shape={self._shape}, dtype={self.dtype}, device={self.device.name!r})"

    def summary(self, *, color: Optional[bool] = None) -> str:
        """Return a zero-transfer Unicode box summary of this Array's metadata and backing Buffer."""
        buf = self._buffer
        state = "live" if buf._ptr else "closed"
        logical_bytes = self.size * self.dtype.itemsize
        backing_bytes = buf.nbytes if buf._ptr else 0
        size_str = (
            fmt_bytes(logical_bytes)
            if backing_bytes == logical_bytes or not buf._ptr
            else f"{fmt_bytes(logical_bytes)} (backing {fmt_bytes(backing_bytes)})"
        )
        rows = [
            ("shape", str(self._shape)),
            ("dtype", str(self.dtype)),
            ("elements", f"{self.size:,}"),
            ("size", size_str),
            ("device", self.device.name if self.device._ptr else "closed"),
            ("device_local", str(buf.is_device_local) if buf._ptr else "n/a"),
            ("external", str(buf.is_external) if buf._ptr else "n/a"),
            ("buffer", state),
        ]
        return render_box("Array", [(None, rows)], color=color)

    def __getitem__(self, key) -> "Array":
        return _slice_array(self, key)

    def __setitem__(self, key, value) -> None:
        _setitem_array(self, key, value)

    # --- Shape ops (zero-copy view over same Buffer) ---
    def reshape(self, *shape) -> "Array":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target = list(shape[0])
        else:
            target = list(shape)
        neg_idx = [i for i, d in enumerate(target) if d == -1]
        if len(neg_idx) > 1:
            raise ValueError("Can only specify one unknown dimension (-1)")
        if neg_idx:
            known = _prod([d for d in target if d != -1])
            if known == 0 or self.size % known != 0:
                raise ValueError(f"Cannot reshape size {self.size} into {tuple(target)}")
            target[neg_idx[0]] = self.size // known
        target_t = tuple(int(d) for d in target)
        if _prod(target_t) != self.size:
            raise ValueError(f"Cannot reshape array of size {self.size} into shape {target_t}")
        return Array(self._buffer, target_t, dtype=self._dtype)

    # --- Arithmetic, bitwise & comparison operators ---
    def __neg__(self) -> "Array": return negative(self)
    def __pos__(self) -> "Array": return positive(self)
    def __abs__(self) -> "Array": return abs(self)
    def __invert__(self) -> "Array": return bitwise_invert(self)

    def __add__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else add(self, other)
    def __radd__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else add(other, self)
    def __sub__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else subtract(self, other)
    def __rsub__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else subtract(other, self)
    def __mul__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else multiply(self, other)
    def __rmul__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else multiply(other, self)
    def __truediv__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else divide(self, other)
    def __rtruediv__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else divide(other, self)
    def __floordiv__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else floor_divide(self, other)
    def __rfloordiv__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else floor_divide(other, self)
    def __mod__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else remainder(self, other)
    def __rmod__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else remainder(other, self)
    def __pow__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else pow(self, other)
    def __rpow__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else pow(other, self)
    def __matmul__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else matmul(self, other)
    def __rmatmul__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else matmul(other, self)

    def __and__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_and(self, other)
    def __rand__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_and(other, self)
    def __or__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_or(self, other)
    def __ror__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_or(other, self)
    def __xor__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_xor(self, other)
    def __rxor__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_xor(other, self)
    def __lshift__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_left_shift(self, other)
    def __rlshift__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_left_shift(other, self)
    def __rshift__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_right_shift(self, other)
    def __rrshift__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else bitwise_right_shift(other, self)

    def __eq__(self, other) -> "Array":  # type: ignore[override]
        return NotImplemented if _is_foreign_ufunc_operand(other) else equal(self, other)
    def __ne__(self, other) -> "Array":  # type: ignore[override]
        return NotImplemented if _is_foreign_ufunc_operand(other) else not_equal(self, other)
    def __lt__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else less(self, other)
    def __le__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else less_equal(self, other)
    def __gt__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else greater(self, other)
    def __ge__(self, other) -> "Array":
        return NotImplemented if _is_foreign_ufunc_operand(other) else greater_equal(self, other)

    # --- Reductions ---
    def sum(self, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> "Array":
        return sum(self, axis=axis, keepdims=keepdims, dtype=dtype)

    def prod(self, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> "Array":
        return prod(self, axis=axis, keepdims=keepdims, dtype=dtype)

    def all(self, axis: AxisArg = None, keepdims: bool = False) -> "Array":
        return all(self, axis=axis, keepdims=keepdims)

    def any(self, axis: AxisArg = None, keepdims: bool = False) -> "Array":
        return any(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> "Array":
        return mean(self, axis=axis, keepdims=keepdims, dtype=dtype)

    def max(self, axis: AxisArg = None, keepdims: bool = False) -> "Array":
        return max(self, axis=axis, keepdims=keepdims)

    def min(self, axis: AxisArg = None, keepdims: bool = False) -> "Array":
        return min(self, axis=axis, keepdims=keepdims)

    def var(self, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> "Array":
        return var(self, axis=axis, correction=correction, keepdims=keepdims)

    def std(self, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> "Array":
        return std(self, axis=axis, correction=correction, keepdims=keepdims)

    def argmax(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return argmax(self, axis=axis, keepdims=keepdims)

    def argmin(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return argmin(self, axis=axis, keepdims=keepdims)

    def cumsum(self, axis: Optional[int] = None, dtype: Optional[object] = None) -> "Array":
        return cumsum(self, axis=axis, dtype=dtype)

    def cumprod(self, axis: Optional[int] = None, dtype: Optional[object] = None) -> "Array":
        return cumprod(self, axis=axis, dtype=dtype)

    def cummax(self, axis: Optional[int] = None) -> "Array":
        return cummax(self, axis=axis)

    def cummin(self, axis: Optional[int] = None) -> "Array":
        return cummin(self, axis=axis)

    def sort(self, axis: Optional[int] = -1, *, descending: bool = False, stable: bool = True) -> "Array":
        return sort(self, axis=axis, descending=descending, stable=stable)

    def argsort(self, axis: Optional[int] = -1, *, descending: bool = False, stable: bool = True) -> "Array":
        return argsort(self, axis=axis, descending=descending, stable=stable)

    def searchsorted(self, v: Any, side: str = "left", sorter: Any = None) -> "Array":
        return searchsorted(self, v, side=side, sorter=sorter)


# ---------------------------------------------------------------------------
# Creation & copy functions
# ---------------------------------------------------------------------------

def asarray(
    obj,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
    copy: Optional[builtins.bool] = None,
) -> Array:
    """Convert ``obj`` to a Vulkan-backed ``Array`` (Array API 2025.12).

    ``copy`` follows Array API semantics: ``None`` reuses an existing Array when
    possible, ``False`` raises ``ValueError`` rather than copying, and ``True``
    guarantees a fresh Array/buffer.
    """
    if copy is not None and not isinstance(copy, (builtins.bool, np.bool_)):
        raise TypeError(f"copy must be bool or None, got {type(copy).__name__}")
    if copy is not None:
        copy = builtins.bool(copy)

    if isinstance(obj, Array):
        sem = _normalize_dtype(dtype) if dtype is not None else obj.dtype
        dev = device or obj.device
        same = obj.device is dev and sem == obj.dtype
        if copy is False:
            if not same:
                raise ValueError(
                    "asarray(copy=False) cannot change dtype or device without copying"
                )
            return obj
        if same:
            return obj.copy() if copy is True else obj
        if _is_64bit_dtype(sem):
            _require_float64(dev, str(sem))
        arr = obj.to_numpy()
    else:
        if copy is False:
            raise ValueError("asarray(copy=False) requires an existing pahoe.Array")
        if dtype is not None:
            sem = _normalize_dtype(dtype)
            # Convert directly to the requested dtype: letting NumPy infer first turns
            # large Python uint64 values (> 2**63) into float64 and loses precision.
            arr = np.asarray(obj, dtype=sem)
            np_arr = arr
        else:
            np_arr = np.asarray(obj)
            preserve_int = isinstance(obj, (np.ndarray, np.generic))
            sem = _infer_dtype(np_arr, preserve_int=preserve_int)
            arr = np_arr
        dev = device or default_device()
        if _is_64bit_dtype(sem):
            _require_float64(dev, str(sem))
        if np_arr.ndim == 0 and _is_scalar(obj):
            # Materialize Python/NumPy scalar constants with a GPU fill kernel instead of
            # a host upload (keeps scalar constants in fused GPU pipelines transfer-free).
            return full((), obj, dtype=sem, device=dev)
    sem_arr = np.asarray(arr, dtype=sem)
    storage_arr = np.ascontiguousarray(sem_arr.astype(_storage_dtype(sem)))
    if storage_arr.shape != sem_arr.shape:
        storage_arr = storage_arr.reshape(sem_arr.shape)
    buf_shape = _pad_buffer_shape(storage_arr.shape)
    buf = dev.buffer(buf_shape, _storage_dtype(sem))
    if storage_arr.size > 0:
        buf.upload(storage_arr.reshape(buf_shape))
    return Array(buf, storage_arr.shape, dtype=sem)


def copy(x: Array) -> Array:
    """Return a deep GPU copy of ``x``."""
    x = _as_gpu(x)
    dev = x.device
    if _is_host_int_dtype(x.dtype) and not _can_gpu_int(dev, x.dtype):
        return asarray(x.to_numpy().copy(), dtype=x.dtype, device=dev)
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    _copy_buffer_gpu(dev, x.buffer, out_buf, n, x.dtype)
    return Array(out_buf, x.shape, dtype=x.dtype)


def empty(
    shape: Union[int, Sequence[int]], *, dtype: Optional[object] = None, device: Optional[Device] = None
) -> Array:
    dev = device or default_device()
    shp = _normalize_shape(shape)
    sem = _normalize_dtype(dtype, default=float32)
    if _is_64bit_dtype(sem):
        _require_float64(dev, str(sem))
    return Array(_alloc_out(dev, shp, sem), shp, dtype=sem)


def full(
    shape: Union[int, Sequence[int]],
    fill_value: object,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
) -> Array:
    dev = device or default_device()
    shp = _normalize_shape(shape)
    n = _prod(shp)
    sem = _normalize_dtype(dtype) if dtype is not None else _infer_dtype(np.asarray(fill_value))
    if _is_host_int_dtype(sem):
        if _can_gpu_int(dev, sem):
            out_buf = _alloc_out(dev, shp, sem)
            if n > 0:
                if _is_int64_dtype(sem):
                    s_lo, s_hi = _i64_scalar_words(fill_value, sem)
                    _i64_dispatch(dev, "i64_fill", [out_buf, out_buf, out_buf], (n + 511) // 512, p0=n, s_lo=s_lo, s_hi=s_hi)
                else:
                    nwords = _int_nwords(n, sem)
                    pat = _int_fill_word(fill_value, sem)
                    _int_dispatch(dev, "int_fill", [out_buf, out_buf, out_buf], (nwords + 1023) // 1024, p0=nwords, p1=pat)
            return Array(out_buf, shp, dtype=sem)
        return asarray(np.full(shp, fill_value, dtype=sem), dtype=sem, device=dev)
    if sem == float64:
        _require_float64(dev, str(sem))
        out_buf = _alloc_out(dev, shp, sem)
        if n > 0:
            kern = dev.cached_kernel("array/unary_f64.slang", entry="unary_f64", num_buffers=2, push_bytes=32)
            push = struct.pack("<4I2d", n, 12, 0, 0, float(fill_value), 0.0)
            kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, shp, dtype=sem)
    if _is_64bit_dtype(sem):
        _require_float64(dev, str(sem))
        out_buf = _alloc_out(dev, shp, sem)
        if n > 0:
            out_buf.upload(np.full(_pad_buffer_shape(shp), fill_value, dtype=sem))
        return Array(out_buf, shp, dtype=sem)
    out_buf = _alloc_out(dev, shp, sem)
    if n > 0:
        if sem == complex64:
            cv = builtins.complex(fill_value)
            kern = dev.cached_kernel("array/complex_ops.slang", entry="c64_fill", num_buffers=3, push_bytes=80)
            push = struct.pack("<4I2f2i4I4I4i", n, 0, 0, 0, float(cv.real), float(cv.imag), 0, 0, *([0] * 12))
            kern.dispatch([out_buf, out_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
        else:
            kern = dev.cached_kernel("array/typed_fill.slang", entry="typed_fill", num_buffers=1, push_bytes=16)
            push = struct.pack("<IIII", n, _fill_bits(fill_value, sem), 0, _dtype_code(sem))
            kern.dispatch([out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, shp, dtype=sem)


def zeros(
    shape: Union[int, Sequence[int]], *, dtype: Optional[object] = None, device: Optional[Device] = None
) -> Array:
    sem = _normalize_dtype(dtype, default=float32)
    return full(shape, 0, dtype=sem, device=device)


def ones(
    shape: Union[int, Sequence[int]], *, dtype: Optional[object] = None, device: Optional[Device] = None
) -> Array:
    sem = _normalize_dtype(dtype, default=float32)
    return full(shape, 1, dtype=sem, device=device)


def eye(
    n_rows: int,
    n_cols: Optional[int] = None,
    k: int = 0,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
) -> Array:
    """Array API 2025.12 ``eye(n_rows, n_cols=None, k=0)`` identity / offset-diagonal matrix."""
    rows = int(n_rows)
    cols = rows if n_cols is None else int(n_cols)
    if rows < 0 or cols < 0:
        raise ValueError(f"eye dimensions must be non-negative (got {rows}, {cols})")
    sem = _normalize_dtype(dtype, default=float32)
    dev = device or default_device()
    if _is_complex_dtype(sem):
        real_sem = float64 if sem == complex128 else float32
        return _cast(eye(rows, cols, k, dtype=real_sem, device=dev), sem)
    if _is_host_int_dtype(sem):
        return asarray(np.eye(rows, cols, k=k, dtype=sem), dtype=sem, device=dev)
    out_shape = (rows, cols)
    n = rows * cols
    if sem == float64:
        _require_float64(dev, "float64 eye")
        out_buf = _alloc_out(dev, out_shape, sem)
        if n > 0:
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_eye", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", rows, cols, 0, 0, int(k), 0, 0, 0, *([0] * 12))
            kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=sem)
    out_buf = _alloc_out(dev, out_shape, sem)
    if n > 0:
        kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_eye", num_buffers=2, push_bytes=80)
        one_bits = _fill_bits(1, sem)
        zero_bits = _fill_bits(0, sem)
        push = struct.pack("<4I4i12I", rows, cols, one_bits, zero_bits, int(k), 0, 0, 0, *([0] * 12))
        kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=sem)


def arange(
    start: float,
    stop: Optional[float] = None,
    step: float = 1,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
) -> Array:
    if stop is None:
        raw_args = (0, start, step)
        start, stop = 0.0, float(start)
    else:
        raw_args = (start, stop, step)
    n = builtins.max(0, int(math.ceil((float(stop) - float(start)) / float(step))))
    if dtype is None:
        all_int = builtins.all(
            isinstance(v, (builtins.int, np.integer)) and not isinstance(v, (builtins.bool, np.bool_))
            for v in raw_args
        )
        sem = int32 if all_int else float32
    else:
        sem = _normalize_dtype(dtype)
    if sem == bool_ or _is_complex_dtype(sem):
        raise NotImplementedError(f"arange is not implemented for dtype {sem}")
    dev = device or default_device()
    if _is_host_int_dtype(sem):
        arr_np = np.arange(start, stop, step, dtype=sem)
        return asarray(arr_np, dtype=sem, device=dev)
    if sem == float32:
        out_buf = _alloc_out(dev, (n,), float32)
        if n > 0:
            kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
            kern.dispatch(
                [out_buf, out_buf],
                ((n + 1023) // 1024, 1, 1),
                push=struct.pack("<Iff", n, float(start), float(step)),
            )
        return Array(out_buf, (n,), dtype=float32)
    if sem == float64:
        _require_float64(dev, "float64 arange")
        out_buf = _alloc_out(dev, (n,), float64)
        if n > 0:
            kern = dev.cached_kernel("array/unary_f64.slang", entry="unary_f64", num_buffers=2, push_bytes=32)
            kern.dispatch(
                [out_buf, out_buf],
                ((n + 255) // 256, 1, 1),
                push=struct.pack("<4I2d", n, 13, 0, 0, float(start), float(step)),
            )
        return Array(out_buf, (n,), dtype=float64)
    out_buf = _alloc_out(dev, (n,), int32)
    if n > 0:
        kern = dev.cached_kernel("array/typed_fill.slang", entry="typed_arange", num_buffers=1, push_bytes=16)
        start_bits = _fill_bits(int(start), int32)
        step_bits = _fill_bits(int(step), int32)
        kern.dispatch([out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<IIII", n, start_bits, step_bits, 1))
    return Array(out_buf, (n,), dtype=int32)


def linspace(
    start: float,
    stop: float,
    /,
    num: int,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
    endpoint: builtins.bool = True,
) -> Array:
    sem = _normalize_dtype(dtype, default=float32)
    if sem not in (float32, float64):
        raise NotImplementedError("linspace currently supports float32 and float64 only")
    dev = device or default_device()
    if sem == float64:
        _require_float64(dev, "float64 linspace")
    if num <= 1:
        return full((builtins.max(0, int(num)),), start, dtype=sem, device=dev)
    denom = float(num - 1) if endpoint else float(num)
    step = (float(stop) - float(start)) / denom
    if sem == float64:
        out_buf = _alloc_out(dev, (num,), float64)
        kern = dev.cached_kernel("array/unary_f64.slang", entry="unary_f64", num_buffers=2, push_bytes=32)
        kern.dispatch(
            [out_buf, out_buf],
            ((num + 255) // 256, 1, 1),
            push=struct.pack("<4I2d", num, 13, 0, 0, float(start), float(step)),
        )
        out = Array(out_buf, (num,), dtype=float64)
        if endpoint:
            idx = arange(0, num, dtype=int32, device=dev)
            return where(idx == (num - 1), float(stop), out)
        return out
    out_buf = _alloc_out(dev, (num,), float32)
    kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
    kern.dispatch(
        [out_buf, out_buf],
        ((num + 1023) // 1024, 1, 1),
        push=struct.pack("<Iff", num, float(start), float(step)),
    )
    out = Array(out_buf, (num,), dtype=float32)
    if endpoint:
        out = where(arange(0, num, dtype=int32, device=dev) == (num - 1), float(stop), out)
    return out


# ---------------------------------------------------------------------------
# Unary elementwise ops
# ---------------------------------------------------------------------------

def _c64_dispatch(dev: Device, entry: str, a_buf: Buffer, b_buf: Buffer, out_buf: Buffer, n: int, *, p1: int = 0, p2: int = 0, p3: int = 0, f0: float = 0.0, f1: float = 0.0, k0: int = 0, k1: int = 0, v0=(0, 0, 0, 0), v1=(0, 0, 0, 0), v2=(0, 0, 0, 0)) -> None:
    if n <= 0:
        return
    kern = dev.cached_kernel("array/complex_ops.slang", entry=entry, num_buffers=3, push_bytes=80)
    push = struct.pack("<4I2f2i4I4I4i", n, p1, p2, p3, float(f0), float(f1), int(k0), int(k1), *v0, *v1, *v2)
    kern.dispatch([a_buf, b_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)


def _c128_shape_kernel(dev: Device, entry: str):
    _require_float64(dev, f"complex128 {entry}")
    return dev.cached_kernel("array/complex128_shape.slang", entry=entry, num_buffers=2, push_bytes=80)


def _c128_shape_push(p0: int, *, p1: int = 0, p2: int = 0, p3: int = 0, k0: int = 0, k1: int = 0, k2: int = 0, k3: int = 0, v0=(0, 0, 0, 0), v1=(0, 0, 0, 0), v2=(0, 0, 0, 0)) -> bytes:
    return struct.pack(
        "<4I4i4I4I4i",
        int(p0), int(p1), int(p2), int(p3),
        int(k0), int(k1), int(k2), int(k3),
        *v0, *v1, *v2,
    )


def real(x: Array) -> Array:
    """Return the real part of ``x``."""
    x = _as_gpu(x)
    if x.dtype == complex64:
        out_buf = _alloc_out(x.device, x.shape, float32)
        _c64_dispatch(x.device, "c64_real", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=float32)
    if x.dtype == complex128:
        return _cast(x, float64)
    return copy(x)


def imag(x: Array) -> Array:
    """Return the imaginary part of ``x``."""
    x = _as_gpu(x)
    if x.dtype == complex64:
        out_buf = _alloc_out(x.device, x.shape, float32)
        _c64_dispatch(x.device, "c64_imag", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=float32)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 imag")
        out_buf = _alloc_out(x.device, x.shape, float64)
        if x.size > 0:
            kern = x.device.cached_kernel("fft/fft_f64_real.slang", entry="c128_to_f64_imag", num_buffers=4, push_bytes=16)
            kern.dispatch(
                [out_buf, x.buffer, x.buffer, out_buf],
                ((x.size + 255) // 256, 1, 1),
                push=struct.pack("<4I", x.size, 0, 0, 0),
            )
        return Array(out_buf, x.shape, dtype=float64)
    return zeros_like(x)


def conj(x: Array) -> Array:
    """Return the complex conjugate of ``x``."""
    x = _as_gpu(x)
    if x.dtype == complex64:
        out_buf = _alloc_out(x.device, x.shape, complex64)
        _c64_dispatch(x.device, "c64_conj", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=complex64)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 conj")
        out_buf = _alloc_out(x.device, x.shape, complex128)
        if x.size > 0:
            kern = x.device.cached_kernel("fft/fft_f64.slang", entry="c128_conj", num_buffers=3, push_bytes=64)
            kern.dispatch([x.buffer, x.buffer, out_buf], ((x.size + 255) // 256, 1, 1), push=struct.pack("<8I2d4i", x.size, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0))
        return Array(out_buf, x.shape, dtype=complex128)
    return copy(x)


conjugate = conj


def angle(x: Array) -> Array:
    """Return the phase angle (radians) of ``x``."""
    x = _as_gpu(x)
    if x.dtype == complex64:
        out_buf = _alloc_out(x.device, x.shape, float32)
        _c64_dispatch(x.device, "c64_angle", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=float32)
    if x.dtype == complex128:
        _require_float64(x.device, "angle(complex128)")
        return atan2(imag(x), real(x))
    if x.dtype == float64:
        _require_float64(x.device, "angle(float64)")
        return atan2(zeros_like(x, dtype=float64), x)
    return atan2(zeros_like(x, dtype=float32), _cast(x, float32))


_F64_UNARY_OPS = {
    "unary_neg": 0,
    "unary_abs": 1,
    "unary_sqrt": 2,
    "unary_floor": 3,
    "unary_ceil": 4,
    "unary_trunc": 5,
    "unary_round": 6,
    "unary_sign": 7,
    "unary_square": 8,
    "unary_recip": 9,
    "unary_relu": 10,
    "unary_clip": 11,
    "unary_exp": 14,
    "unary_exp2": 15,
    "unary_expm1": 16,
    "unary_log": 17,
    "unary_log2": 18,
    "unary_log10": 19,
    "unary_log1p": 20,
    "unary_sin": 21,
    "unary_cos": 22,
    "unary_tan": 23,
    "unary_sinh": 24,
    "unary_cosh": 25,
    "unary_tanh": 26,
    "unary_asin": 27,
    "unary_acos": 28,
    "unary_atan": 29,
    "unary_asinh": 30,
    "unary_acosh": 31,
    "unary_atanh": 32,
    "unary_cbrt": 33,
    "unary_sigmoid": 34,
    "unary_silu": 35,
    "unary_gelu": 36,
}

_F64_PRED_OPS = {
    "unary_isnan": 0,
    "unary_isinf": 1,
    "unary_isfinite": 2,
    "unary_signbit": 3,
    "unary_logical_not": 4,
}


def _unary(x: Array, entry: str, p0: float = 0.0, p1: float = 0.0) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        if x.dtype == complex64:
            c64_unary = {
                "unary_neg": ("c64_neg", complex64),
                "unary_abs": ("c64_abs", float32),
                "unary_square": ("c64_square", complex64),
                "unary_recip": ("c64_recip", complex64),
                "unary_exp": ("c64_exp", complex64),
                "unary_exp2": ("c64_exp2", complex64),
                "unary_log": ("c64_log", complex64),
                "unary_log2": ("c64_log2", complex64),
                "unary_log10": ("c64_log10", complex64),
                "unary_expm1": ("c64_expm1", complex64),
                "unary_log1p": ("c64_log1p", complex64),
                "unary_sqrt": ("c64_sqrt", complex64),
                "unary_sin": ("c64_sin", complex64),
                "unary_cos": ("c64_cos", complex64),
                "unary_tan": ("c64_tan", complex64),
                "unary_sinh": ("c64_sinh", complex64),
                "unary_cosh": ("c64_cosh", complex64),
                "unary_tanh": ("c64_tanh", complex64),
                "unary_asin": ("c64_asin", complex64),
                "unary_acos": ("c64_acos", complex64),
                "unary_atan": ("c64_atan", complex64),
                "unary_asinh": ("c64_asinh", complex64),
                "unary_acosh": ("c64_acosh", complex64),
                "unary_atanh": ("c64_atanh", complex64),
            }.get(entry)
            if c64_unary is not None:
                c_entry, out_dt = c64_unary
                out_buf = _alloc_out(x.device, x.shape, out_dt)
                _c64_dispatch(x.device, c_entry, x.buffer, x.buffer, out_buf, x.size)
                return Array(out_buf, x.shape, dtype=out_dt)
        elif x.dtype == complex128:
            c128_entry = {
                "unary_neg": "c128_neg",
                "unary_square": "c128_square",
                "unary_recip": "c128_recip",
            }.get(entry)
            if c128_entry is not None:
                dev = x.device
                _require_float64(dev, f"complex128 {c128_entry}")
                n = x.size
                out_buf = _alloc_out(dev, x.shape, complex128)
                if n > 0:
                    kern = dev.cached_kernel(
                        "array/complex128_ops.slang", entry=c128_entry, num_buffers=3, push_bytes=80
                    )
                    push = struct.pack("<4I2d12I", n, 0, 0, 0, 0.0, 0.0, *([0] * 12))
                    kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
                return Array(out_buf, x.shape, dtype=complex128)
        fn = _NP_UNARY_COMPLEX_FUNCS.get(entry)
        if fn is not None:
            try:
                z_np = x.to_numpy()
                with np.errstate(all="ignore"):
                    res = np.asarray(fn(z_np))
                res = _complex_unary_special_cases(z_np, entry, res)
            except Exception as exc:
                raise NotImplementedError(f"Unary op {entry!r} is not implemented for {x.dtype}") from exc
            return asarray(res, dtype=x.dtype, device=x.device)
        raise NotImplementedError(f"Unary op {entry!r} is not implemented for {x.dtype}")
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            if entry in _INT_UNARY_OPS:
                return _typed_unary(x, entry, x.dtype)
            if entry == "unary_relu":
                return maximum(x, 0)
            x = _cast(x, float32)
        else:
            if entry in ("unary_neg", "unary_abs", "unary_square", "unary_sign"):
                fn = _NP_UNARY_COMPLEX_FUNCS[entry]
                res_np = fn(x.to_numpy())
                return _array_from_numpy(res_np, x.dtype, x.device)
            if entry == "unary_relu":
                return maximum(x, 0)
            x = _cast(x, float32)
    if x.dtype == float64:
        _require_float64(x.device, f"float64 unary {entry!r}")
        op = _F64_UNARY_OPS.get(entry)
        if op is None:
            raise NotImplementedError(f"Unary op {entry!r} is not implemented for float64")
        dev = x.device
        n = x.size
        out_buf = _alloc_out(dev, x.shape, float64)
        if n > 0:
            kern = dev.cached_kernel("array/unary_f64.slang", entry="unary_f64", num_buffers=2, push_bytes=32)
            push = struct.pack("<4I2d", n, op, 0, 0, float(p0), float(p1))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, x.shape, dtype=float64)
    if _is_64bit_dtype(x.dtype):
        raise NotImplementedError(f"Unary op {entry!r} is not implemented for {x.dtype}")
    if x.dtype != float32:
        if x.dtype == int32:
            if entry == "unary_neg":
                return subtract(0, x)
            if entry == "unary_abs":
                return maximum(x, subtract(0, x))
            if entry == "unary_square":
                return multiply(x, x)
            if entry == "unary_relu":
                return maximum(x, 0)
        x = _cast(x, float32)
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, float32)
    if n > 0:
        kern = dev.cached_kernel("array/unary.slang", entry=entry, num_buffers=2, push_bytes=12)
        kern.dispatch([x.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=struct.pack("<Iff", n, float(p0), float(p1)))
    return Array(out_buf, x.shape, dtype=float32)


def _typed_unary(
    x: Array,
    entry: str,
    out_dtype: np.dtype,
    p0: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            if entry == "unary_nan_to_num":
                return copy(x)
            uop = _INT_UNARY_OPS.get(entry)
            if uop is None:
                raise NotImplementedError(f"Unary op {entry!r} is not implemented for dtype {x.dtype}")
            dev = x.device
            n = x.size
            out_buf = _alloc_out(dev, x.shape, out_dtype)
            if n > 0:
                is_bool_out = 1 if out_dtype == bool_ else 0
                if _is_int64_dtype(x.dtype):
                    groups = (n + 255) // 256 if is_bool_out else (n + 511) // 512
                    _i64_dispatch(
                        dev,
                        "i64_unary",
                        [x.buffer, x.buffer, out_buf],
                        groups,
                        p0=n,
                        p1=uop,
                        dt=0 if x.dtype == int64 else 1,
                        flags=is_bool_out,
                    )
                else:
                    nwords = n if is_bool_out else _int_nwords(n, x.dtype)
                    _int_dispatch(
                        dev,
                        "int_unary",
                        [x.buffer, x.buffer, out_buf],
                        (nwords + 255) // 256,
                        p0=n,
                        p1=uop,
                        p3=_INT_OP_CODES[x.dtype],
                        flags=is_bool_out,
                    )
            return Array(out_buf, x.shape, dtype=out_dtype)
        arr = x.to_numpy()
        if entry in ("unary_isnan", "unary_isinf"):
            res = np.zeros(arr.shape, dtype=np.bool_)
        elif entry == "unary_isfinite":
            res = np.ones(arr.shape, dtype=np.bool_)
        elif entry == "unary_signbit":
            res = np.signbit(arr)
        elif entry == "unary_logical_not":
            res = np.logical_not(arr)
        elif entry == "unary_bitwise_invert":
            res = np.invert(arr)
        elif entry == "unary_sign_i32":
            res = np.sign(arr)
        elif entry == "unary_nan_to_num":
            res = arr.copy()
        else:
            raise NotImplementedError(f"Unary op {entry!r} is not implemented for dtype {x.dtype}")
        return asarray(np.asarray(res), dtype=out_dtype, device=x.device)
    if x.dtype == float64:
        _require_float64(x.device, f"float64 unary {entry!r}")
        op = _F64_PRED_OPS.get(entry)
        if op is None or out_dtype != bool_:
            raise NotImplementedError(f"Unary op {entry!r} is not implemented for float64")
        dev = x.device
        n = x.size
        out_buf = _alloc_out(dev, x.shape, bool_)
        if n > 0:
            kern = dev.cached_kernel("array/pred_f64.slang", entry="pred_f64", num_buffers=2, push_bytes=16)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, op, 0, 0))
        return Array(out_buf, x.shape, dtype=bool_)
    if x.dtype not in _DTYPE_CODES:
        raise NotImplementedError(f"Unary op {entry!r} is not implemented for dtype {x.dtype}")
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, out_dtype)
    if n > 0:
        kern = dev.cached_kernel("array/typed_unary.slang", entry=entry, num_buffers=2, push_bytes=20)
        push = struct.pack("<IIfff", n, _dtype_code(x.dtype), float(p0), float(p1), float(p2))
        kern.dispatch([x.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=out_dtype)


def positive(x: Array) -> Array:
    return copy(_as_gpu(x))


def negative(x: Array) -> Array: return _unary(x, "unary_neg")
def abs(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 abs")
        re = real(x)
        im = imag(x)
        return hypot(re, im)
    return _unary(x, "unary_abs")
def exp(x: Array) -> Array: return _unary(x, "unary_exp")
def exp2(x: Array) -> Array: return _unary(x, "unary_exp2")
def expm1(x: Array) -> Array: return _unary(x, "unary_expm1")
def log(x: Array) -> Array: return _unary(x, "unary_log")
def log2(x: Array) -> Array: return _unary(x, "unary_log2")
def log10(x: Array) -> Array: return _unary(x, "unary_log10")
def log1p(x: Array) -> Array: return _unary(x, "unary_log1p")
def sqrt(x: Array) -> Array: return _unary(x, "unary_sqrt")
def cbrt(x: Array) -> Array: return _unary(x, "unary_cbrt")
def sin(x: Array) -> Array: return _unary(x, "unary_sin")
def cos(x: Array) -> Array: return _unary(x, "unary_cos")
def tan(x: Array) -> Array: return _unary(x, "unary_tan")
def sinh(x: Array) -> Array: return _unary(x, "unary_sinh")
def cosh(x: Array) -> Array: return _unary(x, "unary_cosh")
def tanh(x: Array) -> Array: return _unary(x, "unary_tanh")
def asin(x: Array) -> Array: return _unary(x, "unary_asin")
def acos(x: Array) -> Array: return _unary(x, "unary_acos")
def atan(x: Array) -> Array: return _unary(x, "unary_atan")
def asinh(x: Array) -> Array: return _unary(x, "unary_asinh")
def acosh(x: Array) -> Array: return _unary(x, "unary_acosh")
def atanh(x: Array) -> Array: return _unary(x, "unary_atanh")
def square(x: Array) -> Array: return _unary(x, "unary_square")
def reciprocal(x: Array) -> Array: return _unary(x, "unary_recip")
def relu(x: Array) -> Array: return _unary(x, "unary_relu")
def sigmoid(x: Array) -> Array: return _unary(x, "unary_sigmoid")
def silu(x: Array) -> Array: return _unary(x, "unary_silu")
def gelu(x: Array) -> Array: return _unary(x, "unary_gelu")

# NumPy-style trig aliases
arcsin = asin
arccos = acos
arctan = atan
arcsinh = asinh
arccosh = acosh
arctanh = atanh


def floor(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_floor")


def ceil(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_ceil")


def trunc(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_trunc")


def rint(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_round")


def round(x: Array, decimals: int = 0) -> Array:
    x = _as_gpu(x)
    dec = int(decimals)
    if _is_complex_dtype(x.dtype):
        re = real(x)
        im = imag(x)
        if dec != 0:
            scale = 10.0 ** dec
            re = rint(re * scale) / scale
            im = rint(im * scale) / scale
        else:
            re = rint(re)
            im = rint(im)
        if x.dtype == complex64:
            out_buf = _alloc_out(x.device, x.shape, complex64)
            if x.size > 0:
                _c64_dispatch(x.device, "c64_from_parts", re.buffer, im.buffer, out_buf, x.size)
            return Array(out_buf, x.shape, dtype=complex64)
        return asarray(np.asarray(re.to_numpy() + 1j * im.to_numpy(), dtype=complex128), dtype=complex128, device=x.device)
    if dec == 0 or _is_integer_dtype(x.dtype):
        return rint(x)
    scale = 10.0 ** dec
    return rint(x * scale) / scale


def sign(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == int32:
        return _typed_unary(x, "unary_sign_i32", int32)
    return _unary(x, "unary_sign")


def isnan(x: Array) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return logical_or(isnan(real(x)), isnan(imag(x)))
    return _typed_unary(x, "unary_isnan", bool_)


def isinf(x: Array) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return logical_or(isinf(real(x)), isinf(imag(x)))
    return _typed_unary(x, "unary_isinf", bool_)


def isfinite(x: Array) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return logical_and(isfinite(real(x)), isfinite(imag(x)))
    return _typed_unary(x, "unary_isfinite", bool_)


def signbit(x: Array) -> Array:
    return _typed_unary(x, "unary_signbit", bool_)


def logical_not(x: Array) -> Array:
    return _typed_unary(x, "unary_logical_not", bool_)


def bitwise_invert(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype not in _ALL_INT_DTYPES and x.dtype != bool_:
        raise TypeError(f"bitwise_invert is only supported for integer and bool arrays (got {x.dtype})")
    return _typed_unary(x, "unary_bitwise_invert", x.dtype)


invert = bitwise_invert


def nan_to_num(
    x: Array,
    copy: builtins.bool = True,
    nan: float = 0.0,
    posinf: Optional[float] = None,
    neginf: Optional[float] = None,
) -> Array:
    x = _as_gpu(x)
    if x.dtype == float64:
        fi = np.finfo(np.float64)
        pos = float(fi.max) if posinf is None else float(posinf)
        neg = float(fi.min) if neginf is None else float(neginf)
        is_inf = isinf(x)
        pos_mask = logical_and(is_inf, greater(x, 0.0))
        neg_mask = logical_and(is_inf, less(x, 0.0))
        out = where(isnan(x), float(nan), x)
        out = where(pos_mask, pos, out)
        out = where(neg_mask, neg, out)
        return out
    if x.dtype != float32:
        return globals()["copy"](x) if copy else x
    fi = np.finfo(np.float32)
    pos = float(fi.max) if posinf is None else float(posinf)
    neg = float(fi.min) if neginf is None else float(neginf)
    return _typed_unary(x, "unary_nan_to_num", float32, float(nan), pos, neg)


def clip(x: Array, min: Any = None, max: Any = None) -> Array:
    """Clamp values to ``[min, max]``; either bound may be ``None`` or an ``Array``."""
    x = _as_gpu(x)
    if min is None and max is None:
        return copy(x)
    if (
        x.dtype == float32
        and min is not None
        and max is not None
        and _is_scalar(min)
        and _is_scalar(max)
        and math.isfinite(float(min))
        and math.isfinite(float(max))
    ):
        return _unary(x, "unary_clip", float(min), float(max))
    out = x
    if min is not None:
        out = maximum(out, min)
    if max is not None:
        out = minimum(out, max)
    return out


# ---------------------------------------------------------------------------
# Binary elementwise ops (4D NumPy broadcast + float4 fast-path)
# ---------------------------------------------------------------------------

_ARITH_OPS = {
    "add": 0,
    "subtract": 1,
    "multiply": 2,
    "divide": 3,
    "pow": 4,
    "maximum": 5,
    "minimum": 6,
    "floor_divide": 13,
    "remainder": 14,
    "fmod": 15,
    "atan2": 16,
    "hypot": 17,
    "copysign": 18,
    "fmax": 19,
    "fmin": 20,
    "logaddexp": 21,
    "nextafter": 22,
}
_COMPARE_OPS = {"equal": 7, "less": 8, "less_equal": 9, "greater": 10, "greater_equal": 11, "not_equal": 12}
_LOGICAL_OPS = {"logical_and": 23, "logical_or": 24, "logical_xor": 25}
_BITWISE_OPS = {
    "bitwise_and": 26,
    "bitwise_or": 27,
    "bitwise_xor": 28,
    "bitwise_left_shift": 29,
    "bitwise_right_shift": 30,
}
_FLOAT_ONLY_OPS = {"atan2", "hypot", "copysign", "logaddexp", "nextafter"}
_F64_BINARY_UNSUPPORTED: set[str] = set()
_INT_PROMOTE_BOOL_OPS = {"add", "subtract", "multiply", "pow", "floor_divide", "remainder", "fmod"}

_NP_BINARY_FUNCS: Dict[str, Any] = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": np.true_divide,
    "floor_divide": np.floor_divide,
    "remainder": np.remainder,
    "fmod": np.fmod,
    "pow": np.power,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "fmax": np.fmax,
    "fmin": np.fmin,
    "atan2": np.arctan2,
    "hypot": np.hypot,
    "copysign": np.copysign,
    "logaddexp": np.logaddexp,
    "nextafter": np.nextafter,
    "equal": np.equal,
    "not_equal": np.not_equal,
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
    "logical_xor": np.logical_xor,
    "bitwise_and": np.bitwise_and,
    "bitwise_or": np.bitwise_or,
    "bitwise_xor": np.bitwise_xor,
    "bitwise_left_shift": getattr(np, "bitwise_left_shift", np.left_shift),
    "bitwise_right_shift": getattr(np, "bitwise_right_shift", np.right_shift),
}

_NP_UNARY_COMPLEX_FUNCS: Dict[str, Any] = {
    "unary_neg": np.negative,
    "unary_abs": np.abs,
    "unary_exp": np.exp,
    "unary_exp2": np.exp2,
    "unary_expm1": np.expm1,
    "unary_log": np.log,
    "unary_log2": np.log2,
    "unary_log10": np.log10,
    "unary_log1p": np.log1p,
    "unary_sqrt": np.sqrt,
    "unary_sin": np.sin,
    "unary_cos": np.cos,
    "unary_tan": np.tan,
    "unary_sinh": np.sinh,
    "unary_cosh": np.cosh,
    "unary_tanh": np.tanh,
    "unary_asin": np.arcsin,
    "unary_acos": np.arccos,
    "unary_atan": np.arctan,
    "unary_asinh": np.arcsinh,
    "unary_acosh": np.arccosh,
    "unary_atanh": np.arctanh,
    "unary_square": np.square,
    "unary_recip": np.reciprocal,
    "unary_sign": np.sign,
}

def _complex_unary_special_cases(z_np: np.ndarray, entry: str, out: np.ndarray) -> np.ndarray:
    """Apply Array API / C99 complex special-value masks that NumPy leaves NaN."""
    out_dt = z_np.dtype
    re = np.real(z_np)
    im = np.imag(z_np)

    def put(mask: Any, value: Any) -> None:
        nonlocal out
        out = np.where(mask, np.asarray(value, dtype=out_dt), out)

    if entry == "unary_expm1":
        put((re == 0) & (im == 0), 0j)
        put(np.isposinf(re) & (im == 0), complex(float("inf"), 0.0))
        put(np.isposinf(re) & np.isinf(im), complex(float("inf"), float("nan")))
        put(np.isposinf(re) & np.isnan(im), complex(float("inf"), float("nan")))
        put(np.isneginf(re) & np.isinf(im), complex(-1.0, 0.0))
        put(np.isneginf(re) & np.isnan(im), complex(-1.0, 0.0))
        put(np.isnan(re) & (im == 0), complex(float("nan"), 0.0))
    elif entry == "unary_acosh":
        put((re == 0) & np.isnan(im), complex(float("nan"), np.pi / 2.0))
    elif entry == "unary_tanh":
        put(np.isposinf(re) & np.isfinite(im) & (im > 0), complex(1.0, 0.0))
    return out.astype(out_dt, copy=False)


_F32_BINARY_ENTRIES = {
    "add": "binary_add",
    "subtract": "binary_sub",
    "multiply": "binary_mul",
    "divide": "binary_div",
    "pow": "binary_pow",
    "maximum": "binary_max",
    "minimum": "binary_min",
    "floor_divide": "binary_floor_div",
    "remainder": "binary_remainder",
    "fmod": "binary_fmod",
    "atan2": "binary_atan2",
    "hypot": "binary_hypot",
    "copysign": "binary_copysign",
    "fmax": "binary_fmax",
    "fmin": "binary_fmin",
    "logaddexp": "binary_logaddexp",
    "nextafter": "binary_nextafter",
}


def _binary(a, b, op_name: str) -> Array:
    is_cmp = op_name in _COMPARE_OPS
    is_log = op_name in _LOGICAL_OPS
    is_bit = op_name in _BITWISE_OPS
    if is_cmp:
        op_code = _COMPARE_OPS[op_name]
    elif is_log:
        op_code = _LOGICAL_OPS[op_name]
    elif is_bit:
        op_code = _BITWISE_OPS[op_name]
    else:
        op_code = _ARITH_OPS[op_name]

    a_arr = isinstance(a, Array)
    b_arr = isinstance(b, Array)
    a_scalar = not a_arr and _is_scalar(a)
    b_scalar = not b_arr and _is_scalar(b)
    if not a_arr and not a_scalar:
        a = asarray(a, device=b.device if b_arr else None)
    if not b_arr and not b_scalar:
        b = asarray(b, device=a.device if isinstance(a, Array) else None)
    if a_scalar and b_scalar:
        a = asarray(a)
        b = asarray(b, device=a.device)
        a_scalar = b_scalar = False

    dt_a = _scalar_dtype(a) if a_scalar else a.dtype
    dt_b = _scalar_dtype(b) if b_scalar else b.dtype
    # Integer/boolean Python scalars are weakly promoted to the array operand's
    # dtype (Array API 2025.12). Floating/complex Python scalars still promote a
    # lower-precision integer/bool array to the scalar's kind (e.g. int32 + 0.5
    # -> float32), preserving pahoehoe's historical Python-float behavior.
    float_complex_dtypes = (float32, float64, complex64, complex128)
    prom_dt_a = dt_b if (a_scalar and not b_scalar and dt_a not in float_complex_dtypes) else dt_a
    prom_dt_b = dt_a if (b_scalar and not a_scalar and dt_b not in float_complex_dtypes) else dt_b

    common_code = -1
    if is_bit:
        if dt_a in (float32, float64, complex64, complex128) or dt_b in (float32, float64, complex64, complex128):
            raise TypeError(f"{op_name} is only supported for int32 and bool arrays (got {dt_a}, {dt_b})")
        if op_name in ("bitwise_left_shift", "bitwise_right_shift"):
            common = _promote(prom_dt_a, prom_dt_b)
        else:
            common = bool_ if (prom_dt_a == bool_ and prom_dt_b == bool_) else _promote(prom_dt_a, prom_dt_b)
        out_sem = common
    elif is_cmp or is_log:
        common = _promote(prom_dt_a, prom_dt_b)
        out_sem = bool_
    else:
        common = _promote(prom_dt_a, prom_dt_b)
        if _is_complex_dtype(common):
            out_sem = common
        elif op_name == "divide" or op_name in _FLOAT_ONLY_OPS:
            common = float64 if common == float64 else float32
            out_sem = common
        elif common == bool_ and op_name in _INT_PROMOTE_BOOL_OPS:
            common = int32
            out_sem = common
        else:
            out_sem = common

    # Fallback for >4D broadcast shapes (GPU kernels are 4D) and complex128 powers
    # (NumPy's IEEE complex pow covers complex128).
    shapes = []
    if isinstance(a, Array):
        shapes.append(a.shape)
    if isinstance(b, Array):
        shapes.append(b.shape)
    op_ndim = len(_broadcast_shapes(*shapes)) if len(shapes) == 2 else (len(shapes[0]) if shapes else 0)
    dev_peer = _peer_device(a, b)
    has_host_int = builtins.any(_is_host_int_dtype(d) for d in (dt_a, dt_b, common, out_sem))
    can_gpu_host_int = (
        has_host_int
        and op_ndim <= 4
        and op_name in (_INT_SUPPORTED_BINARY_OPS if common in _ALL_INT_DTYPES else _NP_BINARY_FUNCS)
        and (not _is_host_int_dtype(dt_a) or _can_gpu_int(dev_peer, dt_a))
        and (not _is_host_int_dtype(dt_b) or _can_gpu_int(dev_peer, dt_b))
        and (not _is_host_int_dtype(common) or _can_gpu_int(dev_peer, common))
        and (not _is_host_int_dtype(out_sem) or _can_gpu_int(dev_peer, out_sem))
    )
    use_host_fallback = (
        op_ndim > 4
        or (op_name == "pow" and common == complex128)
        or (has_host_int and not can_gpu_host_int)
    )
    if use_host_fallback:
        dev = dev_peer

        def _to_np(v: Any) -> Any:
            if isinstance(v, Array):
                arr_np = v.to_numpy()
                return arr_np if arr_np.dtype == common else arr_np.astype(common, copy=False)
            return np.asarray(v).astype(common, copy=False)

        av = _to_np(a)
        bv = _to_np(b)
        with np.errstate(all="ignore"):
            res = _NP_BINARY_FUNCS[op_name](av, bv)
        return asarray(np.asarray(res), dtype=out_sem, device=dev)

    if can_gpu_host_int and common in _ALL_INT_DTYPES:
        dev = dev_peer
        is_bool_out = 1 if out_sem == bool_ else 0
        if a_scalar or b_scalar:
            arr = _cast(b if a_scalar else a, common)
            raw_s = a if a_scalar else b
            smode = 2 if a_scalar else 1
            n = arr.size
            out_buf = _alloc_out(dev, arr.shape, out_sem)
            if n > 0:
                if _is_int64_dtype(common):
                    s_lo, s_hi = _i64_scalar_words(raw_s, common)
                    groups = (n + 255) // 256 if is_bool_out else (n + 511) // 512
                    _i64_dispatch(
                        dev,
                        "i64_binary",
                        [arr.buffer, arr.buffer, out_buf],
                        groups,
                        p0=n,
                        p1=op_code,
                        p2=0,
                        p3=smode,
                        dt=0 if common == int64 else 1,
                        flags=is_bool_out,
                        s_lo=s_lo,
                        s_hi=s_hi,
                    )
                else:
                    s_bits = int.from_bytes(np.asarray(raw_s, dtype=common).reshape(1).tobytes()[:4].ljust(4, b"\0"), "little")
                    nwords = n if is_bool_out else _int_nwords(n, common)
                    _int_dispatch(
                        dev,
                        "int_binary",
                        [arr.buffer, arr.buffer, out_buf],
                        (nwords + 255) // 256,
                        p0=n,
                        p1=op_code,
                        p2=0,
                        p3=smode,
                        dt_a=_INT_OP_CODES[common],
                        s_bits=s_bits,
                        flags=is_bool_out,
                    )
            return Array(out_buf, arr.shape, dtype=out_sem)
        aa = _cast(a, common)
        bb = _cast(b, common)
        out_shape = _broadcast_shapes(aa.shape, bb.shape)
        n = _prod(out_shape)
        out_buf = _alloc_out(dev, out_shape, out_sem)
        if n > 0:
            same_shape = aa.shape == bb.shape
            ndim_flag = 0 if same_shape else len(out_shape)
            oshp4 = (0, 0, 0, 0) if same_shape else _pad4(out_shape, pad=1)
            astr4 = (0, 0, 0, 0) if same_shape else _broadcast_strides(aa.shape, out_shape)
            bstr4 = (0, 0, 0, 0) if same_shape else _broadcast_strides(bb.shape, out_shape)
            if _is_int64_dtype(common):
                groups = (n + 511) // 512 if (not is_bool_out and ndim_flag == 0) else (n + 255) // 256
                _i64_dispatch(
                    dev,
                    "i64_binary",
                    [aa.buffer, bb.buffer, out_buf],
                    groups,
                    p0=n,
                    p1=op_code,
                    p2=ndim_flag,
                    p3=0,
                    dt=0 if common == int64 else 1,
                    flags=is_bool_out,
                    v0=oshp4,
                    v1=astr4,
                    v2=bstr4,
                )
            else:
                nwords = n if is_bool_out else _int_nwords(n, common)
                _int_dispatch(
                    dev,
                    "int_binary",
                    [aa.buffer, bb.buffer, out_buf],
                    (nwords + 255) // 256,
                    p0=n,
                    p1=op_code,
                    p2=ndim_flag,
                    p3=0,
                    dt_a=_INT_OP_CODES[common],
                    flags=is_bool_out,
                    v0=oshp4,
                    v1=astr4,
                    v2=bstr4,
                )
        return Array(out_buf, out_shape, dtype=out_sem)

    if common == complex64:
        c64_ops = {"add": 0, "subtract": 1, "multiply": 2, "divide": 3, "equal": 4, "not_equal": 5, "pow": 6}
        if op_name not in c64_ops:
            raise NotImplementedError(f"Binary op {op_name!r} is not implemented for complex64")
        c_op = c64_ops[op_name]
        if a_scalar or b_scalar:
            arr = _cast(b if a_scalar else a, complex64)
            sv = builtins.complex(a if a_scalar else b)
            mode = 2 if a_scalar else 1
            out_buf = _alloc_out(arr.device, arr.shape, out_sem)
            _c64_dispatch(
                arr.device, "c64_binary", arr.buffer, arr.buffer, out_buf, arr.size,
                p1=c_op, p2=0, p3=mode, f0=float(sv.real), f1=float(sv.imag),
            )
            return Array(out_buf, arr.shape, dtype=out_sem)
        aa = _cast(a, complex64)
        bb = _cast(b, complex64)
        out_shape = _broadcast_shapes(aa.shape, bb.shape)
        out_buf = _alloc_out(aa.device, out_shape, out_sem)
        if aa.shape == bb.shape:
            _c64_dispatch(aa.device, "c64_binary", aa.buffer, bb.buffer, out_buf, _prod(out_shape), p1=c_op)
        else:
            _c64_dispatch(
                aa.device, "c64_binary", aa.buffer, bb.buffer, out_buf, _prod(out_shape),
                p1=c_op, p2=len(out_shape), p3=0,
                v0=_pad4(out_shape, pad=1),
                v1=_broadcast_strides(aa.shape, out_shape),
                v2=_broadcast_strides(bb.shape, out_shape),
            )
        return Array(out_buf, out_shape, dtype=out_sem)

    if common == complex128:
        dev = _peer_device(a, b)
        _require_float64(dev, f"complex128 binary {op_name!r}")
        if op_name in ("equal", "not_equal"):
            if a_scalar:
                aa = asarray(a, dtype=complex128, device=dev)
            else:
                aa = _cast(a, complex128)
            if b_scalar:
                bb = asarray(b, dtype=complex128, device=dev)
            else:
                bb = _cast(b, complex128)
            eq = logical_and(equal(real(aa), real(bb)), equal(imag(aa), imag(bb)))
            return eq if op_name == "equal" else logical_not(eq)
        c128_ops = {"add": 0, "subtract": 1, "multiply": 2, "divide": 3}
        if op_name not in c128_ops:
            raise NotImplementedError(f"Binary op {op_name!r} is not implemented for dtype complex128")
        c_op = c128_ops[op_name]
        if a_scalar or b_scalar:
            arr = b if a_scalar else a
            arr = _cast(arr, complex128) if arr.dtype != complex128 else arr
            sv = builtins.complex(a if a_scalar else b)
            mode = 2 if a_scalar else 1
            out_buf = _alloc_out(dev, arr.shape, complex128)
            n = arr.size
            if n > 0:
                kern = dev.cached_kernel("array/complex128_ops.slang", entry="c128_binary", num_buffers=3, push_bytes=80)
                push = struct.pack("<4I2d4I4I4I", n, c_op, mode, 0, sv.real, sv.imag, *([0] * 12))
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
            return Array(out_buf, arr.shape, dtype=complex128)
        aa = _cast(a, complex128) if a.dtype != complex128 else a
        bb = _cast(b, complex128) if b.dtype != complex128 else b
        out_shape = _broadcast_shapes(aa.shape, bb.shape)
        out_buf = _alloc_out(dev, out_shape, complex128)
        n = _prod(out_shape)
        if n > 0:
            kern = dev.cached_kernel("array/complex128_ops.slang", entry="c128_binary", num_buffers=3, push_bytes=80)
            if aa.shape == bb.shape:
                push = struct.pack("<4I2d4I4I4I", n, c_op, 0, 0, 0.0, 0.0, *([0] * 12))
            else:
                oshp = _pad4(out_shape, pad=1)
                astr = _broadcast_strides(aa.shape, out_shape)
                bstr = _broadcast_strides(bb.shape, out_shape)
                push = struct.pack("<4I2d4I4I4I", n, c_op, 0, 1, 0.0, 0.0, *oshp, *astr, *bstr)
            kern.dispatch([aa.buffer, bb.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=complex128)
    if common == float64:
        if op_name in _F64_BINARY_UNSUPPORTED:
            raise NotImplementedError(f"Binary op {op_name!r} is not implemented for float64")
        _require_float64(_peer_device(a, b), f"float64 binary {op_name!r}")
        kern = None
        if a_scalar or b_scalar:
            arr = b if a_scalar else a
            arr = _cast(arr, float64) if arr.dtype != float64 else arr
            scalar_val = a if a_scalar else b
            mode = 2 if a_scalar else 1
            dev = arr.device
            n = arr.size
            out_buf = _alloc_out(dev, arr.shape, out_sem)
            if n > 0:
                kern = dev.cached_kernel("array/binary_f64.slang", entry="binary_f64", num_buffers=3, push_bytes=80)
                lo, hi = struct.unpack("<II", struct.pack("<d", float(scalar_val)))
                push = struct.pack("<8I12I", n, op_code, 0, mode, lo, hi, 0, 0, *([0] * 12))
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
            return Array(out_buf, arr.shape, dtype=out_sem)

        aa = _cast(a, float64) if a.dtype != float64 else a
        bb = _cast(b, float64) if b.dtype != float64 else b
        dev = aa.device
        out_shape = _broadcast_shapes(aa.shape, bb.shape)
        n = _prod(out_shape)
        out_buf = _alloc_out(dev, out_shape, out_sem)
        if n > 0:
            kern = dev.cached_kernel("array/binary_f64.slang", entry="binary_f64", num_buffers=3, push_bytes=80)
            if aa.shape == bb.shape:
                push = struct.pack("<8I12I", n, op_code, 0, 0, 0, 0, 0, 0, *([0] * 12))
            else:
                oshp = _pad4(out_shape, pad=1)
                astr = _broadcast_strides(aa.shape, out_shape)
                bstr = _broadcast_strides(bb.shape, out_shape)
                push = struct.pack(
                    "<8I4I4I4I", n, op_code, len(out_shape), 0, 0, 0, 0, 0, *oshp, *astr, *bstr
                )
            kern.dispatch([aa.buffer, bb.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=out_sem)

    common_code = _dtype_code(common)
    use_f32_fast = common == float32 and op_name in _F32_BINARY_ENTRIES

    if a_scalar or b_scalar:
        arr = b if a_scalar else a
        arr = _cast(arr, common) if arr.dtype != common else arr
        scalar_val = a if a_scalar else b
        mode = 2 if a_scalar else 1
        dev = arr.device
        n = arr.size
        out_buf = _alloc_out(dev, arr.shape, out_sem)
        if n > 0:
            if use_f32_fast:
                kern = dev.cached_kernel(
                    "array/binary.slang", entry=_F32_BINARY_ENTRIES[op_name], num_buffers=3, push_bytes=64
                )
                push = struct.pack("<IIIf12I", n, 0, mode, float(scalar_val), *([0] * 12))
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
            else:
                kern = dev.cached_kernel("array/typed_binary.slang", entry="typed_binary", num_buffers=3, push_bytes=80)
                push = struct.pack(
                    "<8I12I", n, op_code, 0, mode, common_code, _fill_bits(scalar_val, common), 0, 0, *([0] * 12)
                )
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, arr.shape, dtype=out_sem)

    aa = _cast(a, common) if a.dtype != common else a
    bb = _cast(b, common) if b.dtype != common else b
    dev = aa.device
    out_shape = _broadcast_shapes(aa.shape, bb.shape)
    n = _prod(out_shape)
    out_buf = _alloc_out(dev, out_shape, out_sem)
    if n > 0:
        if use_f32_fast and aa.shape == bb.shape:
            kern = dev.cached_kernel(
                "array/binary.slang", entry=_F32_BINARY_ENTRIES[op_name], num_buffers=3, push_bytes=64
            )
            push = struct.pack("<IIIf12I", n, 0, 0, 0.0, *([0] * 12))
            kern.dispatch([aa.buffer, bb.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
        else:
            kern = dev.cached_kernel("array/typed_binary.slang", entry="typed_binary", num_buffers=3, push_bytes=80)
            if aa.shape == bb.shape:
                push = struct.pack("<8I12I", n, op_code, 0, 0, common_code, 0, 0, 0, *([0] * 12))
            else:
                oshp = _pad4(out_shape, pad=1)
                astr = _broadcast_strides(aa.shape, out_shape)
                bstr = _broadcast_strides(bb.shape, out_shape)
                push = struct.pack(
                    "<8I4I4I4I", n, op_code, len(out_shape), 0, common_code, 0, 0, 0, *oshp, *astr, *bstr
                )
            kern.dispatch([aa.buffer, bb.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=out_sem)


def add(a, b) -> Array: return _binary(a, b, "add")
def subtract(a, b) -> Array: return _binary(a, b, "subtract")
def multiply(a, b) -> Array: return _binary(a, b, "multiply")
def divide(a, b) -> Array: return _binary(a, b, "divide")
def floor_divide(a, b) -> Array: return _binary(a, b, "floor_divide")
def remainder(a, b) -> Array: return _binary(a, b, "remainder")
def fmod(a, b) -> Array: return _binary(a, b, "fmod")
def pow(a, b) -> Array: return _binary(a, b, "pow")
def maximum(a, b) -> Array: return _binary(a, b, "maximum")
def minimum(a, b) -> Array: return _binary(a, b, "minimum")
def fmax(a, b) -> Array: return _binary(a, b, "fmax")
def fmin(a, b) -> Array: return _binary(a, b, "fmin")
def atan2(a, b) -> Array: return _binary(a, b, "atan2")
def hypot(a, b) -> Array: return _binary(a, b, "hypot")
def copysign(a, b) -> Array: return _binary(a, b, "copysign")
def logaddexp(a, b) -> Array: return _binary(a, b, "logaddexp")
def nextafter(a, b) -> Array: return _binary(a, b, "nextafter")
def equal(a, b) -> Array: return _binary(a, b, "equal")
def not_equal(a, b) -> Array: return _binary(a, b, "not_equal")
def less(a, b) -> Array: return _binary(a, b, "less")
def less_equal(a, b) -> Array: return _binary(a, b, "less_equal")
def greater(a, b) -> Array: return _binary(a, b, "greater")
def greater_equal(a, b) -> Array: return _binary(a, b, "greater_equal")
def logical_and(a, b) -> Array: return _binary(a, b, "logical_and")
def logical_or(a, b) -> Array: return _binary(a, b, "logical_or")
def logical_xor(a, b) -> Array: return _binary(a, b, "logical_xor")
def bitwise_and(a, b) -> Array: return _binary(a, b, "bitwise_and")
def bitwise_or(a, b) -> Array: return _binary(a, b, "bitwise_or")
def bitwise_xor(a, b) -> Array: return _binary(a, b, "bitwise_xor")
def bitwise_left_shift(a, b) -> Array: return _binary(a, b, "bitwise_left_shift")
def bitwise_right_shift(a, b) -> Array: return _binary(a, b, "bitwise_right_shift")

mod = remainder
arctan2 = atan2
left_shift = bitwise_left_shift
right_shift = bitwise_right_shift


# ---------------------------------------------------------------------------
# Shape, manipulation & Linear Algebra ops
# ---------------------------------------------------------------------------

def reshape(x: Array, /, shape: Tuple[int, ...], *, copy: Optional[builtins.bool] = None) -> Array:
    out = _as_gpu(x).reshape(shape)
    return out.copy() if copy is True else out


def ravel(x: Array) -> Array:
    return _as_gpu(x).reshape((-1,))


def squeeze(x: Array, axis: AxisArg = None) -> Array:
    x = _as_gpu(x)
    if axis is None:
        return x.reshape(tuple(d for d in x.shape if d != 1))
    axes = _normalize_axes(axis, x.ndim)
    assert axes is not None
    for ax in axes:
        if x.shape[ax] != 1:
            raise ValueError(f"Cannot squeeze axis {ax} of length {x.shape[ax]}")
    drop = set(axes)
    return x.reshape(tuple(d for i, d in enumerate(x.shape) if i not in drop))


def expand_dims(x: Array, axis: AxisArg) -> Array:
    x = _as_gpu(x)
    if isinstance(axis, (int, np.integer)):
        ax = int(axis)
        if ax < 0:
            ax += x.ndim + 1
        if ax < 0 or ax > x.ndim:
            raise IndexError(f"axis {axis} is out of bounds for array of dimension {x.ndim + 1}")
        return x.reshape(x.shape[:ax] + (1,) + x.shape[ax:])
    assert axis is not None
    out_ndim = x.ndim + len(axis)
    norm = sorted(_normalize_axis(int(a), out_ndim) for a in axis)
    if len(set(norm)) != len(norm):
        raise ValueError(f"repeated axis in expand_dims: {axis!r}")
    shape = list(x.shape)
    for ax in norm:
        shape.insert(ax, 1)
    return x.reshape(tuple(shape))


def permute_dims(x: Array, axes: Sequence[int]) -> Array:
    x = _as_gpu(x)
    ax = tuple(_normalize_axis(int(a), x.ndim) for a in axes)
    if len(ax) != x.ndim or len(set(ax)) != x.ndim:
        raise ValueError(f"Invalid permutation {axes} for {x.ndim}D array")
    if x.ndim > 4 or (_is_host_int_dtype(x.dtype) and not _can_gpu_int(x.device, x.dtype)):
        return _array_from_numpy(np.transpose(x.to_numpy(), ax), x.dtype, x.device)
    in_strides = _row_major_strides(x.shape)
    out_shape = tuple(x.shape[a] for a in ax)
    perm_strides = tuple(in_strides[a] for a in ax)

    dev = x.device
    n = x.size
    oshp4 = _pad4(out_shape, pad=1)
    istr4 = _pad4(perm_strides, pad=0)
    if _is_int64_dtype(x.dtype):
        out_buf = _alloc_out(dev, out_shape, x.dtype)
        if n > 0:
            _i64_dispatch(dev, "i64_transpose_nd", [x.buffer, x.buffer, out_buf], (n + 255) // 256, p0=n, v0=oshp4, v1=istr4)
        return Array(out_buf, out_shape, dtype=x.dtype)
    if _is_sub32_int_dtype(x.dtype):
        out_buf = _alloc_out(dev, out_shape, x.dtype)
        if n > 0:
            nwords = _int_nwords(n, x.dtype)
            _int_dispatch(
                dev, "int_transpose_nd", [x.buffer, x.buffer, out_buf], (nwords + 255) // 256,
                p0=n, dt_a=_INT_OP_CODES[x.dtype], v0=oshp4, v1=istr4,
            )
        return Array(out_buf, out_shape, dtype=x.dtype)
    if x.dtype == complex64:
        out_buf = _alloc_out(dev, out_shape, complex64)
        _c64_dispatch(dev, "c64_transpose_nd", x.buffer, x.buffer, out_buf, n, v0=oshp4, v1=istr4)
        return Array(out_buf, out_shape, dtype=complex64)
    if x.dtype == float64:
        _require_float64(dev, "float64 permute_dims")
        out_buf = _alloc_out(dev, out_shape, float64)
        if n > 0:
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="f64_transpose_nd", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, x.ndim, 0, 0, *oshp4, *istr4, *([0] * 8))
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=float64)
    if x.dtype == complex128:
        _require_float64(dev, "complex128 permute_dims")
        out_buf = _alloc_out(dev, out_shape, complex128)
        if n > 0:
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="c128_transpose_nd", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, x.ndim, 0, 0, *oshp4, *istr4, *([0] * 8))
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=complex128)
    if x.dtype == float32:
        out_buf = _alloc_out(dev, out_shape, float32)
        if n > 0:
            kern = dev.cached_kernel("array/linalg.slang", entry="transpose_nd", num_buffers=3, push_bytes=48)
            push = struct.pack("<IIII4I4I", n, x.ndim, 0, 0, *oshp4, *istr4)
            kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=float32)
    out_buf = _alloc_out(dev, out_shape, x.dtype)
    if n > 0:
        kern = dev.cached_kernel("array/typed_select.slang", entry="typed_transpose_nd", num_buffers=4, push_bytes=80)
        push = struct.pack("<4I4I4I4I4I", n, x.ndim, 0, 0, *oshp4, *istr4, *([0] * 8))
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def transpose(x: Array, axes: Optional[Sequence[int]] = None) -> Array:
    x = _as_gpu(x)
    if axes is None:
        axes = tuple(reversed(range(x.ndim)))
    return permute_dims(x, axes)


def matrix_transpose(x: Array) -> Array:
    return _as_gpu(x).mT


def swapaxes(x: Array, axis1: int, axis2: int) -> Array:
    x = _as_gpu(x)
    a1 = _normalize_axis(axis1, x.ndim)
    a2 = _normalize_axis(axis2, x.ndim)
    axes = list(range(x.ndim))
    axes[a1], axes[a2] = axes[a2], axes[a1]
    return permute_dims(x, tuple(axes))


def moveaxis(x: Array, source: Union[int, Sequence[int]], destination: Union[int, Sequence[int]]) -> Array:
    x = _as_gpu(x)
    src = (source,) if isinstance(source, (int, np.integer)) else tuple(source)
    dst = (destination,) if isinstance(destination, (int, np.integer)) else tuple(destination)
    src_n = [_normalize_axis(int(a), x.ndim) for a in src]
    dst_n = [_normalize_axis(int(a), x.ndim) for a in dst]
    if len(src_n) != len(dst_n):
        raise ValueError("`source` and `destination` arguments must have the same number of elements")
    if len(set(src_n)) != len(src_n) or len(set(dst_n)) != len(dst_n):
        raise ValueError("repeated axis in moveaxis")
    order = [a for a in range(x.ndim) if a not in src_n]
    for d, s in sorted(zip(dst_n, src_n)):
        order.insert(d, s)
    return permute_dims(x, tuple(order))


def broadcast_to(x: Array, shape: Union[int, Sequence[int]]) -> Array:
    """Broadcast ``x`` to ``shape`` on GPU (up to 4D)."""
    x = _as_gpu(x)
    target = _normalize_shape(shape)
    if len(target) < x.ndim:
        raise ValueError(f"Cannot broadcast shape {x.shape} to smaller ndim shape {target}")
    pad = (1,) * (len(target) - x.ndim) + x.shape
    for src_d, dst_d in zip(pad, target):
        if src_d != dst_d and src_d != 1:
            raise ValueError(f"Cannot broadcast shape {x.shape} to {target}")
    if len(target) > 4 or x.ndim > 4 or (_is_host_int_dtype(x.dtype) and not _can_gpu_int(x.device, x.dtype)):
        out_np = np.array(np.broadcast_to(x.to_numpy(), target), copy=True, dtype=x.dtype)
        return _array_from_numpy(out_np, x.dtype, x.device)
    if x.shape == target:
        return copy(x)
    dev = x.device
    n = _prod(target)
    if _is_int64_dtype(x.dtype):
        out_buf = _alloc_out(dev, target, x.dtype)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            _i64_dispatch(dev, "i64_transpose_nd", [x.buffer, x.buffer, out_buf], (n + 255) // 256, p0=n, v0=oshp4, v1=istr4)
        return Array(out_buf, target, dtype=x.dtype)
    if _is_sub32_int_dtype(x.dtype):
        out_buf = _alloc_out(dev, target, x.dtype)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            nwords = _int_nwords(n, x.dtype)
            _int_dispatch(
                dev, "int_transpose_nd", [x.buffer, x.buffer, out_buf], (nwords + 255) // 256,
                p0=n, dt_a=_INT_OP_CODES[x.dtype], v0=oshp4, v1=istr4,
            )
        return Array(out_buf, target, dtype=x.dtype)
    if x.dtype == complex64:
        out_buf = _alloc_out(dev, target, complex64)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            _c64_dispatch(dev, "c64_transpose_nd", x.buffer, x.buffer, out_buf, n, v0=oshp4, v1=istr4)
        return Array(out_buf, target, dtype=complex64)
    if x.dtype == float64:
        _require_float64(dev, "float64 broadcast_to")
        out_buf = _alloc_out(dev, target, float64)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="f64_transpose_nd", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, len(target), 0, 0, *oshp4, *istr4, *([0] * 8))
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, target, dtype=float64)
    if x.dtype == complex128:
        _require_float64(dev, "complex128 broadcast_to")
        out_buf = _alloc_out(dev, target, complex128)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="c128_transpose_nd", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, len(target), 0, 0, *oshp4, *istr4, *([0] * 8))
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, target, dtype=complex128)
    out_buf = _alloc_out(dev, target, x.dtype)
    if n > 0:
        oshp4 = _pad4(target, pad=1)
        istr4 = _broadcast_strides(x.shape, target)
        kern = dev.cached_kernel("array/typed_select.slang", entry="typed_transpose_nd", num_buffers=4, push_bytes=80)
        push = struct.pack("<4I4I4I4I4I", n, len(target), 0, 0, *oshp4, *istr4, *([0] * 8))
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, target, dtype=x.dtype)


def broadcast_shapes(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    """Broadcast compatible shapes to a single shape (Array API 2025.12)."""
    result: Tuple[int, ...] = ()
    for shape in shapes:
        if isinstance(shape, (int, np.integer)):
            raise TypeError("broadcast_shapes expects shape tuples")
        shp = tuple(int(d) for d in shape)
        if builtins.any(d < 0 for d in shp):
            raise ValueError(f"negative dimensions are not allowed: {shp}")
        result = _broadcast_shapes(result, shp)
    return result


def broadcast_arrays(*arrays: Array) -> Tuple[Array, ...]:
    if not arrays:
        return ()
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    shp = arrs[0].shape
    for a in arrs[1:]:
        shp = _broadcast_shapes(shp, a.shape)
    return tuple(broadcast_to(a, shp) for a in arrs)


def flip(x: Array, axis: AxisArg = None) -> Array:
    """Reverse elements along the specified ``axis`` (or all axes when ``None``)."""
    x = _as_gpu(x)
    if axis is None:
        axes = tuple(range(x.ndim))
    else:
        axes = _normalize_axes(axis, x.ndim) or ()
    if not axes or x.ndim == 0:
        return copy(x)
    ax_set = set(axes)
    key = tuple(slice(None, None, -1) if i in ax_set else slice(None) for i in range(x.ndim))
    return _slice_array(x, key)


def roll(x: Array, shift: Union[int, Sequence[int]], axis: AxisArg = None) -> Array:
    """Roll array elements along one or more axes on GPU."""
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        return _array_from_numpy(np.roll(x.to_numpy(), shift, axis=axis), x.dtype, x.device)
    if axis is None:
        sh = int(shift[0]) if isinstance(shift, (tuple, list)) else int(shift)
        flat = x.reshape((-1,))
        return roll(flat, sh, axis=0).reshape(x.shape)
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    shifts = (shift,) * len(axes) if isinstance(shift, (int, np.integer)) else tuple(shift)
    if len(shifts) != len(axes):
        raise ValueError("`shift` and `axis` must have the same length")
    back = [0] * x.ndim
    for sh, ax_raw in zip(shifts, axes):
        ax = _normalize_axis(int(ax_raw), x.ndim)
        dim = x.shape[ax]
        if dim > 0:
            back[ax] = (back[ax] - int(sh)) % dim
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    if n > 0:
        shp4 = _pad4(x.shape, pad=1)
        str4 = _pad4(_row_major_strides(x.shape), pad=0)
        bk4 = _pad4(back, pad=0)
        if x.dtype == complex64:
            _c64_dispatch(dev, "c64_roll_4d", x.buffer, x.buffer, out_buf, n, v0=shp4, v1=str4, v2=bk4)
        elif x.dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_roll_4d")
            push = _c128_shape_push(n, v0=shp4, v1=str4, v2=bk4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 roll")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_roll_4d", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i4I4I4I", n, 0, 0, 0, 0, 0, 0, 0, *shp4, *str4, *bk4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif _is_64bit_dtype(x.dtype):
            raise NotImplementedError(f"roll is not implemented for dtype {x.dtype}")
        else:
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_roll_4d", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i4I4I4I", n, 0, 0, 0, 0, 0, 0, 0, *shp4, *str4, *bk4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=x.dtype)


def tile(x: Array, reps: Union[int, Sequence[int]]) -> Array:
    """Repeat ``x`` according to ``reps`` along each axis on GPU (up to 4D)."""
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        return _array_from_numpy(np.tile(x.to_numpy(), reps), x.dtype, x.device)
    reps_t = (int(reps),) if isinstance(reps, (int, np.integer)) else tuple(int(r) for r in reps)
    if builtins.any(r < 0 for r in reps_t):
        raise ValueError(f"tile repetitions must be non-negative (got {reps_t})")
    nd = builtins.max(x.ndim, len(reps_t))
    src_shp = (1,) * (nd - x.ndim) + x.shape
    reps_p = (1,) * (nd - len(reps_t)) + reps_t
    out_shape = tuple(d * r for d, r in zip(src_shp, reps_p))
    dev = x.device
    n = _prod(out_shape)
    out_buf = _alloc_out(dev, out_shape, x.dtype)
    if n > 0:
        oshp4 = _pad4(out_shape, pad=1)
        sshp4 = _pad4(src_shp, pad=1)
        sstr4 = _pad4(_row_major_strides(src_shp), pad=0)
        if x.dtype == complex64:
            _c64_dispatch(dev, "c64_tile_4d", x.buffer, x.buffer, out_buf, n, v0=oshp4, v1=sshp4, v2=sstr4)
        elif x.dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_tile_4d")
            push = _c128_shape_push(n, v0=oshp4, v1=sshp4, v2=sstr4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 tile")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_tile_4d", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i4I4I4I", n, 0, 0, 0, 0, 0, 0, 0, *oshp4, *sshp4, *sstr4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        else:
            if _is_64bit_dtype(x.dtype):
                raise NotImplementedError(f"tile is not implemented for dtype {x.dtype}")
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_tile_4d", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i4I4I4I", n, 0, 0, 0, 0, 0, 0, 0, *oshp4, *sshp4, *sstr4)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def repeat(x: Array, repeats: Union[int, Array], /, *, axis: Optional[int] = None) -> Array:
    """Repeat each element of ``x`` ``repeats`` times along ``axis`` on GPU."""
    x = _as_gpu(x)
    dev = x.device
    if _is_host_int_dtype(x.dtype):
        if isinstance(repeats, (bool, np.bool_)):
            raise TypeError("repeats must have an integer dtype, got bool")
        rep = repeats.to_numpy() if isinstance(repeats, Array) else repeats
        if isinstance(repeats, Array) and (
            repeats.dtype == bool_ or not np.issubdtype(repeats.dtype, np.integer)
        ):
            raise TypeError(f"repeats must have an integer dtype, got {repeats.dtype}")
        if not isinstance(rep, (int, np.integer)) and not isinstance(repeats, Array):
            rep_np = np.asarray(rep)
            if rep_np.dtype == np.bool_ or not np.issubdtype(rep_np.dtype, np.integer):
                raise TypeError(f"repeats must have an integer dtype, got {rep_np.dtype}")
        return _array_from_numpy(np.repeat(x.to_numpy(), rep, axis=axis), x.dtype, dev)
    if not isinstance(repeats, (int, np.integer)) or isinstance(repeats, (bool, np.bool_)):
        if isinstance(repeats, Array):
            if repeats.dtype == bool_ or not np.issubdtype(repeats.dtype, np.integer):
                raise TypeError(f"repeats must have an integer dtype, got {repeats.dtype}")
            rep_np = repeats.to_numpy().astype(np.int64, copy=False)
        else:
            rep_np = np.asarray(repeats)
            if rep_np.dtype == np.bool_ or not np.issubdtype(rep_np.dtype, np.integer):
                raise TypeError(f"repeats must have an integer dtype, got {rep_np.dtype}")
            rep_np = rep_np.astype(np.int64, copy=False)
        if axis is None:
            x_work = ravel(x)
            target_axis = 0
        else:
            x_work = x
            target_axis = _normalize_axis(axis, x.ndim)
        size = x_work.shape[target_axis]
        if rep_np.ndim != 1 or rep_np.size not in (1, size):
            raise ValueError(
                f"repeats must have shape (1,) or ({size},) for axis {axis}, got {rep_np.shape}"
            )
        if bool(np.any(rep_np < 0)):
            raise ValueError("repeats must be non-negative")
        if rep_np.size == 1:
            rep_np = np.full((size,), int(rep_np[0]), dtype=np.int64)
        idx_np = np.repeat(np.arange(size, dtype=np.int32), rep_np)
        if x_work.dtype == complex128:
            # Complex128 gather is not wired to the index kernel yet; repeats is already
            # host-synchronized for its data-dependent shape, so stage this dtype on host.
            _require_float64(dev, "complex128 repeat")
            out_np = np.repeat(x_work.to_numpy(), rep_np, axis=target_axis)
            return asarray(out_np, dtype=complex128, device=dev)
        idx = asarray(idx_np, dtype=int32, device=dev)
        return take(x_work, idx, axis=target_axis)
    rep = int(repeats)
    if rep < 0:
        raise ValueError(f"repeats must be non-negative (got {rep})")
    if axis is None:
        x = ravel(x)
        ax = 0
    else:
        ax = _normalize_axis(axis, x.ndim)
    outer = _prod(x.shape[:ax])
    src_axis = x.shape[ax]
    inner = _prod(x.shape[ax + 1 :])
    out_shape = x.shape[:ax] + (src_axis * rep,) + x.shape[ax + 1 :]
    dev = x.device
    n = _prod(out_shape)
    out_buf = _alloc_out(dev, out_shape, x.dtype)
    if n > 0:
        if x.dtype == complex64:
            _c64_dispatch(dev, "c64_repeat_axis", x.buffer, x.buffer, out_buf, n, p1=src_axis, p2=rep, p3=inner)
        elif x.dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_repeat_axis")
            push = _c128_shape_push(outer, p1=src_axis, p2=rep, p3=inner)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 repeat")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_repeat_axis", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", outer, src_axis, rep, inner, 0, 0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        else:
            if _is_64bit_dtype(x.dtype):
                raise NotImplementedError(f"repeat is not implemented for dtype {x.dtype}")
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_repeat_axis", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", outer, src_axis, rep, inner, 0, 0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def _tri(x: Array, k: int, mode: int) -> Array:
    x = _as_gpu(x)
    if x.ndim < 2:
        raise ValueError(f"{'tril' if mode == 0 else 'triu'} requires >= 2D array (got {x.ndim}D)")
    if _is_host_int_dtype(x.dtype):
        res = np.triu(x.to_numpy(), k=k) if mode == 1 else np.tril(x.to_numpy(), k=k)
        return _array_from_numpy(res, x.dtype, x.device)
    M, N = x.shape[-2], x.shape[-1]
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    if n > 0:
        if x.dtype == complex64:
            _c64_dispatch(dev, "c64_tri", x.buffer, x.buffer, out_buf, n, p1=M, p2=N, p3=mode, k0=int(k))
        elif x.dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_tri")
            push = _c128_shape_push(n, p1=M, p2=N, p3=mode, k0=int(k))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 triangular mask")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_tri", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", n, M, N, mode, int(k), 0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        else:
            if _is_64bit_dtype(x.dtype):
                raise NotImplementedError(f"triangular mask is not implemented for dtype {x.dtype}")
            zero_bits = _fill_bits(0, x.dtype)
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_tri", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", n, M, N, mode, int(k), zero_bits if zero_bits < (1 << 31) else zero_bits - (1 << 32), 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=x.dtype)


def tril(x: Array, k: int = 0) -> Array:
    """Return the lower triangular part of a matrix (or batch of matrices)."""
    return _tri(x, k, mode=0)


def triu(x: Array, k: int = 0) -> Array:
    """Return the upper triangular part of a matrix (or batch of matrices)."""
    return _tri(x, k, mode=1)


def diagonal(x: Array, offset: int = 0, axis1: int = -2, axis2: int = -1) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return _array_from_numpy(
            np.diagonal(x.to_numpy(), offset=offset, axis1=axis1, axis2=axis2), x.dtype, x.device
        )
    if x.ndim < 2:
        raise ValueError(f"diagonal requires >= 2D array (got {x.ndim}D)")
    if _is_host_int_dtype(x.dtype):
        return _array_from_numpy(
            np.diagonal(x.to_numpy(), offset=offset, axis1=axis1, axis2=axis2), x.dtype, x.device
        )
    a1 = _normalize_axis(axis1, x.ndim)
    a2 = _normalize_axis(axis2, x.ndim)
    if a1 == a2:
        raise ValueError("axis1 and axis2 cannot be the same")
    if (a1, a2) != (x.ndim - 2, x.ndim - 1):
        rem = [i for i in range(x.ndim) if i not in (a1, a2)]
        x = permute_dims(x, tuple(rem + [a1, a2]))
    batch_shape = x.shape[:-2]
    batch = _prod(batch_shape) if batch_shape else 1
    M, N = x.shape[-2], x.shape[-1]
    row_start = builtins.max(0, -int(offset))
    col_start = builtins.max(0, int(offset))
    diag_len = builtins.max(0, builtins.min(M - row_start, N - col_start))
    out_shape = batch_shape + (diag_len,)
    dev = x.device
    n = batch * diag_len
    out_buf = _alloc_out(dev, out_shape, x.dtype)
    if n > 0:
        if x.dtype == float64:
            _require_float64(dev, "float64 diagonal")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_diag_extract", num_buffers=2, push_bytes=80)
        else:
            if _is_64bit_dtype(x.dtype):
                raise NotImplementedError(f"diagonal is not implemented for dtype {x.dtype}")
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_diag_extract", num_buffers=2, push_bytes=80)
        push = struct.pack("<4I4i12I", batch, M, N, diag_len, row_start, col_start, 0, 0, *([0] * 12))
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def diag(v: Array, k: int = 0) -> Array:
    v = _as_gpu(v)
    if _is_host_int_dtype(v.dtype):
        return _array_from_numpy(np.diag(v.to_numpy(), k=k), v.dtype, v.device)
    if v.ndim == 2:
        return diagonal(v, offset=k, axis1=0, axis2=1)
    if v.ndim != 1:
        raise ValueError(f"diag requires a 1D or 2D array (got {v.ndim}D)")
    if _is_complex_dtype(v.dtype):
        raise NotImplementedError(f"diag is not implemented for dtype {v.dtype}")
    diag_len = v.size
    M = diag_len + builtins.abs(int(k))
    out_shape = (M, M)
    dev = v.device
    n = M * M
    out_buf = _alloc_out(dev, out_shape, v.dtype)
    if n > 0:
        if v.dtype == float64:
            _require_float64(dev, "float64 diag")
            kern = dev.cached_kernel("array/typed_shape_f64.slang", entry="f64_diag_construct", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", M, diag_len, 0, 0, int(k), 0, 0, 0, *([0] * 12))
        else:
            if _is_64bit_dtype(v.dtype):
                raise NotImplementedError(f"diag is not implemented for dtype {v.dtype}")
            zero_bits = _fill_bits(0, v.dtype)
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_diag_construct", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", M, diag_len, zero_bits, 0, int(k), 0, 0, 0, *([0] * 12))
        kern.dispatch([v.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=v.dtype)


def trace(
    x: Array,
    offset: int = 0,
    axis1: int = -2,
    axis2: int = -1,
    dtype: Optional[object] = None,
) -> Array:
    return sum(diagonal(x, offset=offset, axis1=axis1, axis2=axis2), axis=-1, dtype=dtype)


def split(x: Array, indices_or_sections: Union[int, Sequence[int]], axis: int = 0) -> list[Array]:
    x = _as_gpu(x)
    ax = _normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    if isinstance(indices_or_sections, (int, np.integer)):
        sections = int(indices_or_sections)
        if sections <= 0:
            raise ValueError("number sections must be larger than 0.")
        if dim % sections != 0:
            raise ValueError("array split does not result in an equal division")
        step = dim // sections
        pts = list(range(0, dim + 1, step))
    else:
        pts = [0] + [builtins.min(builtins.max(0, int(p)), dim) for p in indices_or_sections] + [dim]
    out: list[Array] = []
    for st, sp in zip(pts[:-1], pts[1:]):
        key = tuple(slice(st, sp) if i == ax else slice(None) for i in range(x.ndim))
        out.append(_slice_array(x, key))
    return out


def unstack(x: Array, axis: int = 0) -> Tuple[Array, ...]:
    x = _as_gpu(x)
    ax = _normalize_axis(axis, x.ndim)
    return tuple(
        _slice_array(x, tuple(i if d == ax else slice(None) for d in range(x.ndim)))
        for i in range(x.shape[ax])
    )


def vstack(arrays: Sequence[Array]) -> Array:
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    if not arrs:
        raise ValueError("vstack requires at least one array")
    promoted = [a.reshape((1, -1)) if a.ndim == 1 else a for a in arrs]
    return concat(promoted, axis=0)


def hstack(arrays: Sequence[Array]) -> Array:
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    if not arrs:
        raise ValueError("hstack requires at least one array")
    if builtins.all(a.ndim == 1 for a in arrs):
        return concat(arrs, axis=0)
    return concat(arrs, axis=1)


def meshgrid(*arrays: Array, indexing: str = "xy") -> Tuple[Array, ...]:
    if indexing not in ("xy", "ij"):
        raise ValueError(f"Valid values for `indexing` are 'xy' and 'ij' (got {indexing!r})")
    if not arrays:
        return ()
    dev = _peer_device(*arrays)
    arrs = [ravel(_as_gpu(a, device=dev)) for a in arrays]
    ndim = len(arrs)
    shape = tuple(a.size for a in arrs)
    if indexing == "xy" and ndim >= 2:
        shape = (shape[1], shape[0]) + shape[2:]
        order = [1, 0] + list(range(2, ndim))
    else:
        order = list(range(ndim))
    out: list[Array] = []
    for idx, a in enumerate(arrs):
        target_ax = order[idx]
        view_shape = tuple(a.size if i == target_ax else 1 for i in range(ndim))
        out.append(broadcast_to(a.reshape(view_shape), shape))
    return tuple(out)


def matmul(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    a = _as_gpu(a, device=dev)
    b = _as_gpu(b, device=dev)
    result_dtype = _promote(a.dtype, b.dtype)
    if a.dtype not in (float32, float64) or b.dtype not in (float32, float64):
        if result_dtype in _ALL_INT_DTYPES or result_dtype == bool_:
            if a.ndim == 0 or b.ndim == 0:
                raise ValueError("matmul does not support 0D scalar inputs")
            res = np.matmul(
                np.asarray(a.to_numpy(), dtype=result_dtype),
                np.asarray(b.to_numpy(), dtype=result_dtype),
            )
            return _array_from_numpy(res, result_dtype, dev)
        if _is_complex_dtype(result_dtype):
            if a.ndim == 0 or b.ndim == 0:
                raise ValueError("matmul does not support 0D scalar inputs")
            if result_dtype == complex128:
                _require_float64(dev, "complex128 matmul")
            ac = _cast(a, result_dtype)
            bc = _cast(b, result_dtype)
            ar, ai = real(ac), imag(ac)
            br, bi = real(bc), imag(bc)
            re = matmul(ar, br) - matmul(ai, bi)
            im = matmul(ar, bi) + matmul(ai, br)
            if result_dtype == complex64:
                out_buf = _alloc_out(dev, re.shape, complex64)
                if re.size > 0:
                    _c64_dispatch(dev, "c64_from_parts", re.buffer, im.buffer, out_buf, re.size)
                return Array(out_buf, re.shape, dtype=complex64)
            return _cast(re, complex128) + _cast(im, complex128) * 1j
        raise TypeError("matmul currently supports real numeric arrays (use .astype(float32) to cast)")
    work_dtype = float64 if (a.dtype == float64 or b.dtype == float64) else float32
    if work_dtype == float64:
        _require_float64(dev, "float64 matmul")
    if a.dtype != work_dtype:
        a = _cast(a, work_dtype)
    if b.dtype != work_dtype:
        b = _cast(b, work_dtype)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul does not support 0D scalar inputs")

    # 1D promotion matching NumPy / Array API 2025.12
    squeeze_a = a.ndim == 1
    squeeze_b = b.ndim == 1
    if squeeze_a:
        a = expand_dims(a, -2)
    if squeeze_b:
        b = expand_dims(b, -1)

    M, K = a.shape[-2], a.shape[-1]
    K2, N = b.shape[-2], b.shape[-1]
    if K != K2:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")

    batch_shape = _broadcast_shapes(a.shape[:-2], b.shape[:-2])
    if a.shape[:-2] != batch_shape:
        a = broadcast_to(a, batch_shape + (M, K))
    if b.shape[:-2] != batch_shape:
        b = broadcast_to(b, batch_shape + (K, N))

    B = _prod(batch_shape) if batch_shape else 1
    out_shape = batch_shape + (M, N)
    out_buf = _alloc_out(dev, out_shape, work_dtype)
    if _prod(out_shape) > 0 and K > 0:
        push = struct.pack("<IIII8I", B, M, N, K, *([0] * 8))
        if work_dtype == float64:
            kern = dev.cached_kernel("array/linalg_f64.slang", entry="matmul_batched_f64", num_buffers=3, push_bytes=48)
            kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 31) // 32, (M + 31) // 32, B), push=push)
        else:
            kern = dev.cached_kernel("array/linalg.slang", entry="matmul_batched", num_buffers=3, push_bytes=48)
            kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 63) // 64, (M + 63) // 64, B), push=push)
    elif _prod(out_shape) > 0 and K == 0:
        return zeros(out_shape, dtype=work_dtype, device=dev)

    out = Array(out_buf, out_shape, dtype=work_dtype)
    if squeeze_a and squeeze_b:
        return out.reshape(())
    if squeeze_a:
        return squeeze(out, axis=-2)
    if squeeze_b:
        return squeeze(out, axis=-1)
    return out


def vecdot(x1: Array, x2: Array, *, axis: int = -1) -> Array:
    dev = _peer_device(x1, x2)
    a = _as_gpu(x1, device=dev)
    b = _as_gpu(x2, device=dev)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("vecdot requires >= 1D arrays")
    # Array API vecdot broadcasts all non-contracted axes and requires the
    # contracted axis sizes to match (no broadcasting along that axis).
    bshape = _broadcast_shapes(a.shape, b.shape)
    nd = len(bshape)
    ax = _normalize_axis(axis, nd)
    a_shape = (1,) * (nd - a.ndim) + a.shape
    b_shape = (1,) * (nd - b.ndim) + b.shape
    if a_shape[ax] != b_shape[ax]:
        raise ValueError(
            f"vecdot contracted axis {axis} has mismatched sizes {a_shape[ax]} and {b_shape[ax]}"
        )
    # Array API vecdot conjugates the first argument for complex dtypes.
    a_b = broadcast_to(conj(a) if _is_complex_dtype(a.dtype) else a, bshape)
    b_b = broadcast_to(b, bshape)
    prod = moveaxis(a_b, ax, -1) * moveaxis(b_b, ax, -1)
    result_dtype = _promote(a.dtype, b.dtype)
    return sum(prod, axis=-1, dtype=result_dtype)


def outer(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    aa = ravel(_as_gpu(a, device=dev)).reshape((-1, 1))
    bb = ravel(_as_gpu(b, device=dev)).reshape((1, -1))
    return aa * bb


def dot(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    aa = _as_gpu(a, device=dev)
    bb = _as_gpu(b, device=dev)
    if aa.ndim == 0 or bb.ndim == 0:
        return aa * bb
    if aa.ndim == 1 and bb.ndim == 1:
        return sum(aa * bb)
    if aa.ndim == 2 and bb.ndim == 2:
        return matmul(aa, bb)
    if bb.ndim == 1:
        return sum(aa * bb, axis=-1)
    # General ND dot: contract last axis of a with second-to-last axis of b
    b_moved = moveaxis(bb, -2, 0)
    a_flat = aa.reshape((-1, aa.shape[-1]))
    b_flat = b_moved.reshape((bb.shape[-2], -1))
    out_shape = aa.shape[:-1] + bb.shape[:-2] + (bb.shape[-1],)
    return matmul(a_flat, b_flat).reshape(out_shape)


def vdot(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    return sum(ravel(_as_gpu(a, device=dev)) * ravel(_as_gpu(b, device=dev)))


def inner(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    aa = _as_gpu(a, device=dev)
    bb = _as_gpu(b, device=dev)
    if aa.ndim == 0 or bb.ndim == 0:
        return aa * bb
    if aa.ndim == 1 and bb.ndim == 1:
        return sum(aa * bb)
    if aa.shape[-1] != bb.shape[-1]:
        raise ValueError(f"inner shapes mismatch along last axis: {aa.shape} and {bb.shape}")
    a_flat = aa.reshape((-1, aa.shape[-1]))
    b_flat = bb.reshape((-1, bb.shape[-1]))
    out_shape = aa.shape[:-1] + bb.shape[:-1]
    return matmul(a_flat, b_flat.T).reshape(out_shape)


# ---------------------------------------------------------------------------
# Subgroup-accelerated reductions (WaveActiveSum / WaveActiveMax / WaveActiveMin)
# ---------------------------------------------------------------------------

def _reduction_geometry(
    x: Array, axis: Optional[int], keepdims: bool
) -> tuple[int, int, int, Tuple[int, ...]]:
    if axis is None:
        outer_d, reduce_len, inner_d = 1, x.size, 1
        out_shape = (1,) * x.ndim if keepdims else ()
    else:
        ax = _normalize_axis(axis, x.ndim)
        outer_d = _prod(x.shape[:ax])
        reduce_len = x.shape[ax]
        inner_d = _prod(x.shape[ax + 1 :])
        out_shape = (
            x.shape[:ax] + (1,) + x.shape[ax + 1 :]
            if keepdims
            else x.shape[:ax] + x.shape[ax + 1 :]
        )
    return outer_d, reduce_len, inner_d, out_shape


def _reduce_empty(op_name: str, out_shape: Tuple[int, ...], out_dtype: np.dtype, dev: Device) -> Array:
    if op_name in ("max", "min", "argmax", "argmin"):
        raise ValueError(f"zero-size array to reduction operation {op_name} which has no identity")
    if op_name == "sum":
        return zeros(out_shape, dtype=out_dtype, device=dev)
    if op_name == "prod":
        return ones(out_shape, dtype=out_dtype, device=dev)
    if op_name == "all":
        return full(out_shape, True, dtype=bool_, device=dev)
    if op_name == "any":
        return full(out_shape, False, dtype=bool_, device=dev)
    return full(out_shape, math.nan, dtype=out_dtype, device=dev)


def _reduce(x: Array, entry: str, op_name: str, axis: Optional[int], keepdims: bool, divide_by_len: bool = False) -> Array:
    if x.dtype != float32:
        raise TypeError("_reduce is the float32 kernel path; cast or use a typed reduction")
    if x.dtype not in _DTYPE_CODES:
        raise NotImplementedError(f"Reduction {op_name!r} is not implemented for dtype {x.dtype}")
    outer_d, reduce_len, inner_d, out_shape = _reduction_geometry(x, axis, keepdims)
    dev = x.device
    total_out = outer_d * inner_d
    if total_out == 0:
        return Array(_alloc_out(dev, out_shape, float32), out_shape, dtype=float32)
    if reduce_len == 0:
        return _reduce_empty(op_name, out_shape, float32, dev)
    out_buf = _alloc_out(dev, out_shape, float32)
    kern = dev.cached_kernel("array/reduce.slang", entry=entry, num_buffers=2, push_bytes=16)
    push = struct.pack("<IIII", outer_d, reduce_len, inner_d, 1 if divide_by_len else 0)
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=float32)


def _typed_reduce(
    x: Array,
    op: int,
    op_name: str,
    axis: Optional[int],
    keepdims: bool,
    out_dtype: np.dtype,
    divide_by_len: bool = False,
) -> Array:
    if x.dtype not in _DTYPE_CODES:
        raise NotImplementedError(f"Reduction {op_name!r} is not implemented for dtype {x.dtype}")
    outer_d, reduce_len, inner_d, out_shape = _reduction_geometry(x, axis, keepdims)
    dev = x.device
    total_out = outer_d * inner_d
    if total_out == 0:
        return Array(_alloc_out(dev, out_shape, out_dtype), out_shape, dtype=out_dtype)
    if reduce_len == 0:
        return _reduce_empty(op_name, out_shape, out_dtype, dev)
    out_buf = _alloc_out(dev, out_shape, out_dtype)
    kern = dev.cached_kernel("array/typed_reduce.slang", entry="typed_reduce", num_buffers=2, push_bytes=32)
    push = struct.pack(
        "<IIIIIIII",
        outer_d,
        reduce_len,
        inner_d,
        op,
        _dtype_code(x.dtype),
        _dtype_code(out_dtype),
        1 if divide_by_len else 0,
        0,
    )
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=out_dtype)


_F64_REDUCE_OPS = {
    "sum": 0,
    "prod": 1,
    "max": 2,
    "min": 3,
    "all": 4,
    "any": 5,
    "argmax": 6,
    "argmin": 7,
}


def _reduce_f64(
    x: Array,
    op_name: str,
    axis: Optional[int],
    keepdims: bool,
    divide_by_len: bool = False,
) -> Array:
    _require_float64(x.device, f"float64 {op_name}")
    outer_d, reduce_len, inner_d, out_shape = _reduction_geometry(x, axis, keepdims)
    if op_name in ("all", "any"):
        out_dtype = bool_
    elif op_name in ("argmax", "argmin"):
        out_dtype = int32
    else:
        out_dtype = float64
    dev = x.device
    total_out = outer_d * inner_d
    if total_out == 0:
        return Array(_alloc_out(dev, out_shape, out_dtype), out_shape, dtype=out_dtype)
    if reduce_len == 0:
        return _reduce_empty("mean" if divide_by_len else op_name, out_shape, out_dtype, dev)
    out_buf = _alloc_out(dev, out_shape, out_dtype)
    kern = dev.cached_kernel("array/typed_reduce_f64.slang", entry="typed_reduce_f64", num_buffers=2, push_bytes=32)
    push = struct.pack(
        "<IIIIIIII",
        outer_d,
        reduce_len,
        inner_d,
        _F64_REDUCE_OPS[op_name],
        1 if divide_by_len else 0,
        0,
        0,
        0,
    )
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=out_dtype)


def _apply_multi_axis(
    x: Array,
    axis: AxisArg,
    keepdims: bool,
    step_fn: Callable[[Array, Optional[int], bool], Array],
    *,
    empty_dtype: Optional[object] = None,
) -> Array:
    axes = _normalize_axes(axis, x.ndim)
    if axes is None:
        return step_fn(x, None, keepdims)
    if len(axes) == 0:
        if empty_dtype is None:
            return copy(x)
        target = _normalize_dtype(empty_dtype)
        return copy(x) if target == x.dtype else _cast(x, target)
    if len(axes) == x.ndim:
        res = step_fn(x, None, False)
        return res.reshape((1,) * x.ndim) if keepdims else res
    out = x
    for ax in reversed(axes):
        out = step_fn(out, ax, keepdims)
    return out


def sum(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    requested_dtype = _normalize_dtype(dtype) if dtype is not None else None
    if requested_dtype is not None:
        x = _cast(x, requested_dtype)
    if _is_host_int_dtype(x.dtype):
        out_dt = requested_dtype if requested_dtype is not None else _accum_dtype(x.dtype, None)
        if _can_gpu_int(x.device, x.dtype) and _can_gpu_int(x.device, out_dt):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "sum", ax, kd, out_dt),
                empty_dtype=out_dt,
            )
        res = np.sum(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=out_dt)
        return _array_from_numpy(res, out_dt, x.device)
    if x.dtype == complex64:
        def c_step(a: Array, ax: Optional[int], kd: bool) -> Array:
            od, rl, ind, oshp = _reduction_geometry(a, ax, kd)
            if od * ind == 0:
                return Array(_alloc_out(a.device, oshp, complex64), oshp, dtype=complex64)
            if rl == 0:
                return zeros(oshp, dtype=complex64, device=a.device)
            out_buf = _alloc_out(a.device, oshp, complex64)
            kern = a.device.cached_kernel("array/complex_ops.slang", entry="c64_reduce_sum", num_buffers=3, push_bytes=80)
            push = struct.pack("<4I2f2i4I4I4i", od, rl, ind, 0, 0.0, 0.0, 0, 0, *([0] * 12))
            kern.dispatch([a.buffer, a.buffer, out_buf], (od * ind, 1, 1), push=push)
            return Array(out_buf, oshp, dtype=complex64)
        return _apply_multi_axis(x, axis, keepdims, c_step, empty_dtype=complex64)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 sum")
        res_np = np.sum(x.to_numpy(), axis=axis, keepdims=keepdims)
        return asarray(np.asarray(res_np, dtype=np.complex128), dtype=complex128, device=x.device)
    if x.dtype == float64:
        return _apply_multi_axis(
            x, axis, keepdims, lambda a, ax, kd: _reduce_f64(a, "sum", ax, kd), empty_dtype=float64
        )
    if _is_64bit_dtype(x.dtype):
        raise NotImplementedError(f"sum is not implemented for dtype {x.dtype}")
    out_dt = float32 if x.dtype == float32 else int32
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_sum", "sum", ax, kd, divide_by_len=False)
        return _typed_reduce(a, 0, "sum", ax, kd, out_dt)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=out_dt)


def prod(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    requested_dtype = _normalize_dtype(dtype) if dtype is not None else None
    if requested_dtype is not None:
        x = _cast(x, requested_dtype)
    if _is_host_int_dtype(x.dtype):
        out_dt = requested_dtype if requested_dtype is not None else _accum_dtype(x.dtype, None)
        if _can_gpu_int(x.device, x.dtype) and _can_gpu_int(x.device, out_dt):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "prod", ax, kd, out_dt),
                empty_dtype=out_dt,
            )
        res = np.prod(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=out_dt)
        return _array_from_numpy(res, out_dt, x.device)
    if x.dtype in (complex64, complex128):
        if x.dtype == complex128:
            _require_float64(x.device, "complex128 prod")
        res = np.prod(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=x.dtype)
        return _array_from_numpy(np.asarray(res, dtype=x.dtype), x.dtype, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float64:
            return _reduce_f64(a, "prod", ax, kd)
        return _typed_reduce(a, 1, "prod", ax, kd, a.dtype)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=x.dtype)


def all(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        x = x != 0
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "all", ax, kd, bool_),
                empty_dtype=bool_,
            )
        res = np.all(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, bool_, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float64:
            return _reduce_f64(a, "all", ax, kd)
        return _typed_reduce(a, 4, "all", ax, kd, bool_)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=bool_)


def any(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        x = x != 0
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "any", ax, kd, bool_),
                empty_dtype=bool_,
            )
        res = np.any(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, bool_, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float64:
            return _reduce_f64(a, "any", ax, kd)
        return _typed_reduce(a, 5, "any", ax, kd, bool_)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=bool_)


def mean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype == complex64:
        cnt = _axis_count(x.shape, axis)
        s = sum(x, axis=axis, keepdims=keepdims)
        res = s / float(cnt) if cnt > 0 else full(s.shape, complex(math.nan, math.nan), dtype=complex64, device=x.device)
        return _cast(res, dtype) if dtype is not None else res
    if dtype is not None and _normalize_dtype(dtype) == float64 and x.dtype != float64:
        x = _cast(x, float64)
    if x.dtype == float64:
        axes = _normalize_axes(axis, x.ndim)
        if axes is None or len(axes) == 1:
            ax = None if axes is None else axes[0]
            res = _reduce_f64(x, "sum", ax, keepdims, divide_by_len=True)
        elif len(axes) == 0:
            res = copy(x)
        else:
            count = _prod([x.shape[a] for a in axes])
            s = sum(x, axis=axes, keepdims=keepdims)
            res = s / float(count) if count > 0 else full(s.shape, math.nan, dtype=float64, device=x.device)
        return _cast(res, dtype) if dtype is not None else res
    if _is_64bit_dtype(x.dtype):
        raise NotImplementedError(f"mean is not implemented for dtype {x.dtype}")
    if x.dtype != float32:
        x = _cast(x, float32)
    axes = _normalize_axes(axis, x.ndim)
    if axes is None or len(axes) == 1:
        ax = None if axes is None else axes[0]
        res = _reduce(x, "reduce_sum", "mean", ax, keepdims, divide_by_len=True)
    elif len(axes) == 0:
        res = copy(x)
    else:
        count = _prod([x.shape[a] for a in axes])
        s = sum(x, axis=axes, keepdims=keepdims)
        res = s / float(count) if count > 0 else full(s.shape, math.nan, dtype=float32, device=x.device)
    return _cast(res, dtype) if dtype is not None else res


def max(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "max", ax, kd, x.dtype),
                empty_dtype=x.dtype,
            )
        return _array_from_numpy(np.max(x.to_numpy(), axis=axis, keepdims=keepdims), x.dtype, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_max", "max", ax, kd, divide_by_len=False)
        if a.dtype == float64:
            return _reduce_f64(a, "max", ax, kd)
        return _typed_reduce(a, 2, "max", ax, kd, a.dtype)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=x.dtype)


def min(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        if _can_gpu_int(x.device, x.dtype):
            return _apply_multi_axis(
                x,
                axis,
                keepdims,
                lambda a, ax, kd: _int_reduce_step(a, "min", ax, kd, x.dtype),
                empty_dtype=x.dtype,
            )
        return _array_from_numpy(np.min(x.to_numpy(), axis=axis, keepdims=keepdims), x.dtype, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_min", "min", ax, kd, divide_by_len=False)
        if a.dtype == float64:
            return _reduce_f64(a, "min", ax, kd)
        return _typed_reduce(a, 3, "min", ax, kd, a.dtype)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=x.dtype)


def argmax(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        res = np.argmax(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    if x.dtype == float64:
        return _reduce_f64(x, "argmax", axis, keepdims)
    return _typed_reduce(x, 6, "argmax", axis, keepdims, int32)


def argmin(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        res = np.argmin(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    if x.dtype == float64:
        return _reduce_f64(x, "argmin", axis, keepdims)
    return _typed_reduce(x, 7, "argmin", axis, keepdims, int32)


def count_nonzero(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        res = np.count_nonzero(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    return sum(x != 0, axis=axis, keepdims=keepdims)


def _axis_count(shape: Tuple[int, ...], axis: AxisArg) -> int:
    axes = _normalize_axes(axis, len(shape))
    return _prod(shape) if axes is None else _prod([shape[a] for a in axes])


def var(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    mu = mean(x, axis=axis, keepdims=True)
    diff = x - mu
    sq_sum = sum(square(diff), axis=axis, keepdims=keepdims)
    denom = float(_axis_count(x.shape, axis)) - float(correction)
    return sq_sum / denom


def std(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    return sqrt(var(x, axis=axis, correction=correction, keepdims=keepdims))


def nansum(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return sum(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return sum(where(isnan(x), 0.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanprod(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return prod(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return prod(where(isnan(x), 1.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanmean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return mean(x, axis=axis, keepdims=keepdims, dtype=dtype)
    valid = logical_not(isnan(x))
    s = sum(where(valid, x, 0.0), axis=axis, keepdims=keepdims)
    cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float64 if x.dtype == float64 else float32)
    res = s / cnt
    return _cast(res, dtype) if dtype is not None else res


def nanmax(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return max(x, axis=axis, keepdims=keepdims)
    is_n = isnan(x)
    m = max(where(is_n, -inf, x), axis=axis, keepdims=keepdims)
    all_n = all(is_n, axis=axis, keepdims=keepdims)
    return where(all_n, nan, m)


def nanmin(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return min(x, axis=axis, keepdims=keepdims)
    is_n = isnan(x)
    m = min(where(is_n, inf, x), axis=axis, keepdims=keepdims)
    all_n = all(is_n, axis=axis, keepdims=keepdims)
    return where(all_n, nan, m)


def nanvar(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (float32, float64):
        return var(x, axis=axis, correction=correction, keepdims=keepdims)
    valid = logical_not(isnan(x))
    mu = nanmean(x, axis=axis, keepdims=True)
    diff = where(valid, x - mu, 0.0)
    cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float64 if x.dtype == float64 else float32)
    denom = cnt - float(correction)
    sq = sum(square(diff), axis=axis, keepdims=keepdims)
    return where(denom <= 0.0, nan, sq / denom)


def nanstd(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    return sqrt(nanvar(x, axis=axis, correction=correction, keepdims=keepdims))


# ---------------------------------------------------------------------------
# Selection, slicing, concat & stack (shaders/array/typed_select.slang)
# ---------------------------------------------------------------------------

def where(condition, x, y) -> Array:
    """Elementwise selection ``condition ? x : y`` with up to 4D NumPy broadcasting."""
    dev = _peer_device(condition, x, y)
    c_arr = condition if isinstance(condition, Array) else asarray(condition, device=dev)
    x_scalar = not isinstance(x, Array) and _is_scalar(x)
    y_scalar = not isinstance(y, Array) and _is_scalar(y)
    x_arr = None if x_scalar else (x if isinstance(x, Array) else asarray(x, device=dev))
    y_arr = None if y_scalar else (y if isinstance(y, Array) else asarray(y, device=dev))
    dx = _scalar_dtype(x) if x_scalar else x_arr.dtype
    dy = _scalar_dtype(y) if y_scalar else y_arr.dtype
    result_dtype = _promote(dx, dy)
    if x_arr is None:
        x_arr = asarray(x, dtype=result_dtype, device=dev)
    elif x_arr.dtype != result_dtype:
        x_arr = _cast(x_arr, result_dtype)
    if y_arr is None:
        y_arr = asarray(y, dtype=result_dtype, device=dev)
    elif y_arr.dtype != result_dtype:
        y_arr = _cast(y_arr, result_dtype)

    out_shape = _broadcast_shapes(_broadcast_shapes(c_arr.shape, x_arr.shape), y_arr.shape)
    n = _prod(out_shape)
    if len(out_shape) > 4:
        res = np.where(
            c_arr.to_numpy().astype(np.bool_, copy=False),
            x_arr.to_numpy(),
            y_arr.to_numpy(),
        )
        return _array_from_numpy(np.asarray(res, dtype=result_dtype), result_dtype, dev)
    if _is_host_int_dtype(result_dtype) or _is_host_int_dtype(c_arr.dtype):
        if (
            len(out_shape) <= 4
            and result_dtype in _ALL_INT_DTYPES
            and _can_gpu_int(dev, result_dtype)
            and (not _is_host_int_dtype(c_arr.dtype) or _can_gpu_int(dev, c_arr.dtype))
        ):
            if c_arr.dtype != bool_:
                c_arr = _cast(c_arr, bool_)
            c_b = broadcast_to(c_arr, out_shape) if c_arr.shape != out_shape else c_arr
            x_b = broadcast_to(x_arr, out_shape) if x_arr.shape != out_shape else x_arr
            y_b = broadcast_to(y_arr, out_shape) if y_arr.shape != out_shape else y_arr
            out_buf = _alloc_out(dev, out_shape, result_dtype)
            if n > 0:
                if _is_int64_dtype(result_dtype):
                    _i64_dispatch(
                        dev, "i64_where", [x_b.buffer, y_b.buffer, out_buf, c_b.buffer],
                        (n + 255) // 256, p0=n,
                    )
                else:
                    nwords = _int_nwords(n, result_dtype)
                    _int_dispatch(
                        dev, "int_where", [x_b.buffer, y_b.buffer, out_buf, c_b.buffer],
                        (nwords + 255) // 256, p0=n, dt_a=_INT_OP_CODES[result_dtype],
                    )
            return Array(out_buf, out_shape, dtype=result_dtype)
        res = np.where(
            c_arr.to_numpy().astype(np.bool_, copy=False),
            x_arr.to_numpy(),
            y_arr.to_numpy(),
        )
        return _array_from_numpy(res, result_dtype, dev)
    if result_dtype == float64:
        _require_float64(dev, "float64 where")
        if c_arr.dtype != bool_:
            c_arr = astype(c_arr, bool_)
        out_buf = _alloc_out(dev, out_shape, result_dtype)
        if n > 0:
            kern = dev.cached_kernel("array/where_f64.slang", entry="where_f64", num_buffers=4, push_bytes=80)
            oshp = _pad4(out_shape, pad=1)
            cs = _broadcast_strides(c_arr.shape, out_shape)
            xs = _broadcast_strides(x_arr.shape, out_shape)
            ys = _broadcast_strides(y_arr.shape, out_shape)
            push = struct.pack("<4I4I4I4I4I", n, 2, 0, 0, *oshp, *cs, *xs, *ys)
            kern.dispatch([c_arr.buffer, x_arr.buffer, y_arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=result_dtype)
    if _is_complex_dtype(result_dtype):
        if result_dtype == complex128:
            _require_float64(dev, "complex128 where")
        if c_arr.dtype != bool_:
            c_arr = astype(c_arr, bool_)
        res = np.where(c_arr.to_numpy(), x_arr.to_numpy(), y_arr.to_numpy())
        return _array_from_numpy(res, result_dtype, dev)
    out_buf = _alloc_out(dev, out_shape, result_dtype)
    if n > 0:
        kern = dev.cached_kernel("array/typed_select.slang", entry="typed_where_4d", num_buffers=4, push_bytes=80)
        oshp = _pad4(out_shape, pad=1)
        cs = _broadcast_strides(c_arr.shape, out_shape)
        xs = _broadcast_strides(x_arr.shape, out_shape)
        ys = _broadcast_strides(y_arr.shape, out_shape)
        push = struct.pack("<4I4I4I4I4I", n, _dtype_code(c_arr.dtype), 0, 0, *oshp, *cs, *xs, *ys)
        kern.dispatch([c_arr.buffer, x_arr.buffer, y_arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=result_dtype)


def select(condlist: Sequence[Any], choicelist: Sequence[Any], default: Any = 0) -> Array:
    """GPU ``np.select``: choose from ``choicelist`` by the first true condition."""
    conds = list(condlist)
    choices = list(choicelist)
    if len(conds) == 0:
        raise ValueError("select with an empty condition list is not possible")
    if len(conds) != len(choices):
        raise ValueError("list of cases must be same length as list of conditions")
    dev = _peer_device(*conds, *choices, default)
    cond_arrs = []
    for cond in conds:
        c_arr = cond if isinstance(cond, Array) else asarray(cond, device=dev)
        if c_arr.dtype != bool_:
            c_arr = astype(c_arr, bool_)
        cond_arrs.append(c_arr)
    # Keep scalar choices/defaults raw so where() promotes them directly to the target dtype
    # (preserving float64 precision instead of round-tripping through float32).
    choice_arrs = list(choices)
    result = default
    for cond, choice in zip(reversed(cond_arrs), reversed(choice_arrs)):
        result = where(cond, choice, result)
    return result


def _pack_index_pc(
    n: int,
    outer: int = 1,
    src_axis: int = 1,
    inner: int = 1,
    idx_axis: int = 1,
    mode: int = 0,
    out_k: int = 0,
    shape: Tuple[int, ...] = (),
) -> bytes:
    if len(shape) > 4:
        raise ValueError(f"index unravel supports up to 4D shapes (got {len(shape)}D)")
    shp4 = tuple([int(v) for v in shape] + [1] * (4 - len(shape)))
    return struct.pack(
        "<8I4I",
        int(n),
        int(outer),
        int(src_axis),
        int(inner),
        int(idx_axis),
        int(mode),
        int(out_k),
        0,
        *shp4,
    )


def _index_shader_and_suffix(dtype: np.dtype, op: str) -> Tuple[str, str]:
    dt = np.dtype(dtype)
    if dt in (float64, complex64):
        return "array/index_f64.slang", "_64"
    if _is_64bit_dtype(dt):
        raise NotImplementedError(f"{op} is not implemented for dtype {dt}")
    return "array/index.slang", "_32"


def _index_dispatch(
    dev: Device,
    shader: str,
    entry: str,
    buffers: Sequence[Buffer],
    n: int,
    push: bytes,
) -> None:
    if n <= 0:
        return
    kern = dev.cached_kernel(shader, entry=entry, num_buffers=4, push_bytes=48)
    kern.dispatch(list(buffers), ((n + 255) // 256, 1, 1), push=push)


def _as_index_array(indices: Any, dev: Device, name: str = "indices") -> Array:
    if isinstance(indices, Array):
        if indices.device is not dev:
            raise ValueError(f"{name} must be on the same Device as the target array")
        if indices.dtype == bool_:
            raise TypeError(f"{name} must have an integer dtype, got bool")
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError(f"{name} must have an integer dtype, got {indices.dtype}")
        return indices if indices.dtype == int32 else indices.astype(int32)
    arr_np = np.asarray(indices)
    if arr_np.dtype == np.bool_ or not np.issubdtype(arr_np.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype, got {arr_np.dtype}")
    return asarray(arr_np.astype(np.int32), dtype=int32, device=dev)


def _parse_index_mode(mode: str, *, allow_raise: bool = True) -> int:
    if mode == "raise":
        if not allow_raise:
            raise ValueError("mode='raise' is not supported here")
        return 0
    if mode == "wrap":
        return 0
    if mode == "clip":
        return 1
    raise ValueError(f"mode must be 'raise', 'wrap', or 'clip', got {mode!r}")


def _check_index_bounds(idx: Array, axis_len: int, mode: str) -> None:
    if mode != "raise" or idx.size == 0:
        return
    if axis_len == 0:
        raise IndexError("cannot do a non-empty take/put from an empty axis")
    oob = logical_or(idx < -axis_len, idx >= axis_len)
    if bool(any(oob).to_numpy()):
        raise IndexError(f"index out of bounds for axis with size {axis_len}")


def _host_normalize_indices(idx: Any, axis_len: int, mode: str) -> np.ndarray:
    arr = np.asarray(idx)
    if arr.size == 0:
        return arr.astype(np.int64, copy=False)
    if axis_len == 0:
        raise IndexError("cannot do a non-empty take/put from an empty axis")
    if mode == "raise":
        if bool(np.any(arr < -axis_len)) or bool(np.any(arr >= axis_len)):
            raise IndexError(f"index out of bounds for axis with size {axis_len}")
        return np.where(arr < 0, arr + axis_len, arr).astype(np.int64, copy=False)
    if mode == "wrap":
        return np.mod(arr, axis_len).astype(np.int64, copy=False)
    if mode == "clip":
        return np.clip(arr, 0, axis_len - 1).astype(np.int64, copy=False)
    raise ValueError(f"mode must be 'raise', 'wrap', or 'clip', got {mode!r}")


def _normalize_indices_gpu(idx: Array, axis_len: int, mode: str) -> Array:
    dev = idx.device
    if mode == "clip":
        lo = full((), 0, dtype=int32, device=dev)
        hi = full((), builtins.max(axis_len - 1, 0), dtype=int32, device=dev)
        return clip(idx, lo, hi)
    # wrap (or already bounds-checked raise)
    return where(idx < 0, idx + axis_len, idx).astype(int32)


def take(
    a: Any,
    indices: Any,
    axis: Optional[int] = None,
    *,
    mode: str = "raise",
) -> Array:
    """Take elements from an array along an axis (or flattened when ``axis=None``)."""
    mode_code = _parse_index_mode(mode)
    dev = a.device if isinstance(a, Array) else (indices.device if isinstance(indices, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    idx = _as_index_array(indices, dev, "indices")
    if _is_host_int_dtype(arr.dtype) or arr.dtype == complex128:
        arr_np = arr.to_numpy()
        idx_np = idx.to_numpy()
        if axis is None:
            norm = _host_normalize_indices(idx_np, arr.size, mode)
            return _array_from_numpy(np.take(arr_np.reshape((-1,)), norm), arr.dtype, dev)
        ax = _normalize_axis(axis, arr.ndim)
        norm = _host_normalize_indices(idx_np, arr.shape[ax], mode)
        return _array_from_numpy(np.take(arr_np, norm, axis=ax), arr.dtype, dev)
    shader, suffix = _index_shader_and_suffix(arr.dtype, "take")

    if axis is None:
        _check_index_bounds(idx, arr.size, mode)
        out_shape = idx.shape
        out_buf = _alloc_out(dev, out_shape, arr.dtype)
        n = _prod(out_shape)
        if n > 0:
            _index_dispatch(
                dev,
                shader,
                f"take_flat{suffix}",
                [arr.buffer, idx.buffer, arr.buffer, out_buf],
                n,
                _pack_index_pc(n, src_axis=arr.size, mode=mode_code),
            )
        return Array(out_buf, out_shape, dtype=arr.dtype)

    ax = _normalize_axis(axis, arr.ndim)
    src_axis = arr.shape[ax]
    _check_index_bounds(idx, src_axis, mode)
    outer = _prod(arr.shape[:ax])
    inner = _prod(arr.shape[ax + 1 :])
    idx_axis = idx.size
    out_shape = arr.shape[:ax] + idx.shape + arr.shape[ax + 1 :]
    out_buf = _alloc_out(dev, out_shape, arr.dtype)
    n = _prod(out_shape)
    if n > 0:
        _index_dispatch(
            dev,
            shader,
            f"take_axis{suffix}",
            [arr.buffer, idx.buffer, arr.buffer, out_buf],
            n,
            _pack_index_pc(n, outer=outer, src_axis=src_axis, inner=inner, idx_axis=idx_axis, mode=mode_code),
        )
    return Array(out_buf, out_shape, dtype=arr.dtype)


def take_along_axis(arr: Any, indices: Any, axis: Any = _NO_VALUE) -> Array:
    """Take values from ``arr`` by matching index slices along ``axis``.

    Omitting ``axis`` follows Array API 2025.12 (defaults to the last axis); passing
    ``axis=None`` explicitly keeps NumPy ``take_along_axis`` flattened-index semantics.
    """
    dev = arr.device if isinstance(arr, Array) else (indices.device if isinstance(indices, Array) else default_device())
    x = _as_gpu(arr, device=dev)
    idx = _as_index_array(indices, dev, "indices")
    if axis is _NO_VALUE:
        if x.ndim == 0:
            raise ValueError("take_along_axis requires at least a 1D input")
        axis = x.ndim - 1
    elif axis is None:
        if idx.ndim != 1:
            raise ValueError("when axis=None, indices must be 1D")
        return take(x, idx, axis=None, mode="raise")
    if _is_host_int_dtype(x.dtype) or x.dtype == complex128:
        if idx.ndim != x.ndim:
            raise ValueError(f"indices and arr must have the same number of dimensions ({idx.ndim} vs {x.ndim})")
        ax = _normalize_axis(axis, x.ndim)
        idx_np = idx.to_numpy()
        x_np = x.to_numpy()
        b_shape = tuple(
            idx.shape[d] if d == ax else builtins.max(x.shape[d], idx.shape[d]) for d in range(x.ndim)
        )
        x_shape_b = tuple(x.shape[d] if d == ax else b_shape[d] for d in range(x.ndim))
        x_b = np.broadcast_to(x_np, x_shape_b)
        idx_b = np.broadcast_to(idx_np, b_shape)
        idx_b = _host_normalize_indices(idx_b, x_b.shape[ax], "raise")
        res = np.take_along_axis(x_b, idx_b, axis=ax)
        return _array_from_numpy(res, x.dtype, dev)
    shader, suffix = _index_shader_and_suffix(x.dtype, "take_along_axis")

    if idx.ndim != x.ndim:
        raise ValueError(f"indices and arr must have the same number of dimensions ({idx.ndim} vs {x.ndim})")
    ax = _normalize_axis(axis, x.ndim)
    b_shape = tuple(
        idx.shape[d] if d == ax else builtins.max(x.shape[d], idx.shape[d]) for d in range(x.ndim)
    )
    x_shape_b = tuple(x.shape[d] if d == ax else b_shape[d] for d in range(x.ndim))
    if x.shape != x_shape_b:
        x = broadcast_to(x, x_shape_b)
    if idx.shape != b_shape:
        idx = broadcast_to(idx, b_shape)

    src_axis = x.shape[ax]
    _check_index_bounds(idx, src_axis, "raise")
    outer = _prod(b_shape[:ax])
    inner = _prod(b_shape[ax + 1 :])
    idx_axis = b_shape[ax]
    out_buf = _alloc_out(dev, b_shape, x.dtype)
    n = _prod(b_shape)
    if n > 0:
        _index_dispatch(
            dev,
            shader,
            f"take_along_axis{suffix}",
            [x.buffer, idx.buffer, x.buffer, out_buf],
            n,
            _pack_index_pc(n, outer=outer, src_axis=src_axis, inner=inner, idx_axis=idx_axis, mode=0),
        )
    return Array(out_buf, b_shape, dtype=x.dtype)


def put(a: Array, ind: Any, v: Any, mode: str = "raise") -> None:
    """Replace specified flat elements of ``a`` in-place with values from ``v``."""
    if not isinstance(a, Array):
        raise TypeError("put requires a pahoe.Array target")
    mode_code = _parse_index_mode(mode)
    dev = a.device
    idx = _as_index_array(ind, dev, "ind")
    if _is_host_int_dtype(a.dtype) or a.dtype == complex128:
        if idx.size == 0:
            return
        arr_np = a.to_numpy().copy()
        idx_np = _host_normalize_indices(idx.to_numpy(), a.size, mode)
        vals_np = v.to_numpy() if isinstance(v, Array) else np.asarray(v)
        vals_np = np.asarray(vals_np, dtype=a.dtype)
        if vals_np.size == 0:
            raise ValueError("cannot put from an empty values array")
        np.put(arr_np.reshape((-1,)), idx_np, vals_np, mode="raise")
        uploaded = np.ascontiguousarray(arr_np, dtype=a.dtype).reshape(_pad_buffer_shape(a.shape))
        a.buffer.upload(uploaded)
        return
    _check_index_bounds(idx, a.size, mode)
    if idx.size == 0:
        return
    vals = v if isinstance(v, Array) else asarray(np.asarray(v), dtype=a.dtype, device=dev)
    if vals.dtype != a.dtype:
        vals = vals.astype(a.dtype)
    if vals.size == 0:
        raise ValueError("cannot put from an empty values array")
    shader, suffix = _index_shader_and_suffix(a.dtype, "put")
    _index_dispatch(
        dev,
        shader,
        f"put_flat{suffix}",
        [idx.buffer, vals.buffer, idx.buffer, a.buffer],
        idx.size,
        _pack_index_pc(idx.size, src_axis=a.size, idx_axis=vals.size, mode=mode_code),
    )


def put_along_axis(arr: Array, indices: Any, values: Any, axis: Optional[int]) -> None:
    """Put values into ``arr`` in-place along ``axis`` using ``indices``."""
    if not isinstance(arr, Array):
        raise TypeError("put_along_axis requires a pahoe.Array target")
    dev = arr.device
    idx = _as_index_array(indices, dev, "indices")
    if _is_host_int_dtype(arr.dtype) or arr.dtype == complex128:
        if axis is None:
            if idx.ndim != 1:
                raise ValueError("indices must be 1D when axis=None")
            put(arr, idx, values, mode="raise")
            return
        if idx.ndim != arr.ndim:
            raise ValueError(f"indices and arr must have the same number of dimensions ({idx.ndim} vs {arr.ndim})")
        ax = _normalize_axis(axis, arr.ndim)
        idx_np = idx.to_numpy()
        arr_np = arr.to_numpy().copy()
        vals_np = values.to_numpy() if isinstance(values, Array) else np.asarray(values)
        vals_np = np.asarray(vals_np, dtype=arr.dtype)
        if vals_np.shape != idx.shape:
            vals_np = np.broadcast_to(vals_np, idx.shape)
        idx_np = _host_normalize_indices(idx_np, arr.shape[ax], "raise")
        if idx_np.size > 0:
            np.put_along_axis(arr_np, idx_np, vals_np, axis=ax)
        uploaded = np.ascontiguousarray(arr_np, dtype=arr.dtype).reshape(_pad_buffer_shape(arr.shape))
        arr.buffer.upload(uploaded)
        return
    vals = values if isinstance(values, Array) else asarray(np.asarray(values), dtype=arr.dtype, device=dev)
    if vals.dtype != arr.dtype:
        vals = vals.astype(arr.dtype)
    if axis is None:
        if idx.ndim != 1:
            raise ValueError("indices must be 1D when axis=None")
        put(arr, idx, vals, mode="raise")
        return
    if idx.ndim != arr.ndim:
        raise ValueError(f"indices and arr must have the same number of dimensions ({idx.ndim} vs {arr.ndim})")
    ax = _normalize_axis(axis, arr.ndim)
    _check_index_bounds(idx, arr.shape[ax], "raise")
    vals_b = broadcast_to(vals, idx.shape) if vals.shape != idx.shape else vals
    outer = _prod(idx.shape[:ax])
    inner = _prod(idx.shape[ax + 1 :])
    idx_axis = idx.shape[ax]
    n = _prod(idx.shape)
    if n == 0:
        return
    shader, suffix = _index_shader_and_suffix(arr.dtype, "put_along_axis")
    _index_dispatch(
        dev,
        shader,
        f"put_along_axis{suffix}",
        [idx.buffer, vals_b.buffer, idx.buffer, arr.buffer],
        n,
        _pack_index_pc(n, outer=outer, src_axis=arr.shape[ax], inner=inner, idx_axis=idx_axis, mode=0),
    )


def scatter_add(
    out: Array,
    indices: Any,
    values: Any,
    axis: Optional[int] = None,
    *,
    mode: str = "raise",
) -> Array:
    """In-place scatter-add: ``out[indices] += values`` (returns ``out``).

    Uses portable 32-bit CAS/atomic adds for ``float32``/``int32``, and an atomic-free
    deterministic sort+prefix-sum reduction for ``float64`` (no ``atomic_float`` ext).
    """
    if not isinstance(out, Array):
        raise TypeError("scatter_add requires a pahoe.Array target")
    mode_code = _parse_index_mode(mode)
    dev = out.device
    idx = _as_index_array(indices, dev, "indices")
    vals = values if isinstance(values, Array) else asarray(np.asarray(values), dtype=out.dtype, device=dev)
    if vals.dtype != out.dtype:
        vals = vals.astype(out.dtype)
    if idx.size == 0:
        return out

    if _is_host_int_dtype(out.dtype):
        out_np = out.to_numpy().copy()
        vals_np = vals.to_numpy()
        idx_np = idx.to_numpy()
        if axis is None:
            norm = _host_normalize_indices(idx_np, out.size, mode)
            m = norm.size
            if vals_np.size == 1:
                v_exp = np.full((m,), vals_np.reshape(()), dtype=out.dtype)
            elif vals_np.size == m:
                v_exp = vals_np.reshape((m,))
            else:
                v_exp = vals_np.reshape((-1,))[np.mod(np.arange(m), vals_np.size)]
            np.add.at(out_np.reshape((-1,)), norm, v_exp)
        else:
            ax = _normalize_axis(axis, out.ndim)
            norm = _host_normalize_indices(idx_np, out.shape[ax], mode)
            expected_shape = out.shape[:ax] + idx.shape + out.shape[ax + 1 :]
            vals_b = vals_np if vals_np.shape == expected_shape else np.broadcast_to(vals_np, expected_shape)
            key = [slice(None)] * out.ndim
            key[ax] = norm
            np.add.at(out_np, tuple(key), vals_b)
        uploaded = np.ascontiguousarray(out_np, dtype=out.dtype).reshape(_pad_buffer_shape(out.shape))
        out.buffer.upload(uploaded)
        return out

    if out.dtype == float64:
        _require_float64(dev, "float64 scatter_add")
        if axis is None:
            _check_index_bounds(idx, out.size, mode)
            idx_norm = _normalize_indices_gpu(idx.reshape((idx.size,)), out.size, mode)
            m = idx_norm.size
            if vals.size == 1:
                v_exp = broadcast_to(vals.reshape((1,)), (m,))
            elif vals.size == m:
                v_exp = vals.reshape((m,))
            else:
                v_idx = remainder(arange(0, m, dtype=int32, device=dev), vals.size)
                v_exp = take(vals.reshape((vals.size,)), v_idx, axis=None, mode="wrap")
            dst_n = out.size
        else:
            ax = _normalize_axis(axis, out.ndim)
            dst_axis = out.shape[ax]
            _check_index_bounds(idx, dst_axis, mode)
            outer = _prod(out.shape[:ax])
            inner = _prod(out.shape[ax + 1 :])
            idx_axis = idx.size
            expected_shape = out.shape[:ax] + idx.shape + out.shape[ax + 1 :]
            v_b = broadcast_to(vals, expected_shape) if vals.shape != expected_shape else vals
            m = _prod(expected_shape)
            idx_1d = _normalize_indices_gpu(idx.reshape((idx_axis,)), dst_axis, mode)
            # Build flat destination index o * (dst_axis * inner) + d * inner + k
            o_grid = arange(0, outer, dtype=int32, device=dev).reshape((outer, 1, 1))
            d_grid = idx_1d.reshape((1, idx_axis, 1))
            k_grid = arange(0, inner, dtype=int32, device=dev).reshape((1, 1, inner))
            idx_norm = (o_grid * (dst_axis * inner) + d_grid * inner + k_grid).reshape((m,))
            v_exp = v_b.reshape((m,))
            dst_n = out.size

        order = argsort(idx_norm)
        s_idx = take(idx_norm, order, axis=None, mode="wrap")
        s_val = take(v_exp, order, axis=None, mode="wrap")
        prefix = cumsum(s_val)
        bins = arange(0, dst_n, dtype=int32, device=dev)
        starts = searchsorted(s_idx, bins, side="left")
        ends = searchsorted(s_idx, bins, side="right")
        zero_i = zeros((), dtype=int32, device=dev)
        safe_end = where(ends > 0, ends - 1, zero_i)
        safe_start = where(starts > 0, starts - 1, zero_i)
        p_end = take(prefix, safe_end, axis=None, mode="wrap")
        p_start = where(starts > 0, take(prefix, safe_start, axis=None, mode="wrap"), zeros((), dtype=float64, device=dev))
        added = where(ends > starts, p_end - p_start, zeros((), dtype=float64, device=dev))
        updated = out.reshape((dst_n,)) + added
        put(out, bins, updated, mode="wrap")
        return out

    if out.dtype not in (float32, int32):
        raise NotImplementedError(f"scatter_add is not implemented for dtype {out.dtype}")
    suffix = "f32" if out.dtype == float32 else "i32"

    if axis is None:
        _check_index_bounds(idx, out.size, mode)
        if vals.size == 0:
            raise ValueError("cannot scatter_add from an empty values array")
        _index_dispatch(
            dev,
            "array/index.slang",
            f"scatter_add_flat_{suffix}",
            [idx.buffer, vals.buffer, idx.buffer, out.buffer],
            idx.size,
            _pack_index_pc(idx.size, src_axis=out.size, idx_axis=vals.size, mode=mode_code),
        )
        return out

    ax = _normalize_axis(axis, out.ndim)
    dst_axis = out.shape[ax]
    _check_index_bounds(idx, dst_axis, mode)
    outer = _prod(out.shape[:ax])
    inner = _prod(out.shape[ax + 1 :])
    idx_axis = idx.size
    expected_shape = out.shape[:ax] + idx.shape + out.shape[ax + 1 :]
    vals_b = broadcast_to(vals, expected_shape) if vals.shape != expected_shape else vals
    n = _prod(expected_shape)
    if n > 0:
        _index_dispatch(
            dev,
            "array/index.slang",
            f"scatter_add_axis_{suffix}",
            [idx.buffer, vals_b.buffer, idx.buffer, out.buffer],
            n,
            _pack_index_pc(n, outer=outer, src_axis=dst_axis, inner=inner, idx_axis=idx_axis, mode=mode_code),
        )
    return out


def compress(condition: Any, a: Any, axis: Optional[int] = None) -> Array:
    """Return selected slices of ``a`` along ``axis`` where ``condition`` is True."""
    dev = a.device if isinstance(a, Array) else (condition.device if isinstance(condition, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    cond = _as_gpu(condition, device=dev)
    if cond.ndim != 1:
        raise ValueError(f"condition must be a 1D array, got shape {cond.shape}")
    cond_b = cond if cond.dtype == bool_ else cond.astype(bool_)
    if _is_host_int_dtype(arr.dtype) or arr.dtype == complex128:
        cond_np = cond_b.to_numpy().astype(np.bool_, copy=False)
        arr_np = arr.to_numpy()
        if axis is None:
            if cond_np.size > arr.size:
                raise IndexError(f"condition length ({cond_np.size}) exceeds flattened array size ({arr.size})")
            res = np.compress(cond_np, arr_np.reshape((-1,)))
        else:
            ax = _normalize_axis(axis, arr.ndim)
            if cond_np.size > arr.shape[ax]:
                raise IndexError(
                    f"condition length ({cond_np.size}) exceeds axis {ax} size ({arr.shape[ax]})"
                )
            res = np.compress(cond_np, arr_np, axis=ax)
        return _array_from_numpy(res, arr.dtype, dev)
    shader, suffix = _index_shader_and_suffix(arr.dtype, "compress")

    if axis is None:
        if cond_b.size > arr.size:
            raise IndexError(f"condition length ({cond_b.size}) exceeds flattened array size ({arr.size})")
        m = cond_b.size
        if m == 0:
            return Array(_alloc_out(dev, (0,), arr.dtype), (0,), dtype=arr.dtype)
        prefix = cumsum(cond_b.astype(int32))
        total = int(prefix[m - 1 : m].to_numpy()[0])
        out_buf = _alloc_out(dev, (total,), arr.dtype)
        if total > 0:
            _index_dispatch(
                dev,
                shader,
                f"compact_scatter{suffix}",
                [arr.buffer, cond_b.buffer, prefix.buffer, out_buf],
                m,
                _pack_index_pc(m, out_k=total),
            )
        return Array(out_buf, (total,), dtype=arr.dtype)

    ax = _normalize_axis(axis, arr.ndim)
    src_axis = arr.shape[ax]
    if cond_b.size > src_axis:
        raise IndexError(f"condition length ({cond_b.size}) exceeds axis {ax} size ({src_axis})")
    m = cond_b.size
    if m == 0:
        out_shape = arr.shape[:ax] + (0,) + arr.shape[ax + 1 :]
        return Array(_alloc_out(dev, out_shape, arr.dtype), out_shape, dtype=arr.dtype)
    prefix = cumsum(cond_b.astype(int32))
    out_axis = int(prefix[m - 1 : m].to_numpy()[0])
    out_shape = arr.shape[:ax] + (out_axis,) + arr.shape[ax + 1 :]
    out_buf = _alloc_out(dev, out_shape, arr.dtype)
    if out_axis > 0 and _prod(out_shape) > 0:
        outer = _prod(arr.shape[:ax])
        inner = _prod(arr.shape[ax + 1 :])
        src_work = outer * m * inner
        # If condition is shorter than src_axis, slice leading m entries along axis.
        src_arr = arr
        if m < src_axis:
            sl = tuple(slice(0, m) if d == ax else slice(None) for d in range(arr.ndim))
            src_arr = _slice_array(arr, sl)
        _index_dispatch(
            dev,
            shader,
            f"compress_axis{suffix}",
            [src_arr.buffer, cond_b.buffer, prefix.buffer, out_buf],
            src_work,
            _pack_index_pc(src_work, outer=outer, src_axis=m, inner=inner, idx_axis=out_axis),
        )
    return Array(out_buf, out_shape, dtype=arr.dtype)


def flatnonzero(a: Any) -> Array:
    """Return 1D ``int32`` indices of non-zero elements in flattened ``a``."""
    arr = _as_gpu(a)
    dev = arr.device
    if _is_host_int_dtype(arr.dtype):
        idx = np.flatnonzero(arr.to_numpy())
        return _array_from_numpy(np.asarray(idx, dtype=int32), int32, dev)
    if arr.size == 0:
        return Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32)
    mask = (arr != 0) if arr.dtype != bool_ else arr
    mask_flat = mask.reshape((mask.size,))
    prefix = cumsum(mask_flat.astype(int32))
    k = int(prefix[mask_flat.size - 1 : mask_flat.size].to_numpy()[0])
    out_buf = _alloc_out(dev, (k,), int32)
    if k > 0:
        _index_dispatch(
            dev,
            "array/index.slang",
            "compact_indices_1d",
            [mask_flat.buffer, prefix.buffer, mask_flat.buffer, out_buf],
            mask_flat.size,
            _pack_index_pc(mask_flat.size, out_k=k),
        )
    return Array(out_buf, (k,), dtype=int32)


def nonzero(a: Any) -> Tuple[Array, ...]:
    """Return a tuple of 1D ``int32`` arrays holding indices of non-zero elements."""
    arr = _as_gpu(a)
    dev = arr.device
    if arr.ndim == 0:
        raise ValueError("nonzero requires an array with at least one dimension")
    if _is_host_int_dtype(arr.dtype):
        return tuple(
            _array_from_numpy(np.asarray(c, dtype=int32), int32, dev)
            for c in np.nonzero(arr.to_numpy())
        )
    if arr.ndim == 1:
        return (flatnonzero(arr),)
    if arr.ndim > 4:
        raise NotImplementedError(f"nonzero currently supports up to 4D arrays (got {arr.ndim}D)")
    flat_idx = flatnonzero(arr)
    k = flat_idx.size
    if k == 0:
        return tuple(Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) for _ in range(arr.ndim))
    coords_buf = _alloc_out(dev, (arr.ndim, k), int32)
    _index_dispatch(
        dev,
        "array/index.slang",
        "unravel_nonzero_4d",
        [flat_idx.buffer, flat_idx.buffer, flat_idx.buffer, coords_buf],
        k,
        _pack_index_pc(k, idx_axis=arr.ndim, out_k=k, shape=arr.shape),
    )
    coords = Array(coords_buf, (arr.ndim, k), dtype=int32)
    return tuple(_slice_array(coords, (d, slice(None))) for d in range(arr.ndim))


def argwhere(a: Any) -> Array:
    """Return a 2D ``(k, ndim)`` ``int32`` array of coordinates where ``a`` is non-zero."""
    arr = _as_gpu(a)
    dev = arr.device
    if arr.ndim == 0:
        k = 1 if bool(arr.to_numpy()) else 0
        return Array(_alloc_out(dev, (k, 0), int32), (k, 0), dtype=int32)
    if _is_host_int_dtype(arr.dtype):
        res = np.argwhere(arr.to_numpy())
        return _array_from_numpy(np.asarray(res, dtype=int32).reshape((-1, arr.ndim)), int32, dev)
    if arr.ndim > 4:
        raise NotImplementedError(f"argwhere currently supports up to 4D arrays (got {arr.ndim}D)")
    flat_idx = flatnonzero(arr)
    k = flat_idx.size
    out_buf = _alloc_out(dev, (k, arr.ndim), int32)
    if k > 0:
        _index_dispatch(
            dev,
            "array/index.slang",
            "unravel_argwhere_4d",
            [flat_idx.buffer, flat_idx.buffer, flat_idx.buffer, out_buf],
            k,
            _pack_index_pc(k, idx_axis=arr.ndim, out_k=k, shape=arr.shape),
        )
    return Array(out_buf, (k, arr.ndim), dtype=int32)


def _bool_getitem(x: Array, mask: Array) -> Array:
    if mask.device is not x.device:
        raise ValueError("boolean mask must be on the same Device as the target array")
    if mask.ndim == 0:
        if bool(mask.to_numpy()):
            return copy(x).reshape((1,) + x.shape)
        out_shape = (0,) + x.shape
        return Array(_alloc_out(x.device, out_shape, x.dtype), out_shape, dtype=x.dtype)
    if mask.shape == x.shape:
        return compress(mask.reshape((mask.size,)), x.reshape((x.size,)), axis=None)
    if mask.ndim == 1 and x.ndim >= 1 and mask.shape[0] == x.shape[0]:
        return compress(mask, x, axis=0)
    raise IndexError(f"boolean index did not match indexed array; shape {mask.shape} vs {x.shape}")


def _setitem_array(x: Array, key: Any, value: Any) -> None:
    dev = x.device
    def _is_basic_key(k: Any) -> builtins.bool:
        if isinstance(k, tuple):
            return builtins.all(_is_basic_key(item) for item in k)
        return k is Ellipsis or k is None or isinstance(k, (int, np.integer, slice))

    if (_is_host_int_dtype(x.dtype) or x.dtype == complex128) and not (
        _is_basic_key(key) and x.ndim <= 4 and x.dtype in _SLICE_SET_DTYPES and (not _is_int64_dtype(x.dtype) or _has_int64(dev))
    ):
        arr_np = x.to_numpy()
        key_np = _to_numpy_index_key(key)
        val_np = value.to_numpy() if isinstance(value, Array) else value
        arr_np[key_np] = val_np
        if arr_np.size == 0:
            return
        uploaded = np.ascontiguousarray(arr_np, dtype=x.dtype).reshape(_pad_buffer_shape(x.shape))
        x.buffer.upload(uploaded)
        return
    if isinstance(key, tuple) and _contains_advanced_index(key):
        _validate_advanced_index(key)
        arr_np = x.to_numpy().copy()
        val_np = value.to_numpy() if isinstance(value, Array) else value
        arr_np[_to_numpy_index_key(key)] = val_np
        if arr_np.size == 0:
            return
        uploaded = np.ascontiguousarray(arr_np, dtype=x.dtype).reshape(_pad_buffer_shape(x.shape))
        x.buffer.upload(uploaded)
        return
    # Boolean mask write (in-place)
    is_bool_key = False
    mask: Optional[Array] = None
    if isinstance(key, Array) and key.dtype == bool_:
        is_bool_key = True
        mask = key
    elif isinstance(key, np.ndarray) and key.dtype == np.bool_:
        is_bool_key = True
        mask = asarray(key, dtype=bool_, device=dev)
    elif isinstance(key, list):
        k_np = np.asarray(key)
        if k_np.dtype == np.bool_:
            is_bool_key = True
            mask = asarray(k_np, dtype=bool_, device=dev)

    if is_bool_key:
        assert mask is not None
        if mask.device is not dev:
            raise ValueError("boolean mask must be on the same Device as the target array")
        if mask.shape != x.shape:
            raise IndexError(f"boolean index did not match indexed array; shape {mask.shape} vs {x.shape}")
        if isinstance(value, Array):
            vals = value
        elif np.isscalar(value):
            vals = full((), value, dtype=x.dtype, device=dev)
        else:
            vals = asarray(np.asarray(value), dtype=x.dtype, device=dev)
        if vals.dtype != x.dtype:
            vals = vals.astype(x.dtype)
        shader, suffix = _index_shader_and_suffix(x.dtype, "__setitem__")
        n = x.size
        if n == 0:
            return
        if vals.size == 1 or vals.shape == x.shape:
            v_flat = vals.reshape((vals.size,))
            _index_dispatch(
                dev,
                shader,
                f"masked_scatter{suffix}",
                [mask.buffer, v_flat.buffer, mask.buffer, x.buffer],
                n,
                _pack_index_pc(n, idx_axis=v_flat.size, mode=1),
            )
        else:
            prefix = cumsum(mask.reshape((n,)).astype(int32))
            k = int(prefix[n - 1 : n].to_numpy()[0])
            if vals.size != k:
                raise ValueError(f"NumPy boolean array indexing assignment cannot assign {vals.size} input values to the {k} output values where the mask is true")
            if k > 0:
                v_flat = vals.reshape((k,))
                _index_dispatch(
                    dev,
                    shader,
                    f"masked_scatter{suffix}",
                    [mask.buffer, v_flat.buffer, prefix.buffer, x.buffer],
                    n,
                    _pack_index_pc(n, idx_axis=k, mode=0),
                )
        return

    # 1D integer fancy index write
    if x.ndim == 1 and (
        (isinstance(key, Array) and np.issubdtype(key.dtype, np.integer) and key.dtype != bool_)
        or (isinstance(key, np.ndarray) and np.issubdtype(key.dtype, np.integer))
        or (isinstance(key, list) and key and isinstance(key[0], (int, np.integer)) and not isinstance(key[0], bool))
    ):
        put(x, key, value, mode="raise")
        return

    # Basic indexing assignment (ints, slices, Ellipsis, newaxis, tuples): GPU for 32/64/128-bit
    # dtypes up to 4D; host NumPy fallback for >4D, sub-32-bit packed ints, or missing shaderInt64.
    if _is_basic_key(key):
        if x.ndim <= 4 and x.dtype in _SLICE_SET_DTYPES and (not _is_int64_dtype(x.dtype) or _has_int64(dev)):
            norm_key = key if isinstance(key, tuple) else (key,)
            n_non_new = builtins.sum(1 for k in norm_key if k is not None and k is not Ellipsis)
            ellipsis_positions = [i for i, k in enumerate(norm_key) if k is Ellipsis]
            if len(ellipsis_positions) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            if ellipsis_positions:
                idx = ellipsis_positions[0]
                n_fill = builtins.max(0, x.ndim - n_non_new)
                norm_key = norm_key[:idx] + (slice(None),) * n_fill + norm_key[idx + 1 :]
            real_keys = [k for k in norm_key if k is not None]
            if len(real_keys) > x.ndim:
                raise IndexError(f"too many indices for {x.ndim}D array")
            norm_key = norm_key + (slice(None),) * (x.ndim - len(real_keys))

            dst_strides = _row_major_strides(x.shape)
            starts, steps, slice_shape, target_shape = [], [], [], []
            is_axis_kept: list[builtins.bool] = []
            target_is_new: list[builtins.bool] = []
            dim_idx = 0
            for k in norm_key:
                if k is None:
                    target_shape.append(1)
                    target_is_new.append(True)
                    continue
                dim = x.shape[dim_idx]
                dim_idx += 1
                if isinstance(k, (int, np.integer)):
                    ik = int(k)
                    if ik < 0:
                        ik += dim
                    if ik < 0 or ik >= dim:
                        raise IndexError(f"index {k} is out of bounds for axis with size {dim}")
                    starts.append(ik)
                    steps.append(1)
                    slice_shape.append(1)
                    is_axis_kept.append(False)
                elif isinstance(k, slice):
                    st, sp, step = k.indices(dim)
                    if step == 0:
                        raise ValueError("slice step cannot be zero")
                    if step > 0:
                        length = builtins.max(0, (sp - st + step - 1) // step)
                    else:
                        length = builtins.max(0, (st - sp - step - 1) // (-step))
                    starts.append(st)
                    steps.append(step)
                    slice_shape.append(length)
                    target_shape.append(length)
                    is_axis_kept.append(True)
                    target_is_new.append(False)
                else:
                    raise TypeError(f"Unsupported index type: {type(k).__name__}")

            target_shape_t = tuple(target_shape)
            if isinstance(value, Array):
                if value.device is not dev:
                    raise ValueError("assigned array must reside on the same Device as the target array")
                val = value
                if val.dtype != x.dtype:
                    val = _cast(val, x.dtype)
                elif val.buffer is x.buffer:
                    # Copy RHS before in-place write to avoid self-aliasing hazards (e.g. x[1:] = x[:-1]).
                    tmp_buf = _alloc_out(dev, val.shape, val.dtype)
                    _copy_buffer_gpu(dev, val.buffer, tmp_buf, val.size, val.dtype)
                    val = Array(tmp_buf, val.shape, dtype=val.dtype)
            elif np.isscalar(value):
                val = full((), value, dtype=x.dtype, device=dev)
            else:
                val = asarray(np.asarray(value), dtype=x.dtype, device=dev)

            bshape = _broadcast_shapes(val.shape, target_shape_t)
            if bshape != target_shape_t:
                raise ValueError(f"could not broadcast input array from shape {val.shape} into shape {target_shape_t}")
            n = _prod(target_shape_t)
            if n == 0:
                return

            # Map broadcast strides of `val` (against target_shape_t) onto x's slice_shape axes.
            val_pad = (1,) * (len(target_shape_t) - val.ndim) + val.shape
            val_raw_str = _row_major_strides(val.shape)
            val_pad_str = (0,) * (len(target_shape_t) - val.ndim) + val_raw_str
            kept_vstr = [
                0 if d == 1 else st
                for d, st, is_new in zip(val_pad, val_pad_str, target_is_new)
                if not is_new
            ]
            vstr_list = []
            ki = 0
            for kept in is_axis_kept:
                if kept:
                    vstr_list.append(kept_vstr[ki])
                    ki += 1
                else:
                    vstr_list.append(0)

            oshp4 = _pad4(slice_shape, pad=1)
            dstr4 = _pad4(dst_strides, pad=0)
            st4 = _pad4(starts, pad=0)
            step4 = _pad4(steps, pad=1)
            vstr4 = _pad4(vstr_list, pad=0)

            src_scalar = 1 if (val.size == 1) else 0
            # Contiguous fast path when target elements form one contiguous run in `x`
            # and `val` is either scalar or contiguous in matching order.
            is_contig = True
            active_dims = [d for d in range(x.ndim) if slice_shape[d] > 1]
            if active_dims:
                first_act = active_dims[0]
                last_act = active_dims[-1]
                for d in active_dims:
                    if steps[d] != 1:
                        is_contig = False
                        break
                if is_contig:
                    for d in range(first_act + 1, x.ndim):
                        if slice_shape[d] != x.shape[d]:
                            is_contig = False
                            break
                if is_contig and not src_scalar:
                    expected_vs = 1
                    for d in range(last_act, first_act - 1, -1):
                        if slice_shape[d] > 1:
                            if vstr_list[d] != expected_vs:
                                is_contig = False
                                break
                            expected_vs *= slice_shape[d]
            dst_base = builtins.sum(st * sd for st, sd in zip(starts, dst_strides))
            contig_flag = 1 if is_contig else 0
            if x.dtype in (float32, int32, uint32, bool_):
                entry = "slice_set_32"
                groups = (n + 1023) // 1024 if contig_flag else (n + 255) // 256
            elif x.dtype in (float64, complex64, int64, uint64):
                entry = "slice_set_64"
                groups = (n + 511) // 512 if contig_flag else (n + 255) // 256
            else:
                entry = "slice_set_128"
                groups = (n + 255) // 256
            kern = dev.cached_kernel("array/slice_set.slang", entry=entry, num_buffers=2, push_bytes=96)
            push = struct.pack(
                "<4I4I4I4i4i4I",
                n, contig_flag, dst_base, src_scalar,
                *oshp4, *dstr4, *st4, *step4, *vstr4,
            )
            kern.dispatch([val.buffer, x.buffer], (groups, 1, 1), push=push)
            return
        arr_np = x.to_numpy()
        val_np = value.to_numpy() if isinstance(value, Array) else value
        arr_np[key] = val_np
        if arr_np.size == 0:
            return
        uploaded = np.ascontiguousarray(arr_np, dtype=x.dtype).reshape(_pad_buffer_shape(x.shape))
        x.buffer.upload(uploaded)
        return
    raise TypeError(f"Unsupported __setitem__ key type: {type(key).__name__}")


def _to_numpy_index_key(key: Any) -> Any:
    if isinstance(key, Array):
        return key.to_numpy()
    if isinstance(key, tuple):
        return tuple(_to_numpy_index_key(k) for k in key)
    if isinstance(key, list):
        return [_to_numpy_index_key(k) for k in key]
    return key


def _contains_advanced_index(key: Any) -> builtins.bool:
    if isinstance(key, (Array, np.ndarray, list)):
        return True
    if isinstance(key, tuple):
        return builtins.any(_contains_advanced_index(k) for k in key)
    return False


def _validate_advanced_index(key: Any) -> None:
    if isinstance(key, Array):
        if key.dtype != bool_ and not np.issubdtype(key.dtype, np.integer):
            raise TypeError(f"Unsupported index type: {type(key).__name__}")
        return
    if isinstance(key, np.ndarray):
        if key.dtype != np.bool_ and not np.issubdtype(key.dtype, np.integer):
            raise TypeError(f"Unsupported index type: {type(key).__name__}")
        return
    if isinstance(key, list):
        k_np = np.asarray(_to_numpy_index_key(key))
        if k_np.dtype != np.bool_ and not np.issubdtype(k_np.dtype, np.integer):
            raise TypeError(f"Unsupported index type: {type(key).__name__}")
        return
    if isinstance(key, tuple):
        for item in key:
            _validate_advanced_index(item)


def _slice_array(x: Array, key) -> Array:
    def _is_basic_slice_key(k: Any) -> builtins.bool:
        if isinstance(k, tuple):
            return builtins.all(_is_basic_slice_key(item) for item in k)
        return k is Ellipsis or k is None or isinstance(k, (int, np.integer, slice))

    if _is_host_int_dtype(x.dtype) and not (
        _is_basic_slice_key(key) and x.ndim <= 4 and x.dtype in (uint32, int64, uint64) and _can_gpu_int(x.device, x.dtype)
    ):
        res_np = np.asarray(x.to_numpy()[_to_numpy_index_key(key)])
        return asarray(res_np, dtype=x.dtype, device=x.device)
    if isinstance(key, tuple) and _contains_advanced_index(key):
        _validate_advanced_index(key)
        res_np = np.asarray(x.to_numpy()[_to_numpy_index_key(key)])
        return asarray(res_np, dtype=x.dtype, device=x.device)
    if isinstance(key, Array):
        if key.dtype == bool_:
            return _bool_getitem(x, key)
        if np.issubdtype(key.dtype, np.integer):
            return take(x, key, axis=0)
        raise TypeError(f"Unsupported index type: {type(key).__name__}")
    if isinstance(key, np.ndarray):
        if key.dtype == np.bool_:
            return _bool_getitem(x, asarray(key, dtype=bool_, device=x.device))
        if np.issubdtype(key.dtype, np.integer):
            return take(x, asarray(key.astype(np.int32), dtype=int32, device=x.device), axis=0)
        raise TypeError(f"Unsupported index type: {type(key).__name__}")
    if isinstance(key, list):
        k_np = np.asarray(key)
        if k_np.dtype == np.bool_:
            return _bool_getitem(x, asarray(k_np, dtype=bool_, device=x.device))
        if np.issubdtype(k_np.dtype, np.integer):
            return take(x, asarray(k_np.astype(np.int32), dtype=int32, device=x.device), axis=0)
        raise TypeError(f"Unsupported index type: {type(key).__name__}")
    if x.ndim > 4:
        return asarray(np.asarray(x.to_numpy()[key]), dtype=x.dtype, device=x.device)
    if not isinstance(key, tuple):
        key = (key,)
    # Count non-newaxis entries for Ellipsis expansion. Compare by identity only:
    # equality against a pahoe.Array index would dispatch an elementwise GPU kernel.
    n_non_new = builtins.sum(1 for k in key if k is not None and k is not Ellipsis)
    ellipsis_positions = [i for i, k in enumerate(key) if k is Ellipsis]
    if len(ellipsis_positions) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    if ellipsis_positions:
        idx = ellipsis_positions[0]
        n_fill = builtins.max(0, x.ndim - n_non_new)
        key = key[:idx] + (slice(None),) * n_fill + key[idx + 1 :]
    real_keys = [k for k in key if k is not None]
    if len(real_keys) > x.ndim:
        raise IndexError(f"too many indices for {x.ndim}D array")
    key = key + (slice(None),) * (x.ndim - len(real_keys))

    in_strides = _row_major_strides(x.shape)
    starts, steps, slice_shape, out_shape = [], [], [], []
    dim_idx = 0
    for k in key:
        if k is None:
            out_shape.append(1)
            continue
        dim = x.shape[dim_idx]
        dim_idx += 1
        if isinstance(k, (int, np.integer)):
            ik = int(k)
            if ik < 0:
                ik += dim
            if ik < 0 or ik >= dim:
                raise IndexError(f"index {k} is out of bounds for axis with size {dim}")
            starts.append(ik)
            steps.append(1)
            slice_shape.append(1)
        elif isinstance(k, slice):
            st, sp, step = k.indices(dim)
            if step == 0:
                raise ValueError("slice step cannot be zero")
            if step > 0:
                length = builtins.max(0, (sp - st + step - 1) // step)
            else:
                length = builtins.max(0, (st - sp - step - 1) // (-step))
            starts.append(st)
            steps.append(step)
            slice_shape.append(length)
            out_shape.append(length)
        else:
            raise TypeError(f"Unsupported index type: {type(k).__name__}")

    out_shape_t = tuple(out_shape)
    n = _prod(out_shape_t)
    dev = x.device
    out_buf = _alloc_out(dev, out_shape_t, x.dtype)
    if n > 0:
        oshp4 = _pad4(slice_shape, pad=1)
        istr4 = _pad4(in_strides, pad=0)
        st4 = _pad4(starts, pad=0)
        step4 = _pad4(steps, pad=1)
        if x.dtype == complex64:
            _c64_dispatch(
                dev, "c64_slice_4d", x.buffer, x.buffer, out_buf, n,
                p1=st4[0], p2=st4[1], p3=st4[2], k0=st4[3],
                v0=oshp4, v1=istr4, v2=step4,
            )
        elif x.dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_slice_4d")
            push = _c128_shape_push(
                n, k0=st4[0], k1=st4[1], k2=st4[2], k3=st4[3],
                v0=oshp4, v1=istr4, v2=step4,
            )
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 slicing")
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="f64_slice_4d", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, 0, 0, 0, *oshp4, *istr4, *st4, *step4)
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif _is_int64_dtype(x.dtype):
            _i64_dispatch(
                dev, "i64_slice_4d", [x.buffer, x.buffer, out_buf], (n + 255) // 256,
                p0=n, v0=oshp4, v1=istr4, v2=tuple(int(s) & 0xFFFFFFFF for s in step4), v3=st4,
            )
        elif _is_64bit_dtype(x.dtype):
            raise NotImplementedError(f"slicing is not implemented for dtype {x.dtype}")
        else:
            kern = dev.cached_kernel("array/typed_select.slang", entry="typed_slice_4d", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, 0, 0, 0, *oshp4, *istr4, *st4, *step4)
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape_t, dtype=x.dtype)


def concat(arrays: Sequence[Array], axis: Optional[int] = 0) -> Array:
    """Concatenate a non-empty sequence of ``pahoe.Array``s along ``axis`` (``None`` flattens)."""
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    if not arrs:
        raise ValueError("concat requires at least one array")
    if axis is None:
        arrs = [ravel(a) for a in arrs]
        axis = 0
    first = arrs[0]
    ax = _normalize_axis(axis, first.ndim)
    for a in arrs[1:]:
        if a.ndim != first.ndim or a.shape[:ax] != first.shape[:ax] or a.shape[ax + 1 :] != first.shape[ax + 1 :]:
            raise ValueError(f"Incompatible shapes for concat along axis {axis}: {[x.shape for x in arrs]}")

    outer_d = _prod(first.shape[:ax])
    inner_d = _prod(first.shape[ax + 1 :])
    dst_axis = builtins.sum(a.shape[ax] for a in arrs)
    out_shape = first.shape[:ax] + (dst_axis,) + first.shape[ax + 1 :]
    result_dtype = _promote(*[a.dtype for a in arrs])
    if _is_host_int_dtype(result_dtype):
        # Host-staged integer dtypes store narrow/wide elements natively; the GPU
        # concat shader is currently 32-bit-slot only.
        np_arrs = [np.asarray(a.to_numpy(), dtype=result_dtype) for a in arrs]
        res = np.concatenate(np_arrs, axis=ax)
        return _array_from_numpy(res, result_dtype, dev)
    arrs = [_cast(a, result_dtype) if a.dtype != result_dtype else a for a in arrs]

    out_buf = _alloc_out(dev, out_shape, result_dtype)
    if _prod(out_shape) > 0:
        if result_dtype == complex64:
            offset = 0
            for a in arrs:
                src_axis = a.shape[ax]
                n = outer_d * src_axis * inner_d
                if n > 0:
                    kern = dev.cached_kernel("array/complex_ops.slang", entry="c64_concat_copy", num_buffers=3, push_bytes=80)
                    push = struct.pack("<4I2f2i4I4I4i", outer_d, src_axis, dst_axis, inner_d, 0.0, 0.0, int(offset), 0, *([0] * 12))
                    kern.dispatch([a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
                offset += src_axis
        elif result_dtype == complex128:
            kern = _c128_shape_kernel(dev, "c128_concat_copy")
            offset = 0
            for a in arrs:
                src_axis = a.shape[ax]
                n = outer_d * src_axis * inner_d
                if n > 0:
                    push = _c128_shape_push(outer_d, p1=src_axis, p2=dst_axis, p3=inner_d, k0=offset)
                    kern.dispatch([a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
                offset += src_axis
        elif result_dtype == float64:
            _require_float64(dev, "float64 concat")
            kern = dev.cached_kernel("array/typed_select_f64.slang", entry="f64_concat_copy", num_buffers=4, push_bytes=80)
            offset = 0
            for a in arrs:
                src_axis = a.shape[ax]
                n = outer_d * src_axis * inner_d
                if n > 0:
                    push = struct.pack("<4I4I4I4I4i", outer_d, src_axis, dst_axis, inner_d, offset, 0, 0, 0, *([0] * 12))
                    kern.dispatch([a.buffer, a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
                offset += src_axis
        elif _is_64bit_dtype(result_dtype):
            raise NotImplementedError(f"concat is not implemented for dtype {result_dtype}")
        else:
            kern = dev.cached_kernel("array/typed_select.slang", entry="typed_concat_copy", num_buffers=4, push_bytes=80)
            offset = 0
            for a in arrs:
                src_axis = a.shape[ax]
                n = outer_d * src_axis * inner_d
                if n > 0:
                    push = struct.pack("<4I4I12I", outer_d, src_axis, dst_axis, inner_d, offset, 0, 0, 0, *([0] * 12))
                    kern.dispatch([a.buffer, a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
                offset += src_axis
    return Array(out_buf, out_shape, dtype=result_dtype)


def stack(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Stack a sequence of same-shaped ``pahoe.Array``s along a new ``axis``."""
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    if not arrs:
        raise ValueError("stack requires at least one array")
    return concat([expand_dims(a, axis) for a in arrs], axis=axis)


def isclose(
    a: Array,
    b: Array,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: builtins.bool = False,
) -> Array:
    dev = _peer_device(a, b)
    aa = _as_gpu(a, device=dev)
    bb = _as_gpu(b, device=dev)
    if _is_complex_dtype(aa.dtype) or _is_complex_dtype(bb.dtype):
        common = _promote(aa.dtype, bb.dtype)
        if common == complex128:
            _require_float64(dev, "complex128 isclose")
            ac = _cast(aa, complex128) if aa.dtype != complex128 else aa
            bc = _cast(bb, complex128) if bb.dtype != complex128 else bb
            ra, ia = real(ac), imag(ac)
            rb, ib = real(bc), imag(bc)
            a_nan = logical_or(isnan(ra), isnan(ia))
            b_nan = logical_or(isnan(rb), isnan(ib))
            a_fin = logical_and(isfinite(ra), isfinite(ia))
            b_fin = logical_and(isfinite(rb), isfinite(ib))
            both_fin = logical_and(a_fin, b_fin)
            fin = logical_and(
                both_fin,
                hypot(ra - rb, ia - ib) <= float(atol) + float(rtol) * hypot(rb, ib),
            )
            same_inf = logical_and(
                logical_and(logical_not(both_fin), logical_and(logical_not(a_nan), logical_not(b_nan))),
                logical_and(ra == rb, ia == ib),
            )
            res = logical_or(fin, same_inf)
            if equal_nan:
                res = logical_or(res, logical_and(a_nan, b_nan))
            return res
        ac = _cast(aa, complex64)
        bc = _cast(bb, complex64)
        return logical_and(
            isclose(real(ac), real(bc), rtol=rtol, atol=atol, equal_nan=equal_nan),
            isclose(imag(ac), imag(bc), rtol=rtol, atol=atol, equal_nan=equal_nan),
        )
    fin = logical_and(logical_and(isfinite(aa), isfinite(bb)), abs(aa - bb) <= float(atol) + float(rtol) * abs(bb))
    same_inf = logical_and(logical_and(isinf(aa), isinf(bb)), aa == bb)
    res = logical_or(fin, same_inf)
    if equal_nan:
        res = logical_or(res, logical_and(isnan(aa), isnan(bb)))
    return res


def allclose(
    a: Array,
    b: Array,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: builtins.bool = False,
) -> builtins.bool:
    return bool(all(isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)))


def array_equal(a: Array, b: Array, equal_nan: builtins.bool = False) -> builtins.bool:
    dev = _peer_device(a, b)
    aa = _as_gpu(a, device=dev)
    bb = _as_gpu(b, device=dev)
    if aa.shape != bb.shape:
        return False
    if aa.size == 0:
        return True
    eq = aa == bb
    if equal_nan and aa.dtype == bb.dtype and aa.dtype in (float32, float64):
        eq = logical_or(eq, logical_and(isnan(aa), isnan(bb)))
    return bool(all(eq))


# ---------------------------------------------------------------------------
# DLPack & Array API 2025.12 helpers
# ---------------------------------------------------------------------------

def from_dlpack(x: Any, /, *, device: Optional[Device] = None, copy: Optional[builtins.bool] = None) -> Array:
    """Import any object implementing the Python DLPack protocol (`__dlpack__`) into a GPU `pahoe.Array`."""
    from .dlpack import import_dlpack

    return import_dlpack(x, device=device, copy=copy)


def astype(
    x: Array,
    dtype: object,
    /,
    *,
    copy: builtins.bool = True,
    device: Optional[Device] = None,
) -> Array:
    """Array API 2025.12 free-function `astype(x, dtype, *, copy=True, device=None)`."""
    out = _as_gpu(x).astype(dtype, copy=copy)
    if device is not None and out.device is not device:
        out = out.to_device(device)
    return out


def isdtype(dtype: object, kind: Any) -> builtins.bool:
    """Array API 2025.12 `isdtype(dtype, kind)` used by scikit-learn & scipy array_api_dispatch."""
    dt = dtype.dtype if isinstance(dtype, Array) else _normalize_dtype(dtype)
    if isinstance(kind, tuple):
        return builtins.any(isdtype(dt, k) for k in kind)
    if isinstance(kind, str):
        if kind == "bool":
            return dt == bool_
        if kind == "signed integer":
            return dt in _SIGNED_INT_DTYPES
        if kind == "unsigned integer":
            return dt in _UNSIGNED_INT_DTYPES
        if kind == "integral":
            return dt in _ALL_INT_DTYPES
        if kind == "real floating":
            return dt in (float32, float64)
        if kind == "complex floating":
            return dt in (complex64, complex128)
        if kind == "numeric":
            return dt in _ALL_INT_DTYPES or dt in (float32, float64, complex64, complex128)
        raise ValueError(f"Unknown dtype kind {kind!r}")
    return dt == _normalize_dtype(kind)


def can_cast(from_: object, to: object) -> builtins.bool:
    """Array API 2025.12 ``can_cast(from_, to)`` over supported dtypes."""
    src = from_.dtype if isinstance(from_, Array) else _normalize_dtype(from_)
    dst = _normalize_dtype(to)
    if src == dst:
        return True
    if src == bool_:
        return dst in _ALL_DTYPES and dst != bool_
    if src in _ALL_INT_DTYPES:
        if dst in _ALL_INT_DTYPES:
            return _promote_int(src, dst) == dst
        return dst in (float32, float64, complex64, complex128)
    if src == float32:
        return dst in (float64, complex64, complex128)
    if src == float64:
        return dst == complex128
    if src == complex64:
        return dst == complex128
    return False


def result_type(*arrays_and_dtypes: object) -> np.dtype:
    """Array API `result_type(*arrays_and_dtypes)` with Python/NumPy scalars.

    Scalar arguments are weakly promoted against array/dtype arguments: integer
    scalars keep an integer/float/complex result dtype, float scalars promote
    integer/bool results to float, and complex scalars promote real results to the
    matching precision complex dtype.
    """
    explicit: list[np.dtype] = []
    scalars: list[object] = []
    for x in arrays_and_dtypes:
        if isinstance(x, Array):
            explicit.append(x.dtype)
        elif isinstance(x, (builtins.bool, builtins.int, builtins.float, builtins.complex, np.generic)):
            scalars.append(x)
        else:
            explicit.append(_normalize_dtype(x))
    if not explicit:
        return _promote(*(_scalar_dtype(x) for x in scalars))
    out = _promote(*explicit)
    for scalar in scalars:
        sdt = _scalar_dtype(scalar)
        if sdt in (float32, float64):
            if out not in (float32, float64, complex64, complex128):
                out = _promote(out, sdt)
        elif sdt in (complex64, complex128):
            if out not in (complex64, complex128):
                out = _promote(out, sdt)
        # bool/int scalars are weak and keep the explicit result dtype.
    return out


class _Finfo:
    """Array API ``finfo`` result with Python scalar fields (delegates extras to NumPy)."""

    def __init__(self, info: np.finfo) -> None:
        self._info = info
        self.bits = int(info.bits)
        self.eps = float(info.eps)
        self.max = float(info.max)
        self.min = float(info.min)
        self.smallest_normal = float(info.smallest_normal)
        self.dtype = info.dtype

    def __getattr__(self, name: str) -> Any:
        return getattr(self._info, name)


def finfo(type_: object) -> _Finfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt not in (float32, float64, complex64, complex128):
        raise ValueError(f"finfo requires a floating-point dtype, got {dt}")
    return _Finfo(np.finfo(dt))


class _Iinfo:
    """Array API ``iinfo`` result with Python int scalar fields."""

    def __init__(self, info: np.iinfo) -> None:
        self._info = info
        self.bits = int(info.bits)
        self.min = int(info.min)
        self.max = int(info.max)
        self.dtype = np.dtype(info.dtype)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._info, name)


def iinfo(type_: object) -> _Iinfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt not in _ALL_INT_DTYPES:
        raise ValueError(f"iinfo requires an integer dtype, got {dt}")
    return _Iinfo(np.iinfo(dt))


def empty_like(x: Array, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    x = _as_gpu(x)
    return empty(x.shape, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


def zeros_like(x: Array, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    x = _as_gpu(x)
    return zeros(x.shape, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


def ones_like(x: Array, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    x = _as_gpu(x)
    return ones(x.shape, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


def full_like(x: Array, fill_value: object, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    x = _as_gpu(x)
    return full(x.shape, fill_value, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


# ---------------------------------------------------------------------------
# Prefix scans, diff, gradient, and trapezoidal integration (GPU scan engine)
# ---------------------------------------------------------------------------

_SCAN_TILE = 1024
_SCAN_OPS = {
    float32: {"add": "AddF32", "mul": "MulF32", "max": "MaxF32", "min": "MinF32"},
    float64: {"add": "AddF64", "mul": "MulF64", "max": "MaxF64", "min": "MinF64"},
    int32: {"add": "AddI32", "mul": "MulI32", "max": "MaxI32", "min": "MinI32"},
    bool_: {"max": "MaxBool", "min": "MinBool"},
}


def _scan_op_name(dtype: np.dtype, op: str) -> str:
    table = _SCAN_OPS.get(dtype)
    if table is None or op not in table:
        raise NotImplementedError(f"scan op {op!r} is not implemented for dtype {dtype}")
    return table[op]


def _scan_buffer(
    dev: Device,
    in_buf: Buffer,
    outer: int,
    length: int,
    inner: int,
    op_name: str,
    out_dtype: np.dtype,
) -> Buffer:
    ntiles = (length + _SCAN_TILE - 1) // _SCAN_TILE
    n_elem = outer * length * inner
    out_dtype = np.dtype(out_dtype)
    is_f64 = out_dtype == float64
    shader = "array/scan_f64.slang" if is_f64 else "array/scan.slang"
    bt_dtype = float64 if is_f64 else np.uint32
    out_buf = dev.buffer((builtins.max(1, n_elem),), out_dtype)
    bt_buf = dev.buffer((builtins.max(1, outer * ntiles * inner),), bt_dtype)
    push = struct.pack("<4I", outer, length, inner, ntiles)
    grid = (outer * inner * ntiles, 1, 1)
    kern = dev.cached_specialized_kernel(shader, entry="scan_tile", specialize=[op_name], optimize="high")
    kern.dispatch([in_buf, out_buf, bt_buf], grid, push=push)
    if ntiles == 1:
        return out_buf
    bt_scanned = _scan_buffer(dev, bt_buf, outer, ntiles, inner, op_name, bt_dtype)
    final_buf = dev.buffer((builtins.max(1, n_elem),), out_dtype)
    apply_kern = dev.cached_specialized_kernel(
        shader, entry="scan_apply_offset", specialize=[op_name], optimize="high"
    )
    apply_kern.dispatch([out_buf, final_buf, bt_scanned], grid, push=push)
    return final_buf


def _scan_insert_initial_f64(
    dev: Device,
    src_buf: Buffer,
    out_shape: Tuple[int, ...],
    outer: int,
    length: int,
    inner: int,
    op_name: str,
) -> Array:
    total = _prod(out_shape)
    out_buf = _alloc_out(dev, out_shape, float64)
    if total > 0:
        kern = dev.cached_specialized_kernel(
            "array/scan_f64.slang", entry="scan_insert_initial", specialize=[op_name], optimize="high"
        )
        kern.dispatch(
            [src_buf, out_buf, dev._dummy_buffer()],
            ((total + 255) // 256, 1, 1),
            push=struct.pack("<4I", outer, length, inner, 0),
        )
    return Array(out_buf, out_shape, dtype=float64)


def _scan_impl(
    x: Array,
    op: str,
    axis: Optional[int],
    out_dtype: np.dtype,
    *,
    include_initial: builtins.bool = False,
) -> Array:
    x = _as_gpu(x)
    dev = x.device
    out_dtype = np.dtype(out_dtype)
    if x.dtype == bool_ and op in ("add", "mul"):
        x = _cast(x, int32)
    if x.dtype not in _SCAN_OPS:
        raise NotImplementedError(f"scan {op!r} is not implemented for dtype {x.dtype}")
    op_name = _scan_op_name(x.dtype, op)
    if _is_64bit_dtype(x.dtype) or _is_64bit_dtype(out_dtype):
        if x.dtype != float64 or out_dtype != float64:
            raise NotImplementedError(f"scan {op!r} is not implemented for dtype {out_dtype}")
        _require_float64(dev, f"scan {op!r} for float64")

    if axis is None:
        n = x.size
        if n == 0:
            res = Array(_alloc_out(dev, (0,), out_dtype), (0,), dtype=out_dtype)
        else:
            raw = _scan_buffer(dev, x.buffer, 1, n, 1, op_name, _storage_dtype(out_dtype))
            res = Array(raw, (n,), dtype=out_dtype)
        if include_initial:
            if out_dtype == float64:
                res = _scan_insert_initial_f64(dev, res.buffer, (n + 1,), 1, n, 1, op_name)
            else:
                init = ones((1,), dtype=out_dtype, device=dev) if op == "mul" else zeros((1,), dtype=out_dtype, device=dev)
                res = concat([init, res], axis=0)
        return res

    ax = _normalize_axis(axis, x.ndim)
    if x.ndim == 0:
        raise ValueError("axis must be specified for 0-D arrays")
    outer = _prod(x.shape[:ax])
    length = x.shape[ax]
    inner = _prod(x.shape[ax + 1 :])
    if x.size == 0 or length == 0:
        res = Array(_alloc_out(dev, x.shape, out_dtype), x.shape, dtype=out_dtype)
    else:
        raw = _scan_buffer(dev, x.buffer, outer, length, inner, op_name, _storage_dtype(out_dtype))
        res = Array(raw, x.shape, dtype=out_dtype)
    if include_initial:
        new_shape = list(x.shape)
        new_shape[ax] = length + 1
        if out_dtype == float64:
            res = _scan_insert_initial_f64(dev, res.buffer, tuple(new_shape), outer, length, inner, op_name)
        else:
            init_shape = list(x.shape)
            init_shape[ax] = 1
            init = (
                ones(tuple(init_shape), dtype=out_dtype, device=dev)
                if op == "mul"
                else zeros(tuple(init_shape), dtype=out_dtype, device=dev)
            )
            res = concat([init, res], axis=ax)
    return res


def _host_cumulative_np(
    x: Array,
    op: str,
    axis: Optional[int],
    requested_dtype: Optional[np.dtype],
    include_initial: builtins.bool,
) -> Array:
    if op in ("add", "mul"):
        out_dt = requested_dtype if requested_dtype is not None else _accum_dtype(x.dtype, None)
        init_val: Any = 0 if op == "add" else 1
    else:
        out_dt = requested_dtype if requested_dtype is not None else x.dtype
        init_val = None
    arr = np.asarray(x.to_numpy(), dtype=out_dt)
    if axis is None:
        flat = arr.reshape((-1,))
        if op == "add":
            res = np.cumsum(flat, dtype=out_dt)
        elif op == "mul":
            res = np.cumprod(flat, dtype=out_dt)
        elif op == "max":
            res = np.maximum.accumulate(flat) if flat.size else flat.copy()
        else:
            res = np.minimum.accumulate(flat) if flat.size else flat.copy()
        if include_initial:
            res = np.concatenate([np.asarray([init_val if init_val is not None else 0], dtype=out_dt), res])
        return _array_from_numpy(res, out_dt, x.device)
    ax = _normalize_axis(axis, arr.ndim)
    if op == "add":
        res = np.cumsum(arr, axis=ax, dtype=out_dt)
    elif op == "mul":
        res = np.cumprod(arr, axis=ax, dtype=out_dt)
    elif op == "max":
        res = np.maximum.accumulate(arr, axis=ax) if arr.shape[ax] else arr.copy()
    else:
        res = np.minimum.accumulate(arr, axis=ax) if arr.shape[ax] else arr.copy()
    if include_initial:
        init_shape = list(res.shape)
        init_shape[ax] = 1
        init = np.full(tuple(init_shape), init_val if init_val is not None else 0, dtype=out_dt)
        res = np.concatenate([init, res], axis=ax)
    return _array_from_numpy(res, out_dt, x.device)


def cumsum(
    x: Array,
    axis: Optional[int] = None,
    dtype: Optional[object] = None,
    *,
    include_initial: builtins.bool = False,
) -> Array:
    x = _as_gpu(x)
    requested_dtype = _normalize_dtype(dtype) if dtype is not None else None
    if requested_dtype is not None and requested_dtype != x.dtype:
        x = _cast(x, requested_dtype)
    if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype) or (requested_dtype is not None and (_is_host_int_dtype(requested_dtype) or _is_complex_dtype(requested_dtype))):
        return _host_cumulative_np(x, "add", axis, requested_dtype, include_initial)
    if requested_dtype is not None:
        out_dt = requested_dtype
    else:
        out_dt = float64 if x.dtype == float64 else (float32 if x.dtype == float32 else int32)
    if x.dtype not in (float32, int32, bool_, float64):
        raise NotImplementedError(f"cumsum is not implemented for dtype {x.dtype}")
    if requested_dtype is not None and out_dt not in (float32, int32, float64):
        raise NotImplementedError(f"cumsum dtype {out_dt} is not supported")
    return _scan_impl(x, "add", axis, out_dt, include_initial=include_initial)


def cumprod(
    x: Array,
    axis: Optional[int] = None,
    dtype: Optional[object] = None,
    *,
    include_initial: builtins.bool = False,
) -> Array:
    x = _as_gpu(x)
    requested_dtype = _normalize_dtype(dtype) if dtype is not None else None
    if requested_dtype is not None and requested_dtype != x.dtype:
        x = _cast(x, requested_dtype)
    if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype) or (requested_dtype is not None and (_is_host_int_dtype(requested_dtype) or _is_complex_dtype(requested_dtype))):
        return _host_cumulative_np(x, "mul", axis, requested_dtype, include_initial)
    if requested_dtype is not None:
        out_dt = requested_dtype
    else:
        out_dt = float64 if x.dtype == float64 else (float32 if x.dtype == float32 else int32)
    if x.dtype not in (float32, int32, bool_, float64):
        raise NotImplementedError(f"cumprod is not implemented for dtype {x.dtype}")
    if requested_dtype is not None and out_dt not in (float32, int32, float64):
        raise NotImplementedError(f"cumprod dtype {out_dt} is not supported")
    return _scan_impl(x, "mul", axis, out_dt, include_initial=include_initial)


def _cum_extremum(
    x: Array,
    op: str,
    axis: Optional[int],
    dtype: Optional[object],
    include_initial: builtins.bool,
) -> Array:
    x = _as_gpu(x)
    requested_dtype = _normalize_dtype(dtype) if dtype is not None else None
    if requested_dtype is not None and requested_dtype != x.dtype:
        x = _cast(x, requested_dtype)
    if _is_host_int_dtype(x.dtype) or (requested_dtype is not None and _is_host_int_dtype(requested_dtype)):
        return _host_cumulative_np(x, op, axis, requested_dtype, include_initial)
    if requested_dtype is not None:
        out_dt = requested_dtype
    else:
        out_dt = x.dtype
    if x.dtype not in (float32, int32, bool_, float64):
        raise NotImplementedError(f"cum{op} is not implemented for dtype {x.dtype}")
    return _scan_impl(x, op, axis, out_dt, include_initial=include_initial)


def cummax(
    x: Array,
    axis: Optional[int] = None,
    dtype: Optional[object] = None,
    *,
    include_initial: builtins.bool = False,
) -> Array:
    return _cum_extremum(x, "max", axis, dtype, include_initial)


def cummin(
    x: Array,
    axis: Optional[int] = None,
    dtype: Optional[object] = None,
    *,
    include_initial: builtins.bool = False,
) -> Array:
    return _cum_extremum(x, "min", axis, dtype, include_initial)


def _axis_slice(arr: Array, axis: int, sl: slice) -> Array:
    key = [slice(None)] * arr.ndim
    key[axis] = sl
    return arr[tuple(key)]


def _vec_along_axis(vec: Array, ndim: int, axis: int) -> Array:
    shape = [1] * ndim
    shape[axis] = vec.shape[0]
    return vec.reshape(tuple(shape))


def diff(
    a,
    n: int = 1,
    axis: Optional[int] = -1,
    prepend=_NO_VALUE,
    append=_NO_VALUE,
) -> Array:
    x = _as_gpu(a)
    n = int(n)
    if n < 0:
        raise ValueError("order must be non-negative but got negative value")
    if n == 0:
        return copy(x)
    if _is_host_int_dtype(x.dtype):
        kwargs: Dict[str, Any] = {}
        if prepend is not _NO_VALUE:
            kwargs["prepend"] = prepend.to_numpy() if isinstance(prepend, Array) else prepend
        if append is not _NO_VALUE:
            kwargs["append"] = append.to_numpy() if isinstance(append, Array) else append
        res = np.diff(x.to_numpy(), n=n, axis=axis, **kwargs)
        return _array_from_numpy(res, x.dtype, x.device)
    if x.dtype not in (float32, float64, int32, complex64, complex128):
        if x.dtype == bool_:
            raise TypeError("diff is not supported for boolean arrays")
        raise NotImplementedError(f"diff is not implemented for dtype {x.dtype}")
    if x.dtype == float64:
        _require_float64(x.device, "float64 diff")
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 diff")
    if axis is None:
        x = x.reshape((x.size,))
        ax = 0
    else:
        ax = _normalize_axis(axis, x.ndim)
    dev = x.device

    if prepend is not _NO_VALUE or append is not _NO_VALUE:
        def pad_piece(v: Any) -> Array:
            is_arr = isinstance(v, Array) or np.ndim(v) > 0
            if is_arr:
                va = _as_gpu(v, device=dev)
                if va.dtype != x.dtype:
                    va = _cast(va, x.dtype)
                if va.size == 1:
                    shp = list(x.shape)
                    shp[ax] = 1
                    return broadcast_to(va.reshape((1,) * x.ndim), tuple(shp))
                return va
            shp = list(x.shape)
            shp[ax] = 1
            return full(tuple(shp), v, dtype=x.dtype, device=dev)

        pieces = []
        if prepend is not _NO_VALUE:
            pieces.append(pad_piece(prepend))
        pieces.append(x)
        if append is not _NO_VALUE:
            pieces.append(pad_piece(append))
        x = concat(pieces, axis=ax)

    for _ in range(n):
        length = x.shape[ax]
        if length <= 1:
            shp = list(x.shape)
            shp[ax] = 0
            return Array(_alloc_out(dev, tuple(shp), x.dtype), tuple(shp), dtype=x.dtype)
        hi = _axis_slice(x, ax, slice(1, None))
        lo = _axis_slice(x, ax, slice(None, -1))
        x = hi - lo
    return x


def _gradient_axis(
    f: Array,
    ax: int,
    spacing: Any,
    edge_order: int,
    dev: Device,
) -> Array:
    n = f.shape[ax]
    if n < 2:
        raise ValueError("Shape of array too small to calculate a numerical gradient, at least 2 elements needed")
    if edge_order == 2 and n < 3:
        raise ValueError("Shape of array too small to calculate a numerical gradient with edge_order=2")
    ndim = f.ndim
    use_uniform = isinstance(spacing, (int, float, np.integer, np.floating))
    if use_uniform:
        h = float(spacing)
        if h == 0.0:
            raise ValueError("distances must be nonzero")
        if edge_order == 2:
            f0 = _axis_slice(f, ax, slice(0, 1))
            f1 = _axis_slice(f, ax, slice(1, 2))
            f2 = _axis_slice(f, ax, slice(2, 3))
            first = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
            fl = _axis_slice(f, ax, slice(n - 1, n))
            fp1 = _axis_slice(f, ax, slice(n - 2, n - 1))
            fp2 = _axis_slice(f, ax, slice(n - 3, n - 2))
            last = (3.0 * fl - 4.0 * fp1 + fp2) / (2.0 * h)
        else:
            first = (_axis_slice(f, ax, slice(1, 2)) - _axis_slice(f, ax, slice(0, 1))) / h
            last = (_axis_slice(f, ax, slice(n - 1, n)) - _axis_slice(f, ax, slice(n - 2, n - 1))) / h
        if n == 2:
            return concat([first, last], axis=ax)
        interior = (_axis_slice(f, ax, slice(2, None)) - _axis_slice(f, ax, slice(None, -2))) / (2.0 * h)
        return concat([first, interior, last], axis=ax)

    dt = f.dtype
    coords = _as_gpu(spacing, device=dev)
    if coords.ndim != 1 or coords.shape[0] != n:
        raise ValueError("distances must be 1D with length matching the gradient axis")
    if coords.dtype != dt:
        coords = _cast(coords, dt)
    h = diff(coords, n=1)
    if edge_order == 2:
        x0 = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(0, 1)), dt), ndim, ax)
        x1 = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(1, 2)), dt), ndim, ax)
        x2 = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(2, 3)), dt), ndim, ax)
        h0v = x1 - x0
        h1v = x2 - x1
        f0 = _axis_slice(f, ax, slice(0, 1))
        f1 = _axis_slice(f, ax, slice(1, 2))
        f2 = _axis_slice(f, ax, slice(2, 3))
        first = (
            -(2.0 * h0v + h1v) / (h0v * (h0v + h1v)) * f0
            + (h0v + h1v) / (h0v * h1v) * f1
            - h0v / (h1v * (h0v + h1v)) * f2
        )
        xm2 = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(n - 3, n - 2)), dt), ndim, ax)
        xm1 = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(n - 2, n - 1)), dt), ndim, ax)
        xl = _vec_along_axis(_cast(_axis_slice(coords, 0, slice(n - 1, n)), dt), ndim, ax)
        bvec = xm1 - xm2
        avec = xl - xm1
        fm2 = _axis_slice(f, ax, slice(n - 3, n - 2))
        fm1 = _axis_slice(f, ax, slice(n - 2, n - 1))
        fl = _axis_slice(f, ax, slice(n - 1, n))
        last = (
            avec / (bvec * (avec + bvec)) * fm2
            - (avec + bvec) / (avec * bvec) * fm1
            + (2.0 * avec + bvec) / (avec * (avec + bvec)) * fl
        )
    else:
        dx0 = _vec_along_axis(_cast(_axis_slice(h, 0, slice(0, 1)), dt), ndim, ax)
        dxl = _vec_along_axis(_cast(_axis_slice(h, 0, slice(n - 2, n - 1)), dt), ndim, ax)
        first = (_axis_slice(f, ax, slice(1, 2)) - _axis_slice(f, ax, slice(0, 1))) / dx0
        last = (_axis_slice(f, ax, slice(n - 1, n)) - _axis_slice(f, ax, slice(n - 2, n - 1))) / dxl
    if n == 2:
        return concat([first, last], axis=ax)
    # Nonuniform interior: exact NumPy three-point formula (2nd-order accurate).
    dx1 = _vec_along_axis(_cast(_axis_slice(h, 0, slice(None, -1)), dt), ndim, ax)
    dx2 = _vec_along_axis(_cast(_axis_slice(h, 0, slice(1, None)), dt), ndim, ax)
    ca = -dx2 / (dx1 * (dx1 + dx2))
    cb = (dx2 - dx1) / (dx1 * dx2)
    cc = dx1 / (dx2 * (dx1 + dx2))
    interior = (
        ca * _axis_slice(f, ax, slice(None, -2))
        + cb * _axis_slice(f, ax, slice(1, -1))
        + cc * _axis_slice(f, ax, slice(2, None))
    )
    return concat([first, interior, last], axis=ax)


def gradient(f, *varargs, axis: Any = None, edge_order: int = 1) -> Any:
    f = _as_gpu(f)
    if f.dtype not in (float32, float64, int32, bool_) and not _is_host_int_dtype(f.dtype):
        raise NotImplementedError(f"gradient is not implemented for dtype {f.dtype}")
    if edge_order not in (1, 2):
        raise ValueError("'edge_order' must be 1 or 2")
    ndim = f.ndim
    if ndim == 0:
        raise ValueError("Shape of array too small to calculate a numerical gradient")
    if axis is None:
        axes = tuple(range(ndim))
    elif isinstance(axis, (int, np.integer)):
        axes = (_normalize_axis(int(axis), ndim),)
    else:
        axes = tuple(_normalize_axis(int(a), ndim) for a in axis)
    naxes = len(axes)
    if len(varargs) == 0:
        spacings = [1.0] * naxes
    elif len(varargs) == 1 and naxes > 1 and np.ndim(varargs[0]) == 0:
        spacings = [varargs[0]] * naxes
    elif len(varargs) == naxes:
        spacings = list(varargs)
    elif len(varargs) == 1 and naxes == 1:
        spacings = [varargs[0]]
    else:
        raise ValueError("Number of varargs must match number of axes or be a single scalar")
    has_f64_spacing = builtins.any(isinstance(s, Array) and s.dtype == float64 for s in spacings)
    work_dtype = float64 if (f.dtype == float64 or has_f64_spacing) else float32
    if work_dtype == float64:
        _require_float64(f.device, "float64 gradient")
    if f.dtype != work_dtype:
        f = _cast(f, work_dtype)
    dev = f.device
    results = [_gradient_axis(f, axes[i], spacings[i], int(edge_order), dev) for i in range(naxes)]
    if naxes == 1:
        return results[0]
    return results


def trapezoid(y, x=None, dx: float = 1.0, axis: int = -1) -> Array:
    y = _as_gpu(y)
    if y.dtype not in (float32, float64, int32, bool_) and not _is_host_int_dtype(y.dtype):
        raise NotImplementedError(f"trapezoid is not implemented for dtype {y.dtype}")
    work_dtype = float64 if (y.dtype == float64 or (isinstance(x, Array) and x.dtype == float64)) else float32
    if work_dtype == float64:
        _require_float64(y.device, "float64 trapezoid")
    if y.dtype != work_dtype:
        y = _cast(y, work_dtype)
    ax = _normalize_axis(axis, y.ndim)
    n = y.shape[ax]
    dev = y.device
    if n == 0:
        out_shape = y.shape[:ax] + y.shape[ax + 1 :]
        return zeros(out_shape, dtype=work_dtype, device=dev)
    ym = moveaxis(y, ax, -1)
    lo = _axis_slice(ym, ym.ndim - 1, slice(None, -1))
    hi = _axis_slice(ym, ym.ndim - 1, slice(1, None))
    avg = (lo + hi) * 0.5
    if x is None:
        seg = avg * float(dx)
    else:
        xa = _as_gpu(x, device=dev)
        if xa.ndim != 1 or xa.shape[0] != n:
            raise ValueError("x must be 1D with length matching the integration axis")
        if xa.dtype != work_dtype:
            xa = _cast(xa, work_dtype)
        dxa = diff(xa, n=1)
        # Broadcast (n-1,) along last axis of moved y.
        seg = avg * dxa.reshape(tuple([1] * (ym.ndim - 1) + [n - 1]))
    return sum(seg, axis=-1)


def cumulative_trapezoid(
    y,
    x=None,
    dx: float = 1.0,
    axis: int = -1,
    initial: Optional[float] = None,
) -> Array:
    y = _as_gpu(y)
    if y.dtype not in (float32, float64, int32, bool_) and not _is_host_int_dtype(y.dtype):
        raise NotImplementedError(f"cumulative_trapezoid is not implemented for dtype {y.dtype}")
    work_dtype = float64 if (y.dtype == float64 or (isinstance(x, Array) and x.dtype == float64)) else float32
    if work_dtype == float64:
        _require_float64(y.device, "float64 cumulative_trapezoid")
    if y.dtype != work_dtype:
        y = _cast(y, work_dtype)
    ax = _normalize_axis(axis, y.ndim)
    n = y.shape[ax]
    dev = y.device
    ym = moveaxis(y, ax, -1)
    lo = _axis_slice(ym, ym.ndim - 1, slice(None, -1))
    hi = _axis_slice(ym, ym.ndim - 1, slice(1, None))
    avg = (lo + hi) * 0.5
    if x is None:
        seg = avg * float(dx)
    else:
        xa = _as_gpu(x, device=dev)
        if xa.ndim != 1 or xa.shape[0] != n:
            raise ValueError("x must be 1D with length matching the integration axis")
        if xa.dtype != work_dtype:
            xa = _cast(xa, work_dtype)
        dxa = diff(xa, n=1)
        seg = avg * dxa.reshape(tuple([1] * (ym.ndim - 1) + [n - 1]))
    res = cumsum(seg, axis=-1) if n >= 1 else seg
    if initial is not None:
        init_shape = list(res.shape)
        init_shape[-1] = 1
        init_arr = full(tuple(init_shape), initial, dtype=work_dtype, device=dev)
        res = concat([init_arr, res], axis=-1)
    if ax != y.ndim - 1:
        res = moveaxis(res, -1, ax)
    return res


# ---------------------------------------------------------------------------
# GPU sort / select / rank / quantile / searchsorted / bincount / histogram
# ---------------------------------------------------------------------------

_KEY_MAPS = {float32: "KeyF32", int32: "KeyI32", bool_: "KeyBool"}
_KEY_MAPS_EQ = {float32: "KeyF32Eq", int32: "KeyI32", bool_: "KeyBool"}
_KEY_MAPS_64 = {float64: "KeyF64"}
_KEY_MAPS_EQ_64 = {float64: "KeyF64Eq"}
_QUANTILE_METHODS = {"linear": 0, "lower": 1, "higher": 2, "midpoint": 3, "nearest": 4}
_RANK_METHODS = {"average": 0, "min": 1, "max": 2, "ordinal": 3, "dense": 4}

UniqueCountsResult = collections.namedtuple("UniqueCountsResult", ["values", "counts"])
UniqueInverseResult = collections.namedtuple("UniqueInverseResult", ["values", "inverse_indices"])
UniqueAllResult = collections.namedtuple(
    "UniqueAllResult", ["values", "indices", "inverse_indices", "counts"]
)


def _key_map_name(dtype: np.dtype, *, equality: builtins.bool = False) -> str:
    if dtype == float64:
        return "KeyF64Eq" if equality else "KeyF64"
    table = _KEY_MAPS_EQ if equality else _KEY_MAPS
    name = table.get(dtype)
    if name is None:
        raise NotImplementedError(f"sorting/search is not implemented for dtype {dtype}")
    return name


def _pack_ops_pc(
    *,
    n: int = 0,
    rows: int = 0,
    row_len: int = 0,
    method: int = 0,
    side: int = 0,
    use_counts: int = 0,
    weighted: int = 0,
    bins: int = 0,
    omit_nan: int = 0,
    q: float = 0.0,
    lo: float = 0.0,
    hi: float = 0.0,
) -> bytes:
    return struct.pack(
        "<9I3f",
        int(n),
        int(rows),
        int(row_len),
        int(method),
        int(side),
        int(use_counts),
        int(weighted),
        int(bins),
        int(omit_nan),
        float(q),
        float(lo),
        float(hi),
    )


def _ops_dispatch(
    dev: Device,
    entry: str,
    specialize: Sequence[str],
    bufs: Sequence[Optional[Buffer]],
    threads: int,
    pc: bytes,
) -> None:
    if threads <= 0:
        return
    dummy = dev._dummy_buffer()
    full = [b if b is not None else dummy for b in bufs]
    while len(full) < 4:
        full.append(dummy)
    kern = dev.cached_specialized_kernel(
        "array/sort_ops.slang", entry=entry, specialize=tuple(specialize), optimize="high"
    )
    grid = ((int(threads) + 255) // 256, 1, 1)
    kern.dispatch(full[:4], grid, push=pc)


def _ops_dispatch_64(
    dev: Device,
    entry: str,
    bufs: Sequence[Optional[Buffer]],
    threads: int,
    pc: bytes,
) -> None:
    if threads <= 0:
        return
    dummy = dev._dummy_buffer()
    full = [b if b is not None else dummy for b in bufs]
    while len(full) < 4:
        full.append(dummy)
    kern = dev.cached_specialized_kernel(
        "array/sort_ops_f64.slang", entry=entry, specialize=(), optimize="high"
    )
    grid = ((int(threads) + 255) // 256, 1, 1)
    kern.dispatch(full[:4], grid, push=pc)


def _rank_ops_dispatch_64(
    dev: Device,
    entry: str,
    bufs: Sequence[Optional[Buffer]],
    threads: int,
    *,
    n: int = 0,
    rows: int = 0,
    row_len: int = 0,
    method: int = 0,
    side: int = 0,
    omit_nan: int = 0,
) -> None:
    if threads <= 0:
        return
    dummy = dev._dummy_buffer()
    full = [b if b is not None else dummy for b in bufs]
    while len(full) < 4:
        full.append(dummy)
    kern = dev.cached_kernel("array/rank_ops_f64.slang", entry=entry, num_buffers=4, push_bytes=32)
    push = struct.pack(
        "<8I",
        int(n),
        int(rows),
        int(row_len),
        int(method),
        int(side),
        int(omit_nan),
        0,
        0,
    )
    grid = ((int(threads) + 255) // 256, 1, 1)
    kern.dispatch(full[:4], grid, push=push)


def _sort_2d(
    x2: Array,
    *,
    carry_indices: builtins.bool,
    want_values: builtins.bool = True,
    equality_keys: builtins.bool = False,
) -> Tuple[Optional[Array], Optional[Array]]:
    """Sort each contiguous row of a logical ``(rows, L)`` view into fresh buffers."""
    dev = x2.device
    rows, L = (int(x2.shape[0]), int(x2.shape[1])) if x2.ndim == 2 else (1, x2.size)
    total = rows * L
    is_f64 = x2.dtype == float64
    if is_f64:
        _require_float64(dev, "float64 sort")
    key = _key_map_name(x2.dtype, equality=equality_keys)
    if total == 0:
        vals = Array(_alloc_out(dev, x2.shape, x2.dtype), x2.shape, dtype=x2.dtype) if want_values else None
        idxs = Array(_alloc_out(dev, x2.shape, int32), x2.shape, dtype=int32) if carry_indices else None
        return vals, idxs

    if L <= _SCAN_TILE:
        dummy = dev._dummy_buffer()
        keys_out_buf = _alloc_out(dev, x2.shape, x2.dtype)
        vals_out_buf = _alloc_out(dev, x2.shape, int32) if carry_indices else dummy
        bitonic_shader = "array/sort_bitonic_f64.slang" if is_f64 else "array/sort_bitonic.slang"
        kern = dev.cached_specialized_kernel(
            bitonic_shader,
            entry="bitonic_rows",
            specialize=[key, "1" if carry_indices else "0"],
            optimize="high",
        )
        kern.dispatch(
            [x2.buffer, dummy, keys_out_buf, vals_out_buf],
            (rows, 1, 1),
            push=struct.pack("<4I", L, rows, 0, 0),
        )
        vals = Array(keys_out_buf, x2.shape, dtype=x2.dtype) if want_values else None
        idxs = Array(vals_out_buf, x2.shape, dtype=int32) if carry_indices else None
        return vals, idxs

    if is_f64:
        dummy = dev._dummy_buffer()
        k0 = dev.buffer((total,), np.float64)
        k1 = dev.buffer((total,), np.float64)
        map_kern = dev.cached_specialized_kernel(
            "array/sort_f64.slang", entry="map_keys_f64", specialize=[key], optimize="high"
        )
        map_kern.dispatch(
            [x2.buffer, dummy, dummy, k0, dummy],
            ((total + 255) // 256, 1, 1),
            push=struct.pack("<4I", total, 0, 0, 0),
        )
        if carry_indices:
            v0 = dev.buffer((total,), np.int32)
            v1 = dev.buffer((total,), np.int32)
            _ops_dispatch(
                dev, "init_iota", [], [None, None, None, v0], total, _pack_ops_pc(n=total, row_len=L)
            )
        else:
            v0 = v1 = dummy

        blocks = (L + 255) // 256
        total_blocks = rows * blocks
        hist_kern = dev.cached_specialized_kernel(
            "array/sort_radix_f64_hist.slang", entry="radix_hist", specialize=(), optimize="high"
        )
        scatter_kern = dev.cached_specialized_kernel(
            "array/sort_f64.slang",
            entry="radix_scatter",
            specialize=[key, "1" if carry_indices else "0"],
            optimize="high",
        )
        cur_k, nxt_k = k0, k1
        cur_v, nxt_v = v0, v1
        keep: list[Any] = []
        for p in range(16):
            shift = p * 4
            hist = dev.buffer((total_blocks * 16,), np.uint32)
            hist_kern.dispatch(
                [cur_k, dummy, dummy, hist, dummy],
                (total_blocks, 1, 1),
                push=struct.pack("<4I", L, blocks, shift, 0),
            )
            prefix = _scan_buffer(dev, hist, rows, blocks, 16, "AddI32", np.uint32)
            unmap = 1 if p == 15 else 0
            scatter_kern.dispatch(
                [cur_k, cur_v, prefix, nxt_k, nxt_v],
                (total_blocks, 1, 1),
                push=struct.pack("<4I", L, blocks, shift, unmap),
            )
            keep.extend((hist, prefix))
            cur_k, nxt_k = nxt_k, cur_k
            if carry_indices:
                cur_v, nxt_v = nxt_v, cur_v

        vals = Array(cur_k, x2.shape, dtype=x2.dtype) if want_values else None
        idxs = Array(cur_v, x2.shape, dtype=int32) if carry_indices else None
        return vals, idxs

    dummy = dev._dummy_buffer()
    sd = _storage_dtype(x2.dtype)
    k0 = dev.buffer((total,), sd)
    k1 = dev.buffer((total,), sd)
    _ops_dispatch(dev, "map_keys", [key], [x2.buffer, None, None, k0], total, _pack_ops_pc(n=total))
    if carry_indices:
        v0 = dev.buffer((total,), np.int32)
        v1 = dev.buffer((total,), np.int32)
        _ops_dispatch(
            dev, "init_iota", [], [None, None, None, v0], total, _pack_ops_pc(n=total, row_len=L)
        )
    else:
        v0 = v1 = dummy

    blocks = (L + 255) // 256
    total_blocks = rows * blocks
    hist_kern = dev.cached_specialized_kernel(
        "array/sort_radix.slang", entry="radix_hist", specialize=(), optimize="high"
    )
    scatter_kern = dev.cached_specialized_kernel(
        "array/sort_radix.slang",
        entry="radix_scatter",
        specialize=[key, "1" if carry_indices else "0"],
        optimize="high",
    )
    cur_k, nxt_k = k0, k1
    cur_v, nxt_v = v0, v1
    keep: list[Any] = []
    for p in range(8):
        shift = p * 4
        hist = dev.buffer((total_blocks * 16,), np.uint32)
        hist_kern.dispatch(
            [cur_k, dummy, dummy, hist, dummy],
            (total_blocks, 1, 1),
            push=struct.pack("<4I", L, blocks, shift, 0),
        )
        prefix = _scan_buffer(dev, hist, rows, blocks, 16, "AddI32", np.uint32)
        unmap = 1 if p == 7 else 0
        scatter_kern.dispatch(
            [cur_k, cur_v, prefix, nxt_k, nxt_v],
            (total_blocks, 1, 1),
            push=struct.pack("<4I", L, blocks, shift, unmap),
        )
        keep.extend((hist, prefix))
        cur_k, nxt_k = nxt_k, cur_k
        if carry_indices:
            cur_v, nxt_v = nxt_v, cur_v

    vals = Array(cur_k, x2.shape, dtype=x2.dtype) if want_values else None
    idxs = Array(cur_v, x2.shape, dtype=int32) if carry_indices else None
    return vals, idxs


def _sort_axis_core(
    x: Array, axis: Optional[int], *, carry_indices: builtins.bool, want_values: builtins.bool = True
) -> Tuple[Optional[Array], Optional[Array]]:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        if axis is None:
            flat = arr.reshape((-1,))
            vals_np = np.sort(flat, kind="stable") if want_values else None
            idx_np = np.argsort(flat, kind="stable") if carry_indices else None
            vals = _array_from_numpy(vals_np, x.dtype, x.device) if vals_np is not None else None
            idxs = _array_from_numpy(idx_np, int32, x.device) if idx_np is not None else None
            return vals, idxs
        ax = _normalize_axis(axis, x.ndim)
        vals_np = np.sort(arr, axis=ax, kind="stable") if want_values else None
        idx_np = np.argsort(arr, axis=ax, kind="stable") if carry_indices else None
        vals = _array_from_numpy(vals_np, x.dtype, x.device) if vals_np is not None else None
        idxs = _array_from_numpy(idx_np, int32, x.device) if idx_np is not None else None
        return vals, idxs
    if x.dtype not in _KEY_MAPS and x.dtype != float64:
        raise NotImplementedError(f"sorting is not implemented for dtype {x.dtype}")
    if x.dtype == float64:
        _require_float64(x.device, "float64 sort")
    if axis is None:
        if x.size == 0:
            vals = Array(_alloc_out(x.device, (0,), x.dtype), (0,), dtype=x.dtype) if want_values else None
            idxs = Array(_alloc_out(x.device, (0,), int32), (0,), dtype=int32) if carry_indices else None
            return vals, idxs
        vals2, idxs2 = _sort_2d(x.reshape((1, x.size)), carry_indices=carry_indices, want_values=want_values)
        vals = vals2.reshape((x.size,)) if vals2 is not None else None
        idxs = idxs2.reshape((x.size,)) if idxs2 is not None else None
        return vals, idxs

    ax = _normalize_axis(axis, x.ndim)
    if x.size == 0:
        vals = Array(_alloc_out(x.device, x.shape, x.dtype), x.shape, dtype=x.dtype) if want_values else None
        idxs = Array(_alloc_out(x.device, x.shape, int32), x.shape, dtype=int32) if carry_indices else None
        return vals, idxs
    L = x.shape[ax]
    rows = x.size // L
    permuted = x
    inv: Optional[Tuple[int, ...]] = None
    if ax != x.ndim - 1:
        order = tuple(i for i in range(x.ndim) if i != ax) + (ax,)
        permuted = permute_dims(x, order)
        inv_list = [0] * x.ndim
        for new_pos, old_ax in enumerate(order):
            inv_list[old_ax] = new_pos
        inv = tuple(inv_list)
    x2 = permuted.reshape((rows, L))
    vals2, idxs2 = _sort_2d(x2, carry_indices=carry_indices, want_values=want_values)

    def restore(a: Optional[Array]) -> Optional[Array]:
        if a is None:
            return None
        a = a.reshape(permuted.shape)
        if inv is not None:
            a = permute_dims(a, inv)
        return a

    return restore(vals2), restore(idxs2)


def sort(x: Array, axis: Optional[int] = -1, *, descending: builtins.bool = False, stable: builtins.bool = True) -> Array:
    """GPU sort along ``axis`` (flattened for ``axis=None``); stable on ties."""
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        kind = "stable" if stable else "quicksort"
        key = np.invert(arr) if descending else arr
        res = np.sort(key, axis=axis, kind=kind)
        if descending:
            res = np.invert(res)
        return _array_from_numpy(res, x.dtype, x.device)
    vals, _ = _sort_axis_core(x, axis, carry_indices=False, want_values=True)
    assert vals is not None
    if descending:
        vals = flip(vals, axis=0 if axis is None else _normalize_axis(axis, x.ndim))
    return vals


def argsort(
    x: Array, axis: Optional[int] = -1, *, descending: builtins.bool = False, stable: builtins.bool = True
) -> Array:
    """GPU argsort along ``axis`` (flattened for ``axis=None``); stable on ties."""
    x = _as_gpu(x)
    if descending and stable:
        # Reversing an ascending order flips equal-element groups; instead sort
        # by an order-reversing key so equal elements preserve original order.
        if _is_host_int_dtype(x.dtype):
            arr = x.to_numpy()
            idx_np = np.argsort(np.invert(arr), axis=axis, kind="stable")
            return _array_from_numpy(idx_np, int32, x.device)
        if x.dtype in (float32, float64):
            key = negative(x)
            _, idxs = _sort_axis_core(key, axis, carry_indices=True, want_values=False)
            assert idxs is not None
            return idxs
        if x.dtype in (int32, bool_):
            key = bitwise_invert(x)
            _, idxs = _sort_axis_core(key, axis, carry_indices=True, want_values=False)
            assert idxs is not None
            return idxs
        arr = x.to_numpy()
        key = -arr if np.issubdtype(arr.dtype, np.floating) else np.invert(arr)
        idx_np = np.argsort(key, axis=axis, kind="stable")
        return _array_from_numpy(idx_np, int32, x.device)
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        kind = "stable" if stable else "quicksort"
        key = np.invert(arr) if descending else arr
        idx_np = np.argsort(key, axis=axis, kind=kind)
        return _array_from_numpy(idx_np, int32, x.device)
    _, idxs = _sort_axis_core(x, axis, carry_indices=True, want_values=False)
    assert idxs is not None
    if descending:
        idxs = flip(idxs, axis=0 if axis is None else _normalize_axis(axis, x.ndim))
    return idxs


def _validate_kth(kth: Any, n: int) -> None:
    if n == 0:
        return
    seq = [kth] if isinstance(kth, (int, np.integer)) else list(kth)
    for k in seq:
        kk = int(k)
        if kk < 0:
            kk += n
        if kk < 0 or kk >= n:
            raise ValueError(f"kth(={int(k)}) out of bounds ({n})")


def partition(a: Array, kth: Any, axis: Optional[int] = -1, kind: str = "introselect", order: Any = None) -> Array:
    x = _as_gpu(a)
    if order is not None:
        raise NotImplementedError("structured partition order is not supported")
    if axis is None:
        n = x.size
    else:
        n = x.shape[_normalize_axis(axis, x.ndim)]
    _validate_kth(kth, n)
    return sort(x, axis=axis)


def argpartition(a: Array, kth: Any, axis: Optional[int] = -1, kind: str = "introselect", order: Any = None) -> Array:
    x = _as_gpu(a)
    if order is not None:
        raise NotImplementedError("structured argpartition order is not supported")
    if axis is None:
        n = x.size
    else:
        n = x.shape[_normalize_axis(axis, x.ndim)]
    _validate_kth(kth, n)
    return argsort(x, axis=axis)


def topk(
    a: Array, k: int, axis: int = -1, largest: builtins.bool = True, sorted: builtins.bool = True
) -> Tuple[Array, Array]:
    """Return ``(values, indices)`` of the ``k`` largest/smallest elements along ``axis``."""
    x = _as_gpu(a)
    ax = _normalize_axis(axis, x.ndim)
    L = x.shape[ax]
    k = int(k)
    if k < 0 or k > L:
        raise ValueError(f"k ({k}) must be between 0 and axis length ({L})")
    vals, idxs = _sort_axis_core(x, ax, carry_indices=True, want_values=True)
    assert vals is not None and idxs is not None
    if largest:
        start, stop = L - k, L
    else:
        start, stop = 0, k
    vals = _axis_slice(vals, ax, slice(start, stop))
    idxs = _axis_slice(idxs, ax, slice(start, stop))
    if largest and k > 1:
        vals = flip(vals, axis=ax)
        idxs = flip(idxs, axis=ax)
    return vals, idxs


def isin(
    element: Any,
    test_elements: Any,
    *,
    assume_unique: builtins.bool = False,
    invert: builtins.bool = False,
    kind: Optional[str] = None,
) -> Array:
    """GPU ``np.isin``: test whether each element of ``element`` is in ``test_elements``."""
    dev = _peer_device(element, test_elements)
    el = _as_gpu(element, device=dev)
    te = _as_gpu(test_elements, device=dev)
    common = _promote(el.dtype, te.dtype)
    if _is_host_int_dtype(el.dtype) or _is_host_int_dtype(te.dtype) or _is_host_int_dtype(common):
        el_np = np.asarray(el.to_numpy(), dtype=common)
        te_np = np.asarray(te.to_numpy(), dtype=common)
        res = np.isin(
            el_np,
            te_np,
            assume_unique=assume_unique,
            invert=invert,
        )
        return _array_from_numpy(res, bool_, dev)
    if (el.dtype not in _KEY_MAPS and el.dtype != float64) or (te.dtype not in _KEY_MAPS and te.dtype != float64):
        raise NotImplementedError(f"isin is not implemented for dtype {common}")
    if common not in (float32, int32, bool_, float64):
        raise NotImplementedError(f"isin is not implemented for dtype {common}")
    if common == float64:
        _require_float64(dev, "float64 isin")
    el = _cast(el, common) if el.dtype != common else el
    te = _cast(te, common) if te.dtype != common else te
    out_shape = el.shape
    if te.size == 0 or el.size == 0:
        result = zeros(out_shape, dtype=bool_, device=dev)
    else:
        # Sorting test_elements directly (without unique) avoids a data-dependent
        # unique-count host sync; duplicates do not affect membership checks.
        sorted_te = sort(te.reshape((te.size,)))
        pos = searchsorted(sorted_te, el, side="left")
        n_sorted = int(sorted_te.size)
        pos_flat = pos.reshape((el.size,))
        safe = minimum(pos_flat, n_sorted - 1)
        gathered_buf = _alloc_out(dev, (el.size,), common)
        if common == float64:
            _rank_ops_dispatch_64(
                dev, "gather_f64", [sorted_te.buffer, safe.buffer, None, gathered_buf], el.size, n=el.size
            )
        else:
            _ops_dispatch(
                dev,
                "gather_u32",
                [],
                [sorted_te.buffer, safe.buffer, None, gathered_buf],
                el.size,
                _pack_ops_pc(n=el.size),
            )
        gathered = Array(gathered_buf, (el.size,), dtype=common)
        result = equal(gathered, el.reshape((el.size,))).reshape(out_shape)
    return logical_not(result) if invert else result


def in1d(
    ar1: Any,
    ar2: Any,
    assume_unique: builtins.bool = False,
    invert: builtins.bool = False,
    *,
    kind: Optional[str] = None,
) -> Array:
    """Alias for :func:`isin` matching ``np.in1d``."""
    return isin(ar1, ar2, assume_unique=assume_unique, invert=invert, kind=kind)


def searchsorted(a: Array, v: Any, side: str = "left", sorter: Any = None) -> Array:
    a = _as_gpu(a)
    if a.ndim != 1:
        raise ValueError("searchsorted requires a 1-D sorted array")
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if _is_host_int_dtype(a.dtype):
        dev = a.device
        a_np = a.to_numpy()
        scalar_in = not isinstance(v, Array) and np.ndim(v) == 0
        v_np = v.to_numpy() if isinstance(v, Array) else np.asarray(v)
        v_np = np.asarray(v_np, dtype=a.dtype)
        sorter_np = None
        if sorter is not None:
            sorter_np = sorter.to_numpy() if isinstance(sorter, Array) else np.asarray(sorter)
            if not np.issubdtype(sorter_np.dtype, np.integer):
                raise TypeError("sorter must contain integer indices")
            if sorter_np.ndim != 1 or sorter_np.size != a_np.size:
                raise ValueError("sorter must be 1-D with the same length as a")
            if a_np.size > 0 and (
                int(np.min(sorter_np)) < 0 or int(np.max(sorter_np)) >= a_np.size
            ):
                raise ValueError("sorter contains out-of-range indices")
        res = np.searchsorted(a_np, v_np, side=side, sorter=sorter_np)
        if scalar_in:
            return _array_from_numpy(np.asarray(res).reshape(()), int32, dev)
        return _array_from_numpy(res, int32, dev)
    if a.dtype not in _KEY_MAPS and a.dtype != float64:
        raise NotImplementedError(f"searchsorted is not implemented for dtype {a.dtype}")
    dev = a.device
    if a.dtype == float64:
        _require_float64(dev, "float64 searchsorted")
    if sorter is not None:
        if isinstance(sorter, Array):
            s_arr = sorter
            if s_arr.device != dev:
                s_arr = asarray(s_arr.to_numpy(), dtype=int32, device=dev)
            if s_arr.dtype != int32:
                raise TypeError("sorter must be an int32 array")
        else:
            s_np = np.asarray(sorter)
            if s_np.ndim != 1:
                raise ValueError("sorter must be 1-D")
            if not np.issubdtype(s_np.dtype, np.integer):
                raise TypeError("sorter must contain integer indices")
            s_arr = asarray(s_np.astype(np.int32), dtype=int32, device=dev)
        if s_arr.ndim != 1 or s_arr.size != a.size:
            raise ValueError("sorter must be 1-D with the same length as a")
        if a.size > 0:
            if int(min(s_arr).to_numpy()) < 0 or int(max(s_arr).to_numpy()) >= a.size:
                raise ValueError("sorter contains out-of-range indices")
            gathered_buf = _alloc_out(dev, (a.size,), a.dtype)
            if a.dtype == float64:
                _rank_ops_dispatch_64(
                    dev, "gather_f64", [a.buffer, s_arr.buffer, None, gathered_buf], a.size, n=a.size
                )
            else:
                _ops_dispatch(
                    dev,
                    "gather_u32",
                    [],
                    [a.buffer, s_arr.buffer, None, gathered_buf],
                    a.size,
                    _pack_ops_pc(n=a.size),
                )
            a = Array(gathered_buf, (a.size,), dtype=a.dtype)
    key = _key_map_name(a.dtype, equality=True)
    scalar_in = not isinstance(v, Array) and np.ndim(v) == 0
    v_arr = asarray(v, dtype=a.dtype, device=dev) if not isinstance(v, Array) or v.dtype != a.dtype else v
    if not isinstance(v, Array) and v_arr.dtype != a.dtype:
        v_arr = _cast(v_arr, a.dtype)
    n_v = v_arr.size
    if scalar_in:
        out_arr = zeros((1,), dtype=int32, device=dev)
    else:
        out_arr = zeros(v_arr.shape, dtype=int32, device=dev)
    if n_v > 0:
        v_flat = v_arr.reshape((n_v,))
        out_buf = _alloc_out(dev, (n_v,), int32)
        if a.dtype == float64:
            _rank_ops_dispatch_64(
                dev,
                "searchsorted_f64",
                [a.buffer, v_flat.buffer, None, out_buf],
                n_v,
                n=n_v,
                row_len=a.size,
                side=0 if side == "left" else 1,
            )
        else:
            _ops_dispatch(
                dev,
                "searchsorted",
                [key],
                [a.buffer, v_flat.buffer, None, out_buf],
                n_v,
                _pack_ops_pc(n=n_v, row_len=a.size, side=0 if side == "left" else 1),
            )
        res = Array(out_buf, v_arr.shape if not scalar_in else (1,), dtype=int32)
    else:
        res = out_arr
    if scalar_in:
        return Array(res.buffer, (), dtype=int32)
    return res


def _unique_core(
    x: Array, *, want_counts: builtins.bool, want_indices: builtins.bool, want_inverse: builtins.bool
) -> Tuple[Array, Optional[Array], Optional[Array], Optional[Array]]:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        arr = x.to_numpy()
        res = np.unique(
            arr,
            return_index=want_indices,
            return_inverse=want_inverse,
            return_counts=want_counts,
            equal_nan=False,
        )
        if not (want_indices or want_inverse or want_counts):
            return _array_from_numpy(res, x.dtype, x.device), None, None, None
        pos = 1
        idx_np = inv_np = cnt_np = None
        if want_indices:
            idx_np = res[pos]
            pos += 1
        if want_inverse:
            inv_np = res[pos]
            pos += 1
        if want_counts:
            cnt_np = res[pos]
        values = _array_from_numpy(res[0], x.dtype, x.device)
        counts = (
            _array_from_numpy(np.asarray(cnt_np, dtype=int32), int32, x.device)
            if want_counts
            else None
        )
        indices = (
            _array_from_numpy(np.asarray(idx_np, dtype=int32), int32, x.device)
            if want_indices
            else None
        )
        inverse = (
            _array_from_numpy(np.asarray(inv_np, dtype=int32).reshape(x.shape), int32, x.device)
            if want_inverse
            else None
        )
        return values, counts, indices, inverse
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        res = np.unique(
            arr,
            return_index=want_indices,
            return_inverse=want_inverse,
            return_counts=want_counts,
        )
        if not (want_indices or want_inverse or want_counts):
            return _array_from_numpy(res, x.dtype, x.device), None, None, None
        pos = 1
        idx_np = inv_np = cnt_np = None
        if want_indices:
            idx_np = res[pos]
            pos += 1
        if want_inverse:
            inv_np = res[pos]
            pos += 1
        if want_counts:
            cnt_np = res[pos]
        values = _array_from_numpy(res[0], x.dtype, x.device)
        counts = (
            _array_from_numpy(np.asarray(cnt_np, dtype=int32), int32, x.device)
            if want_counts
            else None
        )
        indices = (
            _array_from_numpy(np.asarray(idx_np, dtype=int32), int32, x.device)
            if want_indices
            else None
        )
        inverse = (
            _array_from_numpy(np.asarray(inv_np, dtype=int32).reshape(x.shape), int32, x.device)
            if want_inverse
            else None
        )
        return values, counts, indices, inverse
    if x.dtype == float64:
        _require_float64(x.device, "float64 unique")
        n = x.size
        if n == 0:
            dev = x.device
            vals = Array(_alloc_out(dev, (0,), float64), (0,), dtype=float64)
            counts = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_counts else None
            indices = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_indices else None
            inverse = Array(_alloc_out(dev, x.shape, int32), x.shape, dtype=int32) if want_inverse else None
            return vals, counts, indices, inverse
        vals, counts, indices, inverse = _unique_axis_core(
            x.reshape((n, 1)),
            0,
            want_counts=want_counts,
            want_indices=want_indices,
            want_inverse=want_inverse,
        )
        vals = vals.reshape((vals.shape[0],))
        if inverse is not None:
            inverse = inverse.reshape(x.shape)
        return vals, counts, indices, inverse
    if x.dtype not in _KEY_MAPS:
        raise NotImplementedError(f"unique is not implemented for dtype {x.dtype}")
    dev = x.device
    n = x.size
    keymap = _key_map_name(x.dtype, equality=True)
    if n == 0:
        vals = Array(_alloc_out(dev, (0,), x.dtype), (0,), dtype=x.dtype)
        counts = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_counts else None
        indices = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_indices else None
        inverse = Array(_alloc_out(dev, x.shape, int32), x.shape, dtype=int32) if want_inverse else None
        return vals, counts, indices, inverse
    flat = x.reshape((1, n))
    sorted_vals, sorted_idx = _sort_2d(flat, carry_indices=True, want_values=True, equality_keys=True)
    assert sorted_vals is not None and sorted_idx is not None
    mapped = dev.buffer((n,), np.uint32)
    _ops_dispatch(dev, "map_keys", [keymap], [sorted_vals.buffer, None, None, mapped], n, _pack_ops_pc(n=n))
    flags_buf = _alloc_out(dev, (n,), int32)
    _ops_dispatch(dev, "adjacent_flags", [], [mapped, None, None, flags_buf], n, _pack_ops_pc(n=n))
    flags = Array(flags_buf, (n,), dtype=int32)
    rank = _scan_impl(flags, "add", None, int32)
    n_unique = int(sum(flags).to_numpy())
    vals_buf = _alloc_out(dev, (n_unique,), x.dtype)
    if n_unique > 0:
        _ops_dispatch(
            dev,
            "compact_unique",
            [keymap],
            [mapped, rank.buffer, None, vals_buf],
            n,
            _pack_ops_pc(n=n),
        )
    values = Array(vals_buf, (n_unique,), dtype=x.dtype)
    counts = None
    if want_counts:
        counts = zeros((n_unique,), dtype=int32, device=dev)
        if n_unique > 0:
            _ops_dispatch(
                dev,
                "unique_counts",
                [],
                [rank.buffer, None, None, counts.buffer],
                n,
                _pack_ops_pc(n=n),
            )
    indices = None
    if want_indices:
        idx_buf = _alloc_out(dev, (n_unique,), int32)
        if n_unique > 0:
            _ops_dispatch(
                dev,
                "unique_first_indices",
                [],
                [rank.buffer, sorted_idx.buffer, None, idx_buf],
                n,
                _pack_ops_pc(n=n),
            )
        indices = Array(idx_buf, (n_unique,), dtype=int32)
    inverse = None
    if want_inverse:
        inv_buf = _alloc_out(dev, (n,), int32)
        _ops_dispatch(
            dev,
            "scatter_inverse",
            [],
            [sorted_idx.buffer, rank.buffer, None, inv_buf],
            n,
            _pack_ops_pc(n=n),
        )
        inverse = Array(inv_buf, x.shape, dtype=int32)
    return values, counts, indices, inverse


def _unique_axis_core(
    x: Array,
    axis: Any,
    *,
    want_counts: builtins.bool,
    want_indices: builtins.bool,
    want_inverse: builtins.bool,
) -> Tuple[Array, Optional[Array], Optional[Array], Optional[Array]]:
    x = _as_gpu(x)
    if not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an integer or None")
    dev = x.device
    ax = _normalize_axis(int(axis), x.ndim)
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        res = np.unique(
            arr,
            axis=ax,
            return_index=want_indices,
            return_inverse=want_inverse,
            return_counts=want_counts,
        )
        if not (want_indices or want_inverse or want_counts):
            return _array_from_numpy(res, x.dtype, dev), None, None, None
        pos = 1
        idx_np = inv_np = cnt_np = None
        if want_indices:
            idx_np = res[pos]
            pos += 1
        if want_inverse:
            inv_np = res[pos]
            pos += 1
        if want_counts:
            cnt_np = res[pos]
        values = _array_from_numpy(res[0], x.dtype, dev)
        counts = (
            _array_from_numpy(np.asarray(cnt_np, dtype=int32), int32, dev)
            if want_counts
            else None
        )
        indices = (
            _array_from_numpy(np.asarray(idx_np, dtype=int32), int32, dev)
            if want_indices
            else None
        )
        inverse = (
            _array_from_numpy(np.asarray(inv_np, dtype=int32), int32, dev)
            if want_inverse
            else None
        )
        return values, counts, indices, inverse
    if _is_complex_dtype(x.dtype):
        arr = x.to_numpy()
        res = np.unique(
            arr,
            axis=ax,
            return_index=want_indices,
            return_inverse=want_inverse,
            return_counts=want_counts,
        )
        if not (want_indices or want_inverse or want_counts):
            return _array_from_numpy(res, x.dtype, dev), None, None, None
        pos = 1
        idx_np = inv_np = cnt_np = None
        if want_indices:
            idx_np = res[pos]
            pos += 1
        if want_inverse:
            inv_np = res[pos]
            pos += 1
        if want_counts:
            cnt_np = res[pos]
        values = _array_from_numpy(res[0], x.dtype, dev)
        counts = (
            _array_from_numpy(np.asarray(cnt_np, dtype=int32), int32, dev)
            if want_counts
            else None
        )
        indices = (
            _array_from_numpy(np.asarray(idx_np, dtype=int32), int32, dev)
            if want_indices
            else None
        )
        inverse = (
            _array_from_numpy(np.asarray(inv_np, dtype=int32), int32, dev)
            if want_inverse
            else None
        )
        return values, counts, indices, inverse
    if x.dtype not in _KEY_MAPS and x.dtype != float64:
        raise NotImplementedError(f"unique is not implemented for dtype {x.dtype}")
    is_f64 = x.dtype == float64
    if is_f64:
        _require_float64(x.device, "float64 unique(axis=...)")
    L = x.shape[ax]
    rest_shape = x.shape[:ax] + x.shape[ax + 1 :]
    R = _prod(rest_shape)
    if L == 0:
        vals = Array(_alloc_out(dev, x.shape, x.dtype), x.shape, dtype=x.dtype)
        counts = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_counts else None
        indices = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_indices else None
        inverse = Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32) if want_inverse else None
        return vals, counts, indices, inverse

    # Move the unique axis to the front so slices become contiguous rows (L, R).
    if ax == 0:
        x2 = x.reshape((L, R))
    else:
        order = (ax,) + tuple(i for i in range(x.ndim) if i != ax)
        x2 = permute_dims(x, order).reshape((L, R))

    n_cells = L * R
    keymap = _key_map_name(x.dtype, equality=True)
    dummy = dev._dummy_buffer()
    if is_f64:
        mapped_buf = dev.buffer((builtins.max(1, n_cells),), np.float64)
        if n_cells > 0:
            map_kern = dev.cached_specialized_kernel(
                "array/sort_f64.slang", entry="map_keys_f64", specialize=[keymap], optimize="high"
            )
            map_kern.dispatch(
                [x2.buffer, dummy, dummy, mapped_buf, dummy],
                ((n_cells + 255) // 256, 1, 1),
                push=struct.pack("<4I", n_cells, 0, 0, 0),
            )
        key_ty = np.float64
    else:
        mapped_buf = dev.buffer((builtins.max(1, n_cells),), np.uint32)
        if n_cells > 0:
            _ops_dispatch(
                dev,
                "map_keys",
                [keymap],
                [x2.buffer, None, None, mapped_buf],
                n_cells,
                _pack_ops_pc(n=n_cells),
            )
        key_ty = np.uint32

    ids0 = dev.buffer((builtins.max(1, L),), np.int32)
    keep: list[Any] = []
    if L <= _SCAN_TILE:
        # Small slice count: bitonic sort of row ids comparing whole rows in one workgroup.
        if is_f64:
            row_sort_kern = dev.cached_specialized_kernel(
                "array/sort_rows_bitonic_f64.slang", entry="bitonic_row_ids_f64", specialize=(), optimize="high"
            )
        else:
            row_sort_kern = dev.cached_specialized_kernel(
                "array/sort_rows_bitonic.slang", entry="bitonic_row_ids", specialize=(), optimize="high"
            )
        row_sort_kern.dispatch([mapped_buf, ids0], (1, 1, 1), push=struct.pack("<4I", L, R, 0, 0))
    else:
        ids1 = dev.buffer((builtins.max(1, L),), np.int32)
        _ops_dispatch(dev, "init_iota", [], [None, None, None, ids0], L, _pack_ops_pc(n=L))
        blocks = (L + 255) // 256
        if R > 0:
            k0 = dev.buffer((builtins.max(1, L),), key_ty)
            k1 = dev.buffer((builtins.max(1, L),), key_ty)
            if is_f64:
                gather_kern = dev.cached_specialized_kernel(
                    "array/sort_rows_f64.slang", entry="gather_row_column_f64", specialize=(), optimize="high"
                )
                hist_kern = dev.cached_specialized_kernel(
                    "array/sort_radix_f64_hist.slang", entry="radix_hist", specialize=(), optimize="high"
                )
                scatter_kern = dev.cached_specialized_kernel(
                    "array/sort_f64.slang",
                    entry="radix_scatter",
                    specialize=[keymap, "1"],
                    optimize="high",
                )
                n_passes = 16
            else:
                gather_kern = dev.cached_specialized_kernel(
                    "array/sort_rows.slang", entry="gather_row_column", specialize=(), optimize="high"
                )
                hist_kern = dev.cached_specialized_kernel(
                    "array/sort_radix.slang", entry="radix_hist", specialize=(), optimize="high"
                )
                scatter_kern = dev.cached_specialized_kernel(
                    "array/sort_radix.slang",
                    entry="radix_scatter",
                    specialize=["KeyI32", "1"],
                    optimize="high",
                )
                n_passes = 8

            # Stable LSD radix passes over columns from last to first produce lexicographic rows.
            # An even pass count leaves the sorted row ids back in ids0.
            for col in range(R - 1, -1, -1):
                gather_kern.dispatch(
                    [mapped_buf, ids0, k0],
                    ((L + 255) // 256, 1, 1),
                    push=struct.pack("<4I", L, R, col, 0),
                )
                cur_k, nxt_k = k0, k1
                cur_ids, nxt_ids = ids0, ids1
                for p in range(n_passes):
                    shift = p * 4
                    hist = dev.buffer((blocks * 16,), np.uint32)
                    hist_kern.dispatch(
                        [cur_k, dummy, dummy, hist, dummy],
                        (blocks, 1, 1),
                        push=struct.pack("<4I", L, blocks, shift, 0),
                    )
                    prefix = _scan_buffer(dev, hist, 1, blocks, 16, "AddI32", np.uint32)
                    scatter_kern.dispatch(
                        [cur_k, cur_ids, prefix, nxt_k, nxt_ids],
                        (blocks, 1, 1),
                        push=struct.pack("<4I", L, blocks, shift, 0),
                    )
                    keep.extend((hist, prefix))
                    cur_k, nxt_k = nxt_k, cur_k
                    cur_ids, nxt_ids = nxt_ids, cur_ids

    flags_buf = _alloc_out(dev, (L,), int32)
    if is_f64:
        flags_kern = dev.cached_specialized_kernel(
            "array/sort_rows_f64_flags.slang", entry="row_adjacent_flags_f64", specialize=(), optimize="high"
        )
        flags_kern.dispatch(
            [mapped_buf, ids0, flags_buf],
            ((L + 255) // 256, 1, 1),
            push=struct.pack("<4I", L, R, 0, 0),
        )
    else:
        flags_kern = dev.cached_specialized_kernel(
            "array/sort_rows.slang", entry="row_adjacent_flags", specialize=(), optimize="high"
        )
        flags_kern.dispatch(
            [mapped_buf, ids0, flags_buf],
            ((L + 255) // 256, 1, 1),
            push=struct.pack("<4I", L, R, 0, 0),
        )
    flags = Array(flags_buf, (L,), dtype=int32)
    rank = _scan_impl(flags, "add", None, int32)
    n_unique = int(sum(flags).to_numpy())

    counts = None
    if want_counts:
        counts = zeros((n_unique,), dtype=int32, device=dev)
        if n_unique > 0:
            _ops_dispatch(
                dev, "unique_counts", [], [rank.buffer, None, None, counts.buffer], L, _pack_ops_pc(n=L)
            )

    idx_buf = _alloc_out(dev, (n_unique,), int32)
    if n_unique > 0:
        _ops_dispatch(
            dev,
            "unique_first_indices",
            [],
            [rank.buffer, ids0, None, idx_buf],
            L,
            _pack_ops_pc(n=L),
        )
    indices = Array(idx_buf, (n_unique,), dtype=int32) if want_indices else None

    inverse = None
    if want_inverse:
        inv_buf = _alloc_out(dev, (L,), int32)
        _ops_dispatch(
            dev,
            "scatter_inverse",
            [],
            [ids0, rank.buffer, None, inv_buf],
            L,
            _pack_ops_pc(n=L),
        )
        inverse = Array(inv_buf, (L,), dtype=int32)

    vals_buf = _alloc_out(dev, (n_unique, R), x.dtype)
    if n_unique * R > 0:
        if is_f64:
            row_gather = dev.cached_specialized_kernel(
                "array/sort_rows_f64.slang", entry="gather_unique_rows_f64", specialize=(), optimize="high"
            )
        else:
            row_gather = dev.cached_specialized_kernel(
                "array/sort_rows.slang", entry="gather_unique_rows", specialize=(), optimize="high"
            )
        row_gather.dispatch(
            [x2.buffer, idx_buf, vals_buf],
            ((n_unique * R + 255) // 256, 1, 1),
            push=struct.pack("<4I", n_unique * R, R, 0, 0),
        )
    vals = Array(vals_buf, (n_unique,) + rest_shape, dtype=x.dtype)
    if ax != 0:
        ndim = x.ndim
        axes = tuple(range(1, ax + 1)) + (0,) + tuple(range(ax + 1, ndim))
        vals = permute_dims(vals, axes)
    return vals, counts, indices, inverse


def unique_values(x: Array) -> Array:
    x = _as_gpu(x)
    vals, _, _, _ = _unique_core(x, want_counts=False, want_indices=False, want_inverse=False)
    return vals


def unique_counts(x: Array) -> UniqueCountsResult:
    x = _as_gpu(x)
    vals, counts, _, _ = _unique_core(x, want_counts=True, want_indices=False, want_inverse=False)
    return UniqueCountsResult(vals, counts)


def unique_inverse(x: Array) -> UniqueInverseResult:
    x = _as_gpu(x)
    vals, _, _, inverse = _unique_core(x, want_counts=False, want_indices=False, want_inverse=True)
    return UniqueInverseResult(vals, inverse)


def unique_all(x: Array) -> UniqueAllResult:
    x = _as_gpu(x)
    vals, counts, indices, inverse = _unique_core(x, want_counts=True, want_indices=True, want_inverse=True)
    return UniqueAllResult(vals, indices, inverse, counts)


def unique(
    ar: Any,
    return_index: builtins.bool = False,
    return_inverse: builtins.bool = False,
    return_counts: builtins.bool = False,
    axis: Optional[int] = None,
    *,
    equal_nan: builtins.bool = True,
    sorted: builtins.bool = True,
) -> Any:
    x = _as_gpu(ar)
    if not equal_nan:
        raise NotImplementedError("unique(equal_nan=False) is not supported")
    if axis is not None:
        vals, counts, indices, inverse = _unique_axis_core(
            x,
            axis,
            want_counts=return_counts,
            want_indices=return_index,
            want_inverse=return_inverse,
        )
    else:
        vals, counts, indices, inverse = _unique_core(
            x,
            want_counts=return_counts,
            want_indices=return_index,
            want_inverse=return_inverse,
        )
    out: list[Any] = [vals]
    if return_index:
        out.append(indices)
    if return_inverse:
        out.append(inverse)
    if return_counts:
        out.append(counts)
    return out[0] if len(out) == 1 else tuple(out)


def _axis_rows_setup(x: Array, axis: Any) -> Tuple[Any, Tuple[int, ...], int, int, Tuple[int, ...], Tuple[int, ...], Optional[Tuple[int, ...]]]:
    """Return (rows_view_factory, axes, R, L, reduced_shape, kept_shape, perm)."""
    ndim = x.ndim
    if axis is None:
        reduced_shape = ()
        kept_shape = (1,) * ndim
        perm = None
        R = 1
        L = x.size

        def rows_of(a: Array) -> Array:
            return a.reshape((1, a.size))

        return rows_of, None, R, L, reduced_shape, kept_shape, perm

    if isinstance(axis, (int, np.integer)):
        axes = (_normalize_axis(int(axis), ndim),)
    else:
        axes = tuple(_normalize_axis(int(a), ndim) for a in axis)
        if len(set(axes)) != len(axes):
            raise ValueError("duplicate value in axis")
        axes = tuple(sorted(axes))
    reduced_shape = tuple(x.shape[i] for i in range(ndim) if i not in axes)
    kept_shape = tuple(1 if i in axes else x.shape[i] for i in range(ndim))
    R = _prod(reduced_shape)
    L = _prod([x.shape[i] for i in axes])
    perm: Optional[Tuple[int, ...]]
    if len(axes) == ndim or axes == (ndim - 1,):
        perm = None
    else:
        perm = tuple(i for i in range(ndim) if i not in axes) + axes

    def rows_of2(a: Array) -> Array:
        if perm is not None:
            a = permute_dims(a, perm)
        return a.reshape((R, L))

    return rows_of2, axes, R, L, reduced_shape, kept_shape, perm


def _quantile_impl(
    a: Any,
    q: Any,
    *,
    axis: Any = None,
    method: str = "linear",
    keepdims: builtins.bool = False,
    nan_aware: builtins.bool = False,
    scale_q: float = 1.0,
    empty_raises: builtins.bool = False,
) -> Array:
    x = _as_gpu(a)
    dev = x.device
    if x.dtype not in (float32, int32, bool_, float64) and not _is_host_int_dtype(x.dtype):
        raise NotImplementedError(f"quantile is not implemented for dtype {x.dtype}")
    is_f64 = x.dtype == float64
    if is_f64:
        _require_float64(dev, "float64 quantile")
    if method not in _QUANTILE_METHODS:
        raise NotImplementedError(f"quantile method {method!r} is not supported")
    q_raw = np.asarray(q)
    if np.iscomplexobj(q_raw):
        raise TypeError("q cannot be complex")
    q_vals = q_raw.astype(np.float64) * float(scale_q)
    if np.any(q_vals < 0.0) or np.any(q_vals > 1.0):
        raise ValueError("Quantiles must be in the range [0, 1]" if scale_q == 1.0 else "Percentiles must be in [0, 100]")
    out_dtype = float64 if is_f64 else float32
    rows_of, axes, R, L, reduced_shape, kept_shape, perm = _axis_rows_setup(x, axis)
    scalar_shape = kept_shape if keepdims else reduced_shape
    if R == 0:
        out_shape = tuple(q_vals.shape) + scalar_shape if q_vals.ndim > 0 else scalar_shape
        return zeros(out_shape, dtype=out_dtype, device=dev)
    if L == 0:
        if empty_raises:
            raise IndexError("index -1 is out of bounds for axis with size 0")
        out_shape = tuple(q_vals.shape) + scalar_shape if q_vals.ndim > 0 else scalar_shape
        return full(out_shape, math.nan, dtype=out_dtype, device=dev)

    x_float = x if x.dtype in (float32, float64) else _cast(x, float32)
    rows_float = rows_of(x_float)
    sorted_rows, _ = _sort_2d(rows_float, carry_indices=False, want_values=True)
    assert sorted_rows is not None

    counts_buf: Optional[Buffer] = None
    use_counts = 0
    if nan_aware and x.dtype == float32:
        mask = logical_not(isnan(x))
        if axes is None:
            counts_arr = sum(mask)
        elif len(axes) == 1:
            counts_arr = sum(mask, axis=axes[0])
        else:
            counts_arr = sum(mask, axis=axes)
        counts_arr = counts_arr.reshape((R,))
        if counts_arr.dtype != int32:
            counts_arr = _cast(counts_arr, int32)
        counts_buf = counts_arr.buffer
        use_counts = 1

    method_code = _QUANTILE_METHODS[method]

    if is_f64:
        def dispatch_f64(qv: float, out_buf: Buffer, out_offset: int) -> None:
            pc = struct.pack(
                "<6Id",
                R,
                L,
                method_code,
                1 if nan_aware else 0,
                out_offset,
                0,
                float(qv),
            )
            _ops_dispatch_64(
                dev,
                "quantile_rows_f64",
                [sorted_rows.buffer, None, None, out_buf],
                R,
                pc,
            )

        if q_vals.ndim == 0:
            qv = float(q_vals.reshape(()))
            if np.isnan(qv):
                return full(scalar_shape, math.nan, dtype=float64, device=dev)
            out_buf = _alloc_out(dev, (R,), float64)
            dispatch_f64(qv, out_buf, 0)
            return Array(out_buf, (R,), dtype=float64).reshape(scalar_shape)
        flat_q = q_vals.reshape(-1)
        out_shape = tuple(q_vals.shape) + scalar_shape
        if flat_q.size == 0:
            return zeros(out_shape, dtype=float64, device=dev)
        if np.any(np.isnan(flat_q)):
            out_arr = full(out_shape, math.nan, dtype=float64, device=dev)
            out_buf = out_arr.buffer
        else:
            out_buf = _alloc_out(dev, out_shape, float64)
        for qi, qv in enumerate(flat_q):
            if not np.isnan(qv):
                dispatch_f64(float(qv), out_buf, qi * R)
        return Array(out_buf, out_shape, dtype=float64)

    def run_scalar(qv: float) -> Array:
        if np.isnan(qv):
            return full(scalar_shape, math.nan, dtype=out_dtype, device=dev)
        out_buf = _alloc_out(dev, (R,), float32)
        _ops_dispatch(
            dev,
            "quantile_rows",
            [],
            [sorted_rows.buffer, counts_buf if use_counts else None, None, out_buf],
            R,
            _pack_ops_pc(rows=R, row_len=L, method=method_code, use_counts=use_counts, q=float(qv)),
        )
        res = Array(out_buf, (R,), dtype=out_dtype)
        return res.reshape(scalar_shape)

    if q_vals.ndim == 0:
        return run_scalar(float(q_vals.reshape(())))
    flat_q = q_vals.reshape(-1)
    if flat_q.size == 0:
        out_shape = tuple(q_vals.shape) + scalar_shape
        return zeros(out_shape, dtype=out_dtype, device=dev)
    parts = [expand_dims(run_scalar(float(v)), 0) for v in flat_q]
    stacked = concat(parts, axis=0) if len(parts) > 1 else parts[0]
    return stacked.reshape(tuple(q_vals.shape) + scalar_shape)


def quantile(
    a: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: builtins.bool = False,
    method: str = "linear",
    keepdims: builtins.bool = False,
    *,
    weights: Any = None,
) -> Array:
    if out is not None or weights is not None:
        raise NotImplementedError("quantile out=/weights= are not supported")
    return _quantile_impl(a, q, axis=axis, method=method, keepdims=keepdims, empty_raises=True)


def percentile(
    a: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: builtins.bool = False,
    method: str = "linear",
    keepdims: builtins.bool = False,
    *,
    weights: Any = None,
) -> Array:
    if out is not None or weights is not None:
        raise NotImplementedError("percentile out=/weights= are not supported")
    return _quantile_impl(a, q, axis=axis, method=method, keepdims=keepdims, scale_q=0.01, empty_raises=True)


def median(a: Any, axis: Any = None, out: Any = None, overwrite_input: builtins.bool = False, keepdims: builtins.bool = False) -> Array:
    if out is not None:
        raise NotImplementedError("median out= is not supported")
    return _quantile_impl(a, 0.5, axis=axis, method="linear", keepdims=keepdims)


def nanquantile(
    a: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: builtins.bool = False,
    method: str = "linear",
    keepdims: builtins.bool = False,
    *,
    weights: Any = None,
) -> Array:
    if out is not None or weights is not None:
        raise NotImplementedError("nanquantile out=/weights= are not supported")
    return _quantile_impl(a, q, axis=axis, method=method, keepdims=keepdims, nan_aware=True)


def nanpercentile(
    a: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: builtins.bool = False,
    method: str = "linear",
    keepdims: builtins.bool = False,
    *,
    weights: Any = None,
) -> Array:
    if out is not None or weights is not None:
        raise NotImplementedError("nanpercentile out=/weights= are not supported")
    return _quantile_impl(a, q, axis=axis, method=method, keepdims=keepdims, nan_aware=True, scale_q=0.01)


def nanmedian(a: Any, axis: Any = None, out: Any = None, overwrite_input: builtins.bool = False, keepdims: builtins.bool = False) -> Array:
    if out is not None:
        raise NotImplementedError("nanmedian out= is not supported")
    return _quantile_impl(a, 0.5, axis=axis, method="linear", keepdims=keepdims, nan_aware=True)


def bincount(x: Any, weights: Any = None, minlength: int = 0) -> Array:
    x = _as_gpu(x)
    if x.dtype not in (int32, bool_) and not _is_host_int_dtype(x.dtype):
        raise TypeError("bincount requires an integer or boolean array")
    if x.ndim != 1:
        raise ValueError("bincount requires a 1-D array")
    dev = x.device
    minlength = int(minlength)
    if minlength < 0:
        raise ValueError("minlength must be non-negative")
    if _is_host_int_dtype(x.dtype):
        vals = x.to_numpy()
        if vals.size and bool(np.any(vals < 0)):
            raise ValueError("'list' argument must have no negative elements")
        w_np = None
        if weights is not None:
            w_np = weights.to_numpy() if isinstance(weights, Array) else np.asarray(weights)
            if np.asarray(w_np).shape != vals.shape:
                raise ValueError("The weights and list don't have the same length.")
        res = np.bincount(vals, weights=w_np, minlength=minlength)
        return _array_from_numpy(res, float32 if weights is not None else int32, dev)
    x_int = x if x.dtype == int32 else _cast(x, int32)
    n = x_int.size
    weighted = weights is not None
    w_arr: Optional[Array] = None
    if weighted:
        w_arr = _as_gpu(weights, device=dev)
        if w_arr.shape != x_int.shape:
            raise ValueError("The weights and list don't have the same length.")
        if w_arr.dtype != float32:
            w_arr = _cast(w_arr, float32)
    if n == 0:
        return zeros((minlength,), dtype=float32 if weighted else int32, device=dev)
    mn = int(min(x_int).to_numpy())
    if mn < 0:
        raise ValueError("'list' argument must have no negative elements")
    mx = int(max(x_int).to_numpy())
    out_len = builtins.max(mx + 1, minlength)
    out = zeros((out_len,), dtype=float32 if weighted else int32, device=dev)
    _ops_dispatch(
        dev,
        "bincount_kernel",
        [],
        [x_int.buffer, w_arr.buffer if w_arr is not None else None, None, out.buffer],
        n,
        _pack_ops_pc(n=n, weighted=1 if weighted else 0),
    )
    return out


def histogram(
    a: Any,
    bins: Any = 10,
    range: Optional[Tuple[float, float]] = None,
    density: Optional[builtins.bool] = None,
    weights: Any = None,
) -> Tuple[Array, Array]:
    a = _as_gpu(a)
    if a.dtype not in (float32, float64, int32, bool_) and not _is_host_int_dtype(a.dtype):
        raise NotImplementedError(f"histogram is not implemented for dtype {a.dtype}")
    dev = a.device
    work_dtype = (
        float64
        if (
            a.dtype == float64
            or (isinstance(bins, Array) and bins.dtype == float64)
            or (isinstance(weights, Array) and weights.dtype == float64)
        )
        else float32
    )
    if work_dtype == float64:
        _require_float64(dev, "float64 histogram")
    x = a if a.dtype == work_dtype else _cast(a, work_dtype)
    x_flat = x.reshape((x.size,))
    n = x_flat.size

    if isinstance(bins, (int, np.integer)):
        nb = int(bins)
        if nb < 1:
            raise ValueError("bins must be positive")
        if range is None:
            if n == 0:
                lo, hi = 0.0, 1.0
            else:
                lo = float(min(x_flat).to_numpy())
                hi = float(max(x_flat).to_numpy())
                if lo == hi:
                    lo -= 0.5
                    hi += 0.5
        else:
            lo, hi = float(range[0]), float(range[1])
            if lo > hi:
                raise ValueError("max must be larger than min in range parameter.")
            if lo == hi:
                lo -= 0.5
                hi += 0.5
        if work_dtype == float64:
            edges = linspace(lo, hi, nb + 1, dtype=float64, device=dev)
        else:
            edges_np = np.linspace(lo, hi, nb + 1, dtype=np.float32)
            edges = asarray(edges_np, device=dev)
        widths = diff(edges, n=1)
    else:
        edges = _as_gpu(bins, device=dev)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("bins must be an integer or a 1-D array of bin edges")
        if edges.dtype != work_dtype:
            edges = _cast(edges, work_dtype)
        widths = diff(edges, n=1)
        if work_dtype == float64:
            if bool(any(less(widths, 0.0))):
                raise ValueError("bins must increase monotonically.")
        else:
            edge_np = edges.to_numpy()
            if np.any(np.diff(edge_np) < 0):
                raise ValueError("bins must increase monotonically.")
        nb = edges.size - 1

    weighted = weights is not None
    w_arr: Optional[Array] = None
    if weighted:
        w_arr = _as_gpu(weights, device=dev)
        if w_arr.shape != a.shape:
            raise ValueError("weights should have the same shape as a.")
        if w_arr.dtype != work_dtype:
            w_arr = _cast(w_arr, work_dtype)

    if work_dtype == float64:
        if weighted:
            assert w_arr is not None
            if n == 0:
                out = zeros((nb,), dtype=float64, device=dev)
            else:
                w_flat = w_arr.reshape((n,))
                bin_ids_buf = _alloc_out(dev, (n,), int32)
                _rank_ops_dispatch_64(
                    dev,
                    "histogram_bin_ids_f64",
                    [x_flat.buffer, None, edges.buffer, bin_ids_buf],
                    n,
                    n=n,
                    row_len=nb,
                )
                bin_ids = Array(bin_ids_buf, (n,), dtype=int32)
                sorted_bins, order = _sort_2d(bin_ids.reshape((1, n)), carry_indices=True, want_values=True)
                assert sorted_bins is not None and order is not None
                sorted_bins_1d = sorted_bins.reshape((n,))
                order_1d = order.reshape((n,))
                w_masked = where(less(bin_ids, 0), 0.0, w_flat)
                sorted_w_buf = _alloc_out(dev, (n,), float64)
                _rank_ops_dispatch_64(
                    dev,
                    "gather_f64",
                    [w_masked.buffer, order_1d.buffer, None, sorted_w_buf],
                    n,
                    n=n,
                )
                prefix = cumsum(Array(sorted_w_buf, (n,), dtype=float64), include_initial=True)
                queries = arange(0, nb, dtype=int32, device=dev)
                starts = searchsorted(sorted_bins_1d, queries, side="left")
                ends = searchsorted(sorted_bins_1d, queries, side="right")
                p_start_buf = _alloc_out(dev, (nb,), float64)
                p_end_buf = _alloc_out(dev, (nb,), float64)
                _rank_ops_dispatch_64(dev, "gather_f64", [prefix.buffer, starts.buffer, None, p_start_buf], nb, n=nb)
                _rank_ops_dispatch_64(dev, "gather_f64", [prefix.buffer, ends.buffer, None, p_end_buf], nb, n=nb)
                out = Array(p_end_buf, (nb,), dtype=float64) - Array(p_start_buf, (nb,), dtype=float64)
        else:
            out = zeros((nb,), dtype=int32, device=dev)
            if n > 0:
                _rank_ops_dispatch_64(
                    dev,
                    "histogram_edges_f64",
                    [x_flat.buffer, None, edges.buffer, out.buffer],
                    n,
                    n=n,
                    row_len=nb,
                )
        if density:
            h = _cast(out, float64) if out.dtype != float64 else out
            tot = sum(h)
            h = where(tot == 0.0, 0.0, h / (tot * widths))
            return h, edges
        return out, edges

    out = zeros((nb,), dtype=float32 if weighted else int32, device=dev)
    if n > 0:
        _ops_dispatch(
            dev,
            "histogram_edges_kernel",
            [],
            [x_flat.buffer, w_arr.buffer if w_arr is not None else None, edges.buffer, out.buffer],
            n,
            _pack_ops_pc(n=n, weighted=1 if weighted else 0, bins=nb),
        )
    if density:
        if weighted:
            total = float(sum(w_arr).to_numpy())
        else:
            total = float(n)
        h = _cast(out, float32) if out.dtype != float32 else out
        if total != 0.0:
            h = h / (float(total) * widths)
        else:
            h = zeros((nb,), dtype=float32, device=dev)
        return h, edges
    return out, edges


def digitize(x: Any, bins: Any, right: builtins.bool = False) -> Array:
    if isinstance(x, Array):
        dev = x.device
    elif isinstance(bins, Array):
        dev = bins.device
    else:
        dev = default_device()
    bins_arr = _as_gpu(bins, device=dev)
    x_arr = _as_gpu(x, device=bins_arr.device)
    return searchsorted(bins_arr, x_arr, side="left" if right else "right")


def rankdata(
    a: Any,
    method: str = "average",
    *,
    axis: Optional[int] = None,
    nan_policy: str = "propagate",
) -> Array:
    x = _as_gpu(a)
    if method not in _RANK_METHODS:
        raise ValueError(f"unknown method {method!r}")
    if nan_policy not in ("propagate", "omit"):
        raise ValueError("nan_policy must be 'propagate' or 'omit'")
    if x.dtype not in (float32, int32, bool_, float64) and not _is_host_int_dtype(x.dtype):
        raise NotImplementedError(f"rankdata is not implemented for dtype {x.dtype}")
    dev = x.device
    if _is_host_int_dtype(x.dtype):
        arr = x.to_numpy()
        if axis is None:
            ax = None
            moved = arr.reshape((1, arr.size))
            out_shape = (arr.size,)
        else:
            ax = _normalize_axis(axis, arr.ndim)
            moved = np.moveaxis(arr, ax, -1)
            out_shape = arr.shape
        rows = moved.reshape((-1, moved.shape[-1])) if moved.size else moved.reshape((0, moved.shape[-1]))
        out_rows = np.empty(rows.shape, dtype=np.float32)
        for i, row in enumerate(rows):
            if row.size == 0:
                continue
            if method == "ordinal":
                order = np.argsort(row, kind="stable")
                ranks = np.empty(row.size, dtype=np.float32)
                ranks[order] = np.arange(1, row.size + 1, dtype=np.float32)
                out_rows[i] = ranks
                continue
            uniq, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
            less = np.cumsum(counts) - counts
            if method == "average":
                ranks = (less + 1 + less + counts) * 0.5
            elif method == "min":
                ranks = less + 1
            elif method == "max":
                ranks = less + counts
            else:
                ranks = np.arange(1, uniq.size + 1, dtype=np.float32)
            out_rows[i] = ranks[inverse].astype(np.float32)
        if axis is None:
            return _array_from_numpy(out_rows.reshape(out_shape), float32, dev)
        res = out_rows.reshape(moved.shape)
        res = np.moveaxis(res, -1, ax)
        return _array_from_numpy(res, float32, dev)
    is_f64 = x.dtype == float64
    if is_f64:
        _require_float64(dev, "float64 rankdata")
    out_dtype = float64 if is_f64 else float32
    is_float = x.dtype in (float32, float64)
    n_total = x.size
    if axis is None:
        rows, L = 1, n_total
        x2 = x.reshape((rows, L)) if L > 0 else x.reshape((1, 0))
        restore_perm = None
        permuted_shape = (L,)
        out_shape = (L,)
    else:
        ax = _normalize_axis(axis, x.ndim)
        L = x.shape[ax]
        rows = x.size // L if L else 0
        permuted = x
        inv = None
        if ax != x.ndim - 1:
            order = tuple(i for i in range(x.ndim) if i != ax) + (ax,)
            permuted = permute_dims(x, order)
            inv_list = [0] * x.ndim
            for new_pos, old_ax in enumerate(order):
                inv_list[old_ax] = new_pos
            inv = tuple(inv_list)
        permuted_shape = permuted.shape
        x2 = permuted.reshape((rows, L))
        restore_perm = inv
        out_shape = x.shape
    if n_total == 0:
        if axis is None:
            return Array(_alloc_out(dev, (0,), out_dtype), (0,), dtype=out_dtype)
        return Array(_alloc_out(dev, x.shape, out_dtype), x.shape, dtype=out_dtype)

    if rows == 0 or L == 0:
        if axis is None:
            return Array(_alloc_out(dev, (0,), out_dtype), (0,), dtype=out_dtype)
        return Array(_alloc_out(dev, x.shape, out_dtype), x.shape, dtype=out_dtype)

    sorted_vals, sorted_idx = _sort_2d(x2, carry_indices=True, want_values=True, equality_keys=True)
    assert sorted_vals is not None and sorted_idx is not None
    n_all = rows * L
    flags_buf = _alloc_out(dev, (rows, L), int32)
    if is_f64:
        mapped = dev.buffer((n_all,), np.uint64)
        _rank_ops_dispatch_64(
            dev, "map_keys_f64", [sorted_vals.buffer, None, None, mapped], n_all, n=n_all
        )
        _rank_ops_dispatch_64(
            dev,
            "adjacent_flags_f64",
            [mapped, None, None, flags_buf],
            n_all,
            n=n_all,
            row_len=L,
        )
    else:
        keymap = _key_map_name(x.dtype, equality=True)
        mapped = dev.buffer((n_all,), np.uint32)
        _ops_dispatch(dev, "map_keys", [keymap], [sorted_vals.buffer, None, None, mapped], n_all, _pack_ops_pc(n=n_all))
        _ops_dispatch(
            dev,
            "adjacent_flags",
            [],
            [mapped, None, None, flags_buf],
            n_all,
            _pack_ops_pc(n=n_all, row_len=L),
        )
    flags = Array(flags_buf, (rows, L), dtype=int32)
    dense_buf: Optional[Buffer] = None
    if _RANK_METHODS[method] == 4:
        dense = _scan_impl(flags, "add", -1, int32)
        dense_buf = dense.buffer
    if is_float and nan_policy == "omit":
        out = full((rows, L), math.nan, dtype=out_dtype, device=dev)
        out_buf = out.buffer
    else:
        out_buf = _alloc_out(dev, (rows, L), out_dtype)
    omit_nan = 1 if nan_policy == "omit" and is_float else 0
    if is_f64:
        _rank_ops_dispatch_64(
            dev,
            "rank_assign_f64",
            [mapped, sorted_idx.buffer, dense_buf, out_buf],
            n_all,
            n=L,
            rows=rows,
            row_len=L,
            method=_RANK_METHODS[method],
            omit_nan=omit_nan,
        )
    else:
        _ops_dispatch(
            dev,
            "rank_assign",
            [],
            [mapped, sorted_idx.buffer, dense_buf, out_buf],
            n_all,
            _pack_ops_pc(
                n=L,
                rows=rows,
                row_len=L,
                method=_RANK_METHODS[method],
                omit_nan=omit_nan,
            ),
        )
    res = Array(out_buf, (rows, L), dtype=out_dtype)
    if is_float and nan_policy == "propagate":
        res = where(any(isnan(x)), math.nan, res)
    if axis is None:
        return res.reshape(out_shape)
    res = res.reshape(permuted_shape)
    if restore_perm is not None:
        res = permute_dims(res, restore_perm)
    return res


# ---------------------------------------------------------------------------
# NEP-18 __array_function__ dispatch registrations
# ---------------------------------------------------------------------------

def _check_reduction_kwargs(where_arg: Any, initial: Any) -> builtins.bool:
    if where_arg is not _NO_VALUE and where_arg is not None:
        return False
    if initial is not _NO_VALUE and initial is not None:
        return False
    return True


def _make_reduce_handler(fn: Callable[..., Any], *, accept_dtype: builtins.bool = False):
    def handler(a, axis=None, dtype=None, out=None, keepdims=_NO_VALUE, initial=_NO_VALUE, where=_NO_VALUE):
        if not _check_reduction_kwargs(where, initial):
            return NotImplemented
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        if accept_dtype:
            res = fn(a, axis=axis, keepdims=kd, dtype=dtype)
        elif dtype is not None:
            return NotImplemented
        else:
            res = fn(a, axis=axis, keepdims=kd)
        return _maybe_out(res, out)
    return handler


def _make_var_std_handler(fn: Callable[..., Any]):
    def handler(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NO_VALUE, *, mean=_NO_VALUE, where=_NO_VALUE, correction=_NO_VALUE):
        if dtype is not None:
            return NotImplemented
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        if where is not _NO_VALUE and where is not None:
            return NotImplemented
        if mean is not _NO_VALUE and mean is not None:
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        corr = ddof if correction is _NO_VALUE else correction
        return _maybe_out(fn(a, axis=axis, correction=float(corr), keepdims=kd), out)
    return handler


def _make_argext_handler(fn: Callable[..., Any]):
    def handler(a, axis=None, out=None, *, keepdims=_NO_VALUE):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        return _maybe_out(fn(a, axis=axis, keepdims=kd), out)
    return handler


_implements(np.sum)(_make_reduce_handler(sum, accept_dtype=True))
_implements(np.prod)(_make_reduce_handler(prod, accept_dtype=True))
_implements(np.mean)(_make_reduce_handler(mean, accept_dtype=True))
_implements(np.max, getattr(np, "amax", None))(_make_reduce_handler(max))
_implements(np.min, getattr(np, "amin", None))(_make_reduce_handler(min))
_implements(np.all)(_make_reduce_handler(all))
_implements(np.any)(_make_reduce_handler(any))
_implements(np.nansum)(_make_reduce_handler(nansum, accept_dtype=True))
_implements(np.nanprod)(_make_reduce_handler(nanprod, accept_dtype=True))
_implements(np.nanmean)(_make_reduce_handler(nanmean, accept_dtype=True))
_implements(np.nanmax)(_make_reduce_handler(nanmax))
_implements(np.nanmin)(_make_reduce_handler(nanmin))
_implements(np.var)(_make_var_std_handler(var))
_implements(np.std)(_make_var_std_handler(std))
_implements(np.nanvar)(_make_var_std_handler(nanvar))
_implements(np.nanstd)(_make_var_std_handler(nanstd))
_implements(np.argmax)(_make_argext_handler(argmax))
_implements(np.argmin)(_make_argext_handler(argmin))


@_implements(np.count_nonzero)
def _np_count_nonzero(a, axis=None, *, keepdims=False):
    return count_nonzero(a, axis=axis, keepdims=keepdims)


@_implements(np.where)
def _np_where(condition, x=_NO_VALUE, y=_NO_VALUE):
    if x is _NO_VALUE and y is _NO_VALUE:
        return nonzero(condition)
    if x is _NO_VALUE or y is _NO_VALUE:
        raise ValueError("either both or neither of x and y should be given")
    return where(condition, x, y)


@_implements(np.clip)
def _np_clip(a, a_min=_NO_VALUE, a_max=_NO_VALUE, out=None, **kwargs):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    lo = kwargs.pop("min", _NO_VALUE)
    hi = kwargs.pop("max", _NO_VALUE)
    if kwargs:
        return NotImplemented
    if a_min is not _NO_VALUE:
        lo = a_min
    if a_max is not _NO_VALUE:
        hi = a_max
    return _maybe_out(clip(a, None if lo is _NO_VALUE else lo, None if hi is _NO_VALUE else hi), out)


@_implements(np.round, getattr(np, "around", None))
def _np_round(a, decimals=0, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(round(a, decimals=decimals), out)


@_implements(np.nan_to_num)
def _np_nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    return nan_to_num(x, copy=copy, nan=nan, posinf=posinf, neginf=neginf)


@_implements(np.reshape)
def _np_reshape(a, shape=_NO_VALUE, order="C", *, copy=None, **kwargs):
    if order != "C":
        return NotImplemented
    if shape is _NO_VALUE:
        shape = kwargs.pop("newshape", _NO_VALUE)
    if shape is _NO_VALUE or kwargs:
        return NotImplemented
    res = reshape(a, shape)
    return res.copy() if copy is True else res


@_implements(np.ravel)
def _np_ravel(a, order="C"):
    if order != "C":
        return NotImplemented
    return ravel(a)


@_implements(np.squeeze)
def _np_squeeze(a, axis=None):
    return squeeze(a, axis=axis)


@_implements(np.expand_dims)
def _np_expand_dims(a, axis):
    return expand_dims(a, axis)


@_implements(np.transpose)
def _np_transpose(a, axes=None):
    return transpose(a, axes=axes)


@_implements(getattr(np, "permute_dims", None))
def _np_permute_dims(x, axes):
    return permute_dims(x, axes)


@_implements(getattr(np, "matrix_transpose", None))
def _np_matrix_transpose(x):
    return matrix_transpose(x)


@_implements(np.swapaxes)
def _np_swapaxes(a, axis1, axis2):
    return swapaxes(a, axis1, axis2)


@_implements(np.moveaxis)
def _np_moveaxis(a, source, destination):
    return moveaxis(a, source, destination)


@_implements(np.concatenate, getattr(np, "concat", None))
def _np_concatenate(arrays, axis=0, out=None, dtype=None, casting="same_kind"):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    res = concat(arrays, axis=axis)
    if dtype is not None:
        res = _cast(res, dtype)
    return _maybe_out(res, out, casting=casting)


@_implements(np.stack)
def _np_stack(arrays, axis=0, out=None, *, dtype=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    res = stack(arrays, axis=axis)
    if dtype is not None:
        res = _cast(res, dtype)
    return _maybe_out(res, out)


@_implements(np.vstack)
def _np_vstack(tup, *, dtype=None, casting="same_kind"):
    res = vstack(tup)
    return _cast(res, dtype) if dtype is not None else res


@_implements(np.hstack)
def _np_hstack(tup, *, dtype=None, casting="same_kind"):
    res = hstack(tup)
    return _cast(res, dtype) if dtype is not None else res


@_implements(np.split)
def _np_split(ary, indices_or_sections, axis=0):
    return split(ary, indices_or_sections, axis=axis)


@_implements(getattr(np, "unstack", None))
def _np_unstack(x, *, axis=0):
    return unstack(x, axis=axis)


@_implements(np.broadcast_to)
def _np_broadcast_to(array, shape, subok=False):
    return broadcast_to(array, shape)


@_implements(np.broadcast_arrays)
def _np_broadcast_arrays(*args, subok=False):
    return list(broadcast_arrays(*args))


@_implements(getattr(np, "broadcast_shapes", None))
def _np_broadcast_shapes(*args):
    return broadcast_shapes(*args)


@_implements(np.flip)
def _np_flip(m, axis=None):
    return flip(m, axis=axis)


@_implements(np.roll)
def _np_roll(a, shift, axis=None):
    return roll(a, shift, axis=axis)


@_implements(np.tile)
def _np_tile(A, reps):
    return tile(A, reps)


@_implements(np.repeat)
def _np_repeat(a, repeats, axis=None):
    return repeat(a, repeats, axis=axis)


@_implements(np.tril)
def _np_tril(m, k=0):
    return tril(m, k=k)


@_implements(np.triu)
def _np_triu(m, k=0):
    return triu(m, k=k)


@_implements(np.diag)
def _np_diag(v, k=0):
    return diag(v, k=k)


@_implements(np.diagonal)
def _np_diagonal(a, offset=0, axis1=0, axis2=1):
    return diagonal(a, offset=offset, axis1=axis1, axis2=axis2)


@_implements(np.trace)
def _np_trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(trace(a, offset=offset, axis1=axis1, axis2=axis2, dtype=dtype), out)


@_implements(np.meshgrid)
def _np_meshgrid(*xi, copy=True, sparse=False, indexing="xy"):
    if sparse:
        return NotImplemented
    return list(meshgrid(*xi, indexing=indexing))


@_implements(np.copy)
def _np_copy(a, order="K", subok=False):
    return copy(a)


@_implements(getattr(np, "astype", None))
def _np_astype(x, dtype, /, *, copy=True, device=None):
    if device is not None:
        return NotImplemented
    return astype(x, dtype, copy=copy)


@_implements(np.zeros_like)
def _np_zeros_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if device is not None:
        return NotImplemented
    if shape is not None:
        return zeros(shape, dtype=a.dtype if dtype is None else dtype, device=a.device)
    return zeros_like(a, dtype=dtype)


@_implements(np.ones_like)
def _np_ones_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if device is not None:
        return NotImplemented
    if shape is not None:
        return ones(shape, dtype=a.dtype if dtype is None else dtype, device=a.device)
    return ones_like(a, dtype=dtype)


@_implements(np.full_like)
def _np_full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if device is not None:
        return NotImplemented
    if shape is not None:
        return full(shape, fill_value, dtype=a.dtype if dtype is None else dtype, device=a.device)
    return full_like(a, fill_value, dtype=dtype)


@_implements(np.empty_like)
def _np_empty_like(prototype, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if device is not None:
        return NotImplemented
    if shape is not None:
        return empty(shape, dtype=prototype.dtype if dtype is None else dtype, device=prototype.device)
    return empty_like(prototype, dtype=dtype)


@_implements(np.dot)
def _np_dot(a, b, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(dot(a, b), out)


@_implements(np.outer)
def _np_outer(a, b, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(outer(a, b), out)


@_implements(np.vdot)
def _np_vdot(a, b):
    return vdot(a, b)


@_implements(np.inner)
def _np_inner(a, b):
    return inner(a, b)


@_implements(np.result_type)
def _np_result_type(*arrays_and_types):
    return result_type(*arrays_and_types)


@_implements(np.can_cast)
def _np_can_cast(from_, to, casting="safe"):
    f = from_.dtype if isinstance(from_, Array) else from_
    t = to.dtype if isinstance(to, Array) else to
    return builtins.bool(np.can_cast(f, t, casting=casting))


@_implements(np.array_equal)
def _np_array_equal(a1, a2, equal_nan=False):
    return array_equal(a1, a2, equal_nan=equal_nan)


@_implements(np.isclose)
def _np_isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


@_implements(np.allclose)
def _np_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


@_implements(np.real)
def _np_real(val):
    return real(val)


@_implements(np.imag)
def _np_imag(val):
    return imag(val)


@_implements(np.angle)
def _np_angle(z, deg=False):
    res = angle(z)
    return res * (180.0 / math.pi) if deg else res


# Scan / sort / order-statistics / search / histogram NEP-18 bridges
@_implements(np.cumsum)
def _np_cumsum(a, axis=None, dtype=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(cumsum(a, axis=axis, dtype=dtype), out)


@_implements(np.cumprod)
def _np_cumprod(a, axis=None, dtype=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(cumprod(a, axis=axis, dtype=dtype), out)


@_implements(getattr(np, "cumulative_sum", None))
def _np_cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(cumsum(x, axis=axis, dtype=dtype, include_initial=include_initial), out)


@_implements(getattr(np, "cumulative_prod", None))
def _np_cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(cumprod(x, axis=axis, dtype=dtype, include_initial=include_initial), out)


@_implements(np.diff)
def _np_diff(a, n=1, axis=-1, prepend=_NO_VALUE, append=_NO_VALUE):
    return diff(a, n=n, axis=axis, prepend=prepend, append=append)


@_implements(np.gradient)
def _np_gradient(f, *varargs, axis=None, edge_order=1):
    return gradient(f, *varargs, axis=axis, edge_order=edge_order)


@_implements(np.trapezoid, getattr(np, "trapz", None))
def _np_trapezoid(y, x=None, dx=1.0, axis=-1):
    return trapezoid(y, x=x, dx=dx, axis=axis)


@_implements(np.sort)
def _np_sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=_NO_VALUE):
    if order is not None:
        return NotImplemented
    desc = False if descending is _NO_VALUE else bool(descending)
    return sort(a, axis=axis, descending=desc, stable=True if stable is None else bool(stable))


@_implements(np.argsort)
def _np_argsort(a, axis=-1, kind=None, order=None, *, stable=None, descending=_NO_VALUE):
    if order is not None:
        return NotImplemented
    desc = False if descending is _NO_VALUE else bool(descending)
    return argsort(a, axis=axis, descending=desc, stable=True if stable is None else bool(stable))


@_implements(np.partition)
def _np_partition(a, kth, axis=-1, kind="introselect", order=None):
    if order is not None:
        return NotImplemented
    return partition(a, kth, axis=axis, kind=kind)


@_implements(np.argpartition)
def _np_argpartition(a, kth, axis=-1, kind="introselect", order=None):
    if order is not None:
        return NotImplemented
    return argpartition(a, kth, axis=axis, kind=kind)


@_implements(np.searchsorted)
def _np_searchsorted(a, v, side="left", sorter=None):
    return searchsorted(a, v, side=side, sorter=sorter)


@_implements(np.unique)
def _np_unique(
    ar,
    return_index=False,
    return_inverse=False,
    return_counts=False,
    axis=None,
    *,
    equal_nan=True,
    sorted=True,
):
    return unique(
        ar,
        return_index=return_index,
        return_inverse=return_inverse,
        return_counts=return_counts,
        axis=axis,
        equal_nan=equal_nan,
        sorted=sorted,
    )


@_implements(getattr(np, "unique_values", None))
def _np_unique_values(x):
    return unique_values(x)


@_implements(getattr(np, "unique_counts", None))
def _np_unique_counts(x):
    return unique_counts(x)


@_implements(getattr(np, "unique_inverse", None))
def _np_unique_inverse(x):
    return unique_inverse(x)


@_implements(getattr(np, "unique_all", None))
def _np_unique_all(x):
    return unique_all(x)


@_implements(np.quantile)
def _np_quantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    return _maybe_out(quantile(a, q, axis=axis, method=method, keepdims=keepdims), out)


@_implements(np.percentile)
def _np_percentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    return _maybe_out(percentile(a, q, axis=axis, method=method, keepdims=keepdims), out)


@_implements(np.median)
def _np_median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(median(a, axis=axis, keepdims=keepdims), out)


@_implements(np.nanmedian)
def _np_nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=_NO_VALUE):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    return _maybe_out(nanmedian(a, axis=axis, keepdims=kd), out)


@_implements(np.nanquantile)
def _np_nanquantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NO_VALUE, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    return _maybe_out(nanquantile(a, q, axis=axis, method=method, keepdims=kd), out)


@_implements(np.nanpercentile)
def _np_nanpercentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NO_VALUE, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    return _maybe_out(nanpercentile(a, q, axis=axis, method=method, keepdims=kd), out)


@_implements(np.bincount)
def _np_bincount(x, /, weights=None, minlength=0):
    return bincount(x, weights=weights, minlength=minlength)


@_implements(np.histogram)
def _np_histogram(a, bins=10, range=None, density=None, weights=None):
    return histogram(a, bins=bins, range=range, density=density, weights=weights)


@_implements(np.digitize)
def _np_digitize(x, bins, right=False):
    return digitize(x, bins, right=right)


@_implements(np.select)
def _np_select(condlist, choicelist, default=0):
    return select(condlist, choicelist, default=default)


@_implements(np.isin)
def _np_isin(element, test_elements, assume_unique=False, invert=False, *, kind=None):
    return isin(element, test_elements, assume_unique=assume_unique, invert=invert, kind=kind)


@_implements(np.take)
def _np_take(a, indices, axis=None, out=None, mode="raise"):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(take(a, indices, axis=axis, mode=mode), out)


@_implements(np.take_along_axis)
def _np_take_along_axis(arr, indices, axis):
    return take_along_axis(arr, indices, axis)


@_implements(np.put)
def _np_put(a, ind, v, mode="raise"):
    put(a, ind, v, mode=mode)
    return None


@_implements(np.put_along_axis)
def _np_put_along_axis(arr, indices, values, axis):
    put_along_axis(arr, indices, values, axis)
    return None


@_implements(np.compress)
def _np_compress(condition, a, axis=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    return _maybe_out(compress(condition, a, axis=axis), out)


@_implements(np.flatnonzero)
def _np_flatnonzero(a):
    return flatnonzero(a)


@_implements(np.nonzero)
def _np_nonzero(a):
    return nonzero(a)


@_implements(np.argwhere)
def _np_argwhere(a):
    return argwhere(a)


if hasattr(np, "in1d"):
    @_implements(np.in1d)
    def _np_in1d(ar1, ar2, assume_unique=False, invert=False):
        return in1d(ar1, ar2, assume_unique=assume_unique, invert=invert)


def _register_fft_nep18() -> None:
    def _make_fft_handler(name: str):
        def handler(*args, **kwargs):
            from . import fft as _fft
            if kwargs.get("out") is not None:
                return NotImplemented
            return getattr(_fft, name)(*args, **kwargs)
        return handler

    for fname in (
        "fft", "ifft", "fft2", "ifft2", "fftn", "ifftn",
        "rfft", "irfft", "rfft2", "irfft2", "rfftn", "irfftn",
        "hfft", "ihfft", "fftshift", "ifftshift",
    ):
        obj = getattr(np.fft, fname, None)
        if obj is not None:
            _ARRAY_FUNCTIONS[obj] = _make_fft_handler(fname)


_register_fft_nep18()


def _register_linalg_nep18() -> None:
    def _make_linalg_handler(name: str):
        def handler(*args, **kwargs):
            from . import linalg as _linalg
            if kwargs.get("out") is not None:
                return NotImplemented
            return getattr(_linalg, name)(*args, **kwargs)
        return handler

    for lname in (
        "norm", "vector_norm", "matrix_norm",
        "cholesky", "solve", "inv", "det", "slogdet",
        "qr", "eigh", "eigvalsh", "eig", "eigvals", "svd", "svdvals",
        "pinv", "lstsq", "matrix_rank", "cond", "multi_dot",
        "cross", "diagonal", "matmul", "matrix_power", "tensordot",
    ):
        obj = getattr(np.linalg, lname, None)
        if obj is not None:
            _ARRAY_FUNCTIONS[obj] = _make_linalg_handler(lname)

    for lname, fn in (
        ("matrix_transpose", matrix_transpose),
        ("outer", outer),
        ("vecdot", vecdot),
        ("trace", lambda x, /, *, offset=0, dtype=None: trace(x, offset=offset, axis1=-2, axis2=-1, dtype=dtype)),
    ):
        obj = getattr(np.linalg, lname, None)
        if obj is not None:
            _ARRAY_FUNCTIONS[obj] = fn


_register_linalg_nep18()


@_implements(np.tensordot)
def _np_tensordot(a, b, axes=2):
    from . import linalg as _linalg
    return _linalg.tensordot(a, b, axes=axes)


@_implements(np.cross)
def _np_cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is not None:
        axisa = axisb = axisc = axis
    if axisa != axisb or axisa != axisc:
        return NotImplemented
    a_arr = _as_gpu(a)
    b_arr = _as_gpu(b, device=a_arr.device)
    if a_arr.ndim == 0 or b_arr.ndim == 0:
        return NotImplemented
    norm_ax = axisa if axisa >= 0 else axisa + a_arr.ndim
    norm_bx = axisb if axisb >= 0 else axisb + b_arr.ndim
    if norm_ax < 0 or norm_ax >= a_arr.ndim or norm_bx < 0 or norm_bx >= b_arr.ndim:
        return NotImplemented
    if a_arr.shape[norm_ax] != 3 or b_arr.shape[norm_bx] != 3:
        return NotImplemented
    from . import linalg as _linalg
    return _linalg.cross(a_arr, b_arr, axis=axisa)


# ---------------------------------------------------------------------------
# Python Array API 2025.12 namespace object
# ---------------------------------------------------------------------------

class _ArrayNamespace(types.ModuleType):
    """Hashable module-like Array API namespace with a stable ``__name__``."""

    def __init__(self, name: str, **members: Any) -> None:
        super().__init__(name)
        self.__dict__.update(members)


def _namespace_device(device: Optional[Device]) -> Device:
    if device is None:
        return default_device()
    if not isinstance(device, Device):
        raise ValueError(
            f"pahoe devices must be Device handles, got {type(device).__name__}"
        )
    return device


class _ArrayNamespaceInfo:
    """Array API 2025.12 namespace introspection (``__array_namespace_info__``)."""

    def capabilities(self) -> Dict[str, Any]:
        # ``unique_*`` and boolean-array indexing return data-sized outputs.
        return {"boolean indexing": True, "data-dependent shapes": True, "max dimensions": None}

    def default_dtypes(self, *, device: Optional[Device] = None) -> Dict[str, np.dtype]:
        _namespace_device(device)
        return {
            "real floating": float32,
            "complex floating": complex64,
            "integral": int32,
            "indexing": int32,
            "boolean": bool_,
        }

    def dtypes(
        self, *, device: Optional[Device] = None, kind: Any = None
    ) -> Dict[str, np.dtype]:
        dev = _namespace_device(device)
        entries = [
            ("bool", bool_),
            ("int8", int8),
            ("int16", int16),
            ("int32", int32),
            ("int64", int64),
            ("uint8", uint8),
            ("uint16", uint16),
            ("uint32", uint32),
            ("uint64", uint64),
            ("float32", float32),
            ("complex64", complex64),
        ]
        if dev.info().has_float64:
            entries.extend([("float64", float64), ("complex128", complex128)])
        if kind is None:
            return dict(entries)
        return {name: dt for name, dt in entries if isdtype(dt, kind)}

    def devices(self) -> Tuple[Device, ...]:
        # Arrays carry explicit Device handles; enumerate the process-wide default.
        # Array API 2025.12 specifies a tuple here.
        return (default_device(),)

    def default_device(self) -> Device:
        return default_device()


_ARRAY_NAMESPACE_INFO = _ArrayNamespaceInfo()


def __array_namespace_info__() -> _ArrayNamespaceInfo:
    """Return Array API 2025.12 namespace info (capabilities, dtypes, devices)."""
    return _ARRAY_NAMESPACE_INFO


def _array_api_linalg_namespace() -> _ArrayNamespace:
    def _la():
        from . import linalg as mod

        return mod

    _base_diagonal = globals()["diagonal"]
    _base_matmul = globals()["matmul"]
    _base_matrix_transpose = globals()["matrix_transpose"]
    _base_outer = globals()["outer"]
    _base_trace = globals()["trace"]
    _base_vecdot = globals()["vecdot"]

    def cholesky(x, /, *, upper=False):
        return _la().cholesky(x, upper=upper)

    def cross(x1, x2, /, *, axis=-1):
        return _la().cross(x1, x2, axis=axis)

    def det(x, /):
        return _la().det(x)

    def diagonal(x, /, *, offset=0):
        return _base_diagonal(x, offset=offset)

    def eig(x, /):
        return _la().eig(x)

    def eigh(x, /):
        return _la().eigh(x)

    def eigvals(x, /):
        return _la().eigvals(x)

    def eigvalsh(x, /):
        return _la().eigvalsh(x)

    def inv(x, /):
        return _la().inv(x)

    def matmul(x1, x2, /):
        return _base_matmul(x1, x2)

    def matrix_norm(x, /, *, keepdims=False, ord="fro"):
        return _la().matrix_norm(x, keepdims=keepdims, ord=ord)

    def matrix_power(x, n, /):
        return _la().matrix_power(x, n)

    def matrix_rank(x, /, *, rtol=None):
        return _la().matrix_rank(x, rtol=rtol)

    def matrix_transpose(x, /):
        return _base_matrix_transpose(x)

    def outer(x1, x2, /):
        return _base_outer(x1, x2)

    def pinv(x, /, *, rtol=None):
        return _la().pinv(x, rtol=rtol)

    def qr(x, /, *, mode="reduced"):
        return _la().qr(x, mode=mode)

    def slogdet(x, /):
        return _la().slogdet(x)

    def solve(x1, x2, /):
        return _la().solve(x1, x2)

    def svd(x, /, *, full_matrices=True):
        return _la().svd(x, full_matrices=full_matrices)

    def svdvals(x, /):
        return _la().svdvals(x)

    def tensordot(x1, x2, /, *, axes=2):
        return _la().tensordot(x1, x2, axes=axes)

    def trace(x, /, *, offset=0, dtype=None):
        return _base_trace(x, offset=offset, dtype=dtype)

    def vecdot(x1, x2, /, *, axis=-1):
        return _base_vecdot(x1, x2, axis=axis)

    def vector_norm(x, /, *, axis=None, keepdims=False, ord=2):
        return _la().vector_norm(x, axis=axis, keepdims=keepdims, ord=ord)

    return _ArrayNamespace(
        "pahoe.linalg",
        cholesky=cholesky,
        cross=cross,
        det=det,
        diagonal=diagonal,
        eig=eig,
        eigh=eigh,
        eigvals=eigvals,
        eigvalsh=eigvalsh,
        inv=inv,
        matmul=matmul,
        matrix_norm=matrix_norm,
        matrix_power=matrix_power,
        matrix_rank=matrix_rank,
        matrix_transpose=matrix_transpose,
        outer=outer,
        pinv=pinv,
        qr=qr,
        slogdet=slogdet,
        solve=solve,
        svd=svd,
        svdvals=svdvals,
        tensordot=tensordot,
        trace=trace,
        vecdot=vecdot,
        vector_norm=vector_norm,
    )


def _array_api_fft_namespace() -> _ArrayNamespace:
    def _fft():
        from . import fft as mod

        return mod

    def fft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().fft(x, n=n, axis=axis, norm=norm)

    def ifft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().ifft(x, n=n, axis=axis, norm=norm)

    def fftn(x, /, *, s=None, axes=None, norm="backward"):
        return _fft().fftn(x, s=s, axes=axes, norm=norm)

    def ifftn(x, /, *, s=None, axes=None, norm="backward"):
        return _fft().ifftn(x, s=s, axes=axes, norm=norm)

    def rfft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().rfft(x, n=n, axis=axis, norm=norm)

    def irfft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().irfft(x, n=n, axis=axis, norm=norm)

    def rfftn(x, /, *, s=None, axes=None, norm="backward"):
        return _fft().rfftn(x, s=s, axes=axes, norm=norm)

    def irfftn(x, /, *, s=None, axes=None, norm="backward"):
        return _fft().irfftn(x, s=s, axes=axes, norm=norm)

    def hfft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().hfft(x, n=n, axis=axis, norm=norm)

    def ihfft(x, /, *, n=None, axis=-1, norm="backward"):
        return _fft().ihfft(x, n=n, axis=axis, norm=norm)

    def fftfreq(n, /, *, d=1.0, device=None, dtype=None):
        return _fft().fftfreq(n, d=d, device=device, dtype=dtype)

    def rfftfreq(n, /, *, d=1.0, device=None, dtype=None):
        return _fft().rfftfreq(n, d=d, device=device, dtype=dtype)

    def fftshift(x, /, *, axes=None):
        return _fft().fftshift(x, axes=axes)

    def ifftshift(x, /, *, axes=None):
        return _fft().ifftshift(x, axes=axes)

    return _ArrayNamespace(
        "pahoe.fft",
        fft=fft,
        ifft=ifft,
        fftn=fftn,
        ifftn=ifftn,
        rfft=rfft,
        irfft=irfft,
        rfftn=rfftn,
        irfftn=irfftn,
        hfft=hfft,
        ihfft=ihfft,
        fftfreq=fftfreq,
        rfftfreq=rfftfreq,
        fftshift=fftshift,
        ifftshift=ifftshift,
    )


ArrayApiLinalgNamespace = _array_api_linalg_namespace()
ArrayApiFftNamespace = _array_api_fft_namespace()

array_api = _ArrayNamespace(
    "pahoe",
    __array_api_version__=__array_api_version__,
    __array_namespace_info__=__array_namespace_info__,
    # Dtypes & constants (NumPy scalar classes, matching np's array-API namespace)
    float32=np.float32,
    float64=np.float64,
    int8=np.int8,
    int16=np.int16,
    int32=np.int32,
    int64=np.int64,
    uint8=np.uint8,
    uint16=np.uint16,
    uint32=np.uint32,
    uint64=np.uint64,
    bool=np.bool_,
    complex64=np.complex64,
    complex128=np.complex128,
    pi=pi,
    e=e,
    inf=inf,
    nan=nan,
    newaxis=newaxis,
    # Array & interop
    Array=Array,
    asarray=asarray,
    astype=astype,
    from_dlpack=from_dlpack,
    isdtype=isdtype,
    can_cast=can_cast,
    result_type=result_type,
    finfo=finfo,
    iinfo=iinfo,
    # Creation
    empty=empty,
    zeros=zeros,
    ones=ones,
    full=full,
    eye=eye,
    empty_like=empty_like,
    zeros_like=zeros_like,
    ones_like=ones_like,
    full_like=full_like,
    arange=arange,
    linspace=linspace,
    tril=tril,
    triu=triu,
    meshgrid=meshgrid,
    # Manipulation
    reshape=reshape,
    ravel=ravel,
    squeeze=squeeze,
    expand_dims=expand_dims,
    permute_dims=permute_dims,
    transpose=transpose,
    matrix_transpose=matrix_transpose,
    swapaxes=swapaxes,
    moveaxis=moveaxis,
    broadcast_shapes=broadcast_shapes,
    broadcast_to=broadcast_to,
    broadcast_arrays=broadcast_arrays,
    flip=flip,
    roll=roll,
    tile=tile,
    repeat=repeat,
    concat=concat,
    stack=stack,
    unstack=unstack,
    copy=copy,
    # Elementwise unary
    positive=positive,
    negative=negative,
    abs=abs,
    real=real,
    imag=imag,
    conj=conj,
    angle=angle,
    exp=exp,
    exp2=exp2,
    expm1=expm1,
    log=log,
    log2=log2,
    log10=log10,
    log1p=log1p,
    sqrt=sqrt,
    cbrt=cbrt,
    sin=sin,
    cos=cos,
    tan=tan,
    sinh=sinh,
    cosh=cosh,
    tanh=tanh,
    asin=asin,
    acos=acos,
    atan=atan,
    asinh=asinh,
    acosh=acosh,
    atanh=atanh,
    floor=floor,
    ceil=ceil,
    trunc=trunc,
    round=round,
    rint=rint,
    sign=sign,
    square=square,
    reciprocal=reciprocal,
    clip=clip,
    isnan=isnan,
    isinf=isinf,
    isfinite=isfinite,
    signbit=signbit,
    logical_not=logical_not,
    bitwise_invert=bitwise_invert,
    # Elementwise binary
    add=add,
    subtract=subtract,
    multiply=multiply,
    divide=divide,
    floor_divide=floor_divide,
    remainder=remainder,
    fmod=fmod,
    pow=pow,
    maximum=maximum,
    minimum=minimum,
    fmax=fmax,
    fmin=fmin,
    atan2=atan2,
    hypot=hypot,
    copysign=copysign,
    logaddexp=logaddexp,
    nextafter=nextafter,
    equal=equal,
    not_equal=not_equal,
    less=less,
    less_equal=less_equal,
    greater=greater,
    greater_equal=greater_equal,
    logical_and=logical_and,
    logical_or=logical_or,
    logical_xor=logical_xor,
    bitwise_and=bitwise_and,
    bitwise_or=bitwise_or,
    bitwise_xor=bitwise_xor,
    bitwise_left_shift=bitwise_left_shift,
    bitwise_right_shift=bitwise_right_shift,
    # Linear algebra & reductions
    matmul=matmul,
    vecdot=vecdot,
    tensordot=ArrayApiLinalgNamespace.tensordot,
    linalg=ArrayApiLinalgNamespace,
    fft=ArrayApiFftNamespace,
    sum=sum,
    prod=prod,
    all=all,
    any=any,
    mean=mean,
    max=max,
    min=min,
    var=var,
    std=std,
    argmax=argmax,
    argmin=argmin,
    count_nonzero=count_nonzero,
    where=where,
    select=select,
    isin=isin,
    in1d=in1d,
    isclose=isclose,
    allclose=allclose,
    array_equal=array_equal,
    diag=diag,
    diagonal=diagonal,
    trace=trace,
    # Prefix scans & cumulative ops
    cumulative_sum=cumsum,
    cumulative_prod=cumprod,
    cumulative_max=cummax,
    cumulative_min=cummin,
    cumsum=cumsum,
    cumprod=cumprod,
    cummax=cummax,
    cummin=cummin,
    diff=diff,
    gradient=gradient,
    trapezoid=trapezoid,
    cumulative_trapezoid=cumulative_trapezoid,
    # Sorting, selection, set ops & order statistics
    sort=sort,
    argsort=argsort,
    partition=partition,
    argpartition=argpartition,
    topk=topk,
    searchsorted=searchsorted,
    unique=unique,
    unique_values=unique_values,
    unique_counts=unique_counts,
    unique_inverse=unique_inverse,
    unique_all=unique_all,
    quantile=quantile,
    percentile=percentile,
    median=median,
    nanquantile=nanquantile,
    nanpercentile=nanpercentile,
    nanmedian=nanmedian,
    bincount=bincount,
    histogram=histogram,
    digitize=digitize,
    rankdata=rankdata,
    # Gather, scatter, compaction & fancy indexing
    take=take,
    take_along_axis=take_along_axis,
    put=put,
    put_along_axis=put_along_axis,
    scatter_add=scatter_add,
    compress=compress,
    flatnonzero=flatnonzero,
    nonzero=nonzero,
    argwhere=argwhere,
)

# NEP-13 NumPy ufunc dispatch tables (used by Array.__array_ufunc__).
_NP_VECDEC = getattr(np, "vecdot", None)
_NP_MATVEC = getattr(np, "matvec", None)
_NP_VECMAT = getattr(np, "vecmat", None)


def _ensure_float_gpu(x: Any, *, device: Optional[Device] = None) -> "Array":
    arr = _as_gpu(x, device=device)
    if arr.dtype in (float32, float64, complex64, complex128):
        return arr
    target = float64 if (arr.dtype in (int64, uint64) and arr.device.info().has_float64) else float32
    return _cast(arr, target)


def _ufunc_fabs(x: Any) -> "Array":
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        raise TypeError("ufunc 'fabs' not supported for the input types")
    return abs(_ensure_float_gpu(arr))


def _ufunc_deg2rad(x: Any) -> "Array":
    return _ensure_float_gpu(x) * (math.pi / 180.0)


def _ufunc_rad2deg(x: Any) -> "Array":
    return _ensure_float_gpu(x) * (180.0 / math.pi)


def _ufunc_modf(x: Any) -> Tuple["Array", "Array"]:
    xf = _ensure_float_gpu(x)
    if _is_complex_dtype(xf.dtype):
        raise TypeError("ufunc 'modf' not supported for complex input types")
    t = trunc(xf)
    frac = where(isinf(xf), copysign(zeros_like(xf), xf), xf - t)
    return (frac, t)


def _ufunc_logaddexp2(a: Any, b: Any) -> "Array":
    dev = a.device if isinstance(a, Array) else (b.device if isinstance(b, Array) else None)
    af = _ensure_float_gpu(a, device=dev)
    bf = _ensure_float_gpu(b, device=af.device)
    common = _promote(af.dtype, bf.dtype)
    if _is_complex_dtype(common):
        raise TypeError("ufunc 'logaddexp2' not supported for complex input types")
    af = _cast(af, common)
    bf = _cast(bf, common)
    hi = maximum(af, bf)
    lo = minimum(af, bf)
    diff_term = where(isinf(hi), full_like(hi, -math.inf, dtype=common), lo - hi)
    res = hi + log2(1.0 + exp2(diff_term))
    return where(isnan(af) | isnan(bf), full_like(res, math.nan, dtype=common), res)


def _ufunc_heaviside(a: Any, b: Any) -> "Array":
    dev = a.device if isinstance(a, Array) else (b.device if isinstance(b, Array) else None)
    af = _ensure_float_gpu(a, device=dev)
    bf = _ensure_float_gpu(b, device=af.device)
    common = _promote(af.dtype, bf.dtype)
    if _is_complex_dtype(common):
        raise TypeError("ufunc 'heaviside' not supported for complex input types")
    af = _cast(af, common)
    bf = _cast(bf, common)
    res = where(af < 0.0, 0.0, where(af > 0.0, 1.0, bf))
    return where(isnan(af), af, res)


def _ufunc_divmod(a: Any, b: Any) -> Tuple["Array", "Array"]:
    return (floor_divide(a, b), remainder(a, b))


def _ufunc_float_power(a: Any, b: Any) -> "Array":
    dev = a.device if isinstance(a, Array) else (b.device if isinstance(b, Array) else None)
    ga = _as_gpu(a, device=dev)
    gb = _as_gpu(b, device=ga.device)
    target = complex128 if (_is_complex_dtype(ga.dtype) or _is_complex_dtype(gb.dtype)) else float64
    return pow(_cast(ga, target), _cast(gb, target))


def _reg_ufunc(table: Dict[Any, Any], name: str, fn: Callable[..., Any]) -> None:
    obj = getattr(np, name, None)
    if obj is not None:
        table[obj] = fn


_PREDICATE_UFUNCS = frozenset(
    obj
    for name in (
        "isnan", "isinf", "isfinite", "signbit",
        "equal", "not_equal", "less", "less_equal", "greater", "greater_equal",
        "logical_and", "logical_or", "logical_xor", "logical_not",
    )
    if (obj := getattr(np, name, None)) is not None
)


_UFUNC_UNARY: Dict[Any, Any] = {}
for _uname, _ufn in (
    ("positive", positive),
    ("negative", negative),
    ("abs", abs),
    ("absolute", abs),
    ("fabs", _ufunc_fabs),
    ("conj", conj),
    ("conjugate", conj),
    ("exp", exp),
    ("exp2", exp2),
    ("expm1", expm1),
    ("log", log),
    ("log2", log2),
    ("log10", log10),
    ("log1p", log1p),
    ("sqrt", sqrt),
    ("cbrt", cbrt),
    ("sin", sin),
    ("cos", cos),
    ("tan", tan),
    ("sinh", sinh),
    ("cosh", cosh),
    ("tanh", tanh),
    ("arcsin", asin),
    ("arccos", acos),
    ("arctan", atan),
    ("asinh", asinh),
    ("acosh", acosh),
    ("atanh", atanh),
    ("arcsinh", asinh),
    ("arccosh", acosh),
    ("arctanh", atanh),
    ("deg2rad", _ufunc_deg2rad),
    ("radians", _ufunc_deg2rad),
    ("rad2deg", _ufunc_rad2deg),
    ("degrees", _ufunc_rad2deg),
    ("floor", floor),
    ("ceil", ceil),
    ("trunc", trunc),
    ("rint", rint),
    ("sign", sign),
    ("square", square),
    ("reciprocal", reciprocal),
    ("modf", _ufunc_modf),
    ("isnan", isnan),
    ("isinf", isinf),
    ("isfinite", isfinite),
    ("signbit", signbit),
    ("logical_not", logical_not),
    ("invert", bitwise_invert),
    ("bitwise_not", bitwise_invert),
    ("bitwise_invert", bitwise_invert),
):
    _reg_ufunc(_UFUNC_UNARY, _uname, _ufn)

_UFUNC_BINARY: Dict[Any, Any] = {}
for _bname, _bfn in (
    ("add", add),
    ("subtract", subtract),
    ("multiply", multiply),
    ("divide", divide),
    ("true_divide", divide),
    ("floor_divide", floor_divide),
    ("remainder", remainder),
    ("mod", remainder),
    ("divmod", _ufunc_divmod),
    ("fmod", fmod),
    ("power", pow),
    ("pow", pow),
    ("float_power", _ufunc_float_power),
    ("maximum", maximum),
    ("minimum", minimum),
    ("fmax", fmax),
    ("fmin", fmin),
    ("arctan2", atan2),
    ("hypot", hypot),
    ("copysign", copysign),
    ("logaddexp", logaddexp),
    ("logaddexp2", _ufunc_logaddexp2),
    ("heaviside", _ufunc_heaviside),
    ("nextafter", nextafter),
    ("equal", equal),
    ("not_equal", not_equal),
    ("less", less),
    ("less_equal", less_equal),
    ("greater", greater),
    ("greater_equal", greater_equal),
    ("logical_and", logical_and),
    ("logical_or", logical_or),
    ("logical_xor", logical_xor),
    ("bitwise_and", bitwise_and),
    ("bitwise_or", bitwise_or),
    ("bitwise_xor", bitwise_xor),
    ("left_shift", bitwise_left_shift),
    ("bitwise_left_shift", bitwise_left_shift),
    ("right_shift", bitwise_right_shift),
    ("bitwise_right_shift", bitwise_right_shift),
):
    _reg_ufunc(_UFUNC_BINARY, _bname, _bfn)

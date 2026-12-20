"""Thin GPU Array + Python Array API (2023.12) + NEP-13/NEP-18 bridge backed by Slang shaders."""

from __future__ import annotations

import atexit
import builtins
import math
import struct
import types
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .runtime import Buffer, Device

__array_api_version__ = "2023.12"
float32 = np.dtype(np.float32)
float64 = np.dtype(np.float64)
int32 = np.dtype(np.int32)
bool_ = np.dtype(np.bool_)
complex64 = np.dtype(np.complex64)
complex128 = np.dtype(np.complex128)

# Array API 2023.12 constants
pi = math.pi
e = math.e
inf = math.inf
nan = math.nan
newaxis = None

_DTYPE_CODES = {float32: 0, int32: 1, bool_: 2}
_STORAGE_DTYPES = {
    float32: np.dtype(np.float32),
    float64: np.dtype(np.float64),
    int32: np.dtype(np.int32),
    bool_: np.dtype(np.int32),
    complex64: np.dtype(np.complex64),
    complex128: np.dtype(np.complex128),
}
_NO_VALUE: Any = getattr(np, "_NoValue", object())

_DEFAULT_DEVICE: Optional[Device] = None
_ARRAY_FUNCTIONS: Dict[Any, Callable[..., Any]] = {}


def _require_float64(dev: Device, op: str = "float64/complex128") -> None:
    if not dev.info().has_float64:
        raise RuntimeError(
            f"Device {dev.name!r} does not support Vulkan shaderFloat64 required for {op}"
        )


def _is_complex_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (complex64, complex128)


def _is_64bit_dtype(dt: np.dtype) -> builtins.bool:
    return dt in (float64, complex128)

AxisArg = Optional[Union[int, Tuple[int, ...]]]


def _implements(*np_funcs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a handler in the NEP-18 ``__array_function__`` dispatch table."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        for np_func in np_funcs:
            if np_func is not None:
                _ARRAY_FUNCTIONS[np_func] = func
        return func
    return decorator


def default_device() -> Device:
    """Return (and lazily create) the process-wide default Vulkan Device(0)."""
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is None or _DEFAULT_DEVICE._ptr == 0:
        _DEFAULT_DEVICE = Device(0)
        atexit.register(_close_default_device)
    return _DEFAULT_DEVICE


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
    return isinstance(x, (int, float, bool, np.number, np.bool_))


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
    if isinstance(dtype, np.dtype) and dtype in (bool_, int32, float32, float64, complex64, complex128):
        return dtype
    try:
        dt = np.dtype(dtype)
    except TypeError as exc:
        raise TypeError(f"Unsupported pahoe.Array dtype {dtype!r}") from exc
    if dt in (bool_, int32, float32, float64, complex64, complex128):
        return dt
    if dt in (np.dtype(np.int8), np.dtype(np.int16), np.dtype(np.uint8), np.dtype(np.uint16)):
        return int32
    raise NotImplementedError(
        f"pahoe.Array supports float32, float64, int32, bool, complex64, and complex128 dtypes; got {dt}."
    )


def _infer_dtype(arr: np.ndarray) -> np.dtype:
    dt = arr.dtype
    if dt == np.bool_:
        return bool_
    if np.issubdtype(dt, np.integer):
        return int32
    if np.issubdtype(dt, np.floating):
        # Preserve backwards-compatible float32 default; pass dtype=pahoe.float64 explicitly.
        return float32
    if np.issubdtype(dt, np.complexfloating):
        # Default complex to complex64; pass dtype=pahoe.complex128 explicitly.
        return complex64
    raise NotImplementedError(
        f"pahoe.Array supports float32, float64, int32, bool, complex64, and complex128; cannot infer from {dt}"
    )


def _scalar_dtype(value: object) -> np.dtype:
    if isinstance(value, (builtins.bool, np.bool_)):
        return bool_
    if isinstance(value, (builtins.int, np.integer)):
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


def _promote(*dtypes: np.dtype) -> np.dtype:
    dts = [_normalize_dtype(d) for d in dtypes]
    has_64 = builtins.any(d in (float64, complex128) for d in dts)
    has_c = builtins.any(d in (complex64, complex128) for d in dts)
    has_f = builtins.any(d in (float32, float64) for d in dts)
    if has_c:
        return complex128 if has_64 else complex64
    if has_f:
        return float64 if has_64 else float32
    if builtins.any(d == int32 for d in dts):
        return int32
    return bool_


def _pad_buffer_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return shape if _prod(shape) > 0 else (1,)


def _alloc_out(dev: Device, shape: Tuple[int, ...], dtype: np.dtype) -> Buffer:
    return dev.buffer(_pad_buffer_shape(shape), _storage_dtype(dtype))


def _fill_bits(value: object, dtype: np.dtype) -> int:
    storage = np.asarray(value, dtype=dtype).astype(_storage_dtype(dtype)).reshape(1)
    return int(storage.view(np.uint32)[0])


def _cast(x: "Array", dtype: object) -> "Array":
    target = _normalize_dtype(dtype)
    if x.dtype == target:
        return x
    dev = x.device
    n = x.size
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
        if x.dtype == complex128 and target == float64:
            out_buf = _alloc_out(dev, x.shape, float64)
            if n > 0:
                kern = dev.cached_kernel("fft/fft_f64_real.slang", entry="c128_to_f64_real", num_buffers=4, push_bytes=16)
                kern.dispatch([out_buf, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
            return Array(out_buf, x.shape, dtype=float64)
        return asarray(x.to_numpy().astype(target), dtype=target, device=dev)
    out_buf = _alloc_out(dev, x.shape, target)
    if n > 0:
        kern = dev.cached_kernel("array/typed_cast.slang", entry="typed_cast", num_buffers=2, push_bytes=16)
        push = struct.pack("<IIII", n, _dtype_code(x.dtype), _dtype_code(target), 0)
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=target)


class Array:
    """Thin GPU array wrapping a Vulkan ``pahoe.Buffer`` with Array API 2023.12 semantics."""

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
        arr = self.to_numpy()
        return arr.astype(dtype) if dtype is not None else arr

    def __array_namespace__(self, api_version: Optional[str] = None):
        if api_version is not None and api_version not in ("2022.12", "2023.12"):
            raise ValueError(f"Unsupported Array API version: {api_version!r}")
        return array_api

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NEP-13 bridge: route standard NumPy ufuncs (np.exp, np.add, np.matmul, ...) to Vulkan/Slang kernels."""
        for x in inputs:
            if not isinstance(x, (Array, np.ndarray)) and hasattr(x, "__array_ufunc__"):
                if x.__array_ufunc__ is not None:
                    return NotImplemented
        if method != "__call__":
            return NotImplemented
        if _NP_VECDEC is not None and ufunc is _NP_VECDEC and len(inputs) == 2:
            if set(kwargs) <= {"axis"}:
                return vecdot(inputs[0], inputs[1], **kwargs)
            return NotImplemented
        if kwargs:
            return NotImplemented
        if ufunc is np.matmul and len(inputs) == 2:
            return matmul(inputs[0], inputs[1])
        un_fn = _UFUNC_UNARY.get(ufunc)
        if un_fn is not None and len(inputs) == 1:
            return un_fn(inputs[0])
        bin_fn = _UFUNC_BINARY.get(ufunc)
        if bin_fn is not None and len(inputs) == 2:
            return bin_fn(inputs[0], inputs[1])
        return NotImplemented

    def __array_function__(self, func, types_, args, kwargs):
        """NEP-18 bridge: route NumPy array functions (np.sum, np.where, np.concatenate, ...) to GPU."""
        if not builtins.all(issubclass(t, (Array, np.ndarray)) for t in types_):
            return NotImplemented
        handler = _ARRAY_FUNCTIONS.get(func)
        if handler is None:
            return NotImplemented
        return handler(*args, **kwargs)

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Return DLPack `(device_type, device_id)` tuple (`kDLCPU = 1`, `0`)."""
        return (1, 0)

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[Tuple[int, int]] = None,
        dl_device: Optional[Tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ):
        """Export a DLPack capsule (CPU-staged) for zero-boilerplate handoff to NumPy/PyTorch/JAX."""
        if dl_device is not None and tuple(dl_device) != (1, 0):
            raise BufferError(
                f"pahoe.Array.__dlpack__ exports to CPU dl_device=(1, 0); got unsupported dl_device={dl_device!r}"
            )
        arr = np.ascontiguousarray(self.to_numpy())
        kwargs: Dict[str, Any] = {}
        if stream is not None:
            kwargs["stream"] = stream
        if max_version is not None:
            kwargs["max_version"] = max_version
        if dl_device is not None:
            kwargs["dl_device"] = dl_device
        if copy is not None:
            kwargs["copy"] = copy
        return arr.__dlpack__(**kwargs)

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

    def __repr__(self) -> str:
        return f"pahoe.Array(shape={self._shape}, dtype={self.dtype}, device={self.device.name!r})"

    def __getitem__(self, key) -> "Array":
        return _slice_array(self, key)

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

    def __add__(self, other) -> "Array": return add(self, other)
    def __radd__(self, other) -> "Array": return add(other, self)
    def __sub__(self, other) -> "Array": return subtract(self, other)
    def __rsub__(self, other) -> "Array": return subtract(other, self)
    def __mul__(self, other) -> "Array": return multiply(self, other)
    def __rmul__(self, other) -> "Array": return multiply(other, self)
    def __truediv__(self, other) -> "Array": return divide(self, other)
    def __rtruediv__(self, other) -> "Array": return divide(other, self)
    def __floordiv__(self, other) -> "Array": return floor_divide(self, other)
    def __rfloordiv__(self, other) -> "Array": return floor_divide(other, self)
    def __mod__(self, other) -> "Array": return remainder(self, other)
    def __rmod__(self, other) -> "Array": return remainder(other, self)
    def __pow__(self, other) -> "Array": return pow(self, other)
    def __rpow__(self, other) -> "Array": return pow(other, self)
    def __matmul__(self, other) -> "Array": return matmul(self, other)

    def __and__(self, other) -> "Array": return bitwise_and(self, other)
    def __rand__(self, other) -> "Array": return bitwise_and(other, self)
    def __or__(self, other) -> "Array": return bitwise_or(self, other)
    def __ror__(self, other) -> "Array": return bitwise_or(other, self)
    def __xor__(self, other) -> "Array": return bitwise_xor(self, other)
    def __rxor__(self, other) -> "Array": return bitwise_xor(other, self)
    def __lshift__(self, other) -> "Array": return bitwise_left_shift(self, other)
    def __rlshift__(self, other) -> "Array": return bitwise_left_shift(other, self)
    def __rshift__(self, other) -> "Array": return bitwise_right_shift(self, other)
    def __rrshift__(self, other) -> "Array": return bitwise_right_shift(other, self)

    def __eq__(self, other) -> "Array": return equal(self, other)  # type: ignore[override]
    def __ne__(self, other) -> "Array": return not_equal(self, other)  # type: ignore[override]
    def __lt__(self, other) -> "Array": return less(self, other)
    def __le__(self, other) -> "Array": return less_equal(self, other)
    def __gt__(self, other) -> "Array": return greater(self, other)
    def __ge__(self, other) -> "Array": return greater_equal(self, other)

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


# ---------------------------------------------------------------------------
# Creation & copy functions
# ---------------------------------------------------------------------------

def asarray(obj, *, dtype: Optional[object] = None, device: Optional[Device] = None) -> Array:
    if isinstance(obj, Array):
        sem = _normalize_dtype(dtype) if dtype is not None else obj.dtype
        if (device is None or obj.device is device) and sem == obj.dtype:
            return obj
        dev = device or obj.device
        if _is_64bit_dtype(sem):
            _require_float64(dev, str(sem))
        arr = obj.to_numpy()
    else:
        np_arr = np.asarray(obj)
        sem = _normalize_dtype(dtype) if dtype is not None else _infer_dtype(np_arr)
        arr = np_arr
        dev = device or default_device()
        if _is_64bit_dtype(sem):
            _require_float64(dev, str(sem))
    sem_arr = np.asarray(arr, dtype=sem)
    storage_arr = np.ascontiguousarray(sem_arr.astype(_storage_dtype(sem)))
    buf_shape = _pad_buffer_shape(storage_arr.shape)
    buf = dev.buffer(buf_shape, _storage_dtype(sem))
    if storage_arr.size > 0:
        buf.upload(storage_arr.reshape(buf_shape))
    return Array(buf, storage_arr.shape, dtype=sem)


def copy(x: Array) -> Array:
    """Return a deep GPU copy of ``x``."""
    x = _as_gpu(x)
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    if n > 0:
        if x.dtype == complex64:
            kern = dev.cached_kernel("array/complex_ops.slang", entry="c64_copy", num_buffers=3, push_bytes=80)
            push = struct.pack("<4I2f2i4I4I4i", n, 0, 0, 0, 0.0, 0.0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        elif x.dtype == float64:
            _require_float64(dev, "float64 copy")
            kern = dev.cached_kernel("fft/fft_f64_real.slang", entry="f64_copy", num_buffers=4, push_bytes=16)
            kern.dispatch([x.buffer, out_buf, out_buf, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, 0, 0, 0))
        elif x.dtype == complex128:
            _require_float64(dev, "complex128 copy")
            kern = dev.cached_kernel("fft/fft_f64.slang", entry="c128_copy", num_buffers=3, push_bytes=64)
            kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<8I2d4i", n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0))
        else:
            kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_copy", num_buffers=2, push_bytes=80)
            push = struct.pack("<4I4i12I", n, 0, 0, 0, 0, 0, 0, 0, *([0] * 12))
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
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
    """Array API 2023.12 ``eye(n_rows, n_cols=None, k=0)`` identity / offset-diagonal matrix."""
    rows = int(n_rows)
    cols = rows if n_cols is None else int(n_cols)
    if rows < 0 or cols < 0:
        raise ValueError(f"eye dimensions must be non-negative (got {rows}, {cols})")
    sem = _normalize_dtype(dtype, default=float32)
    dev = device or default_device()
    out_shape = (rows, cols)
    n = rows * cols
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
    step: float = 1.0,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
) -> Array:
    if stop is None:
        start, stop = 0.0, float(start)
    n = builtins.max(0, int(math.ceil((float(stop) - float(start)) / float(step))))
    sem = _normalize_dtype(dtype, default=float32)
    if sem == bool_:
        raise NotImplementedError("arange does not support bool dtype")
    dev = device or default_device()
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
    num: int,
    *,
    dtype: Optional[object] = None,
    device: Optional[Device] = None,
) -> Array:
    sem = _normalize_dtype(dtype, default=float32)
    if sem != float32:
        raise NotImplementedError("linspace currently supports float32 only")
    if num <= 1:
        return full((builtins.max(0, int(num)),), start, dtype=float32, device=device)
    step = (float(stop) - float(start)) / float(num - 1)
    dev = device or default_device()
    out_buf = _alloc_out(dev, (num,), float32)
    kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
    kern.dispatch(
        [out_buf, out_buf],
        ((num + 1023) // 1024, 1, 1),
        push=struct.pack("<Iff", num, float(start), float(step)),
    )
    return Array(out_buf, (num,), dtype=float32)


# ---------------------------------------------------------------------------
# Unary elementwise ops
# ---------------------------------------------------------------------------

def _c64_dispatch(dev: Device, entry: str, a_buf: Buffer, b_buf: Buffer, out_buf: Buffer, n: int, *, p1: int = 0, p2: int = 0, p3: int = 0, f0: float = 0.0, f1: float = 0.0, k0: int = 0, k1: int = 0, v0=(0, 0, 0, 0), v1=(0, 0, 0, 0), v2=(0, 0, 0, 0)) -> None:
    if n <= 0:
        return
    kern = dev.cached_kernel("array/complex_ops.slang", entry=entry, num_buffers=3, push_bytes=80)
    push = struct.pack("<4I2f2i4I4I4i", n, p1, p2, p3, float(f0), float(f1), int(k0), int(k1), *v0, *v1, *v2)
    kern.dispatch([a_buf, b_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)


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
        return asarray(x.to_numpy().imag, dtype=float64, device=x.device)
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
    if _is_64bit_dtype(x.dtype):
        _require_float64(x.device, f"angle({x.dtype})")
        return asarray(np.angle(x.to_numpy()), dtype=float64, device=x.device)
    return atan2(zeros_like(x, dtype=float32), _cast(x, float32))


def _unary(x: Array, entry: str, p0: float = 0.0, p1: float = 0.0) -> Array:
    x = _as_gpu(x)
    if x.dtype == complex64:
        if entry == "unary_neg":
            out_buf = _alloc_out(x.device, x.shape, complex64)
            _c64_dispatch(x.device, "c64_neg", x.buffer, x.buffer, out_buf, x.size)
            return Array(out_buf, x.shape, dtype=complex64)
        if entry == "unary_abs":
            out_buf = _alloc_out(x.device, x.shape, float32)
            _c64_dispatch(x.device, "c64_abs", x.buffer, x.buffer, out_buf, x.size)
            return Array(out_buf, x.shape, dtype=float32)
        raise NotImplementedError(f"Unary op {entry!r} is not implemented for complex64")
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
def abs(x: Array) -> Array: return _unary(x, "unary_abs")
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


def floor(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if x.dtype == int32 else _unary(x, "unary_floor")


def ceil(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if x.dtype == int32 else _unary(x, "unary_ceil")


def trunc(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if x.dtype == int32 else _unary(x, "unary_trunc")


def rint(x: Array) -> Array:
    x = _as_gpu(x)
    return copy(x) if x.dtype == int32 else _unary(x, "unary_round")


def round(x: Array, decimals: int = 0) -> Array:
    x = _as_gpu(x)
    dec = int(decimals)
    if dec == 0 or x.dtype == int32:
        return rint(x)
    scale = 10.0 ** dec
    return rint(x * scale) / scale


def sign(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == int32:
        return _typed_unary(x, "unary_sign_i32", int32)
    return _unary(x, "unary_sign")


def isnan(x: Array) -> Array:
    return _typed_unary(x, "unary_isnan", bool_)


def isinf(x: Array) -> Array:
    return _typed_unary(x, "unary_isinf", bool_)


def isfinite(x: Array) -> Array:
    return _typed_unary(x, "unary_isfinite", bool_)


def signbit(x: Array) -> Array:
    return _typed_unary(x, "unary_signbit", bool_)


def logical_not(x: Array) -> Array:
    return _typed_unary(x, "unary_logical_not", bool_)


def bitwise_invert(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == float32:
        raise TypeError("bitwise_invert is only supported for int32 and bool arrays (got float32)")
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
_INT_PROMOTE_BOOL_OPS = {"add", "subtract", "multiply", "pow", "floor_divide", "remainder", "fmod"}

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

    common_code = -1
    if is_bit:
        if dt_a in (float32, float64, complex64, complex128) or dt_b in (float32, float64, complex64, complex128):
            raise TypeError(f"{op_name} is only supported for int32 and bool arrays (got {dt_a}, {dt_b})")
        if op_name in ("bitwise_left_shift", "bitwise_right_shift"):
            common = int32
        else:
            common = bool_ if (dt_a == bool_ and dt_b == bool_) else int32
        out_sem = common
    elif is_cmp or is_log:
        common = _promote(dt_a, dt_b)
        out_sem = bool_
    else:
        common = _promote(dt_a, dt_b)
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

    if common == complex64:
        c64_ops = {"add": 0, "subtract": 1, "multiply": 2, "divide": 3, "equal": 4, "not_equal": 5}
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

    if _is_64bit_dtype(common):
        raise NotImplementedError(f"Binary op {op_name!r} is not implemented for dtype {common}")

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

def reshape(x: Array, shape: Tuple[int, ...]) -> Array:
    return _as_gpu(x).reshape(shape)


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
            raise ValueError(f"axis {axis} is out of bounds for array of dimension {x.ndim + 1}")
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
    in_strides = _row_major_strides(x.shape)
    out_shape = tuple(x.shape[a] for a in ax)
    perm_strides = tuple(in_strides[a] for a in ax)

    dev = x.device
    n = x.size
    oshp4 = _pad4(out_shape, pad=1)
    istr4 = _pad4(perm_strides, pad=0)
    if x.dtype == complex64:
        out_buf = _alloc_out(dev, out_shape, complex64)
        _c64_dispatch(dev, "c64_transpose_nd", x.buffer, x.buffer, out_buf, n, v0=oshp4, v1=istr4)
        return Array(out_buf, out_shape, dtype=complex64)
    if _is_64bit_dtype(x.dtype):
        _require_float64(dev, f"permute_dims({x.dtype})")
        return asarray(np.transpose(x.to_numpy(), ax), dtype=x.dtype, device=dev)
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
    if x.shape == target:
        return copy(x)
    dev = x.device
    n = _prod(target)
    if x.dtype == complex64:
        out_buf = _alloc_out(dev, target, complex64)
        if n > 0:
            oshp4 = _pad4(target, pad=1)
            istr4 = _broadcast_strides(x.shape, target)
            _c64_dispatch(dev, "c64_transpose_nd", x.buffer, x.buffer, out_buf, n, v0=oshp4, v1=istr4)
        return Array(out_buf, target, dtype=complex64)
    if _is_64bit_dtype(x.dtype):
        _require_float64(dev, f"broadcast_to({x.dtype})")
        return asarray(np.broadcast_to(x.to_numpy(), target), dtype=x.dtype, device=dev)
    out_buf = _alloc_out(dev, target, x.dtype)
    if n > 0:
        oshp4 = _pad4(target, pad=1)
        istr4 = _broadcast_strides(x.shape, target)
        kern = dev.cached_kernel("array/typed_select.slang", entry="typed_transpose_nd", num_buffers=4, push_bytes=80)
        push = struct.pack("<4I4I4I4I4I", n, len(target), 0, 0, *oshp4, *istr4, *([0] * 8))
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, target, dtype=x.dtype)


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
        kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_tile_4d", num_buffers=2, push_bytes=80)
        push = struct.pack("<4I4i4I4I4I", n, 0, 0, 0, 0, 0, 0, 0, *oshp4, *sshp4, *sstr4)
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def repeat(x: Array, repeats: int, axis: Optional[int] = None) -> Array:
    """Repeat each element of ``x`` ``repeats`` times along ``axis`` on GPU."""
    x = _as_gpu(x)
    if not isinstance(repeats, (int, np.integer)):
        raise NotImplementedError("pahoe.repeat currently supports scalar integer `repeats`")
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
        kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_repeat_axis", num_buffers=2, push_bytes=80)
        push = struct.pack("<4I4i12I", outer, src_axis, rep, inner, 0, 0, 0, 0, *([0] * 12))
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def _tri(x: Array, k: int, mode: int) -> Array:
    x = _as_gpu(x)
    if x.ndim < 2:
        raise ValueError(f"{'tril' if mode == 0 else 'triu'} requires >= 2D array (got {x.ndim}D)")
    M, N = x.shape[-2], x.shape[-1]
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    if n > 0:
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
    if x.ndim < 2:
        raise ValueError(f"diagonal requires >= 2D array (got {x.ndim}D)")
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
        kern = dev.cached_kernel("array/typed_shape.slang", entry="typed_diag_extract", num_buffers=2, push_bytes=80)
        push = struct.pack("<4I4i12I", batch, M, N, diag_len, row_start, col_start, 0, 0, *([0] * 12))
        kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def diag(v: Array, k: int = 0) -> Array:
    v = _as_gpu(v)
    if v.ndim == 2:
        return diagonal(v, offset=k, axis1=0, axis2=1)
    if v.ndim != 1:
        raise ValueError(f"diag requires a 1D or 2D array (got {v.ndim}D)")
    diag_len = v.size
    M = diag_len + builtins.abs(int(k))
    out_shape = (M, M)
    dev = v.device
    n = M * M
    out_buf = _alloc_out(dev, out_shape, v.dtype)
    if n > 0:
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


def meshgrid(*arrays: Array, indexing: str = "xy") -> list[Array]:
    if indexing not in ("xy", "ij"):
        raise ValueError(f"Valid values for `indexing` are 'xy' and 'ij' (got {indexing!r})")
    if not arrays:
        return []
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
    return out


def matmul(a: Array, b: Array) -> Array:
    dev = _peer_device(a, b)
    a = _as_gpu(a, device=dev)
    b = _as_gpu(b, device=dev)
    if a.dtype != float32 or b.dtype != float32:
        raise TypeError("matmul currently supports float32 arrays (use .astype(float32) to cast)")
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul does not support 0D scalar inputs")

    # 1D promotion matching NumPy / Array API 2023.12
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
    out_buf = _alloc_out(dev, out_shape, float32)
    if _prod(out_shape) > 0 and K > 0:
        kern = dev.cached_kernel("array/linalg.slang", entry="matmul_batched", num_buffers=3, push_bytes=48)
        push = struct.pack("<IIII8I", B, M, N, K, *([0] * 8))
        kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 63) // 64, (M + 63) // 64, B), push=push)
    elif _prod(out_shape) > 0 and K == 0:
        return zeros(out_shape, dtype=float32, device=dev)

    out = Array(out_buf, out_shape, dtype=float32)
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
    nd = builtins.max(a.ndim, b.ndim)
    ax = _normalize_axis(axis, nd)
    a = moveaxis(a, _normalize_axis(axis, a.ndim), -1) if a.ndim == nd else a
    b = moveaxis(b, _normalize_axis(axis, b.ndim), -1) if b.ndim == nd else b
    if ax != nd - 1:
        # Handle mismatched ndims by broadcasting first along canonical axis order
        a_full = _as_gpu(x1, device=dev)
        b_full = _as_gpu(x2, device=dev)
        return sum(a_full * b_full, axis=ax)
    return sum(a * b, axis=-1)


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
    return full(out_shape, math.nan, dtype=float32, device=dev)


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


def _apply_multi_axis(
    x: Array,
    axis: AxisArg,
    keepdims: bool,
    step_fn: Callable[[Array, Optional[int], bool], Array],
) -> Array:
    axes = _normalize_axes(axis, x.ndim)
    if axes is None:
        return step_fn(x, None, keepdims)
    if len(axes) == 0:
        return copy(x)
    if len(axes) == x.ndim:
        res = step_fn(x, None, False)
        return res.reshape((1,) * x.ndim) if keepdims else res
    out = x
    for ax in reversed(axes):
        out = step_fn(out, ax, keepdims)
    return out


def sum(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if dtype is not None:
        x = _cast(x, dtype)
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
        return _apply_multi_axis(x, axis, keepdims, c_step)
    if _is_64bit_dtype(x.dtype):
        raise NotImplementedError(f"sum is not implemented for dtype {x.dtype}")
    out_dt = float32 if x.dtype == float32 else int32
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_sum", "sum", ax, kd, divide_by_len=False)
        return _typed_reduce(a, 0, "sum", ax, kd, out_dt)
    return _apply_multi_axis(x, axis, keepdims, step)


def prod(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if dtype is not None:
        x = _cast(x, dtype)
    return _apply_multi_axis(x, axis, keepdims, lambda a, ax, kd: _typed_reduce(a, 1, "prod", ax, kd, a.dtype))


def all(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    return _apply_multi_axis(x, axis, keepdims, lambda a, ax, kd: _typed_reduce(a, 4, "all", ax, kd, bool_))


def any(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    return _apply_multi_axis(x, axis, keepdims, lambda a, ax, kd: _typed_reduce(a, 5, "any", ax, kd, bool_))


def mean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype == complex64:
        cnt = _axis_count(x.shape, axis)
        s = sum(x, axis=axis, keepdims=keepdims)
        res = s / float(cnt) if cnt > 0 else full(s.shape, complex(math.nan, math.nan), dtype=complex64, device=x.device)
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
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_max", "max", ax, kd, divide_by_len=False)
        return _typed_reduce(a, 2, "max", ax, kd, a.dtype)
    return _apply_multi_axis(x, axis, keepdims, step)


def min(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float32:
            return _reduce(a, "reduce_min", "min", ax, kd, divide_by_len=False)
        return _typed_reduce(a, 3, "min", ax, kd, a.dtype)
    return _apply_multi_axis(x, axis, keepdims, step)


def argmax(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(_as_gpu(x), 6, "argmax", axis, keepdims, int32)


def argmin(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(_as_gpu(x), 7, "argmin", axis, keepdims, int32)


def count_nonzero(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    return sum(_as_gpu(x) != 0, axis=axis, keepdims=keepdims)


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
    if x.dtype != float32:
        return sum(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return sum(where(isnan(x), 0.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanprod(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype != float32:
        return prod(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return prod(where(isnan(x), 1.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanmean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.dtype != float32:
        return mean(x, axis=axis, keepdims=keepdims, dtype=dtype)
    valid = logical_not(isnan(x))
    s = sum(where(valid, x, 0.0), axis=axis, keepdims=keepdims)
    cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float32)
    res = s / cnt
    return _cast(res, dtype) if dtype is not None else res


def nanmax(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype != float32:
        return max(x, axis=axis, keepdims=keepdims)
    is_n = isnan(x)
    m = max(where(is_n, -inf, x), axis=axis, keepdims=keepdims)
    all_n = all(is_n, axis=axis, keepdims=keepdims)
    return where(all_n, nan, m)


def nanmin(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype != float32:
        return min(x, axis=axis, keepdims=keepdims)
    is_n = isnan(x)
    m = min(where(is_n, inf, x), axis=axis, keepdims=keepdims)
    all_n = all(is_n, axis=axis, keepdims=keepdims)
    return where(all_n, nan, m)


def nanvar(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if x.dtype != float32:
        return var(x, axis=axis, correction=correction, keepdims=keepdims)
    valid = logical_not(isnan(x))
    mu = nanmean(x, axis=axis, keepdims=True)
    diff = where(valid, x - mu, 0.0)
    cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float32)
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
    x_arr = x if isinstance(x, Array) else asarray(x, device=dev)
    y_arr = y if isinstance(y, Array) else asarray(y, device=dev)
    result_dtype = _promote(x_arr.dtype, y_arr.dtype)
    x_arr = _cast(x_arr, result_dtype) if x_arr.dtype != result_dtype else x_arr
    y_arr = _cast(y_arr, result_dtype) if y_arr.dtype != result_dtype else y_arr

    out_shape = _broadcast_shapes(_broadcast_shapes(c_arr.shape, x_arr.shape), y_arr.shape)
    n = _prod(out_shape)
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


def _slice_array(x: Array, key) -> Array:
    if not isinstance(key, tuple):
        key = (key,)
    # Count non-newaxis entries for Ellipsis expansion
    n_non_new = builtins.sum(1 for k in key if k is not None and k is not Ellipsis)
    if Ellipsis in key:
        idx = key.index(Ellipsis)
        if Ellipsis in key[idx + 1 :]:
            raise IndexError("an index can only have a single ellipsis ('...')")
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
        elif _is_64bit_dtype(x.dtype):
            raise NotImplementedError(f"slicing is not implemented for dtype {x.dtype}")
        else:
            kern = dev.cached_kernel("array/typed_select.slang", entry="typed_slice_4d", num_buffers=4, push_bytes=80)
            push = struct.pack("<4I4I4I4I4i", n, 0, 0, 0, *oshp4, *istr4, *st4, *step4)
            kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape_t, dtype=x.dtype)


def concat(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Concatenate a non-empty sequence of ``pahoe.Array``s along ``axis``."""
    dev = _peer_device(*arrays)
    arrs = [_as_gpu(a, device=dev) for a in arrays]
    if not arrs:
        raise ValueError("concat requires at least one array")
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
        ac = _cast(aa, complex64) if (aa.dtype != complex128 and bb.dtype != complex128) else aa
        bc = _cast(bb, complex64) if (aa.dtype != complex128 and bb.dtype != complex128) else bb
        if ac.dtype == complex64 and bc.dtype == complex64:
            return logical_and(
                isclose(real(ac), real(bc), rtol=rtol, atol=atol, equal_nan=equal_nan),
                isclose(imag(ac), imag(bc), rtol=rtol, atol=atol, equal_nan=equal_nan),
            )
        return asarray(np.isclose(aa.to_numpy(), bb.to_numpy(), rtol=rtol, atol=atol, equal_nan=equal_nan), dtype=bool_, device=dev)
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
    if equal_nan and aa.dtype == float32 and bb.dtype == float32:
        eq = logical_or(eq, logical_and(isnan(aa), isnan(bb)))
    return bool(all(eq))


# ---------------------------------------------------------------------------
# DLPack & Array API 2023.12 helpers
# ---------------------------------------------------------------------------

def from_dlpack(x: Any, *, device: Optional[Device] = None) -> Array:
    """Import any object implementing the Python DLPack protocol (`__dlpack__`) into a GPU `pahoe.Array`."""
    if isinstance(x, Array):
        if device is None or x.device is device:
            return x
        return asarray(x.to_numpy(), dtype=x.dtype, device=device)
    arr = np.from_dlpack(x)
    return asarray(arr, device=device)


def astype(x: Array, dtype: object, *, copy: builtins.bool = True) -> Array:
    """Array API 2023.12 free-function `astype(x, dtype)`."""
    return _as_gpu(x).astype(dtype, copy=copy)


def isdtype(dtype: object, kind: Any) -> builtins.bool:
    """Array API 2023.12 `isdtype(dtype, kind)` used by scikit-learn & scipy array_api_dispatch."""
    dt = _normalize_dtype(dtype)
    if isinstance(kind, tuple):
        return builtins.any(isdtype(dt, k) for k in kind)
    if isinstance(kind, str):
        if kind == "bool":
            return dt == bool_
        if kind in ("signed integer", "integral"):
            return dt == int32
        if kind == "unsigned integer":
            return False
        if kind == "real floating":
            return dt in (float32, float64)
        if kind == "complex floating":
            return dt in (complex64, complex128)
        if kind == "numeric":
            return dt in (int32, float32, float64, complex64, complex128)
        raise ValueError(f"Unknown dtype kind {kind!r}")
    return dt == _normalize_dtype(kind)


def can_cast(from_: object, to: object) -> builtins.bool:
    """Array API 2023.12 ``can_cast(from_, to)`` over supported GPU dtypes."""
    src = from_.dtype if isinstance(from_, Array) else _normalize_dtype(from_)
    dst = _normalize_dtype(to)
    if src == dst:
        return True
    allowed = {
        bool_: (int32, float32, float64, complex64, complex128),
        int32: (float32, float64, complex64, complex128),
        float32: (float64, complex64, complex128),
        float64: (complex128,),
        complex64: (complex128,),
        complex128: (),
    }
    return dst in allowed.get(src, ())


def result_type(*arrays_and_dtypes: object) -> np.dtype:
    """Array API 2023.12 `result_type(*arrays_and_dtypes)`."""
    dts = [x.dtype if isinstance(x, Array) else _normalize_dtype(x) for x in arrays_and_dtypes]
    return _promote(*dts)


def finfo(type_: object) -> np.finfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt not in (float32, float64, complex64, complex128):
        raise ValueError(f"finfo requires a floating-point dtype, got {dt}")
    return np.finfo(dt)


def iinfo(type_: object) -> np.iinfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt != int32:
        raise ValueError(f"iinfo requires an integer dtype, got {dt}")
    return np.iinfo(np.int32)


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
# NEP-18 __array_function__ dispatch registrations
# ---------------------------------------------------------------------------

def _check_reduction_kwargs(out: Any, where_arg: Any, initial: Any) -> builtins.bool:
    if out is not None:
        return False
    if where_arg is not _NO_VALUE and where_arg is not None:
        return False
    if initial is not _NO_VALUE and initial is not None:
        return False
    return True


def _make_reduce_handler(fn: Callable[..., Any], *, accept_dtype: builtins.bool = False):
    def handler(a, axis=None, dtype=None, out=None, keepdims=_NO_VALUE, initial=_NO_VALUE, where=_NO_VALUE):
        if not _check_reduction_kwargs(out, where, initial):
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        if accept_dtype:
            return fn(a, axis=axis, keepdims=kd, dtype=dtype)
        if dtype is not None:
            return NotImplemented
        return fn(a, axis=axis, keepdims=kd)
    return handler


def _make_var_std_handler(fn: Callable[..., Any]):
    def handler(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NO_VALUE, *, mean=_NO_VALUE, where=_NO_VALUE, correction=_NO_VALUE):
        if out is not None or dtype is not None:
            return NotImplemented
        if where is not _NO_VALUE and where is not None:
            return NotImplemented
        if mean is not _NO_VALUE and mean is not None:
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        corr = ddof if correction is _NO_VALUE else correction
        return fn(a, axis=axis, correction=float(corr), keepdims=kd)
    return handler


def _make_argext_handler(fn: Callable[..., Any]):
    def handler(a, axis=None, out=None, *, keepdims=_NO_VALUE):
        if out is not None:
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        return fn(a, axis=axis, keepdims=kd)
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
    if x is _NO_VALUE or y is _NO_VALUE:
        return NotImplemented
    return where(condition, x, y)


@_implements(np.clip)
def _np_clip(a, a_min=_NO_VALUE, a_max=_NO_VALUE, out=None, **kwargs):
    if out is not None:
        return NotImplemented
    lo = kwargs.pop("min", _NO_VALUE)
    hi = kwargs.pop("max", _NO_VALUE)
    if kwargs:
        return NotImplemented
    if a_min is not _NO_VALUE:
        lo = a_min
    if a_max is not _NO_VALUE:
        hi = a_max
    return clip(a, None if lo is _NO_VALUE else lo, None if hi is _NO_VALUE else hi)


@_implements(np.round, getattr(np, "around", None))
def _np_round(a, decimals=0, out=None):
    if out is not None:
        return NotImplemented
    return round(a, decimals=decimals)


@_implements(np.nan_to_num)
def _np_nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    return nan_to_num(x, copy=copy, nan=nan, posinf=posinf, neginf=neginf)


@_implements(np.reshape)
def _np_reshape(a, shape=_NO_VALUE, order="C", **kwargs):
    if order != "C":
        return NotImplemented
    if shape is _NO_VALUE:
        shape = kwargs.pop("newshape", _NO_VALUE)
    if shape is _NO_VALUE or kwargs:
        return NotImplemented
    return reshape(a, shape)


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
    if out is not None:
        return NotImplemented
    res = concat(arrays, axis=0 if axis is None else axis)
    return _cast(res, dtype) if dtype is not None else res


@_implements(np.stack)
def _np_stack(arrays, axis=0, out=None, *, dtype=None):
    if out is not None:
        return NotImplemented
    res = stack(arrays, axis=axis)
    return _cast(res, dtype) if dtype is not None else res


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
    if out is not None:
        return NotImplemented
    return trace(a, offset=offset, axis1=axis1, axis2=axis2, dtype=dtype)


@_implements(np.meshgrid)
def _np_meshgrid(*xi, copy=True, sparse=False, indexing="xy"):
    if sparse:
        return NotImplemented
    return meshgrid(*xi, indexing=indexing)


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
    if shape is not None or device is not None:
        return NotImplemented
    return zeros_like(a, dtype=dtype)


@_implements(np.ones_like)
def _np_ones_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if shape is not None or device is not None:
        return NotImplemented
    return ones_like(a, dtype=dtype)


@_implements(np.full_like)
def _np_full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if shape is not None or device is not None:
        return NotImplemented
    return full_like(a, fill_value, dtype=dtype)


@_implements(np.empty_like)
def _np_empty_like(prototype, dtype=None, order="K", subok=True, shape=None, *, device=None):
    if shape is not None or device is not None:
        return NotImplemented
    return empty_like(prototype, dtype=dtype)


@_implements(np.dot)
def _np_dot(a, b, out=None):
    if out is not None:
        return NotImplemented
    return dot(a, b)


@_implements(np.outer)
def _np_outer(a, b, out=None):
    if out is not None:
        return NotImplemented
    return outer(a, b)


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
    return can_cast(from_, to)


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


# ---------------------------------------------------------------------------
# Python Array API 2023.12 namespace object
# ---------------------------------------------------------------------------

array_api = types.SimpleNamespace(
    __array_api_version__=__array_api_version__,
    # Dtypes & constants
    float32=float32,
    float64=float64,
    int32=int32,
    bool=bool_,
    complex64=complex64,
    complex128=complex128,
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
    isclose=isclose,
    allclose=allclose,
    array_equal=array_equal,
    diag=diag,
    diagonal=diagonal,
    trace=trace,
)

# NEP-13 NumPy ufunc dispatch tables (used by Array.__array_ufunc__).
_NP_VECDEC = getattr(np, "vecdot", None)


def _reg_ufunc(table: Dict[Any, Any], name: str, fn: Callable[..., Any]) -> None:
    obj = getattr(np, name, None)
    if obj is not None:
        table[obj] = fn


_UFUNC_UNARY: Dict[Any, Any] = {}
for _uname, _ufn in (
    ("positive", positive),
    ("negative", negative),
    ("abs", abs),
    ("absolute", abs),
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
    ("floor", floor),
    ("ceil", ceil),
    ("trunc", trunc),
    ("rint", rint),
    ("sign", sign),
    ("square", square),
    ("reciprocal", reciprocal),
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
    ("fmod", fmod),
    ("power", pow),
    ("pow", pow),
    ("maximum", maximum),
    ("minimum", minimum),
    ("fmax", fmax),
    ("fmin", fmin),
    ("arctan2", atan2),
    ("hypot", hypot),
    ("copysign", copysign),
    ("logaddexp", logaddexp),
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

"""Thin GPU Array + Python Array API (2023.12) namespace backed by generic Slang shaders."""

from __future__ import annotations

import atexit
import builtins
import math
import struct
import types
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .runtime import Buffer, Device

__array_api_version__ = "2023.12"
float32 = np.dtype(np.float32)
int32 = np.dtype(np.int32)
bool_ = np.dtype(np.bool_)

_DTYPE_CODES = {float32: 0, int32: 1, bool_: 2}
_STORAGE_DTYPES = {float32: np.dtype(np.float32), int32: np.dtype(np.int32), bool_: np.dtype(np.int32)}

_DEFAULT_DEVICE: Optional[Device] = None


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
        raise ValueError(f"pahoe.Array supports up to 4D broadcast/transpose (got {len(vals)}D)")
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


def _is_scalar(x: object) -> bool:
    return isinstance(x, (int, float, bool, np.number, np.bool_))


def _normalize_dtype(dtype: object, *, default: Optional[np.dtype] = None) -> np.dtype:
    if dtype is None:
        if default is None:
            raise TypeError("dtype is required")
        return default
    if dtype is builtins.bool or dtype is np.bool_ or isinstance(dtype, np.dtype) and dtype == bool_:
        return bool_
    if dtype is builtins.int or (isinstance(dtype, np.dtype) and dtype == int32):
        return int32
    if dtype is builtins.float or (isinstance(dtype, np.dtype) and dtype == float32):
        return float32
    try:
        dt = np.dtype(dtype)
    except TypeError as exc:
        raise TypeError(f"Unsupported pahoe.Array dtype {dtype!r}") from exc
    if dt == bool_:
        return bool_
    if dt == int32:
        return int32
    if dt == float32:
        return float32
    if dt in (np.dtype(np.int8), np.dtype(np.int16), np.dtype(np.uint8), np.dtype(np.uint16)):
        return int32
    raise NotImplementedError(
        f"pahoe.Array supports float32, int32, and bool dtypes; got {dt}. "
        "Explicitly cast with astype/device transfer or use a supported dtype."
    )


def _infer_dtype(arr: np.ndarray) -> np.dtype:
    dt = arr.dtype
    if dt == np.bool_:
        return bool_
    if np.issubdtype(dt, np.integer):
        return int32
    if np.issubdtype(dt, np.floating):
        return float32
    raise NotImplementedError(
        f"pahoe.Array supports float32, int32, and bool dtypes; cannot infer from {dt}"
    )


def _scalar_dtype(value: object) -> np.dtype:
    if isinstance(value, (builtins.bool, np.bool_)):
        return bool_
    if isinstance(value, (builtins.int, np.integer)):
        return int32
    if isinstance(value, (builtins.float, np.floating)):
        return float32
    return _normalize_dtype(np.asarray(value).dtype)


def _storage_dtype(dtype: np.dtype) -> np.dtype:
    return _STORAGE_DTYPES[_normalize_dtype(dtype)]


def _dtype_code(dtype: np.dtype) -> int:
    return _DTYPE_CODES[_normalize_dtype(dtype)]


def _promote(*dtypes: np.dtype) -> np.dtype:
    raw = np.result_type(*[_normalize_dtype(d) for d in dtypes])
    if raw == np.bool_:
        return bool_
    if np.issubdtype(raw, np.integer):
        return int32
    if np.issubdtype(raw, np.floating):
        return float32
    raise NotImplementedError(f"Unsupported promoted dtype {raw}")


def _pad_buffer_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return shape if shape else (1,)


def _fill_bits(value: object, dtype: np.dtype) -> int:
    storage = np.asarray(value, dtype=dtype).astype(_storage_dtype(dtype)).reshape(1)
    return int(storage.view(np.uint32)[0])


def _cast(x: "Array", dtype: object) -> "Array":
    target = _normalize_dtype(dtype)
    if x.dtype == target:
        return x
    dev = x.device
    n = x.size
    out_buf = dev.buffer(_pad_buffer_shape(x.shape), _storage_dtype(target))
    kern = dev.cached_kernel("array/typed_cast.slang", entry="typed_cast", num_buffers=2, push_bytes=16)
    push = struct.pack("<IIII", n, _dtype_code(x.dtype), _dtype_code(target), 0)
    kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=target)


class Array:
    """Thin GPU array wrapping a Vulkan ``pahoe.Buffer`` with Array API 2023.12 semantics."""

    def __init__(self, buffer: Buffer, shape: Optional[Tuple[int, ...]] = None, dtype: Optional[object] = None):
        self._buffer = buffer
        self._shape = tuple(int(d) for d in (buffer.shape if shape is None else shape))
        if _prod(self._shape) != _prod(buffer.shape):
            raise ValueError(f"Buffer size {_prod(buffer.shape)} does not match shape {self._shape}")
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
        raw = self._buffer.to_numpy().reshape(self._shape)
        if self._dtype == bool_:
            return raw.astype(np.bool_, copy=False)
        return raw.astype(self._dtype, copy=False)

    def astype(self, dtype: object) -> "Array":
        return _cast(self, dtype)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.to_numpy()
        return arr.astype(dtype) if dtype is not None else arr

    def __array_namespace__(self, api_version: Optional[str] = None):
        if api_version is not None and api_version not in ("2022.12", "2023.12"):
            raise ValueError(f"Unsupported Array API version: {api_version!r}")
        return array_api

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NEP-13 bridge: route standard NumPy ufuncs (np.exp, np.add, ...) to Vulkan/Slang kernels."""
        # Yield to any foreign object implementing its own __array_ufunc__ protocol.
        for x in inputs:
            if not isinstance(x, (Array, np.ndarray)) and hasattr(x, "__array_ufunc__"):
                if x.__array_ufunc__ is not None:
                    return NotImplemented
        if method != "__call__" or kwargs:
            return NotImplemented
        un_fn = _UFUNC_UNARY.get(ufunc)
        if un_fn is not None and len(inputs) == 1:
            return un_fn(inputs[0])
        bin_fn = _UFUNC_BINARY.get(ufunc)
        if bin_fn is not None and len(inputs) == 2:
            return bin_fn(inputs[0], inputs[1])
        return NotImplemented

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
        return Array(self._buffer, tuple(int(d) for d in target), dtype=self._dtype)

    # --- Arithmetic & comparison operators ---
    def __neg__(self) -> "Array": return negative(self)
    def __pos__(self) -> "Array": return self
    def __abs__(self) -> "Array": return abs(self)

    def __add__(self, other) -> "Array": return add(self, other)
    def __radd__(self, other) -> "Array": return add(other, self)
    def __sub__(self, other) -> "Array": return subtract(self, other)
    def __rsub__(self, other) -> "Array": return subtract(other, self)
    def __mul__(self, other) -> "Array": return multiply(self, other)
    def __rmul__(self, other) -> "Array": return multiply(other, self)
    def __truediv__(self, other) -> "Array": return divide(self, other)
    def __rtruediv__(self, other) -> "Array": return divide(other, self)
    def __pow__(self, other) -> "Array": return pow(self, other)
    def __rpow__(self, other) -> "Array": return pow(other, self)
    def __matmul__(self, other) -> "Array": return matmul(self, other)

    def __eq__(self, other) -> "Array": return equal(self, other)  # type: ignore[override]
    def __ne__(self, other) -> "Array": return not_equal(self, other)  # type: ignore[override]
    def __lt__(self, other) -> "Array": return less(self, other)
    def __le__(self, other) -> "Array": return less_equal(self, other)
    def __gt__(self, other) -> "Array": return greater(self, other)
    def __ge__(self, other) -> "Array": return greater_equal(self, other)

    # --- Reductions ---
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return sum(self, axis=axis, keepdims=keepdims)

    def prod(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return prod(self, axis=axis, keepdims=keepdims)

    def all(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return all(self, axis=axis, keepdims=keepdims)

    def any(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return any(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return mean(self, axis=axis, keepdims=keepdims)

    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return max(self, axis=axis, keepdims=keepdims)

    def min(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return min(self, axis=axis, keepdims=keepdims)

    def var(self, axis: Optional[int] = None, correction: float = 0.0, keepdims: bool = False) -> "Array":
        return var(self, axis=axis, correction=correction, keepdims=keepdims)

    def std(self, axis: Optional[int] = None, correction: float = 0.0, keepdims: bool = False) -> "Array":
        return std(self, axis=axis, correction=correction, keepdims=keepdims)

    def argmax(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return argmax(self, axis=axis, keepdims=keepdims)


# ---------------------------------------------------------------------------
# Creation functions
# ---------------------------------------------------------------------------

def asarray(obj, *, dtype: Optional[object] = None, device: Optional[Device] = None) -> Array:
    if isinstance(obj, Array):
        sem = _normalize_dtype(dtype) if dtype is not None else obj.dtype
        if (device is None or obj.device is device) and sem == obj.dtype:
            return obj
        dev = device or obj.device
        arr = obj.to_numpy()
    else:
        np_arr = np.asarray(obj)
        sem = _normalize_dtype(dtype) if dtype is not None else _infer_dtype(np_arr)
        arr = np_arr
        dev = device or default_device()
    sem_arr = np.asarray(arr, dtype=sem)
    storage_arr = np.ascontiguousarray(sem_arr.astype(_storage_dtype(sem)))
    # 0-D scalar stored in a 1-element buffer while preserving () shape
    buf_shape = storage_arr.shape if storage_arr.shape else (1,)
    buf = dev.buffer(buf_shape, _storage_dtype(sem))
    buf.upload(storage_arr.reshape(buf_shape))
    return Array(buf, storage_arr.shape, dtype=sem)


def _unary(x: Array, entry: str, p0: float = 0.0, p1: float = 0.0) -> Array:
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
    out_buf = dev.buffer(x.shape if x.shape else (1,), np.float32)
    kern = dev.cached_kernel("array/unary.slang", entry=entry, num_buffers=2, push_bytes=12)
    kern.dispatch([x.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=struct.pack("<Iff", n, float(p0), float(p1)))
    return Array(out_buf, x.shape, dtype=float32)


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
    out_buf = dev.buffer(shp if shp else (1,), _storage_dtype(sem))
    if n > 0:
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
        out_buf = dev.buffer((builtins.max(n, 1),), np.float32)
        if n > 0:
            kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
            kern.dispatch([out_buf, out_buf], ((n + 1023) // 1024, 1, 1), push=struct.pack("<Iff", n, float(start), float(step)))
        return Array(out_buf, (n,), dtype=float32)
    out_buf = dev.buffer((builtins.max(n, 1),), np.int32)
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
        return full((num,), start, dtype=float32, device=device)
    step = (float(stop) - float(start)) / float(num - 1)
    dev = device or default_device()
    out_buf = dev.buffer((num,), np.float32)
    kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
    kern.dispatch([out_buf, out_buf], ((num + 1023) // 1024, 1, 1), push=struct.pack("<Iff", num, float(start), float(step)))
    return Array(out_buf, (num,), dtype=float32)


# ---------------------------------------------------------------------------
# Unary elementwise ops
# ---------------------------------------------------------------------------

def negative(x: Array) -> Array: return _unary(x, "unary_neg")
def abs(x: Array) -> Array: return _unary(x, "unary_abs")
def exp(x: Array) -> Array: return _unary(x, "unary_exp")
def log(x: Array) -> Array: return _unary(x, "unary_log")
def sqrt(x: Array) -> Array: return _unary(x, "unary_sqrt")
def sin(x: Array) -> Array: return _unary(x, "unary_sin")
def cos(x: Array) -> Array: return _unary(x, "unary_cos")
def tanh(x: Array) -> Array: return _unary(x, "unary_tanh")
def square(x: Array) -> Array: return _unary(x, "unary_square")
def reciprocal(x: Array) -> Array: return _unary(x, "unary_recip")
def relu(x: Array) -> Array: return _unary(x, "unary_relu")
def sigmoid(x: Array) -> Array: return _unary(x, "unary_sigmoid")
def silu(x: Array) -> Array: return _unary(x, "unary_silu")
def gelu(x: Array) -> Array: return _unary(x, "unary_gelu")
def clip(x: Array, min_val: float, max_val: float) -> Array: return _unary(x, "unary_clip", float(min_val), float(max_val))


# ---------------------------------------------------------------------------
# Binary elementwise ops (4D NumPy broadcast + zero-alloc scalar fast-path)
# ---------------------------------------------------------------------------

_ARITH_OPS = {"add": 0, "subtract": 1, "multiply": 2, "divide": 3, "pow": 4, "maximum": 5, "minimum": 6}
_COMPARE_OPS = {"equal": 7, "less": 8, "less_equal": 9, "greater": 10, "greater_equal": 11, "not_equal": 12}
_F32_BINARY_ENTRIES = {
    "add": "binary_add",
    "subtract": "binary_sub",
    "multiply": "binary_mul",
    "divide": "binary_div",
    "pow": "binary_pow",
    "maximum": "binary_max",
    "minimum": "binary_min",
}


def _binary(a, b, op_name: str) -> Array:
    is_cmp = op_name in _COMPARE_OPS
    op_code = _COMPARE_OPS[op_name] if is_cmp else _ARITH_OPS[op_name]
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
    common = _promote(dt_a, dt_b)
    if not is_cmp:
        if op_name == "divide":
            common = float32
        elif common == bool_ and op_name in ("add", "subtract", "multiply", "pow"):
            common = int32
    out_sem = bool_ if is_cmp else common
    out_storage = _storage_dtype(out_sem)
    common_code = _dtype_code(common)

    if a_scalar or b_scalar:
        arr = b if a_scalar else a
        arr = _cast(arr, common) if arr.dtype != common else arr
        scalar_val = a if a_scalar else b
        mode = 2 if a_scalar else 1
        dev = arr.device
        n = arr.size
        out_buf = dev.buffer(_pad_buffer_shape(arr.shape), out_storage)
        if common == float32 and not is_cmp:
            kern = dev.cached_kernel(
                "array/binary.slang", entry=_F32_BINARY_ENTRIES[op_name], num_buffers=3, push_bytes=64
            )
            push = struct.pack("<IIIf12I", n, 0, mode, float(scalar_val), *([0] * 12))
            kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
            return Array(out_buf, arr.shape, dtype=out_sem)
        kern = dev.cached_kernel("array/typed_binary.slang", entry="typed_binary", num_buffers=3, push_bytes=80)
        push = struct.pack(
            "<8I12I",
            n,
            op_code,
            0,
            mode,
            common_code,
            _fill_bits(scalar_val, common),
            0,
            0,
            *([0] * 12),
        )
        kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, arr.shape, dtype=out_sem)

    aa = _cast(a, common) if a.dtype != common else a
    bb = _cast(b, common) if b.dtype != common else b
    dev = aa.device
    out_shape = _broadcast_shapes(aa.shape, bb.shape)
    n = _prod(out_shape)
    out_buf = dev.buffer(_pad_buffer_shape(out_shape), out_storage)
    if common == float32 and not is_cmp and aa.shape == bb.shape:
        kern = dev.cached_kernel(
            "array/binary.slang", entry=_F32_BINARY_ENTRIES[op_name], num_buffers=3, push_bytes=64
        )
        push = struct.pack("<IIIf12I", n, 0, 0, 0.0, *([0] * 12))
        kern.dispatch([aa.buffer, bb.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=out_sem)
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
def pow(a, b) -> Array: return _binary(a, b, "pow")
def maximum(a, b) -> Array: return _binary(a, b, "maximum")
def minimum(a, b) -> Array: return _binary(a, b, "minimum")
def equal(a, b) -> Array: return _binary(a, b, "equal")
def not_equal(a, b) -> Array: return _binary(a, b, "not_equal")
def less(a, b) -> Array: return _binary(a, b, "less")
def less_equal(a, b) -> Array: return _binary(a, b, "less_equal")
def greater(a, b) -> Array: return _binary(a, b, "greater")
def greater_equal(a, b) -> Array: return _binary(a, b, "greater_equal")


# ---------------------------------------------------------------------------
# Shape & Linear Algebra ops
# ---------------------------------------------------------------------------

def reshape(x: Array, shape: Tuple[int, ...]) -> Array:
    return x.reshape(shape)


def squeeze(x: Array, axis: Optional[int] = None) -> Array:
    if axis is None:
        return x.reshape(tuple(d for d in x.shape if d != 1))
    ax = axis % x.ndim
    if x.shape[ax] != 1:
        raise ValueError(f"Cannot squeeze axis {axis} of length {x.shape[ax]}")
    return x.reshape(x.shape[:ax] + x.shape[ax + 1 :])


def expand_dims(x: Array, axis: int) -> Array:
    ax = axis if axis >= 0 else x.ndim + 1 + axis
    return x.reshape(x.shape[:ax] + (1,) + x.shape[ax:])


def permute_dims(x: Array, axes: Sequence[int]) -> Array:
    ax = tuple(int(a) % x.ndim for a in axes)
    if len(ax) != x.ndim or len(set(ax)) != x.ndim:
        raise ValueError(f"Invalid permutation {axes} for {x.ndim}D array")
    in_strides = _row_major_strides(x.shape)
    out_shape = tuple(x.shape[a] for a in ax)
    perm_strides = tuple(in_strides[a] for a in ax)

    dev = x.device
    n = x.size
    oshp4 = _pad4(out_shape, pad=1)
    istr4 = _pad4(perm_strides, pad=0)
    if x.dtype == float32:
        out_buf = dev.buffer(_pad_buffer_shape(out_shape), np.float32)
        kern = dev.cached_kernel("array/linalg.slang", entry="transpose_nd", num_buffers=3, push_bytes=48)
        push = struct.pack("<IIII4I4I", n, x.ndim, 0, 0, *oshp4, *istr4)
        kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, out_shape, dtype=float32)
    out_buf = dev.buffer(_pad_buffer_shape(out_shape), _storage_dtype(x.dtype))
    kern = dev.cached_kernel("array/typed_select.slang", entry="typed_transpose_nd", num_buffers=4, push_bytes=80)
    push = struct.pack("<4I4I4I4I4I", n, x.ndim, 0, 0, *oshp4, *istr4, *([0] * 8))
    kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=x.dtype)


def transpose(x: Array, axes: Optional[Sequence[int]] = None) -> Array:
    if axes is None:
        axes = tuple(reversed(range(x.ndim)))
    return permute_dims(x, axes)


def matmul(a: Array, b: Array) -> Array:
    if a.dtype != float32 or b.dtype != float32:
        raise TypeError("matmul currently supports float32 arrays (use .astype(float32) to cast)")
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(f"matmul requires >= 2D arrays (got {a.shape} and {b.shape})")
    M, K = a.shape[-2], a.shape[-1]
    K2, N = b.shape[-2], b.shape[-1]
    if K != K2:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    if a.shape[:-2] != b.shape[:-2]:
        raise ValueError(f"matmul batch shapes must match (got {a.shape[:-2]} vs {b.shape[:-2]})")

    batch_shape = a.shape[:-2]
    B = _prod(batch_shape) if batch_shape else 1
    out_shape = batch_shape + (M, N)

    dev = a.device
    out_buf = dev.buffer(out_shape, np.float32)
    kern = dev.cached_kernel("array/linalg.slang", entry="matmul_batched", num_buffers=3, push_bytes=48)
    push = struct.pack("<IIII8I", B, M, N, K, *([0] * 8))
    kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 63) // 64, (M + 63) // 64, B), push=push)
    return Array(out_buf, out_shape)


# ---------------------------------------------------------------------------
# Subgroup-accelerated reductions (WaveActiveSum / WaveActiveMax / WaveActiveMin)
# ---------------------------------------------------------------------------

def _reduction_geometry(
    x: Array, axis: Optional[int], keepdims: bool
) -> tuple[int, int, int, Tuple[int, ...]]:
    if axis is None:
        outer, reduce_len, inner = 1, x.size, 1
        out_shape = (1,) * x.ndim if keepdims else ()
    else:
        ax = axis % x.ndim
        outer = _prod(x.shape[:ax])
        reduce_len = x.shape[ax]
        inner = _prod(x.shape[ax + 1 :])
        out_shape = (
            x.shape[:ax] + (1,) + x.shape[ax + 1 :]
            if keepdims
            else x.shape[:ax] + x.shape[ax + 1 :]
        )
    return outer, reduce_len, inner, out_shape


def _reduce(x: Array, entry: str, axis: Optional[int], keepdims: bool, divide_by_len: bool = False) -> Array:
    if x.dtype != float32:
        raise TypeError("_reduce is the float32 kernel path; cast or use a typed reduction")
    outer, reduce_len, inner, out_shape = _reduction_geometry(x, axis, keepdims)
    dev = x.device
    total_out = outer * inner
    out_buf = dev.buffer(out_shape if out_shape else (1,), np.float32)
    kern = dev.cached_kernel("array/reduce.slang", entry=entry, num_buffers=2, push_bytes=16)
    push = struct.pack("<IIII", outer, reduce_len, inner, 1 if divide_by_len else 0)
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=float32)


def _typed_reduce(
    x: Array,
    op: int,
    axis: Optional[int],
    keepdims: bool,
    out_dtype: np.dtype,
    divide_by_len: bool = False,
) -> Array:
    outer, reduce_len, inner, out_shape = _reduction_geometry(x, axis, keepdims)
    dev = x.device
    total_out = outer * inner
    out_buf = dev.buffer(out_shape if out_shape else (1,), _storage_dtype(out_dtype))
    kern = dev.cached_kernel("array/typed_reduce.slang", entry="typed_reduce", num_buffers=2, push_bytes=32)
    push = struct.pack(
        "<IIIIIIII",
        outer,
        reduce_len,
        inner,
        op,
        _dtype_code(x.dtype),
        _dtype_code(out_dtype),
        1 if divide_by_len else 0,
        0,
    )
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=out_dtype)


def sum(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    if x.dtype == float32:
        return _reduce(x, "reduce_sum", axis, keepdims, divide_by_len=False)
    return _typed_reduce(x, 0, axis, keepdims, int32)


def prod(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(x, 1, axis, keepdims, x.dtype)


def all(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(x, 4, axis, keepdims, bool_)


def any(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(x, 5, axis, keepdims, bool_)


def mean(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    if x.dtype != float32:
        x = _cast(x, float32)
    return _reduce(x, "reduce_sum", axis, keepdims, divide_by_len=True)


def max(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    if x.dtype == float32:
        return _reduce(x, "reduce_max", axis, keepdims, divide_by_len=False)
    return _typed_reduce(x, 2, axis, keepdims, x.dtype)


def min(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    if x.dtype == float32:
        return _reduce(x, "reduce_min", axis, keepdims, divide_by_len=False)
    return _typed_reduce(x, 3, axis, keepdims, x.dtype)


def argmax(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _typed_reduce(x, 6, axis, keepdims, int32)


def var(x: Array, axis: Optional[int] = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    mu = mean(x, axis=axis, keepdims=True)
    diff = x - mu
    sq_sum = sum(square(diff), axis=axis, keepdims=keepdims)
    n = x.size if axis is None else x.shape[axis % x.ndim]
    denom = float(n) - float(correction)
    return sq_sum / denom


def std(x: Array, axis: Optional[int] = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    return sqrt(var(x, axis=axis, correction=correction, keepdims=keepdims))


# ---------------------------------------------------------------------------
# Selection, slicing, concat & stack (shaders/array/select.slang)
# ---------------------------------------------------------------------------

def where(condition, x, y) -> Array:
    """Elementwise selection ``condition ? x : y`` with up to 4D NumPy broadcasting."""
    dev = next((a.device for a in (condition, x, y) if isinstance(a, Array)), None) or default_device()
    c_arr = condition if isinstance(condition, Array) else asarray(condition, device=dev)
    x_arr = x if isinstance(x, Array) else asarray(x, device=dev)
    y_arr = y if isinstance(y, Array) else asarray(y, device=dev)
    result_dtype = _promote(x_arr.dtype, y_arr.dtype)
    x_arr = _cast(x_arr, result_dtype) if x_arr.dtype != result_dtype else x_arr
    y_arr = _cast(y_arr, result_dtype) if y_arr.dtype != result_dtype else y_arr

    out_shape = _broadcast_shapes(_broadcast_shapes(c_arr.shape, x_arr.shape), y_arr.shape)
    n = _prod(out_shape)
    out_buf = dev.buffer(_pad_buffer_shape(out_shape), _storage_dtype(result_dtype))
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
    # Expand Ellipsis
    if Ellipsis in key:
        idx = key.index(Ellipsis)
        if Ellipsis in key[idx + 1 :]:
            raise IndexError("an index can only have a single ellipsis ('...')")
        n_fill = x.ndim - (len(key) - 1)
        key = key[:idx] + (slice(None),) * builtins.max(0, n_fill) + key[idx + 1 :]
    if len(key) > x.ndim:
        raise IndexError(f"too many indices for {x.ndim}D array")
    key = key + (slice(None),) * (x.ndim - len(key))

    in_strides = _row_major_strides(x.shape)
    starts, steps, slice_shape, out_shape = [], [], [], []
    for dim, k in zip(x.shape, key):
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
            if step <= 0:
                raise NotImplementedError("pahoe.Array slicing currently requires positive step")
            length = builtins.max(0, (sp - st + step - 1) // step)
            starts.append(st)
            steps.append(step)
            slice_shape.append(length)
            out_shape.append(length)
        else:
            raise TypeError(f"Unsupported index type: {type(k).__name__}")

    out_shape_t = tuple(out_shape)
    n = _prod(out_shape_t)
    dev = x.device
    out_buf = dev.buffer(out_shape_t if out_shape_t else (1,), _storage_dtype(x.dtype))
    if n > 0:
        kern = dev.cached_kernel("array/typed_select.slang", entry="typed_slice_4d", num_buffers=4, push_bytes=80)
        oshp4 = _pad4(slice_shape, pad=1)
        istr4 = _pad4(in_strides, pad=0)
        st4 = _pad4(starts, pad=0)
        step4 = _pad4(steps, pad=1)
        push = struct.pack("<4I4I4I4I4I", n, 0, 0, 0, *oshp4, *istr4, *st4, *step4)
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape_t, dtype=x.dtype)


def concat(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Concatenate a non-empty sequence of ``pahoe.Array``s along ``axis``."""
    arrs = list(arrays)
    if not arrs:
        raise ValueError("concat requires at least one array")
    first = arrs[0]
    ax = axis % first.ndim
    for a in arrs[1:]:
        if a.ndim != first.ndim or a.shape[:ax] != first.shape[:ax] or a.shape[ax + 1 :] != first.shape[ax + 1 :]:
            raise ValueError(f"Incompatible shapes for concat along axis {axis}: {[x.shape for x in arrs]}")

    outer = _prod(first.shape[:ax])
    inner = _prod(first.shape[ax + 1 :])
    dst_axis = builtins.sum(a.shape[ax] for a in arrs)
    out_shape = first.shape[:ax] + (dst_axis,) + first.shape[ax + 1 :]
    result_dtype = _promote(*[a.dtype for a in arrs])
    arrs = [_cast(a, result_dtype) if a.dtype != result_dtype else a for a in arrs]

    dev = first.device
    out_buf = dev.buffer(out_shape, _storage_dtype(result_dtype))
    kern = dev.cached_kernel("array/typed_select.slang", entry="typed_concat_copy", num_buffers=4, push_bytes=80)

    offset = 0
    for a in arrs:
        src_axis = a.shape[ax]
        n = outer * src_axis * inner
        if n > 0:
            push = struct.pack("<4I4I12I", outer, src_axis, dst_axis, inner, offset, 0, 0, 0, *([0] * 12))
            kern.dispatch([a.buffer, a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        offset += src_axis
    return Array(out_buf, out_shape, dtype=result_dtype)


def stack(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Stack a sequence of same-shaped ``pahoe.Array``s along a new ``axis``."""
    arrs = list(arrays)
    if not arrs:
        raise ValueError("stack requires at least one array")
    return concat([expand_dims(a, axis) for a in arrs], axis=axis)


def from_dlpack(x: Any, *, device: Optional[Device] = None) -> Array:
    """Import any object implementing the Python DLPack protocol (`__dlpack__`) into a GPU `pahoe.Array`."""
    if isinstance(x, Array):
        if device is None or x.device is device:
            return x
        return asarray(x.to_numpy(), dtype=x.dtype, device=device)
    arr = np.from_dlpack(x)
    return asarray(arr, device=device)


def astype(x: Array, dtype: object, *, copy: bool = True) -> Array:
    """Array API 2023.12 free-function `astype(x, dtype)`."""
    target = _normalize_dtype(dtype)
    if not copy and x.dtype == target:
        return x
    return x.astype(target)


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
            return dt == float32
        if kind == "complex floating":
            return False
        if kind == "numeric":
            return dt in (int32, float32)
        raise ValueError(f"Unknown dtype kind {kind!r}")
    return dt == _normalize_dtype(kind)


def result_type(*arrays_and_dtypes: object) -> np.dtype:
    """Array API 2023.12 `result_type(*arrays_and_dtypes)`."""
    dts = [x.dtype if isinstance(x, Array) else _normalize_dtype(x) for x in arrays_and_dtypes]
    return _promote(*dts)


def finfo(type_: object) -> np.finfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt != float32:
        raise ValueError(f"finfo requires a floating-point dtype, got {dt}")
    return np.finfo(np.float32)


def iinfo(type_: object) -> np.iinfo:
    dt = type_.dtype if isinstance(type_, Array) else _normalize_dtype(type_)
    if dt != int32:
        raise ValueError(f"iinfo requires an integer dtype, got {dt}")
    return np.iinfo(np.int32)


def zeros_like(x: Array, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    return zeros(x.shape, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


def ones_like(x: Array, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    return ones(x.shape, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


def full_like(x: Array, fill_value: object, *, dtype: object = None, device: Optional[Device] = None) -> Array:
    return full(x.shape, fill_value, dtype=x.dtype if dtype is None else dtype, device=device or x.device)


# ---------------------------------------------------------------------------
# Python Array API 2023.12 namespace object
# ---------------------------------------------------------------------------

array_api = types.SimpleNamespace(
    __array_api_version__=__array_api_version__,
    float32=float32,
    int32=int32,
    bool=bool_,
    Array=Array,
    asarray=asarray,
    astype=astype,
    from_dlpack=from_dlpack,
    isdtype=isdtype,
    result_type=result_type,
    finfo=finfo,
    iinfo=iinfo,
    zeros=zeros,
    ones=ones,
    full=full,
    zeros_like=zeros_like,
    ones_like=ones_like,
    full_like=full_like,
    arange=arange,
    linspace=linspace,
    reshape=reshape,
    squeeze=squeeze,
    expand_dims=expand_dims,
    permute_dims=permute_dims,
    transpose=transpose,
    negative=negative,
    positive=lambda x: x,
    abs=abs,
    exp=exp,
    log=log,
    sqrt=sqrt,
    sin=sin,
    cos=cos,
    tanh=tanh,
    square=square,
    reciprocal=reciprocal,
    clip=clip,
    add=add,
    subtract=subtract,
    multiply=multiply,
    divide=divide,
    pow=pow,
    maximum=maximum,
    minimum=minimum,
    equal=equal,
    not_equal=not_equal,
    less=less,
    less_equal=less_equal,
    greater=greater,
    greater_equal=greater_equal,
    matmul=matmul,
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
    where=where,
    concat=concat,
    stack=stack,
)

# NEP-13 NumPy ufunc dispatch tables (used by Array.__array_ufunc__).
_UFUNC_UNARY: Dict[Any, Any] = {
    np.negative: negative,
    np.abs: abs,
    np.absolute: abs,
    np.exp: exp,
    np.log: log,
    np.sqrt: sqrt,
    np.sin: sin,
    np.cos: cos,
    np.tanh: tanh,
    np.square: square,
    np.reciprocal: reciprocal,
}

_UFUNC_BINARY: Dict[Any, Any] = {
    np.add: add,
    np.subtract: subtract,
    np.multiply: multiply,
    np.divide: divide,
    np.true_divide: divide,
    np.power: pow,
    np.maximum: maximum,
    np.minimum: minimum,
    np.equal: equal,
    np.not_equal: not_equal,
    np.less: less,
    np.less_equal: less_equal,
    np.greater: greater,
    np.greater_equal: greater_equal,
}

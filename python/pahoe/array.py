"""Thin GPU Array + Python Array API (2023.12) namespace backed by generic Slang shaders."""

from __future__ import annotations

import atexit
import builtins
import math
import struct
import types
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .runtime import Buffer, Device

__array_api_version__ = "2023.12"
float32 = np.dtype(np.float32)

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


class Array:
    """Thin GPU array wrapping a Vulkan ``pahoe.Buffer`` with Array API 2023.12 semantics."""

    def __init__(self, buffer: Buffer, shape: Optional[Tuple[int, ...]] = None):
        self._buffer = buffer
        self._shape = tuple(int(d) for d in (buffer.shape if shape is None else shape))
        if _prod(self._shape) != _prod(buffer.shape):
            raise ValueError(f"Buffer size {_prod(buffer.shape)} does not match shape {self._shape}")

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
        return self._buffer.dtype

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
        return self._buffer.to_numpy().reshape(self._shape)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.to_numpy()
        return arr.astype(dtype) if dtype is not None else arr

    def __array_namespace__(self, api_version: Optional[str] = None):
        if api_version is not None and api_version not in ("2022.12", "2023.12"):
            raise ValueError(f"Unsupported Array API version: {api_version!r}")
        return array_api

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized 0-D Array")
        return self._shape[0]

    def __float__(self) -> float:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to Python scalars")
        return float(self.to_numpy().reshape(()))

    def __int__(self) -> int:
        return int(float(self))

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
        return Array(self._buffer, tuple(int(d) for d in target))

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
    def __lt__(self, other) -> "Array": return less(self, other)
    def __le__(self, other) -> "Array": return less_equal(self, other)
    def __gt__(self, other) -> "Array": return greater(self, other)
    def __ge__(self, other) -> "Array": return greater_equal(self, other)

    # --- Reductions ---
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> "Array":
        return sum(self, axis=axis, keepdims=keepdims)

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

def asarray(obj, *, dtype=np.float32, device: Optional[Device] = None) -> Array:
    if isinstance(obj, Array):
        if device is None or obj.device is device:
            return obj
        arr = obj.to_numpy()
    else:
        arr = np.asarray(obj, dtype=dtype)
    dev = device or default_device()
    c = np.ascontiguousarray(arr, dtype=np.float32)
    # 0-D scalar stored in a 1-element buffer while preserving () shape
    buf_shape = c.shape if c.shape else (1,)
    buf = dev.buffer(buf_shape, np.float32)
    buf.upload(c.reshape(buf_shape))
    return Array(buf, c.shape)


def _unary(x: Array, entry: str, p0: float = 0.0, p1: float = 0.0) -> Array:
    dev = x.device
    n = x.size
    out_buf = dev.buffer(x.shape if x.shape else (1,), np.float32)
    kern = dev.cached_kernel("array/unary.slang", entry=entry, num_buffers=2, push_bytes=12)
    kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<Iff", n, float(p0), float(p1)))
    return Array(out_buf, x.shape)


def full(shape: Union[int, Sequence[int]], fill_value: float, *, device: Optional[Device] = None) -> Array:
    dev = device or default_device()
    shp = _normalize_shape(shape)
    n = _prod(shp)
    out_buf = dev.buffer(shp if shp else (1,), np.float32)
    kern = dev.cached_kernel("array/unary.slang", entry="unary_fill", num_buffers=2, push_bytes=12)
    kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<Iff", n, float(fill_value), 0.0))
    return Array(out_buf, shp)


def zeros(shape: Union[int, Sequence[int]], *, device: Optional[Device] = None) -> Array:
    return full(shape, 0.0, device=device)


def ones(shape: Union[int, Sequence[int]], *, device: Optional[Device] = None) -> Array:
    return full(shape, 1.0, device=device)


def arange(start: float, stop: Optional[float] = None, step: float = 1.0, *, device: Optional[Device] = None) -> Array:
    if stop is None:
        start, stop = 0.0, float(start)
    n = builtins.max(0, int(math.ceil((float(stop) - float(start)) / float(step))))
    dev = device or default_device()
    out_buf = dev.buffer((builtins.max(n, 1),), np.float32)
    if n > 0:
        kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
        kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<Iff", n, float(start), float(step)))
    return Array(out_buf, (n,))


def linspace(start: float, stop: float, num: int, *, device: Optional[Device] = None) -> Array:
    if num <= 1:
        return full((num,), start, device=device)
    step = (float(stop) - float(start)) / float(num - 1)
    dev = device or default_device()
    out_buf = dev.buffer((num,), np.float32)
    kern = dev.cached_kernel("array/unary.slang", entry="unary_arange", num_buffers=2, push_bytes=12)
    kern.dispatch([out_buf, out_buf], ((num + 255) // 256, 1, 1), push=struct.pack("<Iff", num, float(start), float(step)))
    return Array(out_buf, (num,))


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

def _binary(a, b, entry: str) -> Array:
    if isinstance(a, Array) and _is_scalar(b):
        dev = a.device
        n = a.size
        out_buf = dev.buffer(a.shape if a.shape else (1,), np.float32)
        kern = dev.cached_kernel("array/binary.slang", entry=entry, num_buffers=3, push_bytes=64)
        push = struct.pack("<IIIf12I", n, 0, 1, float(b), *([0] * 12))
        kern.dispatch([a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, a.shape)

    if _is_scalar(a) and isinstance(b, Array):
        dev = b.device
        n = b.size
        out_buf = dev.buffer(b.shape if b.shape else (1,), np.float32)
        kern = dev.cached_kernel("array/binary.slang", entry=entry, num_buffers=3, push_bytes=64)
        push = struct.pack("<IIIf12I", n, 0, 2, float(a), *([0] * 12))
        kern.dispatch([b.buffer, b.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, b.shape)

    if not isinstance(a, Array):
        a = asarray(a, device=b.device if isinstance(b, Array) else None)
    if not isinstance(b, Array):
        b = asarray(b, device=a.device)

    dev = a.device
    out_shape = _broadcast_shapes(a.shape, b.shape)
    n = _prod(out_shape)
    out_buf = dev.buffer(out_shape if out_shape else (1,), np.float32)
    kern = dev.cached_kernel("array/binary.slang", entry=entry, num_buffers=3, push_bytes=64)

    if a.shape == b.shape:
        push = struct.pack("<IIIf12I", n, 0, 0, 0.0, *([0] * 12))
    else:
        oshp = _pad4(out_shape, pad=1)
        astr = _broadcast_strides(a.shape, out_shape)
        bstr = _broadcast_strides(b.shape, out_shape)
        push = struct.pack("<IIIf4I4I4I", n, len(out_shape), 0, 0.0, *oshp, *astr, *bstr)

    kern.dispatch([a.buffer, b.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape)


def add(a, b) -> Array: return _binary(a, b, "binary_add")
def subtract(a, b) -> Array: return _binary(a, b, "binary_sub")
def multiply(a, b) -> Array: return _binary(a, b, "binary_mul")
def divide(a, b) -> Array: return _binary(a, b, "binary_div")
def pow(a, b) -> Array: return _binary(a, b, "binary_pow")
def maximum(a, b) -> Array: return _binary(a, b, "binary_max")
def minimum(a, b) -> Array: return _binary(a, b, "binary_min")
def equal(a, b) -> Array: return _binary(a, b, "binary_eq")
def less(a, b) -> Array: return _binary(a, b, "binary_lt")
def less_equal(a, b) -> Array: return _binary(a, b, "binary_le")
def greater(a, b) -> Array: return _binary(a, b, "binary_gt")
def greater_equal(a, b) -> Array: return _binary(a, b, "binary_ge")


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
    out_buf = dev.buffer(out_shape, np.float32)
    kern = dev.cached_kernel("array/linalg.slang", entry="transpose_nd", num_buffers=3, push_bytes=48)
    oshp4 = _pad4(out_shape, pad=1)
    istr4 = _pad4(perm_strides, pad=0)
    push = struct.pack("<IIII4I4I", n, x.ndim, 0, 0, *oshp4, *istr4)
    kern.dispatch([x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape)


def transpose(x: Array, axes: Optional[Sequence[int]] = None) -> Array:
    if axes is None:
        axes = tuple(reversed(range(x.ndim)))
    return permute_dims(x, axes)


def matmul(a: Array, b: Array) -> Array:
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

def _reduce(x: Array, entry: str, axis: Optional[int], keepdims: bool, divide_by_len: bool = False) -> Array:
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

    dev = x.device
    total_out = outer * inner
    out_buf = dev.buffer(out_shape if out_shape else (1,), np.float32)
    kern = dev.cached_kernel("array/reduce.slang", entry=entry, num_buffers=2, push_bytes=16)
    push = struct.pack("<IIII", outer, reduce_len, inner, 1 if divide_by_len else 0)
    kern.dispatch([x.buffer, out_buf], (total_out, 1, 1), push=push)
    return Array(out_buf, out_shape)


def sum(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _reduce(x, "reduce_sum", axis, keepdims, divide_by_len=False)


def mean(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _reduce(x, "reduce_sum", axis, keepdims, divide_by_len=True)


def max(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _reduce(x, "reduce_max", axis, keepdims, divide_by_len=False)


def min(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _reduce(x, "reduce_min", axis, keepdims, divide_by_len=False)


def argmax(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    return _reduce(x, "reduce_argmax", axis, keepdims, divide_by_len=False)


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

    out_shape = _broadcast_shapes(_broadcast_shapes(c_arr.shape, x_arr.shape), y_arr.shape)
    n = _prod(out_shape)
    out_buf = dev.buffer(out_shape if out_shape else (1,), np.float32)
    kern = dev.cached_kernel("array/select.slang", entry="where_4d", num_buffers=4, push_bytes=80)
    oshp = _pad4(out_shape, pad=1)
    cs = _broadcast_strides(c_arr.shape, out_shape)
    xs = _broadcast_strides(x_arr.shape, out_shape)
    ys = _broadcast_strides(y_arr.shape, out_shape)
    push = struct.pack("<4I4I4I4I4I", n, 0, 0, 0, *oshp, *cs, *xs, *ys)
    kern.dispatch([c_arr.buffer, x_arr.buffer, y_arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape)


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
    out_buf = dev.buffer(out_shape_t if out_shape_t else (1,), np.float32)
    if n > 0:
        kern = dev.cached_kernel("array/select.slang", entry="slice_4d", num_buffers=4, push_bytes=80)
        oshp4 = _pad4(slice_shape, pad=1)
        istr4 = _pad4(in_strides, pad=0)
        st4 = _pad4(starts, pad=0)
        step4 = _pad4(steps, pad=1)
        push = struct.pack("<4I4I4I4I4I", n, 0, 0, 0, *oshp4, *istr4, *st4, *step4)
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape_t)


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

    dev = first.device
    out_buf = dev.buffer(out_shape, np.float32)
    kern = dev.cached_kernel("array/select.slang", entry="concat_copy", num_buffers=4, push_bytes=80)

    offset = 0
    for a in arrs:
        src_axis = a.shape[ax]
        n = outer * src_axis * inner
        if n > 0:
            push = struct.pack("<4I4I12I", outer, src_axis, dst_axis, inner, offset, 0, 0, 0, *([0] * 12))
            kern.dispatch([a.buffer, a.buffer, a.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        offset += src_axis
    return Array(out_buf, out_shape)


def stack(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Stack a sequence of same-shaped ``pahoe.Array``s along a new ``axis``."""
    arrs = list(arrays)
    if not arrs:
        raise ValueError("stack requires at least one array")
    return concat([expand_dims(a, axis) for a in arrs], axis=axis)


# ---------------------------------------------------------------------------
# Python Array API 2023.12 namespace object
# ---------------------------------------------------------------------------

array_api = types.SimpleNamespace(
    __array_api_version__=__array_api_version__,
    float32=float32,
    Array=Array,
    asarray=asarray,
    zeros=zeros,
    ones=ones,
    full=full,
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
    less=less,
    less_equal=less_equal,
    greater=greater,
    greater_equal=greater_equal,
    matmul=matmul,
    sum=sum,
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

"""_array_core — core Array class, device/buffer helpers, and base ops (internal module)."""
# ruff: noqa: F811

from __future__ import annotations

import atexit
import builtins
import contextlib
import math
import struct
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np

from ._pretty import fmt_bytes, render_box
from .runtime import Buffer, Device

if TYPE_CHECKING:
    from ._array_api_namespace import (
        _NP_MATVEC,
        _NP_VECDEC,
        _NP_VECMAT,
        _PREDICATE_UFUNCS,
        _UFUNC_BINARY,
        _UFUNC_UNARY,
        array_api,
    )
    from ._array_indexing import (
        _setitem_array,
        _slice_array,
        concat,
        take,
        where,
    )
    from ._array_indexing import compress as _op_compress
    from ._array_indexing import nonzero as _op_nonzero
    from ._array_indexing import put as _op_put
    from ._array_order import argpartition as _op_argpartition
    from ._array_order import (
        argsort,
        searchsorted,
        sort,
    )
    from ._array_order import partition as _op_partition
    from ._array_ufuncs import (
        _c64_dispatch,
        _c128_shape_kernel,
        _c128_shape_push,
        abs,
        add,
        bitwise_and,
        bitwise_invert,
        bitwise_left_shift,
        bitwise_or,
        bitwise_right_shift,
        bitwise_xor,
        conj,
        divide,
        equal,
        floor_divide,
        greater,
        greater_equal,
        imag,
        isnan,
        less,
        less_equal,
        logical_and,
        logical_not,
        logical_or,
        maximum,
        minimum,
        multiply,
        negative,
        not_equal,
        positive,
        pow,
        real,
        remainder,
        sqrt,
        square,
        subtract,
    )
    from ._array_ufuncs import clip as _op_clip
    from ._array_ufuncs import round as _op_round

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


class _Float64UnavailableError(RuntimeError):
    """Raised when a device lacks Vulkan shaderFloat64 for float64/complex128 ops."""


_CPU_FALLBACK_LOCAL = threading.local()


def _is_cpu_fallback_enabled() -> builtins.bool:
    stack = getattr(_CPU_FALLBACK_LOCAL, "stack", None)
    return builtins.bool(stack[-1]) if stack else False


@contextlib.contextmanager
def cpu_fallback(enabled: builtins.bool = True) -> Iterator[None]:
    """Opt in (thread-locally) to host NumPy staging for unimplemented ops or missing shaderFloat64.

    By default pahoehoe fails loudly (returning ``NotImplemented`` -> ``TypeError`` for
    unimplemented NEP-13/18 calls, and raising ``RuntimeError`` when ``shaderFloat64`` is
    absent). Foreign ``__array_ufunc__`` / ``__array_function__`` objects and ``ndarray``
    subclasses such as ``MaskedArray`` still defer cleanly inside this context.
    """
    stack = getattr(_CPU_FALLBACK_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CPU_FALLBACK_LOCAL.stack = stack
    stack.append(builtins.bool(enabled))
    try:
        yield
    finally:
        stack.pop()


def _require_float64(dev: Device, op: str = "float64/complex128") -> None:
    if not dev.info().has_float64:
        raise _Float64UnavailableError(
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
    x = x.contiguous()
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


def _array_from_numpy_staged(value: Any, dtype: Optional[object], dev: Device) -> "Array":
    """Upload raw NumPy array bytes without invoking shaderFloat64 checks or GPU fill shaders."""
    arr = np.asarray(value)
    sem = _normalize_dtype(dtype) if dtype is not None else _infer_dtype(arr, preserve_numpy=True)
    sem_arr = np.array(arr, dtype=sem, copy=True, order="C")
    storage_arr = np.ascontiguousarray(sem_arr.astype(_storage_dtype(sem)))
    if storage_arr.shape != sem_arr.shape:
        storage_arr = storage_arr.reshape(sem_arr.shape)
    buf_shape = _pad_buffer_shape(storage_arr.shape)
    buf = dev.buffer(buf_shape, _storage_dtype(sem))
    if storage_arr.size > 0:
        buf.upload(storage_arr.reshape(buf_shape))
    return Array(buf, storage_arr.shape, dtype=sem)


def _unwrap_arrays(obj: Any) -> Any:
    if isinstance(obj, Array):
        return obj.to_numpy()
    if isinstance(obj, tuple):
        return tuple(_unwrap_arrays(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap_arrays(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _unwrap_arrays(v) for k, v in obj.items()}
    return obj


def _rewrap_arrays(obj: Any, dev: Device, *, allow_f64_stage: builtins.bool = False) -> Any:
    if isinstance(obj, np.ndarray):
        dt = _normalize_dtype(obj.dtype)
        if allow_f64_stage and _is_64bit_dtype(dt) and not dev.info().has_float64:
            return _array_from_numpy_staged(obj, dt, dev)
        return asarray(obj, dtype=dt, device=dev)
    if isinstance(obj, np.generic):
        return obj.item() if isinstance(obj, (np.bool_,)) else obj
    if isinstance(obj, tuple):
        return tuple(_rewrap_arrays(x, dev, allow_f64_stage=allow_f64_stage) for x in obj)
    if isinstance(obj, list):
        return [_rewrap_arrays(x, dev, allow_f64_stage=allow_f64_stage) for x in obj]
    return obj


def _stage_np_call(
    dev: Device,
    op_name: str,
    np_func: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    *,
    allow_f64_stage: builtins.bool = False,
) -> Any:
    u_args = _unwrap_arrays(args)
    u_kwargs = _unwrap_arrays(kwargs)
    dev._record_staged(op_name)
    res = np_func(*u_args, **u_kwargs)
    return _rewrap_arrays(res, dev, allow_f64_stage=allow_f64_stage)


def _stage_write_out(out_arg: Any, res_np: Any, dev: Device, *, casting: str = "same_kind") -> Any:
    out_tuple = out_arg if isinstance(out_arg, tuple) else (out_arg,)
    is_multi = isinstance(res_np, tuple)
    res_tuple = res_np if is_multi else (res_np,)
    if len(out_tuple) != len(res_tuple):
        raise ValueError(f"Expected {len(res_tuple)} output array(s), got {len(out_tuple)}")
    outs = []
    for r_np, dst in zip(res_tuple, out_tuple):
        if dst is None:
            outs.append(_rewrap_arrays(r_np, dev, allow_f64_stage=True))
        elif isinstance(dst, Array):
            r_arr = _array_from_numpy_staged(r_np, np.asarray(r_np).dtype, dev)
            outs.append(_write_into(dst, r_arr, casting=casting))
        else:
            outs.append(r_np)
    return tuple(outs) if is_multi else outs[0]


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


_COMPLEX_NUMPY_STAGE_UFUNCS = frozenset(
    obj for name in (
        "maximum", "minimum", "fmax", "fmin", "less", "less_equal", "greater", "greater_equal",
        "logical_and", "logical_or", "logical_xor", "floor_divide", "remainder", "fmod",
        "arctan2", "hypot", "copysign", "logaddexp", "logaddexp2", "nextafter",
    )
    if (obj := getattr(np, name, None)) is not None
)

# Float-only unary ufuncs: NumPy promotes int32/uint32/int64/uint64 inputs to
# float64 and 8/16-bit inputs to float16/float32. pahoe has no float16 storage,
# so the NEP-13 path uses float64 for >=32-bit ints (when the device supports
# shaderFloat64) and float32 for small ints/bool; Array API functions keep the
# default 32-bit-float rule.
_NUMPY_INT_TO_FLOAT_UFUNCS = frozenset(
    obj for name in (
        "acos", "acosh", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh",
        "asin", "asinh", "atan", "atanh", "cbrt", "cos", "cosh", "exp", "exp2", "expm1",
        "log", "log10", "log1p", "log2", "rint", "sin", "sinh", "sqrt", "tan", "tanh",
    )
    if (obj := getattr(np, name, None)) is not None
)


def _needs_numpy_ufunc_stage(ufunc: Any, method: str, inputs: tuple) -> builtins.bool:
    """Select NumPy-exact host staging for a few semantics/dtype edge combinations.

    These are supported NEP-13 surface cases whose NumPy behavior differs from the
    Array API kernel path (integer/bool reciprocal, complex ordering/logical ops,
    and bool-array arithmetic with non-bool scalars). Staging is counted in
    ``Device.stats().staged_ops``.
    """
    if method != "__call__":
        return False
    if ufunc is np.reciprocal and len(inputs) == 1:
        x = inputs[0]
        if isinstance(x, Array):
            return x.dtype == bool_ or x.dtype in _ALL_INT_DTYPES
        return isinstance(x, (builtins.bool, builtins.int, np.bool_, np.integer))
    if ufunc in _COMPLEX_NUMPY_STAGE_UFUNCS:
        for x in inputs:
            if (isinstance(x, Array) and _is_complex_dtype(x.dtype)) or isinstance(x, (builtins.complex, np.complexfloating)):
                return True
    if ufunc.nin == 2 and len(inputs) == 2:
        a, b = inputs
        for arr, other in ((a, b), (b, a)):
            if isinstance(arr, Array) and arr.dtype == bool_ and not isinstance(other, (Array, builtins.bool, np.bool_)):
                if _is_scalar(other):
                    return True
    return False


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


def _compute_is_c_contiguous(shape: Tuple[int, ...], elem_strides: Tuple[int, ...]) -> builtins.bool:
    if not shape or _prod(shape) == 0:
        return True
    expected = 1
    for d, s in zip(reversed(shape), reversed(elem_strides)):
        if d == 1:
            continue
        if s != expected:
            return False
        expected *= d
    return True


def _collapse_strided_dims(
    shape: Tuple[int, ...],
    src_strides: Tuple[int, ...],
    dst_strides: Tuple[int, ...],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Drop size-1 axes and coalesce adjacent dimensions with matching stride progression."""
    dims = [(int(d), int(ss), int(ds)) for d, ss, ds in zip(shape, src_strides, dst_strides) if int(d) > 1]
    if not dims:
        return (1,), (0,), (0,)
    merged: list[Tuple[int, int, int]] = [dims[0]]
    for d, ss, ds in dims[1:]:
        pd, pss, pds = merged[-1]
        if pss == d * ss and pds == d * ds:
            merged[-1] = (pd * d, ss, ds)
        else:
            merged.append((d, ss, ds))
    return (
        tuple(m[0] for m in merged),
        tuple(m[1] for m in merged),
        tuple(m[2] for m in merged),
    )


def _reshape_view_strides(
    old_shape: Tuple[int, ...],
    old_strides: Tuple[int, ...],
    new_shape: Tuple[int, ...],
) -> Optional[Tuple[int, ...]]:
    """Return element strides for a zero-copy view reshape, or ``None`` if a copy is required.

    Follows NumPy's ``PyArray_AttemptNoCopy`` chunk-matching rule over non-unit dimensions.
    """
    old_size = _prod(old_shape)
    if old_size == 0:
        return _row_major_strides(new_shape)
    # Collect contiguous chunks from old non-unit dimensions.
    chunks: list[Tuple[int, int]] = []  # (chunk_len, inner_stride)
    for d, s in zip(old_shape, old_strides):
        if d == 1:
            continue
        if not chunks:
            chunks.append((d, s))
        else:
            cd, cs = chunks[-1]
            if cs == d * s:
                chunks[-1] = (cd * d, s)
            else:
                chunks.append((d, s))
    if not chunks:
        return _row_major_strides(new_shape)
    new_strides = [0] * len(new_shape)
    ci = 0
    rem_d, rem_s = chunks[0]
    ni = 0
    while ni < len(new_shape):
        if new_shape[ni] == 1:
            new_strides[ni] = 0
            ni += 1
            continue
        # Group consecutive non-unit new dims whose product equals rem_d.
        prod_d = 1
        start_ni = ni
        while ni < len(new_shape) and prod_d < rem_d:
            if new_shape[ni] != 1:
                prod_d *= new_shape[ni]
            ni += 1
        if prod_d != rem_d:
            return None
        # Assign strides backwards inside this chunk.
        cur_s = rem_s
        for j in range(ni - 1, start_ni - 1, -1):
            if new_shape[j] == 1:
                new_strides[j] = 0
            else:
                new_strides[j] = cur_s
                cur_s *= new_shape[j]
        ci += 1
        if ci < len(chunks):
            rem_d, rem_s = chunks[ci]
    # Match NumPy's unit-dimension stride rule (PyArray_AttemptNoCopy):
    # trailing unit dims inherit the previous non-unit stride (or 1); others take next_dim * next_stride.
    for j in range(len(new_shape) - 1, -1, -1):
        if new_shape[j] == 1:
            if j == len(new_shape) - 1:
                prev_s = next((new_strides[k] for k in range(j - 1, -1, -1) if new_shape[k] != 1), 1)
                new_strides[j] = prev_s
            else:
                new_strides[j] = new_strides[j + 1] * new_shape[j + 1]
    return tuple(new_strides)


def _strided_copy_gpu(dst: "Array", src: "Array") -> None:
    """Copy elements from ``src`` (same shape or size-1 scalar) into ``dst`` respecting strides & offsets.

    Caller must ensure ``dst.device is src.device``, ``dst.dtype == src.dtype``, ``dst.size > 0``,
    and no unsafe buffer overlap (if ``src._storage_buffer is dst._storage_buffer``, copy ``src`` first).
    """
    dev = dst.device
    n = dst.size
    if n == 0:
        return
    src_scalar = 1 if src.size == 1 else 0
    if src_scalar:
        s_str_in = (0,) * dst.ndim
    else:
        s_str_in = src._elem_strides
    shp_c, s_str_c, d_str_c = _collapse_strided_dims(dst._shape, s_str_in, dst._elem_strides)
    can_gpu = (
        len(shp_c) <= 4
        and not _is_sub32_int_dtype(dst._dtype)
        and (not _is_int64_dtype(dst._dtype) or _has_int64(dev))
        and (not _is_64bit_dtype(dst._dtype) or dev.info().has_float64)
    )
    if can_gpu:
        # Pad on the left or right with unit dims and 0 strides (order doesn't matter for unravel).
        pad = 4 - len(shp_c)
        shp4 = (1,) * pad + shp_c
        ss4 = (0,) * pad + s_str_c
        ds4 = (0,) * pad + d_str_c
        if dst._dtype in (float32, int32, uint32, bool_):
            entry = "strided_copy_32"
        elif dst._dtype in (float64, complex64, int64, uint64):
            entry = "strided_copy_64"
        else:
            entry = "strided_copy_128"
        kern = dev.cached_kernel("array/strided_copy.slang", entry=entry, num_buffers=2, push_bytes=64)
        push = struct.pack(
            "<IiiI4I4i4i",
            int(n),
            int(src._offset),
            int(dst._offset),
            int(src_scalar),
            *shp4,
            *ss4,
            *ds4,
        )
        kern.dispatch([src._storage_buffer, dst._storage_buffer], ((n + 255) // 256, 1, 1), push=push)
        return

    # Exact host NumPy fallback for >4D collapsed views, sub-32-bit packed dtypes, or missing shaderInt64/shaderFloat64.
    dev._record_staged("strided_copy")
    raw_dst = dst._storage_buffer.to_numpy().ravel().copy()
    item = raw_dst.dtype.itemsize
    dst_view = np.ndarray(
        shape=dst._shape,
        dtype=raw_dst.dtype,
        buffer=raw_dst,
        offset=dst._offset * item,
        strides=tuple(s * item for s in dst._elem_strides),
    )
    if src_scalar:
        src_np = src.to_numpy().reshape(())
    else:
        src_np = src.to_numpy()
    dst_view[...] = src_np.astype(raw_dst.dtype, copy=False)
    dst._storage_buffer.upload(raw_dst.reshape(dst._storage_buffer.shape))


def _strided_copy_into_flat(src: "Array") -> "Array":
    """Materialize any ``Array`` view into a freshly allocated exact-flat contiguous ``Array``."""
    dev = src.device
    out_buf = _alloc_out(dev, src._shape, src._dtype)
    if src.size == 0:
        return Array(out_buf, src._shape, dtype=src._dtype)
    shp_c, s_str_c, _ = _collapse_strided_dims(src._shape, src._elem_strides, _row_major_strides(src._shape))
    can_gpu = (
        len(shp_c) <= 4
        and not _is_sub32_int_dtype(src._dtype)
        and (not _is_int64_dtype(src._dtype) or _has_int64(dev))
        and (not _is_64bit_dtype(src._dtype) or dev.info().has_float64)
    )
    if can_gpu:
        dst = Array(out_buf, src._shape, dtype=src._dtype)
        _strided_copy_gpu(dst, src)
        return dst
    # Keep sub-32-bit offset-0 non-negative-stride views (e.g. broadcast_to / permute_dims) on GPU.
    if (
        len(shp_c) <= 4
        and _is_sub32_int_dtype(src._dtype)
        and src._offset == 0
        and builtins.all(s >= 0 for s in s_str_c)
    ):
        pad = 4 - len(shp_c)
        shp4 = (1,) * pad + shp_c
        ss4 = (0,) * pad + s_str_c
        nwords = _int_nwords(src.size, src._dtype)
        _int_dispatch(
            dev,
            "int_transpose_nd",
            [src._storage_buffer, src._storage_buffer, out_buf],
            (nwords + 255) // 256,
            p0=src.size,
            dt_a=_INT_OP_CODES[src._dtype],
            v0=shp4,
            v1=ss4,
        )
        return Array(out_buf, src._shape, dtype=src._dtype)
    # Memory-safe bounded NumPy view over the full 1D backing buffer (handles negative strides & bool_ 4B slots).
    dev._record_staged("strided_copy")
    raw_src = src._storage_buffer.to_numpy().ravel()
    item = raw_src.dtype.itemsize
    src_view = np.ndarray(
        shape=src._shape,
        dtype=raw_src.dtype,
        buffer=raw_src,
        offset=src._offset * item,
        strides=tuple(s * item for s in src._elem_strides),
    )
    contig = np.ascontiguousarray(src_view)
    out_buf.upload(contig.reshape(_pad_buffer_shape(src._shape)))
    return Array(out_buf, src._shape, dtype=src._dtype)


def _as_contig(x: Any, device: Optional[Device] = None) -> "Array":
    return _as_gpu(x, device=device).contiguous()


def _write_into(dst: "Array", src: "Array", *, casting: str = "same_kind") -> "Array":
    if not dst._writeable:
        raise ValueError("assignment destination is read-only")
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
    if dst.size == 0:
        return dst
    if src._storage_buffer is dst._storage_buffer:
        if (
            src._offset == dst._offset
            and src._elem_strides == dst._elem_strides
            and src._shape == dst._shape
        ):
            return dst
        # Materialize RHS before in-place write to eliminate overlap/aliasing races.
        src = src.copy()
    if dst._is_exact_flat and src._is_exact_flat:
        if _is_host_int_dtype(dst.dtype) and not _can_gpu_int(dst.device, dst.dtype):
            dst._storage_buffer.upload(
                src.to_numpy().astype(_storage_dtype(dst.dtype), copy=False).reshape(_pad_buffer_shape(dst.shape))
            )
        else:
            _copy_buffer_gpu(dst.device, src._storage_buffer, dst._storage_buffer, dst.size, dst.dtype)
        return dst
    _strided_copy_gpu(dst, src)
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
            if where_mask is not None:
                w_b = _as_gpu(where_mask, device=r.device)
                if w_b.dtype != bool_:
                    w_b = _cast(w_b, bool_)
                r = where(w_b, r, zeros_like(r))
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
                w_b = _as_gpu(where_mask, device=dst.device)
                if w_b.dtype != bool_:
                    w_b = _cast(w_b, bool_)
                r = where(w_b, r, dst)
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
        raise np.exceptions.AxisError(axis, ndim)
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


def _normalize_reduction_axis(axis: Optional[int], ndim: int) -> Optional[int]:
    """Normalize a scalar reduction axis; NumPy accepts 0/-1 for 0-D arrays as an all-reduction."""
    if ndim == 0 and isinstance(axis, (int, np.integer)) and int(axis) in (0, -1):
        return None
    return _normalize_axis(axis, ndim)


def _normalize_reduction_axes(axis: AxisArg, ndim: int) -> Optional[Tuple[int, ...]]:
    if ndim == 0 and isinstance(axis, (int, np.integer)) and int(axis) in (0, -1):
        return None
    return _normalize_axes(axis, ndim)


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


def _infer_dtype(arr: np.ndarray, *, preserve_int: builtins.bool = False, preserve_numpy: builtins.bool = False) -> np.dtype:
    dt = np.dtype(arr.dtype)
    if dt == bool_:
        return bool_
    if np.issubdtype(dt, np.integer):
        if (preserve_int or preserve_numpy) and dt in _ALL_INT_DTYPES:
            return dt
        return int32
    if np.issubdtype(dt, np.floating):
        if preserve_numpy:
            if dt in (float32, float64):
                return dt
            raise NotImplementedError(
                "pahoe.Array supports bool, int8/16/32/64, uint8/16/32/64, float32/64, "
                f"complex64/128; cannot infer from {dt}"
            )
        # Python lists/scalars follow Array API default_dtypes() (float32).
        return float32
    if np.issubdtype(dt, np.complexfloating):
        if preserve_numpy:
            if dt in (complex64, complex128):
                return dt
            raise NotImplementedError(
                "pahoe.Array supports bool, int8/16/32/64, uint8/16/32/64, float32/64, "
                f"complex64/128; cannot infer from {dt}"
            )
        # Python lists/scalars follow Array API default_dtypes() (complex64).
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
    if isinstance(value, np.floating):
        dt = np.dtype(value.dtype)
        return dt if dt in (float32, float64) else _normalize_dtype(dt)
    if isinstance(value, builtins.float):
        return float32
    if isinstance(value, np.complexfloating):
        dt = np.dtype(value.dtype)
        return dt if dt in (complex64, complex128) else _normalize_dtype(dt)
    if isinstance(value, builtins.complex):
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
    x = x.contiguous()
    dev = x.device
    n = x.size
    if (_is_64bit_dtype(x.dtype) or _is_64bit_dtype(target)) and not dev.info().has_float64:
        if _is_cpu_fallback_enabled():
            dev._record_staged("cast")
            return _array_from_numpy_staged(x.to_numpy().astype(target, copy=False), target, dev)
        _require_float64(dev, f"cast {x.dtype} -> {target}")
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
        dev._record_staged("cast")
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
    """GPU array wrapping a Vulkan ``pahoe.Buffer`` with NumPy-style strided view semantics."""

    def __init__(
        self,
        buffer: Buffer,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[object] = None,
        *,
        strides: Optional[Tuple[int, ...]] = None,
        offset: int = 0,
        base: Optional["Array"] = None,
        writeable: builtins.bool = True,
    ):
        self._buffer = buffer
        self._shape = tuple(int(d) for d in (buffer.shape if shape is None else shape))
        n = _prod(self._shape)
        buf_n = _prod(buffer.shape)
        is_view_spec = strides is not None or offset != 0 or base is not None
        if not is_view_spec:
            # Empty arrays (n == 0) are backed by a 1-element dummy storage buffer for Vulkan SSBO validity.
            if n != buf_n and not (n == 0 and buf_n == 1):
                raise ValueError(f"Buffer size {buf_n} does not match shape {self._shape}")
            self._elem_strides: Tuple[int, ...] = _row_major_strides(self._shape)
            self._offset = 0
            self._base: Optional[Array] = None
        else:
            if strides is None:
                elem_strides = _row_major_strides(self._shape)
            else:
                elem_strides = tuple(int(s) for s in strides)
                if len(elem_strides) != len(self._shape):
                    raise ValueError(
                        f"strides length {len(elem_strides)} does not match shape ndim {len(self._shape)}"
                    )
            off = int(offset)
            if n > 0:
                min_idx = off
                max_idx = off
                for d, s in zip(self._shape, elem_strides):
                    span = (d - 1) * s
                    if span < 0:
                        min_idx += span
                    else:
                        max_idx += span
                if min_idx < 0 or max_idx >= buf_n:
                    raise ValueError(
                        f"View indices [{min_idx}, {max_idx}] out of bounds for backing buffer size {buf_n}"
                    )
            elif off < 0:
                raise ValueError(f"View offset must be non-negative (got {off})")
            self._elem_strides = elem_strides
            self._offset = off
            self._base = base._base if (base is not None and base._base is not None) else base
        sem = _normalize_dtype(dtype) if dtype is not None else _normalize_dtype(buffer.dtype)
        if self._buffer.dtype != _storage_dtype(sem):
            raise ValueError(
                f"Buffer storage dtype {self._buffer.dtype} does not match semantic dtype {sem}"
            )
        self._dtype = sem
        self._writeable = builtins.bool(writeable)
        self._readonly_view = builtins.bool(self._base is not None and not self._writeable)
        self._is_c_contiguous = _compute_is_c_contiguous(self._shape, self._elem_strides)
        self._is_exact_flat = (
            self._offset == 0
            and self._is_c_contiguous
            and (n == buf_n or (n == 0 and buf_n == 1))
        )

    @property
    def _storage_buffer(self) -> Buffer:
        return self._buffer

    @property
    def buffer(self) -> Buffer:
        if not self._is_exact_flat:
            raise ValueError(
                "Array is a strided or offset view and cannot expose its raw flat .buffer directly; "
                "call .contiguous() first or use view-aware _storage_buffer."
            )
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
    def itemsize(self) -> int:
        return int(self._dtype.itemsize)

    @property
    def nbytes(self) -> int:
        return self.size * int(self._dtype.itemsize)

    @property
    def strides(self) -> Tuple[int, ...]:
        item = int(self._dtype.itemsize)
        return tuple(s * item for s in self._elem_strides)

    @property
    def base(self) -> Optional["Array"]:
        return self._base

    @property
    def is_c_contiguous(self) -> builtins.bool:
        return self._is_c_contiguous

    @property
    def writeable(self) -> builtins.bool:
        return self._writeable

    @property
    def flags(self) -> "_ArrayFlags":
        return _ArrayFlags(self)

    def setflags(
        self,
        write: Optional[builtins.bool] = None,
        align: Optional[builtins.bool] = None,
        uic: Optional[builtins.bool] = None,
    ) -> None:
        if align is False:
            raise ValueError("cannot set ALIGNED flag to False on a Vulkan pahoe.Array")
        if uic is True:
            raise ValueError("cannot set WRITEBACKIFCOPY flag to True")
        if write is not None:
            self.flags.writeable = builtins.bool(write)

    def _root_base(self) -> "Array":
        return self._base if self._base is not None else self

    def _make_view(
        self,
        shape: Tuple[int, ...],
        elem_strides: Tuple[int, ...],
        offset: int,
        *,
        writeable: Optional[builtins.bool] = None,
    ) -> "Array":
        w = self._writeable if writeable is None else (self._writeable and builtins.bool(writeable))
        return Array(
            self._buffer,
            shape,
            dtype=self._dtype,
            strides=elem_strides,
            offset=offset,
            base=self._root_base(),
            writeable=w,
        )

    def contiguous(self) -> "Array":
        """Return ``self`` if exact-flat C-contiguous, else a newly allocated contiguous GPU copy."""
        if self._is_exact_flat:
            return self
        return _strided_copy_into_flat(self)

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
        # NumPy semantics: reverse all axes (identity view for 0D/1D); use .mT for last-two-axes transpose.
        return transpose(self)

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
        if not self._is_exact_flat:
            return self.contiguous().to_numpy()
        raw = self._buffer.to_numpy().reshape(self._shape)
        if self._dtype == bool_:
            return raw.astype(np.bool_, copy=False)
        return raw.astype(self._dtype, copy=False)

    def copy(self, order: str = "C") -> "Array":
        if order not in ("C", "F", "A", "K"):
            raise ValueError(f"order must be one of 'C', 'F', 'A', 'K' (got {order!r})")
        return copy(self)

    def astype(
        self,
        dtype: object,
        order: str = "K",
        casting: str = "unsafe",
        subok: builtins.bool = True,
        copy: builtins.bool = True,
    ) -> "Array":
        if order not in ("C", "F", "A", "K"):
            raise ValueError(f"order must be one of 'C', 'F', 'A', 'K' (got {order!r})")
        if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
            raise ValueError(f"casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got {casting!r})")
        target = _normalize_dtype(dtype)
        if not np.can_cast(self._dtype, target, casting=casting):
            raise TypeError(
                f"Cannot cast array data from dtype('{self._dtype}') to dtype('{target}') "
                f"according to the rule '{casting}'"
            )
        if self._dtype == target:
            if not copy and not (order == "C" and not self._is_c_contiguous):
                return self
            return self.copy(order=order)
        return _cast(self, target)

    def tobytes(self, order: str = "C") -> bytes:
        if order not in ("C", "F", "A", "K"):
            raise ValueError(f"order must be one of 'C', 'F', 'A', 'K' (got {order!r})")
        return self.to_numpy().tobytes(order=order)

    def choose(self, choices: Any, out: Optional["Array"] = None, mode: str = "raise") -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return np.choose(self, choices, out=out, mode=mode)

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

    def _stage_ufunc_fallback(self, ufunc, method: str, inputs: tuple, kwargs: dict):
        dev = self.device
        out_kw = kwargs.get("out")
        call_kwargs = {k: v for k, v in kwargs.items() if k != "out"}
        u_inputs = _unwrap_arrays(inputs)
        u_kwargs = _unwrap_arrays(call_kwargs)
        dev._record_staged(f"{ufunc.__name__}.{method}")
        fn = getattr(ufunc, method)
        if method == "at":
            if not isinstance(inputs[0], Array):
                return NotImplemented
            a = inputs[0]
            if not a._writeable:
                raise ValueError("assignment destination is read-only")
            a_np = u_inputs[0].copy()
            fn(a_np, *u_inputs[1:], **u_kwargs)
            _write_into(a, _array_from_numpy_staged(a_np, a.dtype, a.device), casting="unsafe")
            return None
        res_np = fn(*u_inputs, **u_kwargs)
        if out_kw is not None:
            return _stage_write_out(out_kw, res_np, dev, casting=kwargs.get("casting", "same_kind"))
        if isinstance(res_np, (np.number, np.bool_)):
            return _array_from_numpy_staged(np.asarray(res_np), res_np.dtype, dev)
        return _rewrap_arrays(res_np, dev, allow_f64_stage=True)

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
        if (
            method == "__call__"
            and len(inputs) == 1
            and ufunc in _NUMPY_INT_TO_FLOAT_UFUNCS
            and kwargs.get("dtype") is None
            and isinstance(inputs[0], Array)
            and (inputs[0].dtype == bool_ or inputs[0].dtype in _ALL_INT_DTYPES)
        ):
            x0 = inputs[0]
            small = x0.dtype == bool_ or _INT_BITS.get(x0.dtype, 32) <= 16
            target = float32 if (small or not x0.device.info().has_float64) else float64
            inputs = (_cast(x0, target),) + inputs[1:]
        if method == "__call__" and ufunc is np.power and len(inputs) == 2:
            def _int_kind(v: Any) -> builtins.bool:
                if isinstance(v, Array):
                    return v.dtype == bool_ or v.dtype in _ALL_INT_DTYPES
                return isinstance(v, (builtins.bool, builtins.int, np.bool_, np.integer))
            if _int_kind(inputs[0]) and _int_kind(inputs[1]) and isinstance(inputs[1], Array):
                exp = inputs[1]
                if exp.size > 0 and exp.dtype in _SIGNED_INT_DTYPES:
                    neg = np.any(np.less(exp, 0))
                    if builtins.bool(neg.to_numpy().reshape(())):
                        raise ValueError("Integers to negative integer powers are not allowed.")
        if _needs_numpy_ufunc_stage(ufunc, method, inputs):
            return self._stage_ufunc_fallback(ufunc, method, inputs, dict(kwargs))

        try:
            res = self._dispatch_ufunc(ufunc, method, inputs, dict(kwargs))
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                return self._stage_ufunc_fallback(ufunc, method, inputs, dict(kwargs))
            raise
        if res is NotImplemented and _is_cpu_fallback_enabled() and ufunc is not np.isnat:
            return self._stage_ufunc_fallback(ufunc, method, inputs, dict(kwargs))
        return res

    def _dispatch_ufunc(self, ufunc, method, inputs, kwargs):
        if method == "at":
            if ufunc is np.isnat or len(inputs) not in (2, 3) or kwargs:
                return NotImplemented
            if not isinstance(inputs[0], Array):
                return NotImplemented
            a = inputs[0]
            if not a._writeable:
                raise ValueError("assignment destination is read-only")
            a_np = a.to_numpy().copy()
            idx_np = _unwrap_arrays(inputs[1])
            a.device._record_staged(f"{ufunc.__name__}.at")
            if len(inputs) == 2:
                ufunc.at(a_np, idx_np)
            else:
                ufunc.at(a_np, idx_np, _unwrap_arrays(inputs[2]))
            _write_into(a, _array_from_numpy_staged(a_np, a.dtype, a.device), casting="unsafe")
            return None

        if method == "reduceat":
            if ufunc is np.isnat or len(inputs) != 2 or ufunc.nin != 2:
                return NotImplemented
            axis = kwargs.pop("axis", 0)
            dtype = kwargs.pop("dtype", None)
            out = kwargs.pop("out", None)
            if kwargs:
                return NotImplemented
            if out is not None:
                out_items = out if isinstance(out, tuple) else (out,)
                if not builtins.all(o is None or isinstance(o, Array) for o in out_items):
                    return NotImplemented
            dev = self.device
            a_np = _unwrap_arrays(inputs[0])
            idx_np = _unwrap_arrays(inputs[1])
            dev._record_staged(f"{ufunc.__name__}.reduceat")
            res_np = ufunc.reduceat(a_np, idx_np, axis=axis, dtype=dtype)
            res = _rewrap_arrays(res_np, dev, allow_f64_stage=_is_cpu_fallback_enabled())
            return _apply_ufunc_out(res, out) if out is not None else res

        if method == "reduce":
            if len(inputs) != 1:
                return NotImplemented
            axis = kwargs.pop("axis", 0)
            dtype = kwargs.pop("dtype", None)
            out = kwargs.pop("out", None)
            keepdims = bool(kwargs.pop("keepdims", False))
            initial = kwargs.pop("initial", _NO_VALUE)
            where_arg = kwargs.pop("where", _NO_VALUE)
            if kwargs:
                return NotImplemented
            reduce_spec = {
                np.add: (sum, add, 0, True),
                np.multiply: (prod, multiply, 1, True),
                np.maximum: (max, maximum, None, False),
                np.minimum: (min, minimum, None, False),
                np.logical_and: (all, logical_and, True, False),
                np.logical_or: (any, logical_or, False, False),
            }.get(ufunc)
            if reduce_spec is None:
                if ufunc in (np.bitwise_and, np.bitwise_or, np.bitwise_xor):
                    return self._stage_ufunc_fallback(ufunc, method, inputs, dict(kwargs))
                return NotImplemented
            red_fn, bin_fn, identity, accepts_dtype = reduce_spec
            has_initial = initial is not _NO_VALUE and initial is not None
            has_where = where_arg is not _NO_VALUE and where_arg is not None and where_arg is not True
            if ufunc in (np.logical_and, np.logical_or) and dtype is not None and _normalize_dtype(dtype) != bool_:
                return NotImplemented
            x = _as_gpu(inputs[0], device=self.device)
            if dtype is not None:
                x = _cast(x, dtype)
            if ufunc in (np.logical_and, np.logical_or) and x.dtype != bool_:
                x = _cast(x, bool_)
            out_dt = _accum_dtype(x.dtype, dtype) if accepts_dtype else (bool_ if ufunc in (np.logical_and, np.logical_or) else x.dtype)
            if has_where:
                if identity is None and not has_initial:
                    raise ValueError(f"reduction operation '{ufunc.__name__}' does not have an identity")
                w_arr = _as_gpu(where_arg, device=x.device)
                if w_arr.dtype != bool_:
                    w_arr = _cast(w_arr, bool_)
                fill_val = initial if identity is None else identity
                x = where(w_arr, x, full((), fill_val, dtype=x.dtype, device=x.device))
            if has_initial:
                axes = _normalize_axes(axis, x.ndim)
                is_empty_red = (x.size == 0) if axes is None else builtins.any(x.shape[a] == 0 for a in axes)
                if is_empty_red:
                    if axes is None:
                        out_shape = (1,) * x.ndim if keepdims else ()
                    elif keepdims:
                        out_shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
                    else:
                        out_shape = tuple(d for i, d in enumerate(x.shape) if i not in axes)
                    res = full(out_shape, initial, dtype=out_dt, device=x.device)
                    return _apply_ufunc_out(res, out) if out is not None else res
            if accepts_dtype:
                res = red_fn(x, axis=axis, keepdims=keepdims, dtype=dtype)
            else:
                res = red_fn(x, axis=axis, keepdims=keepdims)
            if has_initial:
                init_arr = full((), initial, dtype=res.dtype, device=res.device)
                res = bin_fn(res, init_arr)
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
            where_mask = where_arg

        if _NP_VECDEC is not None and ufunc is _NP_VECDEC and len(inputs) == 2:
            if not (set(kwargs) <= {"axis"}):
                return NotImplemented
            res = vecdot(inputs[0], inputs[1], **kwargs)
            if out is not None:
                return _apply_ufunc_out(res, out, casting=casting, where_mask=where_mask)
            if where_mask is not None:
                w_b = _as_gpu(where_mask, device=res.device)
                if w_b.dtype != bool_:
                    w_b = _cast(w_b, bool_)
                res = where(w_b, res, zeros_like(res))
            return res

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

        if out is not None:
            return _apply_ufunc_out(res, out, casting=casting, where_mask=where_mask)
        if where_mask is not None:
            if isinstance(res, tuple):
                outs = []
                for r in res:
                    w_b = _as_gpu(where_mask, device=r.device)
                    if w_b.dtype != bool_:
                        w_b = _cast(w_b, bool_)
                    outs.append(where(w_b, r, zeros_like(r)))
                return tuple(outs)
            w_b = _as_gpu(where_mask, device=res.device)
            if w_b.dtype != bool_:
                w_b = _cast(w_b, bool_)
            return where(w_b, res, zeros_like(res))
        return res

    def __array_function__(self, func, types_, args, kwargs):
        """NEP-18 bridge: route NumPy array functions (np.sum, np.where, np.concatenate, ...) to GPU."""
        if not builtins.all(issubclass(t, Array) or t is np.ndarray for t in types_):
            return NotImplemented
        handler = _ARRAY_FUNCTIONS.get(func)
        if handler is not None:
            try:
                res = handler(*args, **kwargs)
            except _Float64UnavailableError:
                if not _is_cpu_fallback_enabled():
                    raise
                res = NotImplemented
            if res is not NotImplemented:
                return res
        if not _is_cpu_fallback_enabled():
            return NotImplemented
        dev = self.device
        out_kw = kwargs.get("out")
        call_kwargs = {k: v for k, v in kwargs.items() if k != "out"}
        u_args = _unwrap_arrays(args)
        u_kwargs = _unwrap_arrays(call_kwargs)
        dev._record_staged(getattr(func, "__name__", str(func)))
        res_np = func(*u_args, **u_kwargs)
        if out_kw is not None:
            return _stage_write_out(out_kw, res_np, dev, casting=kwargs.get("casting", "same_kind"))
        if isinstance(res_np, (np.number, np.bool_)):
            return _array_from_numpy_staged(np.asarray(res_np), res_np.dtype, dev)
        return _rewrap_arrays(res_np, dev, allow_f64_stage=True)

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

    def __contains__(self, item: Any) -> builtins.bool:
        if self.size == 0 or item is None:
            return False
        if isinstance(item, (str, bytes, bytearray, dict, set, frozenset)):
            return False
        try:
            return bool(any(equal(self, item)))
        except (TypeError, ValueError, NotImplementedError):
            return False

    def __format__(self, format_spec: str) -> str:
        if not format_spec:
            return str(self)
        if self.ndim == 0:
            return format(self.to_numpy().reshape(()), format_spec)
        raise TypeError("unsupported format string passed to Array.__format__")

    def __round__(self, ndigits: Optional[int] = None) -> Any:
        if self.ndim != 0:
            raise TypeError("type Array doesn't define __round__ method for non-0-d arrays")
        val = self.to_numpy().reshape(()).item()
        return round(val) if ndigits is None else round(val, ndigits)

    def __copy__(self) -> "Array":
        return self.copy()

    def __deepcopy__(self, memo: Any) -> "Array":
        return self.copy()

    def __reduce_ex__(self, protocol: Any):
        return (_unpickle_array, (self.to_numpy(), self._writeable))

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
            ("strides", str(self.strides)),
            ("offset", f"{self._offset} elem(s)"),
            ("view", f"{self._base is not None} (writeable={self._writeable})"),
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

    # --- Shape ops (zero-copy view when strides allow; copy otherwise) ---
    def reshape(self, *shape, order: str = "C", copy: Optional[builtins.bool] = None) -> "Array":
        if order not in ("C", "F", "A"):
            raise ValueError(f"order must be one of 'C', 'F', 'A' (got {order!r})")
        target = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)
        if order in ("C", "A"):
            return reshape(self, target, copy=copy)
        # Fortran-order reshape on GPU: transpose -> C-reshape to reversed shape -> transpose.
        t_list = [int(d) for d in target]
        neg_idx = [i for i, d in enumerate(t_list) if d == -1]
        if len(neg_idx) > 1:
            raise ValueError("Can only specify one unknown dimension (-1)")
        if neg_idx:
            known = _prod([d for d in t_list if d != -1])
            if known == 0 or self.size % known != 0:
                raise ValueError(f"Cannot reshape size {self.size} into {tuple(t_list)}")
            t_list[neg_idx[0]] = self.size // known
        rev_target = tuple(t_list)[::-1]
        return transpose(reshape(transpose(self), rev_target, copy=copy))

    # --- Arithmetic, bitwise & comparison operators ---
    def _unary_op(self, fn, np_ufunc) -> "Array":
        try:
            return fn(self)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                return np_ufunc(self)
            raise

    def _bin_op(self, other, fn, np_ufunc, *, reverse: builtins.bool = False):
        if _is_foreign_ufunc_operand(other):
            return NotImplemented
        try:
            return fn(other, self) if reverse else fn(self, other)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                return np_ufunc(other, self) if reverse else np_ufunc(self, other)
            raise

    def __neg__(self) -> "Array": return self._unary_op(negative, np.negative)
    def __pos__(self) -> "Array": return self._unary_op(positive, np.positive)
    def __abs__(self) -> "Array": return self._unary_op(abs, np.abs)
    def __invert__(self) -> "Array": return self._unary_op(bitwise_invert, np.bitwise_invert)

    def __add__(self, other) -> "Array": return self._bin_op(other, add, np.add)
    def __radd__(self, other) -> "Array": return self._bin_op(other, add, np.add, reverse=True)
    def __sub__(self, other) -> "Array": return self._bin_op(other, subtract, np.subtract)
    def __rsub__(self, other) -> "Array": return self._bin_op(other, subtract, np.subtract, reverse=True)
    def __mul__(self, other) -> "Array": return self._bin_op(other, multiply, np.multiply)
    def __rmul__(self, other) -> "Array": return self._bin_op(other, multiply, np.multiply, reverse=True)
    def __truediv__(self, other) -> "Array": return self._bin_op(other, divide, np.divide)
    def __rtruediv__(self, other) -> "Array": return self._bin_op(other, divide, np.divide, reverse=True)
    def __floordiv__(self, other) -> "Array": return self._bin_op(other, floor_divide, np.floor_divide)
    def __rfloordiv__(self, other) -> "Array": return self._bin_op(other, floor_divide, np.floor_divide, reverse=True)
    def __mod__(self, other) -> "Array": return self._bin_op(other, remainder, np.remainder)
    def __rmod__(self, other) -> "Array": return self._bin_op(other, remainder, np.remainder, reverse=True)
    def __divmod__(self, other):
        return NotImplemented if _is_foreign_ufunc_operand(other) else np.divmod(self, other)
    def __rdivmod__(self, other):
        return NotImplemented if _is_foreign_ufunc_operand(other) else np.divmod(other, self)
    def __pow__(self, other) -> "Array": return self._bin_op(other, pow, np.power)
    def __rpow__(self, other) -> "Array": return self._bin_op(other, pow, np.power, reverse=True)
    def __matmul__(self, other) -> "Array": return self._bin_op(other, matmul, np.matmul)
    def __rmatmul__(self, other) -> "Array": return self._bin_op(other, matmul, np.matmul, reverse=True)

    def __and__(self, other) -> "Array": return self._bin_op(other, bitwise_and, np.bitwise_and)
    def __rand__(self, other) -> "Array": return self._bin_op(other, bitwise_and, np.bitwise_and, reverse=True)
    def __or__(self, other) -> "Array": return self._bin_op(other, bitwise_or, np.bitwise_or)
    def __ror__(self, other) -> "Array": return self._bin_op(other, bitwise_or, np.bitwise_or, reverse=True)
    def __xor__(self, other) -> "Array": return self._bin_op(other, bitwise_xor, np.bitwise_xor)
    def __rxor__(self, other) -> "Array": return self._bin_op(other, bitwise_xor, np.bitwise_xor, reverse=True)
    def __lshift__(self, other) -> "Array": return self._bin_op(other, bitwise_left_shift, np.left_shift)
    def __rlshift__(self, other) -> "Array": return self._bin_op(other, bitwise_left_shift, np.left_shift, reverse=True)
    def __rshift__(self, other) -> "Array": return self._bin_op(other, bitwise_right_shift, np.right_shift)
    def __rrshift__(self, other) -> "Array": return self._bin_op(other, bitwise_right_shift, np.right_shift, reverse=True)

    def _eq_ne(self, other, fn, np_ufunc, *, is_ne: builtins.bool):
        if _is_foreign_ufunc_operand(other):
            return NotImplemented
        if other is None or isinstance(other, (str, bytes, bytearray, dict, set, frozenset)):
            return is_ne
        if (
            not isinstance(other, (Array, np.ndarray, np.generic, builtins.bool, builtins.int, builtins.float, builtins.complex, list, tuple))
            and not hasattr(other, "__array__")
            and not hasattr(other, "__dlpack__")
        ):
            return is_ne
        return self._bin_op(other, fn, np_ufunc)

    def __eq__(self, other):  # type: ignore[override]
        return self._eq_ne(other, equal, np.equal, is_ne=False)

    def __ne__(self, other):  # type: ignore[override]
        return self._eq_ne(other, not_equal, np.not_equal, is_ne=True)
    def __lt__(self, other) -> "Array": return self._bin_op(other, less, np.less)
    def __le__(self, other) -> "Array": return self._bin_op(other, less_equal, np.less_equal)
    def __gt__(self, other) -> "Array": return self._bin_op(other, greater, np.greater)
    def __ge__(self, other) -> "Array": return self._bin_op(other, greater_equal, np.greater_equal)

    # --- In-place operators (write back into self or view) ---
    def _inplace(self, other, op_fn, np_ufunc):
        if _is_foreign_ufunc_operand(other):
            return NotImplemented
        if not self._writeable:
            raise ValueError("assignment destination is read-only")
        try:
            res = op_fn(self, other)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                res = np_ufunc(self, other)
            else:
                raise
        return _write_into(self, res, casting="same_kind")

    def __iadd__(self, other) -> "Array": return self._inplace(other, add, np.add)
    def __isub__(self, other) -> "Array": return self._inplace(other, subtract, np.subtract)
    def __imul__(self, other) -> "Array": return self._inplace(other, multiply, np.multiply)
    def __itruediv__(self, other) -> "Array": return self._inplace(other, divide, np.divide)
    def __ifloordiv__(self, other) -> "Array": return self._inplace(other, floor_divide, np.floor_divide)
    def __imod__(self, other) -> "Array": return self._inplace(other, remainder, np.remainder)
    def __ipow__(self, other) -> "Array": return self._inplace(other, pow, np.power)
    def __iand__(self, other) -> "Array": return self._inplace(other, bitwise_and, np.bitwise_and)
    def __ior__(self, other) -> "Array": return self._inplace(other, bitwise_or, np.bitwise_or)
    def __ixor__(self, other) -> "Array": return self._inplace(other, bitwise_xor, np.bitwise_xor)
    def __ilshift__(self, other) -> "Array": return self._inplace(other, bitwise_left_shift, np.left_shift)
    def __irshift__(self, other) -> "Array": return self._inplace(other, bitwise_right_shift, np.right_shift)

    # --- Reductions & scans ---
    def _call_with_out(self, fn, np_fn, out, args, kwargs) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        try:
            res = fn(self, *args, **kwargs)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                res = _stage_np_call(self.device, np_fn.__name__, np_fn, (self, *args), kwargs, allow_f64_stage=True)
            else:
                raise
        return _maybe_out(res, out)

    def sum(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
        *,
        initial: Any = _NO_VALUE,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if (initial is not _NO_VALUE and initial is not None) or (where is not _NO_VALUE and where is not None and where is not True):
            return self._call_with_out(
                _reduce_with_where_initial,
                np.sum,
                out,
                ("sum",),
                {"axis": axis, "keepdims": keepdims, "dtype": dtype, "initial": initial, "where_arg": where},
            )
        return self._call_with_out(sum, np.sum, out, (), {"axis": axis, "keepdims": keepdims, "dtype": dtype})

    def prod(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
        *,
        initial: Any = _NO_VALUE,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if (initial is not _NO_VALUE and initial is not None) or (where is not _NO_VALUE and where is not None and where is not True):
            return self._call_with_out(
                _reduce_with_where_initial,
                np.prod,
                out,
                ("prod",),
                {"axis": axis, "keepdims": keepdims, "dtype": dtype, "initial": initial, "where_arg": where},
            )
        return self._call_with_out(prod, np.prod, out, (), {"axis": axis, "keepdims": keepdims, "dtype": dtype})

    def all(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        out: Optional["Array"] = None,
        *,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if where is not _NO_VALUE and where is not None and where is not True:
            return self._call_with_out(
                _reduce_with_where_initial,
                np.all,
                out,
                ("all",),
                {"axis": axis, "keepdims": keepdims, "dtype": None, "initial": _NO_VALUE, "where_arg": where},
            )
        return self._call_with_out(all, np.all, out, (), {"axis": axis, "keepdims": keepdims})

    def any(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        out: Optional["Array"] = None,
        *,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if where is not _NO_VALUE and where is not None and where is not True:
            return self._call_with_out(
                _reduce_with_where_initial,
                np.any,
                out,
                ("any",),
                {"axis": axis, "keepdims": keepdims, "dtype": None, "initial": _NO_VALUE, "where_arg": where},
            )
        return self._call_with_out(any, np.any, out, (), {"axis": axis, "keepdims": keepdims})

    def mean(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
        *,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if where is not _NO_VALUE and where is not None and where is not True:
            return self._call_with_out(
                _mean_with_where,
                np.mean,
                out,
                (),
                {"axis": axis, "keepdims": keepdims, "dtype": dtype, "where_arg": where},
            )
        return self._call_with_out(mean, np.mean, out, (), {"axis": axis, "keepdims": keepdims, "dtype": dtype})

    def max(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        out: Optional["Array"] = None,
        *,
        initial: Any = _NO_VALUE,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if (initial is not _NO_VALUE and initial is not None) or (where is not _NO_VALUE and where is not None and where is not True):
            return self._call_with_out(
                _reduce_with_where_initial,
                np.max,
                out,
                ("max",),
                {"axis": axis, "keepdims": keepdims, "dtype": None, "initial": initial, "where_arg": where},
            )
        return self._call_with_out(max, np.max, out, (), {"axis": axis, "keepdims": keepdims})

    def min(
        self,
        axis: AxisArg = None,
        keepdims: bool = False,
        out: Optional["Array"] = None,
        *,
        initial: Any = _NO_VALUE,
        where: Any = _NO_VALUE,
    ) -> "Array":
        if (initial is not _NO_VALUE and initial is not None) or (where is not _NO_VALUE and where is not None and where is not True):
            return self._call_with_out(
                _reduce_with_where_initial,
                np.min,
                out,
                ("min",),
                {"axis": axis, "keepdims": keepdims, "dtype": None, "initial": initial, "where_arg": where},
            )
        return self._call_with_out(min, np.min, out, (), {"axis": axis, "keepdims": keepdims})

    def var(
        self,
        axis: AxisArg = None,
        correction: Optional[float] = None,
        keepdims: bool = False,
        *,
        ddof: Optional[float] = None,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
        where: Any = _NO_VALUE,
        mean: Any = _NO_VALUE,
    ) -> "Array":
        if correction is not None and ddof is not None:
            raise ValueError("Cannot specify both 'correction' and 'ddof'")
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        corr = 0.0 if (correction is None and ddof is None) else (float(ddof) if ddof is not None else float(correction))
        try:
            res = _var_std_with_where(self, axis, corr, keepdims, dtype, where, mean, is_std=False)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                kw: Dict[str, Any] = {"axis": axis, "ddof": corr, "keepdims": keepdims, "dtype": dtype}
                if where is not _NO_VALUE and where is not None and where is not True:
                    kw["where"] = where
                if mean is not _NO_VALUE and mean is not None:
                    kw["mean"] = mean
                res = _stage_np_call(self.device, "var", np.var, (self,), kw, allow_f64_stage=True)
            else:
                raise
        return _maybe_out(res, out)

    def std(
        self,
        axis: AxisArg = None,
        correction: Optional[float] = None,
        keepdims: bool = False,
        *,
        ddof: Optional[float] = None,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
        where: Any = _NO_VALUE,
        mean: Any = _NO_VALUE,
    ) -> "Array":
        if correction is not None and ddof is not None:
            raise ValueError("Cannot specify both 'correction' and 'ddof'")
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        corr = 0.0 if (correction is None and ddof is None) else (float(ddof) if ddof is not None else float(correction))
        try:
            res = _var_std_with_where(self, axis, corr, keepdims, dtype, where, mean, is_std=True)
        except _Float64UnavailableError:
            if _is_cpu_fallback_enabled():
                kw: Dict[str, Any] = {"axis": axis, "ddof": corr, "keepdims": keepdims, "dtype": dtype}
                if where is not _NO_VALUE and where is not None and where is not True:
                    kw["where"] = where
                if mean is not _NO_VALUE and mean is not None:
                    kw["mean"] = mean
                res = _stage_np_call(self.device, "std", np.std, (self,), kw, allow_f64_stage=True)
            else:
                raise
        return _maybe_out(res, out)

    def argmax(self, axis: Optional[int] = None, keepdims: bool = False, out: Optional["Array"] = None) -> "Array":
        return self._call_with_out(argmax, np.argmax, out, (), {"axis": axis, "keepdims": keepdims})

    def argmin(self, axis: Optional[int] = None, keepdims: bool = False, out: Optional["Array"] = None) -> "Array":
        return self._call_with_out(argmin, np.argmin, out, (), {"axis": axis, "keepdims": keepdims})

    def ptp(self, axis: Optional[int] = None, out: Optional["Array"] = None, keepdims: bool = False) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        if self.dtype == bool_:
            raise TypeError(
                "numpy boolean subtract, the `-` operator, is not supported, "
                "use the bitwise_xor, the `^` operator, or the logical_xor function instead."
            )
        res = max(self, axis=axis, keepdims=keepdims) - min(self, axis=axis, keepdims=keepdims)
        return _maybe_out(res, out)

    def cumsum(self, axis: Optional[int] = None, dtype: Optional[object] = None, out: Optional["Array"] = None) -> "Array":
        return self._call_with_out(cumsum, np.cumsum, out, (), {"axis": axis, "dtype": dtype})

    def cumprod(self, axis: Optional[int] = None, dtype: Optional[object] = None, out: Optional["Array"] = None) -> "Array":
        return self._call_with_out(cumprod, np.cumprod, out, (), {"axis": axis, "dtype": dtype})

    def cummax(self, axis: Optional[int] = None) -> "Array":
        return cummax(self, axis=axis)

    def cummin(self, axis: Optional[int] = None) -> "Array":
        return cummin(self, axis=axis)

    def sort(
        self,
        axis: int = -1,
        kind: Optional[str] = None,
        order: Any = None,
        *,
        descending: bool = False,
        stable: bool = True,
    ) -> None:
        if not self._writeable:
            raise ValueError("sort array is read-only")
        if order is not None:
            raise NotImplementedError("structured dtype field order is not supported")
        if axis is None:
            raise TypeError("'NoneType' object cannot be interpreted as an integer")
        res = sort(self, axis=int(axis), descending=descending, stable=stable)
        _write_into(self, res, casting="unsafe")
        return None

    def argsort(
        self,
        axis: Optional[int] = -1,
        kind: Optional[str] = None,
        order: Any = None,
        *,
        descending: bool = False,
        stable: bool = True,
    ) -> "Array":
        if order is not None:
            raise NotImplementedError("structured dtype field order is not supported")
        return argsort(self, axis=axis, descending=descending, stable=stable)

    def partition(self, kth: Any, axis: int = -1, kind: str = "introselect", order: Any = None) -> None:
        if not self._writeable:
            raise ValueError("partition array is read-only")
        if order is not None:
            raise NotImplementedError("structured dtype field order is not supported")
        res = _op_partition(self, kth, axis=axis, kind=kind, order=None)
        _write_into(self, res, casting="unsafe")
        return None

    def argpartition(self, kth: Any, axis: int = -1, kind: str = "introselect", order: Any = None) -> "Array":
        if order is not None:
            raise NotImplementedError("structured dtype field order is not supported")
        return _op_argpartition(self, kth, axis=axis, kind=kind, order=None)

    def searchsorted(self, v: Any, side: str = "left", sorter: Any = None) -> "Array":
        return searchsorted(self, v, side=side, sorter=sorter)

    # --- Additional ndarray methods & properties ---
    def transpose(self, *axes) -> "Array":
        if not axes or (len(axes) == 1 and axes[0] is None):
            ax = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            ax = tuple(int(i) for i in axes[0])
        else:
            ax = tuple(int(i) for i in axes)
        return transpose(self, axes=ax)

    def swapaxes(self, axis1: int, axis2: int) -> "Array":
        return swapaxes(self, axis1, axis2)

    def squeeze(self, axis: AxisArg = None) -> "Array":
        return squeeze(self, axis=axis)

    def ravel(self, order: str = "C") -> "Array":
        if order in ("C", "A", "K"):
            return ravel(self)
        if order == "F":
            return transpose(self).reshape((-1,))
        raise ValueError(f"order must be one of 'C', 'F', 'A', 'K' (got {order!r})")

    def flatten(self, order: str = "C") -> "Array":
        res = self.ravel(order=order)
        if res._base is not None or res._storage_buffer is self._storage_buffer or not res._is_exact_flat:
            return res.copy()
        return res

    def diagonal(self, offset: int = 0, axis1: int = 0, axis2: int = 1) -> "Array":
        return diagonal(self, offset=offset, axis1=axis1, axis2=axis2)

    def trace(
        self,
        offset: int = 0,
        axis1: int = 0,
        axis2: int = 1,
        dtype: Optional[object] = None,
        out: Optional["Array"] = None,
    ) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return _maybe_out(trace(self, offset=offset, axis1=axis1, axis2=axis2, dtype=dtype), out)

    def clip(self, min=_NO_VALUE, max=_NO_VALUE, out: Optional["Array"] = None, **kwargs) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        lo = kwargs.pop("a_min", _NO_VALUE)
        hi = kwargs.pop("a_max", _NO_VALUE)
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(f"clip() got an unexpected keyword argument {bad!r}")
        if min is not _NO_VALUE:
            lo = min
        if max is not _NO_VALUE:
            hi = max
        return _maybe_out(
            _op_clip(self, None if lo is _NO_VALUE else lo, None if hi is _NO_VALUE else hi),
            out,
        )

    def round(self, decimals: int = 0, out: Optional["Array"] = None) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return _maybe_out(_op_round(self, decimals=decimals), out)

    def take(self, indices: Any, axis: Optional[int] = None, out: Optional["Array"] = None, mode: str = "raise") -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return _maybe_out(take(self, indices, axis=axis, mode=mode), out)

    def put(self, indices: Any, values: Any, mode: str = "raise") -> None:
        if not self._writeable:
            raise ValueError("assignment destination is read-only")
        _op_put(self, indices, values, mode=mode)
        return None

    def repeat(self, repeats: Any, axis: Optional[int] = None) -> "Array":
        return repeat(self, repeats, axis=axis)

    def compress(self, condition: Any, axis: Optional[int] = None, out: Optional["Array"] = None) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return _maybe_out(_op_compress(condition, self, axis=axis), out)

    def nonzero(self) -> Tuple["Array", ...]:
        return _op_nonzero(self)

    def dot(self, b: Any, out: Optional["Array"] = None) -> "Array":
        if out is not None and not isinstance(out, Array):
            raise TypeError(f"out must be a pahoe.Array or None, got {type(out).__name__}")
        return _maybe_out(dot(self, b), out)

    def conjugate(self) -> "Array":
        return conj(self)

    def item(self, *args) -> Any:
        if len(args) == 0:
            if self.size != 1:
                raise ValueError("can only convert an array of size 1 to a Python scalar")
            return self.to_numpy().item()
        if len(args) == 1 and isinstance(args[0], tuple):
            args = args[0]
            if len(args) == 0:
                if self.size != 1:
                    raise ValueError("can only convert an array of size 1 to a Python scalar")
                return self.to_numpy().item()
        if len(args) == 1:
            idx = int(args[0])
            if idx < 0:
                idx += self.size
            if idx < 0 or idx >= self.size:
                raise IndexError(f"index {args[0]} is out of bounds for size {self.size}")
            if self.ndim == 0:
                return self.to_numpy().item()
            multi = tuple(int(i) for i in np.unravel_index(idx, self._shape))
            return self[multi].to_numpy().item()
        if len(args) == self.ndim:
            multi_list = []
            for ax, raw in enumerate(args):
                idx = int(raw)
                dim = self._shape[ax]
                if idx < 0:
                    idx += dim
                if idx < 0 or idx >= dim:
                    raise IndexError(f"index {raw} is out of bounds for axis {ax} with size {dim}")
                multi_list.append(idx)
            return self[tuple(multi_list)].to_numpy().item()
        raise ValueError("incorrect number of indices for array")

    def tolist(self) -> Any:
        return self.to_numpy().tolist()

    def fill(self, value: Any) -> None:
        if not self._writeable:
            raise ValueError("assignment destination is read-only")
        if self.size == 0:
            return None
        if _is_64bit_dtype(self.dtype) and not self.device.info().has_float64:
            if _is_cpu_fallback_enabled():
                self.device._record_staged("fill")
                _write_into(self, _array_from_numpy_staged(np.full(self._shape, value, dtype=self.dtype), self.dtype, self.device), casting="unsafe")
                return None
            _require_float64(self.device, f"{self.dtype} fill")
        _write_into(self, broadcast_to(full((), value, dtype=self.dtype, device=self.device), self._shape), casting="unsafe")
        return None

    @property
    def flat(self) -> "_FlatIter":
        return _FlatIter(self)


class _ArrayFlags:
    """NumPy-compatible ``ndarray.flags`` view over a ``pahoe.Array``."""

    def __init__(self, arr: Array) -> None:
        self._arr = arr

    @property
    def c_contiguous(self) -> builtins.bool:
        return self._arr._is_c_contiguous

    contiguous = c_contiguous

    @property
    def f_contiguous(self) -> builtins.bool:
        return _compute_is_f_contiguous(self._arr._shape, self._arr._elem_strides)

    fortran = f_contiguous

    @property
    def owndata(self) -> builtins.bool:
        return self._arr._base is None

    @property
    def aligned(self) -> builtins.bool:
        return True

    @property
    def writebackifcopy(self) -> builtins.bool:
        return False

    @property
    def writeable(self) -> builtins.bool:
        return self._arr._writeable

    @writeable.setter
    def writeable(self, value: builtins.bool) -> None:
        v = builtins.bool(value)
        if v and (self._arr._readonly_view or (self._arr._base is not None and not self._arr._base._writeable)):
            raise ValueError("cannot set WRITEABLE flag to True of this array")
        self._arr._writeable = v

    @property
    def carray(self) -> builtins.bool:
        return self.c_contiguous and self.writeable and self.aligned

    @property
    def farray(self) -> builtins.bool:
        return self.f_contiguous and self.writeable and self.aligned

    @property
    def fnc(self) -> builtins.bool:
        return self.f_contiguous and not self.c_contiguous

    @property
    def forc(self) -> builtins.bool:
        return self.f_contiguous or self.c_contiguous

    @property
    def behaved(self) -> builtins.bool:
        return self.aligned and self.writeable

    def __getitem__(self, key: str) -> builtins.bool:
        mapping = {
            "C": self.c_contiguous,
            "C_CONTIGUOUS": self.c_contiguous,
            "CONTIGUOUS": self.c_contiguous,
            "F": self.f_contiguous,
            "F_CONTIGUOUS": self.f_contiguous,
            "FORTRAN": self.f_contiguous,
            "O": self.owndata,
            "OWNDATA": self.owndata,
            "W": self.writeable,
            "WRITEABLE": self.writeable,
            "A": self.aligned,
            "ALIGNED": self.aligned,
            "CA": self.carray,
            "CARRAY": self.carray,
            "FA": self.farray,
            "FARRAY": self.farray,
            "FNC": self.fnc,
            "FORC": self.forc,
            "B": self.behaved,
            "BEHAVED": self.behaved,
            "WIF": self.writebackifcopy,
            "WRITEBACKIFCOPY": self.writebackifcopy,
        }
        if key not in mapping:
            raise KeyError(f"Unknown flag {key!r}")
        return mapping[key]

    def __setitem__(self, key: str, value: builtins.bool) -> None:
        if key in ("W", "WRITEABLE"):
            self.writeable = value
            return
        if key in ("A", "ALIGNED") and builtins.bool(value):
            return
        if key in ("WIF", "WRITEBACKIFCOPY") and not builtins.bool(value):
            return
        raise ValueError(f"Cannot set flag {key!r} to {value!r}")

    def __repr__(self) -> str:
        return (
            f"  C_CONTIGUOUS : {self.c_contiguous}\n"
            f"  F_CONTIGUOUS : {self.f_contiguous}\n"
            f"  OWNDATA : {self.owndata}\n"
            f"  WRITEABLE : {self.writeable}\n"
            f"  ALIGNED : {self.aligned}\n"
            f"  WRITEBACKIFCOPY : {self.writebackifcopy}"
        )


def _compute_is_f_contiguous(shape: Tuple[int, ...], elem_strides: Tuple[int, ...]) -> builtins.bool:
    if _prod(shape) == 0:
        return True
    expected = 1
    for d, s in zip(shape, elem_strides):
        if d == 1:
            continue
        if s != expected:
            return False
        expected *= d
    return True


class _FlatIter:
    """1D flat iterator view over a ``pahoe.Array`` matching ``ndarray.flat`` basics."""

    def __init__(self, arr: Array) -> None:
        self._arr = arr

    @property
    def base(self) -> Array:
        return self._arr

    def copy(self) -> Array:
        return self._arr.flatten()

    def __len__(self) -> int:
        return self._arr.size

    def __iter__(self) -> Iterator[Any]:
        return iter(self._arr.to_numpy().ravel())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            return np.asarray(self._arr.item(int(key)), dtype=self._arr.dtype)[()]
        if isinstance(key, slice) and self._arr._is_c_contiguous:
            return self._arr.reshape((-1,))[key]
        return self._arr.flatten()[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        if not self._arr._writeable:
            raise ValueError("assignment destination is read-only")
        if (
            self._arr._is_c_contiguous
            and isinstance(key, (int, np.integer, slice))
            and not isinstance(key, (bool, np.bool_))
        ):
            flat_v = self._arr.reshape((-1,))
            flat_v[key] = value
            return
        buf_np = self._arr.to_numpy().copy()
        buf_np.flat[key] = value.to_numpy() if isinstance(value, Array) else value
        self._arr.device._record_staged("flat.__setitem__")
        _write_into(self._arr, _array_from_numpy_staged(buf_np, self._arr.dtype, self._arr.device), casting="unsafe")


# ---------------------------------------------------------------------------
# Creation & copy functions
# ---------------------------------------------------------------------------

def _unpickle_array(np_arr: np.ndarray, writeable: builtins.bool) -> Array:
    dev = default_device()
    dt = _normalize_dtype(np_arr.dtype)
    if _is_64bit_dtype(dt) and not dev.info().has_float64 and _is_cpu_fallback_enabled():
        arr = _array_from_numpy_staged(np_arr, dt, dev)
    else:
        arr = asarray(np_arr, dtype=dt, device=dev)
    arr._writeable = builtins.bool(writeable)
    return arr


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

    Dtype defaults: NumPy arrays/scalars preserve their exact dtype, while Python
    lists, tuples, and scalars follow Array API 2025.12 ``default_dtypes()``
    (``float32``/``complex64``/``int32``/``bool``). In particular,
    ``asarray([1.2345678901234567])`` is ``float32`` (rounded) unlike
    ``np.array([1.2345678901234567])`` (``float64``); pass ``dtype=pahoe.float64``
    or a NumPy array/scalar to preserve precision.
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
            if not dev.info().has_float64:
                if _is_cpu_fallback_enabled():
                    dev._record_staged("asarray_f64")
                    return _array_from_numpy_staged(obj.to_numpy(), sem, dev)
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
            preserve_numpy = isinstance(obj, (np.ndarray, np.generic))
            sem = _infer_dtype(np_arr, preserve_numpy=preserve_numpy)
            arr = np_arr
        dev = device or default_device()
        if _is_64bit_dtype(sem) and not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                return _array_from_numpy_staged(arr, sem, dev)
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
    """Return a deep contiguous GPU copy of ``x``."""
    x = _as_gpu(x)
    if not x._is_exact_flat:
        return _strided_copy_into_flat(x)
    dev = x.device
    if _is_host_int_dtype(x.dtype) and not _can_gpu_int(dev, x.dtype):
        dev._record_staged("copy")
        return asarray(x.to_numpy().copy(), dtype=x.dtype, device=dev)
    if _is_64bit_dtype(x.dtype) and not dev.info().has_float64:
        if _is_cpu_fallback_enabled():
            dev._record_staged("copy")
            return _array_from_numpy_staged(x.to_numpy().copy(), x.dtype, dev)
        _require_float64(dev, f"{x.dtype} copy")
    n = x.size
    out_buf = _alloc_out(dev, x.shape, x.dtype)
    _copy_buffer_gpu(dev, x._storage_buffer, out_buf, n, x.dtype)
    return Array(out_buf, x.shape, dtype=x.dtype)


def empty(
    shape: Union[int, Sequence[int]], *, dtype: Optional[object] = None, device: Optional[Device] = None
) -> Array:
    dev = device or default_device()
    shp = _normalize_shape(shape)
    sem = _normalize_dtype(dtype, default=float32)
    if _is_64bit_dtype(sem) and not dev.info().has_float64:
        if _is_cpu_fallback_enabled():
            dev._record_staged("empty")
            return Array(_alloc_out(dev, shp, sem), shp, dtype=sem)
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
        if not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                dev._record_staged("full")
                return _array_from_numpy_staged(np.full(shp, fill_value, dtype=sem), sem, dev)
            _require_float64(dev, str(sem))
        out_buf = _alloc_out(dev, shp, sem)
        if n > 0:
            kern = dev.cached_kernel("array/unary_f64.slang", entry="unary_f64", num_buffers=2, push_bytes=32)
            push = struct.pack("<4I2d", n, 12, 0, 0, float(fill_value), 0.0)
            kern.dispatch([out_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, shp, dtype=sem)
    if _is_64bit_dtype(sem):
        if not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                dev._record_staged("full")
                return _array_from_numpy_staged(np.full(shp, fill_value, dtype=sem), sem, dev)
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
        if not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                dev._record_staged("eye")
                return _array_from_numpy_staged(np.eye(rows, cols, k=k, dtype=sem), sem, dev)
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
        if not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                dev._record_staged("arange")
                return _array_from_numpy_staged(np.arange(start, stop, step, dtype=sem), sem, dev)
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
        if not dev.info().has_float64:
            if _is_cpu_fallback_enabled():
                dev._record_staged("linspace")
                return _array_from_numpy_staged(np.linspace(start, stop, num, endpoint=endpoint, dtype=sem), sem, dev)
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
# Shape, manipulation & Linear Algebra ops
# ---------------------------------------------------------------------------

def reshape(x: Array, /, shape: Tuple[int, ...], *, copy: Optional[builtins.bool] = None) -> Array:
    x = _as_gpu(x)
    target = list(shape) if isinstance(shape, (tuple, list)) else [int(shape)]
    neg_idx = [i for i, d in enumerate(target) if d == -1]
    if len(neg_idx) > 1:
        raise ValueError("Can only specify one unknown dimension (-1)")
    if neg_idx:
        known = _prod([d for d in target if d != -1])
        if known == 0 or x.size % known != 0:
            raise ValueError(f"Cannot reshape size {x.size} into {tuple(target)}")
        target[neg_idx[0]] = x.size // known
    target_t = tuple(int(d) for d in target)
    if _prod(target_t) != x.size:
        raise ValueError(f"Cannot reshape array of size {x.size} into shape {target_t}")
    if copy is True:
        c = x.copy()
        return Array(c._storage_buffer, target_t, dtype=c._dtype)
    new_strides = _reshape_view_strides(x._shape, x._elem_strides, target_t)
    if new_strides is not None:
        return x._make_view(target_t, new_strides, x._offset)
    if copy is False:
        raise ValueError(
            f"Cannot reshape array of shape {x.shape} with strides {x.strides} into shape {target_t} without copying"
        )
    c = x.contiguous()
    return Array(c._storage_buffer, target_t, dtype=c._dtype)


def ravel(x: Array) -> Array:
    return reshape(_as_gpu(x), (-1,))


def squeeze(x: Array, axis: AxisArg = None) -> Array:
    x = _as_gpu(x)
    if axis is None:
        keep = [i for i, d in enumerate(x.shape) if d != 1]
    else:
        axes = _normalize_axes(axis, x.ndim)
        assert axes is not None
        for ax in axes:
            if x.shape[ax] != 1:
                raise ValueError(f"Cannot squeeze axis {ax} of length {x.shape[ax]}")
        drop = set(axes)
        keep = [i for i in range(x.ndim) if i not in drop]
    return x._make_view(
        tuple(x.shape[i] for i in keep),
        tuple(x._elem_strides[i] for i in keep),
        x._offset,
    )


def expand_dims(x: Array, axis: AxisArg) -> Array:
    x = _as_gpu(x)
    if isinstance(axis, (int, np.integer)):
        ax = int(axis)
        if ax < 0:
            ax += x.ndim + 1
        if ax < 0 or ax > x.ndim:
            raise IndexError(f"axis {axis} is out of bounds for array of dimension {x.ndim + 1}")
        return x.reshape(x.shape[:ax] + (1,) + x.shape[ax:])
    if axis is None:
        raise TypeError("'NoneType' object cannot be interpreted as an integer")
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
    return x._make_view(
        tuple(x.shape[a] for a in ax),
        tuple(x._elem_strides[a] for a in ax),
        x._offset,
    )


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
    """Broadcast ``x`` to ``shape`` as a read-only zero-stride view."""
    x = _as_gpu(x)
    target = _normalize_shape(shape)
    if len(target) < x.ndim:
        raise ValueError(f"Cannot broadcast shape {x.shape} to smaller ndim shape {target}")
    pad_n = len(target) - x.ndim
    pad_shape = (1,) * pad_n + x.shape
    pad_strides = (0,) * pad_n + x._elem_strides
    out_strides: list[int] = []
    for src_d, src_s, dst_d in zip(pad_shape, pad_strides, target):
        if src_d == dst_d:
            out_strides.append(0 if dst_d == 1 else src_s)
        elif src_d == 1:
            out_strides.append(0)
        else:
            raise ValueError(f"Cannot broadcast shape {x.shape} to {target}")
    return x._make_view(target, tuple(out_strides), 0 if 0 in target else x._offset, writeable=False)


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
        return x._make_view(x._shape, x._elem_strides, x._offset)
    ax_set = set(axes)
    key = tuple(slice(None, None, -1) if i in ax_set else slice(None) for i in range(x.ndim))
    return _slice_array(x, key)


def roll(x: Array, shift: Union[int, Sequence[int]], axis: AxisArg = None) -> Array:
    """Roll array elements along one or more axes on GPU."""
    x = _as_contig(x)
    if _is_host_int_dtype(x.dtype):
        x.device._record_staged("roll")
        return _array_from_numpy(np.roll(x.to_numpy(), shift, axis=axis), x.dtype, x.device)
    if axis is None:
        if isinstance(shift, (tuple, list)):
            sh = builtins.sum(int(s) for s in shift)
        else:
            sh = int(shift)
        flat = x.reshape((-1,))
        return roll(flat, sh, axis=0).reshape(x.shape)
    if isinstance(axis, (int, np.integer)):
        axes = (axis,)
        if isinstance(shift, (tuple, list)):
            shifts = (builtins.sum(int(s) for s in shift),)
        else:
            shifts = (int(shift),)
    else:
        axes = tuple(axis)
        if isinstance(shift, (tuple, list)):
            shifts = tuple(int(s) for s in shift)
            if len(shifts) != len(axes):
                raise ValueError("`shift` and `axis` must have the same length")
        else:
            shifts = (int(shift),) * len(axes)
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
    x = _as_contig(x)
    if _is_host_int_dtype(x.dtype):
        x.device._record_staged("tile")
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
        dev._record_staged("repeat")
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
            dev._record_staged("repeat")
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
    x = _as_contig(x)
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
    x = _as_contig(x)
    if x.ndim < 2:
        raise ValueError(f"{'tril' if mode == 0 else 'triu'} requires >= 2D array (got {x.ndim}D)")
    if _is_host_int_dtype(x.dtype):
        x.device._record_staged("tri")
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
    if x.ndim < 2:
        raise ValueError(f"diagonal requires >= 2D array (got {x.ndim}D)")
    a1 = _normalize_axis(axis1, x.ndim)
    a2 = _normalize_axis(axis2, x.ndim)
    if a1 == a2:
        raise ValueError("axis1 and axis2 cannot be the same")
    M, N = x.shape[a1], x.shape[a2]
    off = int(offset)
    row_start = builtins.max(0, -off)
    col_start = builtins.max(0, off)
    diag_len = builtins.max(0, builtins.min(M - row_start, N - col_start))
    rem = [i for i in range(x.ndim) if i not in (a1, a2)]
    out_shape = tuple(x.shape[i] for i in rem) + (diag_len,)
    out_strides = tuple(x._elem_strides[i] for i in rem) + (x._elem_strides[a1] + x._elem_strides[a2],)
    new_offset = (
        0
        if 0 in out_shape
        else x._offset + row_start * x._elem_strides[a1] + col_start * x._elem_strides[a2]
    )
    return x._make_view(out_shape, out_strides, new_offset, writeable=False)


def diag(v: Array, k: int = 0) -> Array:
    v = _as_gpu(v)
    if _is_host_int_dtype(v.dtype):
        v.device._record_staged("diag")
        return _array_from_numpy(np.diag(v.to_numpy(), k=k), v.dtype, v.device)
    if v.ndim == 2:
        return diagonal(v, offset=k, axis1=0, axis2=1)
    if v.ndim != 1:
        raise ValueError(f"diag requires a 1D or 2D array (got {v.ndim}D)")
    if _is_complex_dtype(v.dtype):
        if v.dtype == complex128:
            _require_float64(v.device, "complex128 diag")
        re = diag(real(v), k=k)
        im = diag(imag(v), k=k)
        if re.size == 0:
            return Array(_alloc_out(v.device, re.shape, v.dtype), re.shape, dtype=v.dtype)
        if v.dtype == complex64:
            out_buf = _alloc_out(v.device, re.shape, complex64)
            _c64_dispatch(v.device, "c64_from_parts", re.buffer, im.buffer, out_buf, re.size)
            return Array(out_buf, re.shape, dtype=complex64)
        from ._array_indexing import stack as _op_stack

        stacked = _op_stack((re, im), axis=-1).contiguous()
        out_buf = _alloc_out(v.device, re.shape, complex128)
        _copy_buffer_gpu(v.device, stacked.buffer, out_buf, re.size, complex128)
        return Array(out_buf, re.shape, dtype=complex128)
    v = v.contiguous()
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
        norm_pts = []
        for p in indices_or_sections:
            if isinstance(p, (float, np.floating)):
                raise TypeError("slice indices must be integers or None or have an __index__ method")
            if isinstance(p, (int, np.integer)):
                ip = int(p)
            else:
                ip = int(p.__index__())
            if ip < 0:
                ip += dim
            norm_pts.append(builtins.min(builtins.max(0, ip), dim))
        pts = [0] + norm_pts + [dim]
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


def meshgrid(*arrays: Array, indexing: str = "xy", sparse: builtins.bool = False) -> Tuple[Array, ...]:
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
        view = a.reshape(view_shape)
        out.append(view if sparse else broadcast_to(view, shape))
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
            dev._record_staged("matmul")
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
    if _prod(out_shape) > 0 and K == 0:
        out = zeros(out_shape, dtype=work_dtype, device=dev)
    else:
        out_buf = _alloc_out(dev, out_shape, work_dtype)
        if _prod(out_shape) > 0 and K > 0:
            a = a.contiguous()
            b = b.contiguous()
            push = struct.pack("<IIII8I", B, M, N, K, *([0] * 8))
            if work_dtype == float64:
                kern = dev.cached_kernel("array/linalg_f64.slang", entry="matmul_batched_f64", num_buffers=3, push_bytes=48)
                kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 31) // 32, (M + 31) // 32, B), push=push)
            else:
                kern = dev.cached_kernel("array/linalg.slang", entry="matmul_batched", num_buffers=3, push_bytes=48)
                kern.dispatch([a.buffer, b.buffer, out_buf], ((N + 63) // 64, (M + 63) // 64, B), push=push)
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
    aa = ravel(_as_gpu(a, device=dev))
    bb = ravel(_as_gpu(b, device=dev))
    if aa.size != bb.size:
        raise ValueError(f"cannot reshape array of size {bb.size} into shape ({aa.size},)")
    return sum(conj(aa) * bb)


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
    ax_norm = None if axis is None else _normalize_reduction_axis(axis, x.ndim)
    if ax_norm is None:
        outer_d, reduce_len, inner_d = 1, x.size, 1
        out_shape = (1,) * x.ndim if keepdims else ()
    else:
        ax = ax_norm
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
    x = x.contiguous()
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
    x = x.contiguous()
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
    x = x.contiguous()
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
    axes = _normalize_reduction_axes(axis, x.ndim)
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
        x.device._record_staged("sum")
        res = np.sum(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=out_dt)
        return _array_from_numpy(res, out_dt, x.device)
    if x.dtype == complex64:
        def c_step(a: Array, ax: Optional[int], kd: bool) -> Array:
            a = a.contiguous()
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
        x.device._record_staged("sum")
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
        x.device._record_staged("prod")
        res = np.prod(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=out_dt)
        return _array_from_numpy(res, out_dt, x.device)
    if x.dtype in (complex64, complex128):
        if x.dtype == complex128:
            _require_float64(x.device, "complex128 prod")
        x.device._record_staged("prod")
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
        x.device._record_staged("all")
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
        x.device._record_staged("any")
        res = np.any(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, bool_, x.device)
    def step(a: Array, ax: Optional[int], kd: bool) -> Array:
        if a.dtype == float64:
            return _reduce_f64(a, "any", ax, kd)
        return _typed_reduce(a, 5, "any", ax, kd, bool_)
    return _apply_multi_axis(x, axis, keepdims, step, empty_dtype=bool_)


def mean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if x.ndim == 0 and isinstance(axis, (int, np.integer)) and int(axis) in (0, -1):
        raise np.exceptions.AxisError(axis, 0)
    if x.dtype == complex64:
        cnt = _axis_count(x.shape, axis)
        s = sum(x, axis=axis, keepdims=keepdims)
        res = s / float(cnt) if cnt > 0 else full(s.shape, complex(math.nan, math.nan), dtype=complex64, device=x.device)
        return _cast(res, dtype) if dtype is not None else res
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 mean")
        x.device._record_staged("mean")
        target = _normalize_dtype(dtype) if dtype is not None else complex128
        res_np = np.mean(x.to_numpy(), axis=axis, keepdims=keepdims, dtype=target)
        return _array_from_numpy(np.asarray(res_np, dtype=target), target, x.device)
    if dtype is not None and _normalize_dtype(dtype) == float64 and x.dtype != float64:
        x = _cast(x, float64)
    if x.dtype == float64:
        axes = _normalize_reduction_axes(axis, x.ndim)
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
    axes = _normalize_reduction_axes(axis, x.ndim)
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
        x.device._record_staged("max")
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
        x.device._record_staged("min")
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
        x.device._record_staged("argmax")
        res = np.argmax(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    if x.dtype == float64:
        return _reduce_f64(x, "argmax", axis, keepdims)
    return _typed_reduce(x, 6, "argmax", axis, keepdims, int32)


def argmin(x: Array, axis: Optional[int] = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        x.device._record_staged("argmin")
        res = np.argmin(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    if x.dtype == float64:
        return _reduce_f64(x, "argmin", axis, keepdims)
    return _typed_reduce(x, 7, "argmin", axis, keepdims, int32)


def count_nonzero(x: Array, axis: AxisArg = None, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype):
        x.device._record_staged("count_nonzero")
        res = np.count_nonzero(x.to_numpy(), axis=axis, keepdims=keepdims)
        return _array_from_numpy(res, int32, x.device)
    return sum(x != 0, axis=axis, keepdims=keepdims)


def _axis_count(shape: Tuple[int, ...], axis: AxisArg) -> int:
    axes = _normalize_reduction_axes(axis, len(shape))
    return _prod(shape) if axes is None else _prod([shape[a] for a in axes])


def var(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    x = _as_gpu(x)
    mu = mean(x, axis=axis, keepdims=True)
    diff = x - mu
    sq_elem = real(diff * conj(diff)) if _is_complex_dtype(diff.dtype) else square(diff)
    sq_sum = sum(sq_elem, axis=axis, keepdims=keepdims)
    denom = builtins.max(float(_axis_count(x.shape, axis)) - float(correction), 0.0)
    return sq_sum / denom


def std(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    return sqrt(var(x, axis=axis, correction=correction, keepdims=keepdims))


def _reduce_with_where_initial(
    x: Array,
    op_name: str,
    axis: AxisArg = None,
    keepdims: bool = False,
    dtype: Optional[object] = None,
    initial: Any = _NO_VALUE,
    where_arg: Any = _NO_VALUE,
) -> Array:
    x = _as_gpu(x)
    identities = {"sum": 0, "prod": 1, "max": None, "min": None, "all": True, "any": False}
    red_fns = {"sum": sum, "prod": prod, "max": max, "min": min, "all": all, "any": any}
    bin_fns = {"sum": add, "prod": multiply, "max": maximum, "min": minimum, "all": logical_and, "any": logical_or}
    identity = identities[op_name]
    red_fn = red_fns[op_name]
    bin_fn = bin_fns[op_name]
    accepts_dtype = op_name in ("sum", "prod")
    has_initial = initial is not _NO_VALUE and initial is not None
    has_where = where_arg is not _NO_VALUE and where_arg is not None and where_arg is not True

    if op_name in ("all", "any"):
        if dtype is not None and _normalize_dtype(dtype) != bool_:
            raise TypeError(f"Unsupported dtype {dtype!r} for {op_name}")
        if x.dtype != bool_:
            x = _cast(x, bool_)
    elif dtype is not None:
        x = _cast(x, dtype)

    out_dt = _accum_dtype(x.dtype, dtype) if accepts_dtype else (bool_ if op_name in ("all", "any") else x.dtype)

    if has_where:
        if identity is None and not has_initial:
            raise ValueError(f"zero-size array to reduction operation {op_name} which has no identity")
        w_arr = _as_gpu(where_arg, device=x.device)
        if w_arr.dtype != bool_:
            w_arr = _cast(w_arr, bool_)
        fill_val = initial if identity is None else identity
        x = where(w_arr, x, full((), fill_val, dtype=x.dtype, device=x.device))

    if has_initial:
        axes = _normalize_reduction_axes(axis, x.ndim)
        is_empty_red = (x.size == 0) if axes is None else builtins.any(x.shape[a] == 0 for a in axes)
        if is_empty_red:
            if axes is None:
                out_shape = (1,) * x.ndim if keepdims else ()
            elif keepdims:
                out_shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
            else:
                out_shape = tuple(d for i, d in enumerate(x.shape) if i not in axes)
            return full(out_shape, initial, dtype=out_dt, device=x.device)

    if accepts_dtype:
        res = red_fn(x, axis=axis, keepdims=keepdims, dtype=dtype)
    else:
        res = red_fn(x, axis=axis, keepdims=keepdims)

    if has_initial:
        init_arr = full((), initial, dtype=res.dtype, device=res.device)
        res = bin_fn(res, init_arr)
    return res


def _mean_with_where(
    x: Array,
    axis: AxisArg = None,
    keepdims: bool = False,
    dtype: Optional[object] = None,
    where_arg: Any = _NO_VALUE,
) -> Array:
    x = _as_gpu(x)
    if dtype is not None:
        x = _cast(x, dtype)
    elif not np.issubdtype(x.dtype, np.inexact):
        x = _cast(x, float32)
    has_where = where_arg is not _NO_VALUE and where_arg is not None and where_arg is not True
    if not has_where:
        return mean(x, axis=axis, keepdims=keepdims)
    w_arr = _as_gpu(where_arg, device=x.device)
    if w_arr.dtype != bool_:
        w_arr = _cast(w_arr, bool_)
    masked = where(w_arr, x, full((), 0, dtype=x.dtype, device=x.device))
    s = sum(masked, axis=axis, keepdims=keepdims)
    w_b = broadcast_to(w_arr, masked.shape)
    cnt_dt = float64 if s.dtype in (float64, complex128) else float32
    cnt = sum(w_b, axis=axis, keepdims=keepdims).astype(cnt_dt)
    return s / cnt


def _var_std_with_where(
    x: Array,
    axis: AxisArg,
    corr: float,
    keepdims: bool,
    dtype: Optional[object],
    where_arg: Any,
    mean_arg: Any,
    *,
    is_std: builtins.bool,
) -> Array:
    x = _as_gpu(x)
    has_where = where_arg is not _NO_VALUE and where_arg is not None and where_arg is not True
    has_mean = mean_arg is not _NO_VALUE and mean_arg is not None
    target_dt = _normalize_dtype(dtype) if dtype is not None else None
    if (
        target_dt is not None
        and _is_complex_dtype(x.dtype)
        and not _is_complex_dtype(target_dt)
        and not has_where
    ):
        # NumPy computes the mean with the requested dtype (discarding the imaginary
        # part of the mean for a real dtype) but keeps complex differences.
        if has_mean:
            mu = _as_gpu(mean_arg, device=x.device)
            if _is_complex_dtype(mu.dtype):
                mu = _cast(mu, target_dt)
        else:
            mu = mean(x, axis=axis, keepdims=True, dtype=target_dt)
            if _is_complex_dtype(mu.dtype):
                mu = _cast(mu, target_dt)
        diff = x - mu
        sq = sum(real(diff * conj(diff)), axis=axis, keepdims=keepdims)
        denom = builtins.max(float(_axis_count(x.shape, axis)) - float(corr), 0.0)
        res = sq / denom
        if is_std:
            res = sqrt(res)
        return _cast(res, target_dt) if res.dtype != target_dt else res
    if target_dt is not None:
        x = _cast(x, target_dt)
    elif not np.issubdtype(x.dtype, np.inexact):
        x = _cast(x, float32)
    if has_where:
        w_arr = _as_gpu(where_arg, device=x.device)
        if w_arr.dtype != bool_:
            w_arr = _cast(w_arr, bool_)
        b_shape = _broadcast_shapes(x.shape, w_arr.shape)
        x_b = broadcast_to(x, b_shape)
        w_b = broadcast_to(w_arr, b_shape)
        mu = _as_gpu(mean_arg, device=x.device) if has_mean else _mean_with_where(x_b, axis=axis, keepdims=True, dtype=None, where_arg=w_b)
        diff = where(w_b, x_b - mu, full((), 0, dtype=x_b.dtype, device=x.device))
        sq_elem = real(diff * conj(diff)) if _is_complex_dtype(diff.dtype) else square(diff)
        sq = sum(sq_elem, axis=axis, keepdims=keepdims)
        cnt = sum(w_b, axis=axis, keepdims=keepdims).astype(sq.dtype)
        denom = maximum(cnt - float(corr), zeros_like(cnt))
        res = sq / denom
    elif has_mean:
        mu = _as_gpu(mean_arg, device=x.device)
        diff = x - mu
        sq_elem = real(diff * conj(diff)) if _is_complex_dtype(diff.dtype) else square(diff)
        sq = sum(sq_elem, axis=axis, keepdims=keepdims)
        denom = builtins.max(float(_axis_count(x.shape, axis)) - float(corr), 0.0)
        res = sq / denom
    else:
        res = var(x, axis=axis, correction=corr, keepdims=keepdims)
    res = sqrt(res) if is_std else res
    if dtype is not None:
        target = _normalize_dtype(dtype)
        if target != res.dtype:
            res = _cast(res, target)
    return res


def nansum(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return sum(where(isnan(x), 0, x), axis=axis, keepdims=keepdims, dtype=dtype)
    if x.dtype not in (float32, float64):
        return sum(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return sum(where(isnan(x), 0.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanprod(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        one = full((), complex(1.0, 0.0), dtype=x.dtype, device=x.device)
        return prod(where(isnan(x), one, x), axis=axis, keepdims=keepdims, dtype=dtype)
    if x.dtype not in (float32, float64):
        return prod(x, axis=axis, keepdims=keepdims, dtype=dtype)
    return prod(where(isnan(x), 1.0, x), axis=axis, keepdims=keepdims, dtype=dtype)


def nanmean(x: Array, axis: AxisArg = None, keepdims: bool = False, dtype: Optional[object] = None) -> Array:
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        valid = logical_not(isnan(x))
        s = sum(where(valid, x, 0), axis=axis, keepdims=keepdims)
        real_dt = float64 if x.dtype == complex128 else float32
        cnt = sum(valid, axis=axis, keepdims=keepdims).astype(real_dt)
        res = s / cnt
        return _cast(res, dtype) if dtype is not None else res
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
    if _is_complex_dtype(x.dtype):
        valid = logical_not(isnan(x))
        mu = nanmean(x, axis=axis, keepdims=True)
        diff = where(valid, x - mu, 0)
        sq_elem = real(diff * conj(diff))
        cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float64 if x.dtype == complex128 else float32)
        denom = maximum(cnt - float(correction), zeros_like(cnt))
        sq = sum(sq_elem, axis=axis, keepdims=keepdims)
        return sq / denom
    if x.dtype not in (float32, float64):
        return var(x, axis=axis, correction=correction, keepdims=keepdims)
    valid = logical_not(isnan(x))
    mu = nanmean(x, axis=axis, keepdims=True)
    diff = where(valid, x - mu, 0.0)
    cnt = sum(valid, axis=axis, keepdims=keepdims).astype(float64 if x.dtype == float64 else float32)
    denom = maximum(cnt - float(correction), zeros_like(cnt))
    sq = sum(square(diff), axis=axis, keepdims=keepdims)
    return sq / denom


def nanstd(x: Array, axis: AxisArg = None, correction: float = 0.0, keepdims: bool = False) -> Array:
    return sqrt(nanvar(x, axis=axis, correction=correction, keepdims=keepdims))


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

    Python scalar arguments are weakly promoted against array/dtype arguments:
    integer/bool scalars keep the explicit result dtype, float scalars promote
    integer/bool results to float, and complex scalars promote real results to the
    matching precision complex dtype. NumPy scalar types (``np.generic``) keep their
    concrete dtype, matching NumPy's strong scalar semantics.
    """
    explicit: list[np.dtype] = []
    py_scalars: list[object] = []
    for x in arrays_and_dtypes:
        if isinstance(x, Array):
            explicit.append(x.dtype)
        elif isinstance(x, (builtins.bool, builtins.int, builtins.float, builtins.complex)):
            py_scalars.append(x)
        elif isinstance(x, np.generic):
            explicit.append(_scalar_dtype(x))
        else:
            explicit.append(_normalize_dtype(x))
    if not explicit:
        return _promote(*(_scalar_dtype(x) for x in py_scalars))
    out = _promote(*explicit)
    for scalar in py_scalars:
        sdt = _scalar_dtype(scalar)
        if sdt in (float32, float64):
            if out not in (float32, float64, complex64, complex128):
                out = _promote(out, sdt)
        elif sdt in (complex64, complex128):
            if out not in (complex64, complex128):
                out = _promote(out, sdt)
        # bool/int Python scalars are weak and keep the explicit result dtype.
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
            x = x.contiguous()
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
        x = x.contiguous()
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
    x.device._record_staged(f"cumulative_{op}")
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

    def _prepend_dtype(v: Any) -> np.dtype:
        if isinstance(v, Array):
            return v.dtype
        if isinstance(v, np.generic):
            return _normalize_dtype(v.dtype)
        if isinstance(v, builtins.bool):
            return bool_
        if isinstance(v, builtins.int):
            return int64
        if isinstance(v, builtins.float):
            return float64
        if isinstance(v, builtins.complex):
            return complex128
        if np.ndim(v) > 0:
            return _normalize_dtype(np.asarray(v).dtype)
        return _normalize_dtype(np.asarray(v).dtype)

    work_dtype = x.dtype
    if prepend is not _NO_VALUE:
        work_dtype = _promote(work_dtype, _prepend_dtype(prepend))
    if append is not _NO_VALUE:
        work_dtype = _promote(work_dtype, _prepend_dtype(append))
    if _is_host_int_dtype(x.dtype) or (work_dtype != x.dtype and (x.dtype in _ALL_INT_DTYPES or _is_complex_dtype(x.dtype))):
        kwargs: Dict[str, Any] = {}
        if prepend is not _NO_VALUE:
            kwargs["prepend"] = prepend.to_numpy() if isinstance(prepend, Array) else prepend
        if append is not _NO_VALUE:
            kwargs["append"] = append.to_numpy() if isinstance(append, Array) else append
        x.device._record_staged("diff")
        res = np.diff(x.to_numpy(), n=n, axis=axis, **kwargs)
        return _array_from_numpy(res, _normalize_dtype(res.dtype), x.device)
    if x.dtype not in (float32, float64, int32, complex64, complex128):
        if x.dtype == bool_:
            raise TypeError("diff is not supported for boolean arrays")
        raise NotImplementedError(f"diff is not implemented for dtype {x.dtype}")
    if (work_dtype == float64 or x.dtype == float64) and not x.device.info().has_float64:
        work_dtype = float32
    if (work_dtype == complex128 or x.dtype == complex128) and not x.device.info().has_float64:
        work_dtype = complex64
    if work_dtype == float64 or x.dtype == float64:
        _require_float64(x.device, "float64 diff")
    if work_dtype == complex128 or x.dtype == complex128:
        _require_float64(x.device, "complex128 diff")
    if x.dtype != work_dtype:
        x = _cast(x, work_dtype)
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
                if va.dtype != work_dtype:
                    va = _cast(va, work_dtype)
                if va.size == 1:
                    shp = list(x.shape)
                    shp[ax] = 1
                    return broadcast_to(va.reshape((1,) * x.ndim), tuple(shp))
                return va
            shp = list(x.shape)
            shp[ax] = 1
            return full(tuple(shp), v, dtype=work_dtype, device=dev)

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


def _bind_ops(ops: Dict[str, Any]) -> None:
    """Bind higher-layer ops from sibling ``_array_*`` modules after import."""
    globals().update(ops)

"""_array_ufuncs — elementwise unary/binary ops split out of pahoe.array (internal module)."""

from __future__ import annotations

import builtins
import math
import struct
from typing import Any, Dict, Optional

import numpy as np

from ._array_core import (
    _ALL_INT_DTYPES,
    _DTYPE_CODES,
    _INT_OP_CODES,
    _INT_SUPPORTED_BINARY_OPS,
    _INT_UNARY_OPS,
    Array,
    _alloc_out,
    _array_from_numpy,
    _as_gpu,
    _broadcast_shapes,
    _broadcast_strides,
    _can_gpu_int,
    _cast,
    _dtype_code,
    _fill_bits,
    _i64_dispatch,
    _i64_scalar_words,
    _int_dispatch,
    _int_nwords,
    _is_64bit_dtype,
    _is_complex_dtype,
    _is_host_int_dtype,
    _is_int64_dtype,
    _is_integer_dtype,
    _is_scalar,
    _pad4,
    _peer_device,
    _prod,
    _promote,
    _require_float64,
    _scalar_dtype,
    asarray,
    bool_,
    complex64,
    complex128,
    copy,
    float32,
    float64,
    int32,
    int64,
    zeros_like,
)
from .runtime import Buffer, Device

_F32_MAX = 3.4028234663852886e38


def _f32_scalar(v: Any) -> float:
    """Convert a scalar to float32 push-constant form, mapping overflow to +-inf like NumPy."""
    try:
        f = float(v)
    except OverflowError:
        try:
            neg = bool(v < 0)
        except Exception:
            neg = False
        return -math.inf if neg else math.inf
    if math.isfinite(f) and builtins.abs(f) > _F32_MAX:
        return math.copysign(math.inf, f)
    return f


def _scalar_overflows_f32(v: Any) -> builtins.bool:
    if isinstance(v, (builtins.float, np.floating)):
        try:
            f = float(v)
        except OverflowError:
            return True
        return math.isfinite(f) and builtins.abs(f) > _F32_MAX
    if isinstance(v, (builtins.complex, np.complexfloating)):
        c = complex(v)
        return builtins.any(math.isfinite(p) and builtins.abs(p) > _F32_MAX for p in (c.real, c.imag))
    return False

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
        x = x.contiguous()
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
        x = x.contiguous()
        out_buf = _alloc_out(x.device, x.shape, float32)
        _c64_dispatch(x.device, "c64_imag", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=float32)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 imag")
        x = x.contiguous()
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
    if x.dtype == bool_:
        return _cast(x, np.dtype(np.int8))
    if x.dtype == complex64:
        x = x.contiguous()
        out_buf = _alloc_out(x.device, x.shape, complex64)
        _c64_dispatch(x.device, "c64_conj", x.buffer, x.buffer, out_buf, x.size)
        return Array(out_buf, x.shape, dtype=complex64)
    if x.dtype == complex128:
        _require_float64(x.device, "complex128 conj")
        x = x.contiguous()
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
        x = x.contiguous()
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
                x = x.contiguous()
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
                x = x.contiguous()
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
                x.device._record_staged(f"complex_unary_{entry}")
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
                x.device._record_staged(f"int_unary_{entry}")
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
        x = x.contiguous()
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
    x = x.contiguous()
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
            x = x.contiguous()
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
        x.device._record_staged(f"int_pred_{entry}")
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
        x = x.contiguous()
        n = x.size
        out_buf = _alloc_out(dev, x.shape, bool_)
        if n > 0:
            kern = dev.cached_kernel("array/pred_f64.slang", entry="pred_f64", num_buffers=2, push_bytes=16)
            kern.dispatch([x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=struct.pack("<4I", n, op, 0, 0))
        return Array(out_buf, x.shape, dtype=bool_)
    if x.dtype not in _DTYPE_CODES:
        raise NotImplementedError(f"Unary op {entry!r} is not implemented for dtype {x.dtype}")
    x = x.contiguous()
    dev = x.device
    n = x.size
    out_buf = _alloc_out(dev, x.shape, out_dtype)
    if n > 0:
        kern = dev.cached_kernel("array/typed_unary.slang", entry=entry, num_buffers=2, push_bytes=20)
        push = struct.pack("<IIfff", n, _dtype_code(x.dtype), float(p0), float(p1), float(p2))
        kern.dispatch([x.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=out_dtype)


def positive(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        raise TypeError("ufunc 'positive' did not contain a loop with signature matching types (dtype('bool'),) -> None")
    return copy(x)


def negative(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        raise TypeError(
            "The numpy boolean negative, the `-` operator, is not supported, "
            "use the `~` operator or the logical_not function instead."
        )
    return _unary(x, "unary_neg")


def abs(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        return copy(x)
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
def square(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        return _cast(x, np.dtype(np.int8))
    return _unary(x, "unary_square")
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
    if x.dtype == bool_:
        return copy(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_floor")


def ceil(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        return copy(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_ceil")


def trunc(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        return copy(x)
    return copy(x) if _is_integer_dtype(x.dtype) else _unary(x, "unary_trunc")


def rint(x: Array) -> Array:
    x = _as_gpu(x)
    if x.dtype == bool_:
        return copy(x)
    if _is_complex_dtype(x.dtype):
        re = rint(real(x))
        im = rint(imag(x))
        if x.dtype == complex64:
            out_buf = _alloc_out(x.device, x.shape, complex64)
            if x.size > 0:
                _c64_dispatch(x.device, "c64_from_parts", re.buffer, im.buffer, out_buf, x.size)
            return Array(out_buf, x.shape, dtype=complex64)
        return asarray(np.asarray(re.to_numpy() + 1j * im.to_numpy(), dtype=complex128), dtype=complex128, device=x.device)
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
    if x.dtype == bool_:
        raise TypeError("ufunc 'sign' did not contain a loop with signature matching types (dtype('bool'),) -> None")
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
    x = _as_gpu(x)
    if _is_complex_dtype(x.dtype):
        return logical_and(equal(real(x), 0.0), equal(imag(x), 0.0))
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
    from ._array_indexing import where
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
    if a_scalar and b_arr and isinstance(b, Array) and (b.dtype == bool_ or b.dtype in _ALL_INT_DTYPES) and _scalar_overflows_f32(a):
        if b.device.info().has_float64:
            dt_a = complex128 if isinstance(a, (builtins.complex, np.complexfloating)) else float64
    if b_scalar and a_arr and isinstance(a, Array) and (a.dtype == bool_ or a.dtype in _ALL_INT_DTYPES) and _scalar_overflows_f32(b):
        if a.device.info().has_float64:
            dt_b = complex128 if isinstance(b, (builtins.complex, np.complexfloating)) else float64
    # Python integer/boolean scalars are weakly promoted to the array operand's
    # dtype (Array API 2025.12), except that an integer scalar never collapses
    # into a bool array (bool + 2 must not compute in bool). Python float/complex
    # scalars promote integer/bool arrays to the default 32-bit float/complex kind.
    # NumPy scalar types (np.generic) are strong and keep their concrete dtype.
    float_complex_dtypes = (float32, float64, complex64, complex128)
    _py_scalar_types = (builtins.bool, builtins.int, builtins.float, builtins.complex)

    def _prom_scalar(dt_s: np.dtype, dt_other: np.dtype, val: Any, other_is_array: builtins.bool) -> np.dtype:
        if other_is_array and isinstance(val, _py_scalar_types):
            if dt_s in float_complex_dtypes:
                return dt_s
            if dt_other == bool_ and dt_s != bool_:
                return dt_s
            return dt_other
        return dt_s

    prom_dt_a = _prom_scalar(dt_a, dt_b, a, b_arr) if a_scalar and not b_scalar else dt_a
    prom_dt_b = _prom_scalar(dt_b, dt_a, b, a_arr) if b_scalar and not a_scalar else dt_b

    common_code = -1
    if is_bit:
        if dt_a in (float32, float64, complex64, complex128) or dt_b in (float32, float64, complex64, complex128):
            raise TypeError(f"{op_name} is only supported for int32 and bool arrays (got {dt_a}, {dt_b})")
        if op_name in ("bitwise_left_shift", "bitwise_right_shift") and prom_dt_a == bool_ and prom_dt_b == bool_:
            common = np.dtype(np.int8)
        elif op_name in ("bitwise_left_shift", "bitwise_right_shift"):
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
            if op_name == "subtract":
                raise TypeError(
                    "numpy boolean subtract, the '-' operator, is not supported, "
                    "use the bitwise_xor, the '^' operator, or the logical_xor function instead."
                )
            if op_name == "add":
                return _binary(a, b, "logical_or")
            if op_name == "multiply":
                return _binary(a, b, "logical_and")
            if op_name in ("pow", "floor_divide", "remainder", "fmod"):
                common = np.dtype(np.int8)
            else:
                common = int32
            out_sem = common
        else:
            out_sem = common

    if op_name == "pow" and common in _ALL_INT_DTYPES:
        # Scalar negative integer exponents raise without any host readback; the
        # NEP-13 Array.__array_ufunc__ path additionally validates integer exponent
        # arrays against NumPy's negative-power rule.
        if b_scalar and dt_b in _ALL_INT_DTYPES and int(b) < 0:
            raise ValueError("Integers to negative integer powers are not allowed.")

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
            arr = _cast(b if a_scalar else a, common).contiguous()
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
        aa = _cast(a, common).contiguous()
        bb = _cast(b, common).contiguous()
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
            arr = _cast(b if a_scalar else a, complex64).contiguous()
            sv = builtins.complex(a if a_scalar else b)
            mode = 2 if a_scalar else 1
            out_buf = _alloc_out(arr.device, arr.shape, out_sem)
            _c64_dispatch(
                arr.device, "c64_binary", arr.buffer, arr.buffer, out_buf, arr.size,
                p1=c_op, p2=0, p3=mode, f0=_f32_scalar(sv.real), f1=_f32_scalar(sv.imag),
            )
            return Array(out_buf, arr.shape, dtype=out_sem)
        aa = _cast(a, complex64).contiguous()
        bb = _cast(b, complex64).contiguous()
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
            arr = (_cast(arr, complex128) if arr.dtype != complex128 else arr).contiguous()
            sv = builtins.complex(a if a_scalar else b)
            mode = 2 if a_scalar else 1
            out_buf = _alloc_out(dev, arr.shape, complex128)
            n = arr.size
            if n > 0:
                kern = dev.cached_kernel("array/complex128_ops.slang", entry="c128_binary", num_buffers=3, push_bytes=80)
                push = struct.pack("<4I2d4I4I4I", n, c_op, mode, 0, sv.real, sv.imag, *([0] * 12))
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
            return Array(out_buf, arr.shape, dtype=complex128)
        aa = (_cast(a, complex128) if a.dtype != complex128 else a).contiguous()
        bb = (_cast(b, complex128) if b.dtype != complex128 else b).contiguous()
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
            arr = (_cast(arr, float64) if arr.dtype != float64 else arr).contiguous()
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

        aa = (_cast(a, float64) if a.dtype != float64 else a).contiguous()
        bb = (_cast(b, float64) if b.dtype != float64 else b).contiguous()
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
        arr = (_cast(arr, common) if arr.dtype != common else arr).contiguous()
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
                push = struct.pack("<IIIf12I", n, 0, mode, _f32_scalar(scalar_val), *([0] * 12))
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 1023) // 1024, 1, 1), push=push)
            else:
                kern = dev.cached_kernel("array/typed_binary.slang", entry="typed_binary", num_buffers=3, push_bytes=80)
                push = struct.pack(
                    "<8I12I", n, op_code, 0, mode, common_code, _fill_bits(scalar_val, common), 0, 0, *([0] * 12)
                )
                kern.dispatch([arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
        return Array(out_buf, arr.shape, dtype=out_sem)

    aa = (_cast(a, common) if a.dtype != common else a).contiguous()
    bb = (_cast(b, common) if b.dtype != common else b).contiguous()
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

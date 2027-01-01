"""_array_api_namespace — split out of pahoe.array (internal module)."""

from __future__ import annotations

import math
import types
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ._array_core import (
    Array,
    __array_api_version__,
    _as_gpu,
    _cast,
    _is_complex_dtype,
    _promote,
    all,
    any,
    arange,
    argmax,
    argmin,
    asarray,
    astype,
    bool_,
    broadcast_arrays,
    broadcast_shapes,
    broadcast_to,
    can_cast,
    complex64,
    complex128,
    copy,
    count_nonzero,
    cummax,
    cummin,
    cumprod,
    cumsum,
    cumulative_trapezoid,
    default_device,
    diag,
    diagonal,
    diff,
    e,
    empty,
    empty_like,
    expand_dims,
    eye,
    finfo,
    flip,
    float32,
    float64,
    from_dlpack,
    full,
    full_like,
    gradient,
    iinfo,
    inf,
    int8,
    int16,
    int32,
    int64,
    isdtype,
    linspace,
    matmul,
    matrix_transpose,
    max,
    mean,
    meshgrid,
    min,
    moveaxis,
    nan,
    newaxis,
    ones,
    ones_like,
    permute_dims,
    pi,
    prod,
    ravel,
    repeat,
    reshape,
    result_type,
    roll,
    squeeze,
    std,
    sum,
    swapaxes,
    tile,
    trace,
    transpose,
    trapezoid,
    tril,
    triu,
    uint8,
    uint16,
    uint32,
    uint64,
    unstack,
    var,
    vecdot,
    zeros,
    zeros_like,
)
from ._array_core import outer as _arr_outer
from ._array_indexing import (
    allclose,
    argwhere,
    array_equal,
    compress,
    concat,
    flatnonzero,
    isclose,
    nonzero,
    put,
    put_along_axis,
    scatter_add,
    select,
    stack,
    take,
    take_along_axis,
    where,
)
from ._array_order import (
    argpartition,
    argsort,
    bincount,
    digitize,
    histogram,
    in1d,
    isin,
    median,
    nanmedian,
    nanpercentile,
    nanquantile,
    partition,
    percentile,
    quantile,
    rankdata,
    searchsorted,
    sort,
    topk,
    unique,
    unique_all,
    unique_counts,
    unique_inverse,
    unique_values,
)
from ._array_ufuncs import (
    abs,
    acos,
    acosh,
    add,
    angle,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    bitwise_and,
    bitwise_invert,
    bitwise_left_shift,
    bitwise_or,
    bitwise_right_shift,
    bitwise_xor,
    cbrt,
    ceil,
    clip,
    conj,
    copysign,
    cos,
    cosh,
    divide,
    equal,
    exp,
    exp2,
    expm1,
    floor,
    floor_divide,
    fmax,
    fmin,
    fmod,
    greater,
    greater_equal,
    hypot,
    imag,
    isfinite,
    isinf,
    isnan,
    less,
    less_equal,
    log,
    log1p,
    log2,
    log10,
    logaddexp,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    maximum,
    minimum,
    multiply,
    negative,
    nextafter,
    not_equal,
    positive,
    pow,
    real,
    reciprocal,
    remainder,
    rint,
    round,
    sign,
    signbit,
    sin,
    sinh,
    sqrt,
    square,
    subtract,
    tan,
    tanh,
    trunc,
)
from .runtime import Device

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
    _base_outer = _arr_outer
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
    # Match NumPy 2.5.5: 32/64-bit ints promote to float64 when shaderFloat64 is available;
    # 8/16-bit ints and bool promote to float32 (float16 is not a storage dtype).
    if arr.dtype in (int32, uint32, int64, uint64) and arr.device.info().has_float64:
        return _cast(arr, float64)
    return _cast(arr, float32)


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


def _ufunc_spacing(x: Any) -> "Array":
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        raise TypeError("ufunc 'spacing' not supported for complex input types")
    xf = _ensure_float_gpu(arr)
    # Use xf < 0.0 (not copysign) and explicit smallest_subnormal at ±0.0 so RADV FTZ
    # on subtraction doesn't flush spacing(±0.0) to 0.0.
    sub = float(np.finfo(xf.dtype).smallest_subnormal)
    target = where(xf < 0.0, full_like(xf, -math.inf), full_like(xf, math.inf))
    delta = where(xf == 0.0, full_like(xf, sub), nextafter(xf, target) - xf)
    return where(isfinite(xf), delta, full_like(xf, math.nan))


def _ufunc_bitwise_count(x: Any) -> "Array":
    arr = _as_gpu(x)
    if not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.dtype(np.bool_)):
        raise TypeError("ufunc 'bitwise_count' not supported for the input types")
    arr.device._record_staged("bitwise_count")
    return asarray(np.bitwise_count(arr.to_numpy()), dtype=uint8, device=arr.device)


def _ufunc_frexp(x: Any) -> Tuple["Array", "Array"]:
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        raise TypeError("ufunc 'frexp' not supported for complex input types")
    xf = _ensure_float_gpu(arr)
    xf.device._record_staged("frexp")
    mantissa, exp = np.frexp(xf.to_numpy())
    return (
        asarray(mantissa, dtype=xf.dtype, device=xf.device),
        asarray(exp, dtype=int32, device=xf.device),
    )


def _ufunc_ldexp(x1: Any, x2: Any) -> "Array":
    dev = x1.device if isinstance(x1, Array) else (x2.device if isinstance(x2, Array) else None)
    a = _as_gpu(x1, device=dev)
    b = _as_gpu(x2, device=a.device)
    if _is_complex_dtype(a.dtype):
        raise TypeError("ufunc 'ldexp' not supported for complex input types")
    if not np.issubdtype(b.dtype, np.integer):
        raise TypeError("ufunc 'ldexp' exponent must have an integer dtype")
    af = _ensure_float_gpu(a)
    af.device._record_staged("ldexp")
    res = np.ldexp(af.to_numpy(), b.to_numpy())
    return asarray(res, dtype=res.dtype, device=af.device)


def _ufunc_gcd(a: Any, b: Any) -> "Array":
    dev = a.device if isinstance(a, Array) else (b.device if isinstance(b, Array) else None)
    ga = _as_gpu(a, device=dev)
    gb = _as_gpu(b, device=ga.device)
    if not (np.issubdtype(ga.dtype, np.integer) and np.issubdtype(gb.dtype, np.integer)):
        raise TypeError("ufunc 'gcd' not supported for non-integer input types")
    ga.device._record_staged("gcd")
    res = np.gcd(ga.to_numpy(), gb.to_numpy())
    return asarray(res, dtype=res.dtype, device=ga.device)


def _ufunc_lcm(a: Any, b: Any) -> "Array":
    dev = a.device if isinstance(a, Array) else (b.device if isinstance(b, Array) else None)
    ga = _as_gpu(a, device=dev)
    gb = _as_gpu(b, device=ga.device)
    if not (np.issubdtype(ga.dtype, np.integer) and np.issubdtype(gb.dtype, np.integer)):
        raise TypeError("ufunc 'lcm' not supported for non-integer input types")
    ga.device._record_staged("lcm")
    res = np.lcm(ga.to_numpy(), gb.to_numpy())
    return asarray(res, dtype=res.dtype, device=ga.device)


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
    ("frexp", _ufunc_frexp),
    ("spacing", _ufunc_spacing),
    ("bitwise_count", _ufunc_bitwise_count),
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
    ("ldexp", _ufunc_ldexp),
    ("gcd", _ufunc_gcd),
    ("lcm", _ufunc_lcm),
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

"""_array_numpy_protocol — split out of pahoe.array (internal module)."""

from __future__ import annotations

import builtins
import math
from typing import Any, Callable

import numpy as np

from ._array_core import (
    _ARRAY_FUNCTIONS,
    _NO_VALUE,
    Array,
    _as_gpu,
    _cast,
    _implements,
    _maybe_out,
    all,
    any,
    argmax,
    argmin,
    astype,
    broadcast_arrays,
    broadcast_shapes,
    broadcast_to,
    copy,
    count_nonzero,
    cumprod,
    cumsum,
    diag,
    diagonal,
    diff,
    dot,
    empty,
    empty_like,
    expand_dims,
    flip,
    full,
    full_like,
    gradient,
    hstack,
    inner,
    matrix_transpose,
    max,
    mean,
    meshgrid,
    min,
    moveaxis,
    nanmax,
    nanmean,
    nanmin,
    nanprod,
    nanstd,
    nansum,
    nanvar,
    ones,
    ones_like,
    outer,
    permute_dims,
    prod,
    ravel,
    repeat,
    reshape,
    result_type,
    roll,
    split,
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
    unstack,
    var,
    vdot,
    vecdot,
    vstack,
    zeros,
    zeros_like,
)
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
    searchsorted,
    sort,
    unique,
    unique_all,
    unique_counts,
    unique_inverse,
    unique_values,
)
from ._array_ufuncs import (
    angle,
    clip,
    imag,
    nan_to_num,
    real,
    round,
)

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

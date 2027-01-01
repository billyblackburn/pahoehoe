"""_array_numpy_protocol — split out of pahoe.array (internal module)."""

from __future__ import annotations

import builtins
import math
from typing import Any, Callable, Tuple

import numpy as np

from ._array_core import (
    _ARRAY_FUNCTIONS,
    _NO_VALUE,
    Array,
    _array_from_numpy_staged,
    _as_gpu,
    _cast,
    _implements,
    _is_complex_dtype,
    _is_cpu_fallback_enabled,
    _maybe_out,
    _mean_with_where,
    _normalize_dtype,
    _reduce_with_where_initial,
    _stage_np_call,
    _unwrap_arrays,
    _var_std_with_where,
    _write_into,
    all,
    any,
    argmax,
    argmin,
    asarray,
    astype,
    bool_,
    broadcast_arrays,
    broadcast_shapes,
    broadcast_to,
    complex64,
    complex128,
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
    float32,
    float64,
    full,
    full_like,
    gradient,
    hstack,
    inner,
    int32,
    matmul,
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
    pi,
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
    abs,
    angle,
    clip,
    conj,
    imag,
    isnan,
    nan_to_num,
    real,
    round,
    sin,
    sqrt,
    trunc,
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


def _promote_f64(dt: np.dtype, dev: Any) -> np.dtype:
    dt = np.dtype(dt)
    if dt == float64 and not dev.info().has_float64:
        return float32
    if dt == complex128 and not dev.info().has_float64:
        return complex64
    return _normalize_dtype(dt)


def _numpy_accum_dtype(dt: np.dtype) -> np.dtype:
    """NumPy's default sum/prod accumulator dtype (bool promotes to int64)."""
    dt = np.dtype(dt)
    if dt == np.dtype(np.bool_):
        return np.dtype(np.int64)
    if np.issubdtype(dt, np.signedinteger) and dt.itemsize < 8:
        return np.dtype(np.int64)
    if np.issubdtype(dt, np.unsignedinteger) and dt.itemsize < 8:
        return np.dtype(np.uint64)
    return dt


def _make_reduce_handler(
    fn: Callable[..., Any],
    *,
    op_name: str,
    accept_dtype: builtins.bool = False,
    promote_int_to_float64: builtins.bool = False,
    is_nan: builtins.bool = False,
    numpy_accum: builtins.bool = False,
):
    def handler(a, axis=None, dtype=None, out=None, keepdims=_NO_VALUE, initial=_NO_VALUE, where=_NO_VALUE):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        arr = _as_gpu(a)
        if _is_complex_dtype(arr.dtype) and op_name in ("max", "min"):
            if is_nan:
                fn_np = np.nanmax if op_name == "max" else np.nanmin
            else:
                fn_np = np.max if op_name == "max" else np.min
            call_kw: dict[str, Any] = {"axis": axis, "keepdims": kd}
            if initial is not _NO_VALUE and initial is not None:
                call_kw["initial"] = initial
            if where is not _NO_VALUE and where is not None and where is not True:
                call_kw["where"] = where
            res = _stage_np_call(arr.device, op_name, fn_np, (arr,), call_kw)
            if not isinstance(res, Array):
                res = asarray(np.asarray(res), device=arr.device)
            return _maybe_out(res, out)
        if numpy_accum and dtype is None and not np.issubdtype(arr.dtype, np.inexact):
            target = _normalize_dtype(_numpy_accum_dtype(arr.dtype))
            if target != arr.dtype:
                arr = _cast(arr, target)
                a = arr
        if promote_int_to_float64 and dtype is None and not np.issubdtype(arr.dtype, np.inexact):
            a = _cast(arr, _promote_f64(np.dtype(np.float64), arr.device))
            arr = a
        has_where = where is not _NO_VALUE and where is not None and where is not True
        has_initial = initial is not _NO_VALUE and initial is not None
        if not accept_dtype and dtype is not None and op_name not in ("all", "any"):
            return NotImplemented
        if has_where or has_initial:
            eff_where = where
            if is_nan and has_where and np.issubdtype(arr.dtype, np.inexact):
                w_gpu = _as_gpu(where, device=arr.device)
                if w_gpu.dtype != bool_:
                    w_gpu = _cast(w_gpu, bool_)
                eff_where = w_gpu & ~isnan(arr)
            if op_name == "mean":
                if has_initial:
                    return NotImplemented
                res = _mean_with_where(arr, axis=axis, keepdims=kd, dtype=dtype, where_arg=eff_where)
            else:
                res = _reduce_with_where_initial(
                    arr, op_name, axis=axis, keepdims=kd, dtype=dtype, initial=initial, where_arg=eff_where
                )
            return _maybe_out(res, out)
        if accept_dtype:
            res = fn(a, axis=axis, keepdims=kd, dtype=dtype)
        elif dtype is not None:
            return NotImplemented
        else:
            res = fn(a, axis=axis, keepdims=kd)
        return _maybe_out(res, out)
    return handler


def _make_var_std_handler(fn: Callable[..., Any], *, is_std: builtins.bool, is_nan: builtins.bool = False):
    def handler(a, axis=None, dtype=None, out=None, ddof=_NO_VALUE, keepdims=_NO_VALUE, *, mean=_NO_VALUE, where=_NO_VALUE, correction=_NO_VALUE):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        if ddof is not _NO_VALUE and correction is not _NO_VALUE:
            raise ValueError("ddof and correction can't be provided simultaneously.")
        arr = _as_gpu(a)
        if dtype is None and not np.issubdtype(arr.dtype, np.inexact):
            arr = _cast(arr, _promote_f64(np.dtype(np.float64), arr.device))
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        if correction is not _NO_VALUE:
            corr = correction
        elif ddof is not _NO_VALUE:
            corr = ddof
        else:
            corr = 0.0
        has_where = where is not _NO_VALUE and where is not None and where is not True
        has_mean = mean is not _NO_VALUE and mean is not None
        if dtype is not None or has_where or has_mean:
            eff_where = where
            if is_nan and np.issubdtype(arr.dtype, np.inexact):
                valid = ~isnan(arr)
                if has_where:
                    w_gpu = _as_gpu(where, device=arr.device)
                    if w_gpu.dtype != bool_:
                        w_gpu = _cast(w_gpu, bool_)
                    eff_where = w_gpu & valid
                else:
                    eff_where = valid
            res = _var_std_with_where(arr, axis, float(corr), kd, dtype, eff_where, mean, is_std=is_std)
            return _maybe_out(res, out)
        return _maybe_out(fn(arr, axis=axis, correction=float(corr), keepdims=kd), out)
    return handler


def _make_argext_handler(fn: Callable[..., Any]):
    def handler(a, axis=None, out=None, *, keepdims=_NO_VALUE):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        kd = False if keepdims is _NO_VALUE else bool(keepdims)
        arr = _as_gpu(a)
        if _is_complex_dtype(arr.dtype):
            fn_np = np.argmax if fn is argmax else np.argmin
            res = _stage_np_call(arr.device, fn_np.__name__, fn_np, (arr,), {"axis": axis, "keepdims": kd})
            if not isinstance(res, Array):
                res = asarray(np.asarray(res), dtype=int32, device=arr.device)
            return _maybe_out(res, out)
        return _maybe_out(fn(a, axis=axis, keepdims=kd), out)
    return handler


_implements(np.sum)(_make_reduce_handler(sum, op_name="sum", accept_dtype=True, numpy_accum=True))
_implements(np.prod)(_make_reduce_handler(prod, op_name="prod", accept_dtype=True, numpy_accum=True))
_implements(np.mean)(_make_reduce_handler(mean, op_name="mean", accept_dtype=True, promote_int_to_float64=True))
_implements(np.max, getattr(np, "amax", None))(_make_reduce_handler(max, op_name="max"))
_implements(np.min, getattr(np, "amin", None))(_make_reduce_handler(min, op_name="min"))
_implements(np.all)(_make_reduce_handler(all, op_name="all"))
_implements(np.any)(_make_reduce_handler(any, op_name="any"))
_implements(np.nansum)(_make_reduce_handler(nansum, op_name="sum", accept_dtype=True, is_nan=True, numpy_accum=True))
_implements(np.nanprod)(_make_reduce_handler(nanprod, op_name="prod", accept_dtype=True, is_nan=True, numpy_accum=True))
_implements(np.nanmean)(_make_reduce_handler(nanmean, op_name="mean", accept_dtype=True, promote_int_to_float64=True, is_nan=True))
_implements(np.nanmax)(_make_reduce_handler(nanmax, op_name="max", is_nan=True))
_implements(np.nanmin)(_make_reduce_handler(nanmin, op_name="min", is_nan=True))
_implements(np.var)(_make_var_std_handler(var, is_std=False))
_implements(np.std)(_make_var_std_handler(std, is_std=True))
_implements(np.nanvar)(_make_var_std_handler(nanvar, is_std=False, is_nan=True))
_implements(np.nanstd)(_make_var_std_handler(nanstd, is_std=True, is_nan=True))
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
    if order not in ("C", "F", "A"):
        return NotImplemented
    if shape is _NO_VALUE:
        shape = kwargs.pop("newshape", _NO_VALUE)
    if shape is _NO_VALUE or kwargs:
        return NotImplemented
    return _as_gpu(a).reshape(shape, order=order, copy=copy)


@_implements(np.ravel)
def _np_ravel(a, order="C"):
    if order not in ("C", "F", "A", "K"):
        return NotImplemented
    if order == "C":
        return ravel(a)
    return _as_gpu(a).ravel(order=order)


@_implements(np.squeeze)
def _np_squeeze(a, axis=None):
    return squeeze(a, axis=axis)


@_implements(np.expand_dims)
def _np_expand_dims(a, axis):
    return expand_dims(a, axis)


@_implements(np.transpose, getattr(np, "permute_dims", None))
def _np_transpose(a, axes=None):
    return transpose(a, axes=axes)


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
    if isinstance(indices_or_sections, (float, np.floating)):
        arr = _as_gpu(ary)
        ax = _normalize_axis(axis, arr.ndim)
        dim = arr.shape[ax]
        n = dim // indices_or_sections
        if n * indices_or_sections != dim:
            raise ValueError("array split does not result in an equal division")
        return _np_array_split(ary, indices_or_sections, axis=axis)
    return split(ary, indices_or_sections, axis=axis)


@_implements(getattr(np, "unstack", None))
def _np_unstack(x, *, axis=0):
    return unstack(x, axis=axis)


@_implements(np.broadcast_to)
def _np_broadcast_to(array, shape, subok=False):
    return broadcast_to(array, shape)


@_implements(np.broadcast_arrays)
def _np_broadcast_arrays(*args, subok=False):
    return tuple(broadcast_arrays(*args))


@_implements(getattr(np, "broadcast_shapes", None))
def _np_broadcast_shapes(*args):
    return broadcast_shapes(*args)


def _elem_span(a: Array) -> Tuple[int, int]:
    """Return inclusive ``(min_elem_idx, max_elem_idx)`` in ``a._storage_buffer``."""
    lo = a._offset
    hi = a._offset
    for d, s in zip(a._shape, a._elem_strides):
        if d <= 1 or s == 0:
            continue
        span = (d - 1) * s
        if span < 0:
            lo += span
        else:
            hi += span
    return lo, hi


@_implements(np.may_share_memory)
def _np_may_share_memory(a, b, max_work=None):
    if not isinstance(a, Array) or not isinstance(b, Array):
        return False
    if a._storage_buffer is not b._storage_buffer:
        return False
    if a.size == 0 or b.size == 0:
        return False
    a_lo, a_hi = _elem_span(a)
    b_lo, b_hi = _elem_span(b)
    return not (a_hi < b_lo or b_hi < a_lo)


@_implements(np.shares_memory)
def _np_shares_memory(a, b, max_work=None):
    if not _np_may_share_memory(a, b):
        return False
    # Exact check when spans overlap: check intersection over element indices when small,
    # otherwise fall back to safe exact bound check via host set for small arrays or overlap span.
    a_lo, a_hi = _elem_span(a)
    b_lo, b_hi = _elem_span(b)
    if a._is_c_contiguous and b._is_c_contiguous:
        return not (a_hi < b_lo or b_hi < a_lo)
    lo = builtins.min(a_lo, b_lo)
    hi = builtins.max(a_hi, b_hi)
    if (hi - lo + 1) <= 65536:
        idx = np.arange(lo, hi + 1, dtype=np.int64)
        va = np.ndarray(a._shape, dtype=np.int64, buffer=idx, offset=(a._offset - lo) * 8, strides=tuple(s * 8 for s in a._elem_strides))
        vb = np.ndarray(b._shape, dtype=np.int64, buffer=idx, offset=(b._offset - lo) * 8, strides=tuple(s * 8 for s in b._elem_strides))
        return builtins.bool(np.intersect1d(va.ravel(), vb.ravel()).size > 0)
    if a.size * b.size <= 16384:
        def _elem_indices(arr: Array) -> np.ndarray:
            out = np.full(arr._shape, arr._offset, dtype=np.int64)
            for ax, (d, s) in enumerate(zip(arr._shape, arr._elem_strides)):
                if d > 1 and s != 0:
                    sh = [1] * arr.ndim
                    sh[ax] = d
                    out = out + (np.arange(d, dtype=np.int64).reshape(sh) * s)
            return out.ravel()
        return builtins.bool(np.intersect1d(_elem_indices(a), _elem_indices(b)).size > 0)
    return True


@_implements(np.copyto)
def _np_copyto(dst, src, casting="same_kind", where=True):
    if not isinstance(dst, Array):
        return NotImplemented
    if not dst._writeable:
        raise ValueError("assignment destination is read-only")
    src_arr = src if isinstance(src, Array) else asarray(np.asarray(src), device=dst.device)
    if where is True or where is None:
        from ._array_core import _write_into
        _write_into(dst, src_arr, casting=casting)
        return None
    w_arr = where if isinstance(where, Array) else asarray(np.asarray(where, dtype=np.bool_), dtype=bool_, device=dst.device)
    if w_arr.dtype != bool_:
        w_arr = _cast(w_arr, bool_)
    if src_arr.dtype != dst.dtype and not np.can_cast(src_arr.dtype, dst.dtype, casting=casting):
        raise TypeError(
            f"Cannot cast array data from dtype('{src_arr.dtype}') to dtype('{dst.dtype}') "
            f"according to the rule '{casting}'"
        )
    src_b = broadcast_to(src_arr if src_arr.dtype == dst.dtype else _cast(src_arr, dst.dtype), dst.shape)
    w_b = broadcast_to(w_arr, dst.shape)
    from ._array_indexing import where as _where
    merged = _where(w_b, src_b, dst)
    from ._array_core import _write_into
    _write_into(dst, merged, casting="unsafe")
    return None


@_implements(np.fill_diagonal)
def _np_fill_diagonal(a, val, wrap=False):
    if not isinstance(a, Array):
        return NotImplemented
    if not a._writeable:
        raise ValueError("assignment destination is read-only")
    if a.ndim < 2:
        raise ValueError("array must be at least 2-d")
    if a.ndim == 2:
        step = a._elem_strides[0] + a._elem_strides[1]
        diag_len = builtins.min(a.shape[0], a.shape[1])
        if wrap and a.shape[0] > a.shape[1]:
            # Wrapped diagonal matches NumPy: repeat blocks spaced by (a.shape[1] + 1) rows,
            # continuously cycling non-scalar val across blocks.
            from ._array_core import _write_into
            val_arr = val if isinstance(val, Array) else asarray(np.asarray(val), dtype=a.dtype, device=a.device)
            blocks = []
            r = 0
            while r < a.shape[0]:
                n_blk = builtins.min(a.shape[1], a.shape[0] - r)
                blocks.append((r, n_blk))
                r += a.shape[1] + 1
            if val_arr.size == 1:
                for r0, n_blk in blocks:
                    dv = a._make_view((n_blk,), (step,), a._offset + r0 * a._elem_strides[0])
                    _write_into(dv, val_arr, casting="unsafe")
            else:
                total = builtins.sum(n_blk for _, n_blk in blocks)
                rep = np.resize(val_arr.to_numpy().ravel(), total)
                pos = 0
                for r0, n_blk in blocks:
                    dv = a._make_view((n_blk,), (step,), a._offset + r0 * a._elem_strides[0])
                    _write_into(dv, asarray(rep[pos : pos + n_blk], dtype=a.dtype, device=a.device), casting="unsafe")
                    pos += n_blk
            return None
        dv = a._make_view((diag_len,), (step,), a._offset)
        val_arr = val if isinstance(val, Array) else asarray(np.asarray(val), dtype=a.dtype, device=a.device)
        if val_arr.size == 1 or val_arr.shape == dv.shape:
            from ._array_core import _write_into
            _write_into(dv, val_arr, casting="unsafe")
        else:
            rep = np.resize(val_arr.to_numpy().ravel(), diag_len)
            from ._array_core import _write_into
            _write_into(dv, asarray(rep, dtype=a.dtype, device=a.device), casting="unsafe")
        return None
    # Higher-D: all dimensions must have equal length (NumPy contract).
    if len(set(a.shape)) != 1:
        raise ValueError("All dimensions of input must be of equal length")
    diag_len = a.shape[0]
    step = builtins.sum(a._elem_strides)
    dv = a._make_view((diag_len,), (step,), a._offset)
    val_arr = val if isinstance(val, Array) else asarray(np.asarray(val), dtype=a.dtype, device=a.device)
    from ._array_core import _write_into
    if val_arr.size == 1 or val_arr.shape == dv.shape:
        _write_into(dv, val_arr, casting="unsafe")
    else:
        rep = np.resize(val_arr.to_numpy().ravel(), diag_len)
        _write_into(dv, asarray(rep, dtype=a.dtype, device=a.device), casting="unsafe")
    return None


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
    return tuple(meshgrid(*xi, indexing=indexing, sparse=builtins.bool(sparse)))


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
    arr = _as_gpu(x)
    if axis is None and arr.ndim > 1:
        raise ValueError("For arrays which have more than one dimension ``axis`` argument is required.")
    return _maybe_out(cumsum(arr, axis=axis, dtype=dtype, include_initial=include_initial), out)


@_implements(getattr(np, "cumulative_prod", None))
def _np_cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(x)
    if axis is None and arr.ndim > 1:
        raise ValueError("For arrays which have more than one dimension ``axis`` argument is required.")
    return _maybe_out(cumprod(arr, axis=axis, dtype=dtype, include_initial=include_initial), out)


@_implements(np.diff)
def _np_diff(a, n=1, axis=-1, prepend=_NO_VALUE, append=_NO_VALUE):
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"order must be non-negative but got {n}")
    if n_int == 0:
        return copy(_as_gpu(a))
    if axis is None:
        raise TypeError("'NoneType' object cannot be interpreted as an integer")
    return diff(a, n=n_int, axis=axis, prepend=prepend, append=append)


@_implements(np.gradient)
def _np_gradient(f, *varargs, axis=None, edge_order=1):
    res = gradient(f, *varargs, axis=axis, edge_order=edge_order)
    return tuple(res) if isinstance(res, list) else res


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


def _numpy_quantile_dtype(arr: Array, fn: Any, q: Any, method: str, *, percentile: builtins.bool = False) -> np.dtype:
    """Probe NumPy's result dtype rule on a 1-element dummy (no device data read)."""
    dummy = np.zeros((1,), dtype=arr.dtype)
    with np.errstate(all="ignore"):
        if percentile:
            ref = fn(dummy, q, method=method)
        else:
            ref = fn(dummy, q, method=method)
    return _normalize_dtype(np.asarray(ref).dtype)


def _quantile_result_to_numpy_dtype(res: Array, arr: Array, q: Any, method: str, *, percentile: builtins.bool = False) -> Array:
    fn = np.percentile if percentile else np.quantile
    try:
        target = _numpy_quantile_dtype(arr, fn, q, method, percentile=percentile)
    except Exception:
        return res
    target = _promote_f64(target, res.device)
    if target != res.dtype:
        res = _cast(res, target)
    return res


@_implements(np.quantile)
def _np_quantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    arr = _as_gpu(a)
    res = quantile(arr, q, axis=axis, method=method, keepdims=keepdims)
    res = _quantile_result_to_numpy_dtype(res, arr, q, method)
    return _maybe_out(res, out)


@_implements(np.percentile)
def _np_percentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    arr = _as_gpu(a)
    res = percentile(arr, q, axis=axis, method=method, keepdims=keepdims)
    res = _quantile_result_to_numpy_dtype(res, arr, q, method, percentile=True)
    return _maybe_out(res, out)


@_implements(np.median)
def _np_median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(a)
    res = median(arr, axis=axis, keepdims=keepdims)
    target = _promote_f64(_normalize_dtype(np.median(np.zeros((1,), dtype=arr.dtype)).dtype), res.device)
    if target != res.dtype:
        res = _cast(res, target)
    return _maybe_out(res, out)


@_implements(np.nanmedian)
def _np_nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=_NO_VALUE):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    arr = _as_gpu(a)
    res = nanmedian(arr, axis=axis, keepdims=kd)
    target = _promote_f64(_normalize_dtype(np.nanmedian(np.zeros((1,), dtype=arr.dtype)).dtype), res.device)
    if target != res.dtype:
        res = _cast(res, target)
    return _maybe_out(res, out)


@_implements(np.nanquantile)
def _np_nanquantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NO_VALUE, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    arr = _as_gpu(a)
    res = nanquantile(arr, q, axis=axis, method=method, keepdims=kd)
    res = _quantile_result_to_numpy_dtype(res, arr, q, method)
    return _maybe_out(res, out)


@_implements(np.nanpercentile)
def _np_nanpercentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NO_VALUE, *, weights=None):
    if weights is not None or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    kd = False if keepdims is _NO_VALUE else bool(keepdims)
    arr = _as_gpu(a)
    res = nanpercentile(arr, q, axis=axis, method=method, keepdims=kd)
    res = _quantile_result_to_numpy_dtype(res, arr, q, method, percentile=True)
    return _maybe_out(res, out)


@_implements(np.bincount)
def _np_bincount(x, /, weights=None, minlength=0):
    res = bincount(x, weights=weights, minlength=minlength)
    if weights is not None and res.dtype == float32:
        target = _promote_f64(np.dtype(np.float64), res.device)
        if target != res.dtype:
            res = _cast(res, target)
    return res


@_implements(np.histogram)
def _np_histogram(a, bins=10, range=None, density=None, weights=None):
    if isinstance(bins, str):
        arr = _as_gpu(a)
        dev = arr.device
        w_arg = weights.to_numpy() if isinstance(weights, Array) else weights
        edges = _stage_np_call(
            dev,
            "histogram_bin_edges",
            np.histogram_bin_edges,
            (arr,),
            {"bins": bins, "range": range, **({"weights": w_arg} if weights is not None else {})},
        )
        return histogram(arr, bins=edges, range=None, density=density, weights=weights)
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
    _SINGLE_FLOAT_LINALG = frozenset({
        "norm", "vector_norm", "matrix_norm",
        "cholesky", "inv", "det", "slogdet",
        "qr", "eigh", "eigvalsh", "eig", "eigvals", "svd", "svdvals",
        "pinv", "matrix_rank", "cond",
    })
    _PAIR_FLOAT_LINALG = frozenset({"solve", "lstsq"})

    def _is_int_or_bool_dtype(dt: Any) -> builtins.bool:
        d = np.dtype(dt)
        return np.issubdtype(d, np.integer) or d == np.dtype(np.bool_)

    def _make_linalg_handler(name: str):
        def handler(*args, **kwargs):
            from . import linalg as _linalg
            if kwargs.get("out") is not None:
                return NotImplemented
            if name in _SINGLE_FLOAT_LINALG:
                if args:
                    a0 = args[0]
                    if isinstance(a0, Array) and _is_int_or_bool_dtype(a0.dtype) and a0.device.info().has_float64:
                        args = (a0.astype(float64),) + args[1:]
                else:
                    for key in ("x", "a", "A"):
                        if key in kwargs:
                            ak = kwargs[key]
                            if isinstance(ak, Array) and _is_int_or_bool_dtype(ak.dtype) and ak.device.info().has_float64:
                                kwargs = dict(kwargs)
                                kwargs[key] = ak.astype(float64)
                            break
            elif name == "matrix_power":
                exp = args[1] if len(args) >= 2 else kwargs.get("n")
                if (
                    isinstance(exp, (int, np.integer))
                    and not isinstance(exp, (builtins.bool, np.bool_))
                    and int(exp) < 0
                    and args
                    and isinstance(args[0], Array)
                    and _is_int_or_bool_dtype(args[0].dtype)
                    and args[0].device.info().has_float64
                ):
                    args = (args[0].astype(float64),) + args[1:]
            elif name in _PAIR_FLOAT_LINALG:
                has_a_pos = len(args) >= 1
                has_b_pos = len(args) >= 2
                a_val = args[0] if has_a_pos else kwargs.get("a")
                b_val = args[1] if has_b_pos else kwargs.get("b")
                dev = a_val.device if isinstance(a_val, Array) else (b_val.device if isinstance(b_val, Array) else None)
                if dev is not None and dev.info().has_float64 and a_val is not None and b_val is not None:
                    dt_a = a_val.dtype if isinstance(a_val, Array) else np.asarray(a_val).dtype
                    dt_b = b_val.dtype if isinstance(b_val, Array) else np.asarray(b_val).dtype
                    if _is_int_or_bool_dtype(dt_a) and _is_int_or_bool_dtype(dt_b):
                        a_new = a_val.astype(float64) if isinstance(a_val, Array) else asarray(np.asarray(a_val, dtype=np.float64), dtype=float64, device=dev)
                        b_new = b_val.astype(float64) if isinstance(b_val, Array) else asarray(np.asarray(b_val, dtype=np.float64), dtype=float64, device=dev)
                        if has_a_pos and has_b_pos:
                            args = (a_new, b_new) + args[2:]
                        elif has_a_pos:
                            args = (a_new,) + args[1:]
                            kwargs = dict(kwargs)
                            kwargs["b"] = b_new
                        else:
                            kwargs = dict(kwargs)
                            kwargs["a"] = a_new
                            kwargs["b"] = b_new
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
        raise ValueError(
            "Both input arrays must be (arrays of) 3-dimensional vectors, but they are "
            f"{a_arr.shape[norm_ax]} and {b_arr.shape[norm_bx]} dimensional instead."
        )
    from . import linalg as _linalg
    return _linalg.cross(a_arr, b_arr, axis=axisa)


# ---------------------------------------------------------------------------
# Metadata, predicate, and scalar-free utilities (NEP-18)
# ---------------------------------------------------------------------------

def _as_float_array(a: Any, *, device: Any = None) -> Array:
    arr = _as_gpu(a, device=device)
    if arr.dtype in (float32, float64, complex64, complex128):
        return arr
    target = float64 if (arr.dtype in (np.dtype(np.int64), np.dtype(np.uint64)) and arr.device.info().has_float64) else float32
    return _cast(arr, target)


def _normalize_axis(axis: int, ndim: int) -> int:
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if ax < 0 or ax >= ndim:
        raise np.exceptions.AxisError(axis, ndim)
    return ax


@_implements(np.shape)
def _np_shape(a):
    return a.shape if isinstance(a, Array) else np.shape(a)


@_implements(np.ndim)
def _np_ndim(a):
    return a.ndim if isinstance(a, Array) else np.ndim(a)


@_implements(np.size)
def _np_size(a, axis=None):
    if not isinstance(a, Array):
        return np.size(a, axis=axis)
    if axis is None:
        return a.size
    return a.shape[_normalize_axis(axis, a.ndim)]


@_implements(np.atleast_1d)
def _np_atleast_1d(*arys):
    res = []
    for a in arys:
        arr = _as_gpu(a)
        res.append(arr if arr.ndim >= 1 else reshape(arr, (1,)))
    return res[0] if len(res) == 1 else tuple(res)


@_implements(np.atleast_2d)
def _np_atleast_2d(*arys):
    res = []
    for a in arys:
        arr = _as_gpu(a)
        if arr.ndim == 0:
            arr = reshape(arr, (1, 1))
        elif arr.ndim == 1:
            arr = reshape(arr, (1, arr.shape[0]))
        res.append(arr)
    return res[0] if len(res) == 1 else tuple(res)


@_implements(np.atleast_3d)
def _np_atleast_3d(*arys):
    res = []
    for a in arys:
        arr = _as_gpu(a)
        if arr.ndim == 0:
            arr = reshape(arr, (1, 1, 1))
        elif arr.ndim == 1:
            arr = reshape(arr, (1, arr.shape[0], 1))
        elif arr.ndim == 2:
            arr = reshape(arr, (arr.shape[0], arr.shape[1], 1))
        res.append(arr)
    return res[0] if len(res) == 1 else tuple(res)


@_implements(np.iscomplexobj)
def _np_iscomplexobj(x):
    arr = _as_gpu(x)
    return builtins.bool(_is_complex_dtype(arr.dtype))


@_implements(np.isrealobj)
def _np_isrealobj(x):
    return not _np_iscomplexobj(x)


@_implements(np.iscomplex)
def _np_iscomplex(x):
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        return imag(arr) != 0
    return zeros(arr.shape, dtype=bool_, device=arr.device)


@_implements(np.isreal)
def _np_isreal(x):
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        return imag(arr) == 0
    return ones(arr.shape, dtype=bool_, device=arr.device)


@_implements(np.isposinf)
def _np_isposinf(x, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        raise TypeError("This operation is not supported for complex values")
    if arr.dtype in (float32, float64):
        res = arr == math.inf
    else:
        res = zeros(arr.shape, dtype=bool_, device=arr.device)
    return _maybe_out(res, out)


@_implements(np.isneginf)
def _np_isneginf(x, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(x)
    if _is_complex_dtype(arr.dtype):
        raise TypeError("This operation is not supported for complex values")
    if arr.dtype in (float32, float64):
        res = arr == -math.inf
    else:
        res = zeros(arr.shape, dtype=bool_, device=arr.device)
    return _maybe_out(res, out)


@_implements(np.common_type)
def _np_common_type(*arrays):
    placeholders = [np.empty(0, dtype=a.dtype if isinstance(a, Array) else np.asarray(a).dtype) for a in arrays]
    return np.common_type(*placeholders)


@_implements(np.array_equiv)
def _np_array_equiv(a1, a2):
    arr1 = _as_gpu(a1)
    arr2 = _as_gpu(a2, device=arr1.device)
    try:
        shape = broadcast_shapes(arr1.shape, arr2.shape)
    except ValueError:
        return False
    return builtins.bool(array_equal(broadcast_to(arr1, shape), broadcast_to(arr2, shape)))


@_implements(np.fix)
def _np_fix(x, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(x)
    return _maybe_out(trunc(arr), out)


@_implements(np.sinc)
def _np_sinc(x):
    arr = _as_gpu(x)
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = _cast(arr, _promote_f64(np.dtype(np.float64), arr.device))
    y = arr * pi
    return where(y == 0, ones_like(arr), sin(y) / where(y == 0, ones_like(arr), y))


@_implements(np.real_if_close)
def _np_real_if_close(a, tol=100):
    arr = _as_gpu(a)
    if not _is_complex_dtype(arr.dtype):
        return arr
    real_dt = np.float32 if arr.dtype == complex64 else np.float64
    thresh = float(tol) * float(np.finfo(real_dt).eps) if tol > 1 else float(tol)
    if builtins.bool(all(abs(imag(arr)) < thresh).to_numpy()):
        return real(arr)
    return arr


# ---------------------------------------------------------------------------
# Shape, flip, stack, and split helpers (GPU-composed NEP-18)
# ---------------------------------------------------------------------------

@_implements(np.fliplr)
def _np_fliplr(m):
    arr = _as_gpu(m)
    if arr.ndim < 2:
        raise ValueError(f"Input must be >= 2-d, got {arr.ndim}-d.")
    return flip(arr, axis=1)


@_implements(np.flipud)
def _np_flipud(m):
    arr = _as_gpu(m)
    if arr.ndim < 1:
        raise ValueError(f"Input must be >= 1-d, got {arr.ndim}-d.")
    return flip(arr, axis=0)


@_implements(np.rot90)
def _np_rot90(m, k=1, axes=(0, 1)):
    arr = _as_gpu(m)
    axes_t = tuple(axes)
    if len(axes_t) != 2:
        raise ValueError("len(axes) must be 2.")
    if arr.ndim < 2:
        raise ValueError(f"Input must be >= 2-d, got {arr.ndim}-d.")
    ax0 = _normalize_axis(axes_t[0], arr.ndim)
    ax1 = _normalize_axis(axes_t[1], arr.ndim)
    if ax0 == ax1:
        raise ValueError("Axes must be different.")
    k_mod = int(k) % 4
    if k_mod == 0:
        return arr
    if k_mod == 1:
        return swapaxes(flip(arr, axis=ax1), ax0, ax1)
    if k_mod == 2:
        return flip(flip(arr, axis=ax0), axis=ax1)
    return flip(swapaxes(arr, ax0, ax1), axis=ax1)


@_implements(np.column_stack)
def _np_column_stack(tup):
    arrays = []
    dev = None
    for v in tup:
        a = _as_gpu(v, device=dev)
        dev = a.device
        if a.ndim < 2:
            a = reshape(a, (-1, 1))
        arrays.append(a)
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    return concat(arrays, axis=1)


@_implements(np.dstack)
def _np_dstack(tup):
    arrays = []
    dev = None
    for v in tup:
        a = _as_gpu(v, device=dev)
        dev = a.device
        if a.ndim == 0:
            a = reshape(a, (1, 1, 1))
        elif a.ndim == 1:
            a = reshape(a, (1, a.shape[0], 1))
        elif a.ndim == 2:
            a = reshape(a, (a.shape[0], a.shape[1], 1))
        arrays.append(a)
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    return concat(arrays, axis=2)


@_implements(np.array_split)
def _np_array_split(ary, indices_or_sections, axis=0):
    arr = _as_gpu(ary)
    ax = _normalize_axis(axis, arr.ndim)
    ntotal = arr.shape[ax]
    if isinstance(indices_or_sections, (int, np.integer, float, np.floating)):
        nsections = int(indices_or_sections)
        if nsections <= 0:
            raise ValueError("number sections must be larger than 0.")
        neach, extras = divmod(ntotal, nsections)
        sizes = [0] + extras * [neach + 1] + (nsections - extras) * [neach]
        div_points = np.cumsum(sizes, dtype=np.int64).tolist()
    else:
        div_points = [0] + [int(x) + ntotal if int(x) < 0 else int(x) for x in indices_or_sections] + [ntotal]
    out = []
    for i in range(len(div_points) - 1):
        start = builtins.max(0, builtins.min(ntotal, div_points[i]))
        stop = builtins.max(start, builtins.min(ntotal, div_points[i + 1]))
        slc = tuple(slice(start, stop) if d == ax else slice(None) for d in range(arr.ndim))
        out.append(arr[slc])
    return out


@_implements(np.hsplit)
def _np_hsplit(ary, indices_or_sections):
    arr = _as_gpu(ary)
    if arr.ndim == 0:
        raise ValueError("hsplit only works on arrays of 1 or more dimensions")
    ax = 0 if arr.ndim == 1 else 1
    return split(arr, indices_or_sections, axis=ax)


@_implements(np.vsplit)
def _np_vsplit(ary, indices_or_sections):
    arr = _as_gpu(ary)
    if arr.ndim < 2:
        raise ValueError("vsplit only works on arrays of 2 or more dimensions")
    return split(arr, indices_or_sections, axis=0)


@_implements(np.dsplit)
def _np_dsplit(ary, indices_or_sections):
    arr = _as_gpu(ary)
    if arr.ndim < 3:
        raise ValueError("dsplit only works on arrays of 3 or more dimensions")
    return split(arr, indices_or_sections, axis=2)


@_implements(np.append)
def _np_append(arr, values, axis=None):
    a = _as_gpu(arr)
    v = _as_gpu(values, device=a.device)
    if axis is None:
        return concat([ravel(a), ravel(v)], axis=0)
    return concat([a, v], axis=axis)


@_implements(np.rollaxis)
def _np_rollaxis(a, axis, start=0):
    arr = _as_gpu(a)
    n = arr.ndim
    ax = _normalize_axis(axis, n)
    st = int(start)
    if st < 0:
        st += n
    if st < 0 or st > n:
        raise np.exceptions.AxisError(start, n + 1)
    if ax == st:
        return arr
    dest = st - 1 if st > ax else st
    return moveaxis(arr, ax, dest)


@_implements(np.diagflat)
def _np_diagflat(v, k=0):
    return diag(ravel(_as_gpu(v)), k=k)


@_implements(np.ediff1d)
def _np_ediff1d(ary, to_end=None, to_begin=None):
    arr = ravel(_as_gpu(ary))
    parts = []
    if to_begin is not None:
        parts.append(_cast(ravel(_as_gpu(to_begin, device=arr.device)), arr.dtype))
    if arr.size > 1:
        parts.append(diff(arr))
    else:
        parts.append(zeros((0,), dtype=arr.dtype, device=arr.device))
    if to_end is not None:
        parts.append(_cast(ravel(_as_gpu(to_end, device=arr.device)), arr.dtype))
    return parts[0] if len(parts) == 1 else concat(parts, axis=0)


@_implements(np.extract)
def _np_extract(condition, arr):
    a = _as_gpu(arr)
    c = _as_gpu(condition, device=a.device)
    return compress(ravel(c), ravel(a))


# ---------------------------------------------------------------------------
# Stats, NaN, set, Kronecker, covariance, pad, and einsum (GPU-composed NEP-18)
# ---------------------------------------------------------------------------

@_implements(np.ptp)
def _np_ptp(a, axis=None, out=None, keepdims=False):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(a)
    if arr.dtype == bool_:
        raise TypeError(
            "numpy boolean subtract, the `-` operator, is not supported, "
            "use the bitwise_xor, the `^` operator, or the logical_xor function instead."
        )
    res = max(arr, axis=axis, keepdims=keepdims) - min(arr, axis=axis, keepdims=keepdims)
    return _maybe_out(res, out)


@_implements(np.average)
def _np_average(a, axis=None, weights=None, returned=False, keepdims=False):
    arr = _as_gpu(a)
    if weights is None:
        arr_t = arr if np.issubdtype(arr.dtype, np.inexact) else _cast(arr, _promote_f64(np.dtype(np.float64), arr.device))
        avg = mean(arr_t, axis=axis, keepdims=keepdims)
        if not returned:
            return avg
        if avg.size == 0:
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        scl = full(avg.shape, float(arr_t.size // avg.size), dtype=avg.dtype, device=arr_t.device)
        return avg, scl

    w = _as_gpu(weights, device=arr.device)
    if w.shape != arr.shape:
        if axis is None:
            raise TypeError("Axis must be specified when shapes of a and weights differ.")
        if w.ndim != 1:
            raise TypeError("1D weights expected when shapes of a and weights differ.")
        ax = _normalize_axis(axis, arr.ndim)
        if w.shape[0] != arr.shape[ax]:
            raise ValueError("Length of weights not compatible with specified axis.")
        w_shape = [1] * arr.ndim
        w_shape[ax] = w.shape[0]
        w = reshape(w, tuple(w_shape))
    if np.issubdtype(arr.dtype, np.inexact):
        raw_t = np.result_type(arr.dtype, w.dtype)
    else:
        raw_t = np.result_type(arr.dtype, w.dtype, np.float64)
    target = _promote_f64(raw_t, arr.device)
    arr_t = _cast(arr, target)
    w_t = _cast(w, target)
    scl = sum(w_t, axis=axis, keepdims=keepdims)
    if builtins.bool(any(scl == 0).to_numpy()):
        raise ZeroDivisionError("Weights sum to zero, can't be normalized")
    avg = sum(arr_t * w_t, axis=axis, keepdims=keepdims) / scl
    if returned:
        if scl.shape != avg.shape:
            scl = broadcast_to(scl, avg.shape)
        return avg, scl
    return avg


def _nan_argminmax(a, axis, out, keepdims, *, is_max: builtins.bool):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(a)
    if _is_complex_dtype(arr.dtype):
        # Match NumPy's complex lexicographic ordering fallback only if needed; here use real/imag? Raise or delegate.
        return NotImplemented
    if arr.dtype in (float32, float64):
        mask = isnan(arr)
        if builtins.bool(any(all(mask, axis=axis)).to_numpy()):
            raise ValueError("All-NaN slice encountered")
        fill_val = -math.inf if is_max else math.inf
        filled = where(mask, full_like(arr, fill_val), arr)
    else:
        filled = arr
    res = argmax(filled, axis=axis, keepdims=keepdims) if is_max else argmin(filled, axis=axis, keepdims=keepdims)
    return _maybe_out(res, out)


@_implements(np.nanargmax)
def _np_nanargmax(a, axis=None, out=None, keepdims=False):
    arr = _as_gpu(a)
    if _is_complex_dtype(arr.dtype):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        res = _stage_np_call(arr.device, "nanargmax", np.nanargmax, (arr,), {"axis": axis, "keepdims": keepdims})
        if not isinstance(res, Array):
            res = asarray(np.asarray(res), dtype=int32, device=arr.device)
        return _maybe_out(res, out)
    return _nan_argminmax(a, axis, out, keepdims, is_max=True)


@_implements(np.nanargmin)
def _np_nanargmin(a, axis=None, out=None, keepdims=False):
    arr = _as_gpu(a)
    if _is_complex_dtype(arr.dtype):
        if out is not None and not isinstance(out, Array):
            return NotImplemented
        res = _stage_np_call(arr.device, "nanargmin", np.nanargmin, (arr,), {"axis": axis, "keepdims": keepdims})
        if not isinstance(res, Array):
            res = asarray(np.asarray(res), dtype=int32, device=arr.device)
        return _maybe_out(res, out)
    return _nan_argminmax(a, axis, out, keepdims, is_max=False)


@_implements(np.nancumsum)
def _np_nancumsum(a, axis=None, dtype=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(a)
    if arr.dtype in (float32, float64, complex64, complex128):
        arr = where(isnan(arr), zeros_like(arr), arr)
    return _maybe_out(cumsum(arr, axis=axis, dtype=dtype), out)


@_implements(np.nancumprod)
def _np_nancumprod(a, axis=None, dtype=None, out=None):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    arr = _as_gpu(a)
    if arr.dtype in (float32, float64, complex64, complex128):
        arr = where(isnan(arr), ones_like(arr), arr)
    return _maybe_out(cumprod(arr, axis=axis, dtype=dtype), out)


@_implements(np.union1d)
def _np_union1d(ar1, ar2):
    a1 = _as_gpu(ar1)
    a2 = _as_gpu(ar2, device=a1.device)
    return unique(concat([ravel(a1), ravel(a2)], axis=0))


@_implements(np.intersect1d)
def _np_intersect1d(ar1, ar2, assume_unique=False, return_indices=False):
    a1 = _as_gpu(ar1)
    a2 = _as_gpu(ar2, device=a1.device)
    if not return_indices:
        u1 = ravel(a1) if assume_unique else unique(a1)
        comm = u1[isin(u1, a2)]
        return sort(comm) if assume_unique else comm
    r1 = ravel(a1)
    r2 = ravel(a2)
    if assume_unique:
        idx1_s = argsort(r1)
        idx2_s = argsort(r2)
        u1 = r1[idx1_s]
        u2 = r2[idx2_s]
    else:
        u1, idx1_s = unique(r1, return_index=True)
        u2, idx2_s = unique(r2, return_index=True)
    m1 = isin(u1, u2)
    m2 = isin(u2, u1)
    return u1[m1], idx1_s[m1], idx2_s[m2]


@_implements(np.setdiff1d)
def _np_setdiff1d(ar1, ar2, assume_unique=False):
    a1 = _as_gpu(ar1)
    a2 = _as_gpu(ar2, device=a1.device)
    u1 = ravel(a1) if assume_unique else unique(a1)
    return u1[~isin(u1, a2)]


@_implements(np.setxor1d)
def _np_setxor1d(ar1, ar2, assume_unique=False):
    a1 = _as_gpu(ar1)
    a2 = _as_gpu(ar2, device=a1.device)
    u1 = ravel(a1) if assume_unique else unique(a1)
    u2 = ravel(a2) if assume_unique else unique(a2)
    vals, counts = unique(concat([u1, u2], axis=0), return_counts=True)
    return vals[counts == 1]


@_implements(np.kron)
def _np_kron(a, b):
    ga = _as_gpu(a)
    gb = _as_gpu(b, device=ga.device)
    nda = ga.ndim
    ndb = gb.ndim
    if nda == 0 and ndb == 0:
        return ga * gb
    nd = builtins.max(nda, ndb)
    sa = (1,) * (nd - nda) + ga.shape
    sb = (1,) * (nd - ndb) + gb.shape
    a_exp = reshape(ga, tuple(d for s in sa for d in (s, 1)))
    b_exp = reshape(gb, tuple(d for s in sb for d in (1, s)))
    prod_arr = a_exp * b_exp
    out_shape = tuple(x * y for x, y in zip(sa, sb))
    return reshape(prod_arr, out_shape)


def _prepare_cov_matrix(m, y, rowvar, dtype):
    arr = _as_gpu(m)
    if arr.ndim > 2:
        raise ValueError("m has more than 2 dimensions")
    yg = None
    if y is not None:
        yg = _as_gpu(y, device=arr.device)
        if yg.ndim > 2:
            raise ValueError("y has more than 2 dimensions")
    if dtype is not None:
        target = _normalize_dtype(dtype)
    else:
        raw_t = np.result_type(arr.dtype, yg.dtype, np.float64) if yg is not None else np.result_type(arr.dtype, np.float64)
        target = _promote_f64(raw_t, arr.device)
    x = _cast(arr, target)
    if x.ndim == 0:
        x = reshape(x, (1, 1))
    elif x.ndim == 1:
        x = reshape(x, (1, x.shape[0]))
    elif not rowvar and x.shape[0] != 1:
        x = permute_dims(x, (1, 0))
    if yg is not None:
        y_t = _cast(yg, target)
        if y_t.ndim == 0:
            y_t = reshape(y_t, (1, 1))
        elif y_t.ndim == 1:
            y_t = reshape(y_t, (1, y_t.shape[0]))
        elif not rowvar and y_t.shape[0] != 1:
            y_t = permute_dims(y_t, (1, 0))
        x = concat([x, y_t], axis=0)
    return x


@_implements(np.cov)
def _np_cov(m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, *, dtype=None):
    if ddof is not None and ddof != int(ddof):
        raise ValueError("ddof must be integer")
    x = _prepare_cov_matrix(m, y, rowvar, dtype)
    if ddof is None:
        ddof = 0 if bias else 1
    else:
        ddof = int(ddof)

    w = None
    if fweights is not None:
        fw_dt = fweights.dtype if isinstance(fweights, Array) else np.asarray(fweights).dtype
        if not np.issubdtype(fw_dt, np.integer):
            raise TypeError("fweights must be integer")
        fw = _as_gpu(fweights, device=x.device)
        if fw.ndim > 1:
            raise RuntimeError("cannot handle multidimensional fweights")
        if fw.ndim == 0 or fw.shape[0] != x.shape[1]:
            raise RuntimeError("incompatible numbers of samples and fweights")
        if builtins.bool(any(fw < 0).to_numpy()):
            raise ValueError("fweights cannot be negative")
        w = _cast(fw, x.dtype) if w is None else w * _cast(fw, x.dtype)
    if aweights is not None:
        aw = _as_gpu(aweights, device=x.device)
        if aw.ndim > 1:
            raise RuntimeError("cannot handle multidimensional aweights")
        if aw.ndim == 0 or aw.shape[0] != x.shape[1]:
            raise RuntimeError("incompatible numbers of samples and aweights")
        if builtins.bool(any(aw < 0).to_numpy()):
            raise ValueError("aweights cannot be negative")
        aw_t = _cast(aw, x.dtype)
        w = aw_t if w is None else w * aw_t

    if w is None:
        # Use sum / N rather than mean so constant float32 rows yield exact 0.0 variance.
        avg = sum(x, axis=1, keepdims=True) / float(x.shape[1])
        fact = x.shape[1] - ddof
        if fact <= 0:
            fact = 0
        xm = x - avg
        xt = permute_dims(conj(xm), (1, 0)) if _is_complex_dtype(xm.dtype) else permute_dims(xm, (1, 0))
        c = matmul(xm, xt)
        c = c * (1.0 / fact) if fact > 0 else c * math.nan
    else:
        w_sum = sum(w)
        avg = sum(x * reshape(w, (1, -1)), axis=1, keepdims=True) / w_sum
        if aweights is None:
            fact = w_sum - ddof
        elif ddof == 0:
            fact = w_sum
        else:
            w_sum2 = sum(w * aw_t)
            fact = w_sum - (w_sum2 / w_sum) * ddof
        xm = x - avg
        xmt = xm * reshape(w, (1, -1))
        xt = permute_dims(conj(xm), (1, 0)) if _is_complex_dtype(xm.dtype) else permute_dims(xm, (1, 0))
        raw_c = matmul(xmt, xt) / fact
        c = where(fact <= 0, full_like(raw_c, math.nan), raw_c)

    if c.shape == (1, 1):
        return reshape(c, ())
    return c


@_implements(np.corrcoef)
def _np_corrcoef(x, y=None, rowvar=True, *, dtype=None):
    c = _np_cov(x, y=y, rowvar=rowvar, dtype=dtype)
    if c.ndim == 0:
        return c / c
    d = diag(c)
    if _is_complex_dtype(d.dtype):
        stddev = sqrt(real(d))
    else:
        stddev = sqrt(d)
    inv_l = reshape(stddev, (-1, 1))
    inv_r = reshape(stddev, (1, -1))
    out = (c / inv_l) / inv_r
    if _is_complex_dtype(out.dtype):
        re_c = where(real(out) > 1.0, ones_like(real(out)), where(real(out) < -1.0, -ones_like(real(out)), real(out)))
        im_c = where(imag(out) > 1.0, ones_like(imag(out)), where(imag(out) < -1.0, -ones_like(imag(out)), imag(out)))
        return re_c + im_c * 1j
    return where(out > 1.0, ones_like(out), where(out < -1.0, -ones_like(out), out))


def _normalize_pad_pairs(pad_width, ndim: int) -> list[tuple[int, int]]:
    if isinstance(pad_width, (int, np.integer)):
        p = int(pad_width)
        if p < 0:
            raise ValueError("index can't contain negative values")
        return [(p, p)] * ndim
    pw = list(pad_width)
    if len(pw) == 1 and isinstance(pw[0], (int, np.integer)):
        p = int(pw[0])
        if p < 0:
            raise ValueError("index can't contain negative values")
        return [(p, p)] * ndim
    if len(pw) == 2 and all_int(pw):
        lo, hi = int(pw[0]), int(pw[1])
        if lo < 0 or hi < 0:
            raise ValueError("index can't contain negative values")
        return [(lo, hi)] * ndim
    if len(pw) == 1 and hasattr(pw[0], "__len__") and len(pw[0]) == 2:
        lo, hi = int(pw[0][0]), int(pw[0][1])
        if lo < 0 or hi < 0:
            raise ValueError("index can't contain negative values")
        return [(lo, hi)] * ndim
    if len(pw) != ndim:
        raise ValueError(f"operands could not be broadcast together with remapped shapes [original->remapped]: ({ndim},) ({len(pw)},)")
    out = []
    for item in pw:
        if isinstance(item, (int, np.integer)):
            p = int(item)
            if p < 0:
                raise ValueError("index can't contain negative values")
            out.append((p, p))
        else:
            lo, hi = int(item[0]), int(item[1])
            if lo < 0 or hi < 0:
                raise ValueError("index can't contain negative values")
            out.append((lo, hi))
    return out


def all_int(seq) -> builtins.bool:
    return builtins.all(isinstance(x, (int, np.integer)) for x in seq)


def _pad_index_1d(n: int, before: int, after: int, mode: str) -> np.ndarray:
    if n == 0:
        raise ValueError("can't extend empty axis 0 using modes other than 'constant' or 'empty'")
    coords = np.arange(-before, n + after, dtype=np.int64)
    if mode == "edge":
        return np.clip(coords, 0, n - 1).astype(np.int32)
    if mode == "wrap":
        return np.mod(coords, n).astype(np.int32)
    if n == 1:
        return np.zeros_like(coords, dtype=np.int32)
    if mode == "reflect":
        period = 2 * (n - 1)
        m = np.mod(coords, period)
        return np.where(m < n, m, period - m).astype(np.int32)
    if mode == "symmetric":
        period = 2 * n
        m = np.mod(coords, period)
        return np.where(m < n, m, period - 1 - m).astype(np.int32)
    raise ValueError(f"Unsupported pad mode: {mode!r}")


@_implements(np.pad)
def _np_pad(array, pad_width, mode="constant", **kwargs):
    if callable(mode) or mode not in ("constant", "edge", "reflect", "symmetric", "wrap"):
        return NotImplemented
    if mode in ("reflect", "symmetric") and kwargs.get("reflect_type", "even") != "even":
        return NotImplemented
    allowed_kw = {"constant_values"} if mode == "constant" else {"reflect_type"} if mode in ("reflect", "symmetric") else set()
    if set(kwargs) - allowed_kw:
        return NotImplemented

    arr = _as_gpu(array)
    if arr.ndim == 0:
        return arr
    pairs = _normalize_pad_pairs(pad_width, arr.ndim)
    if mode == "constant":
        cv_raw = kwargs.get("constant_values", 0)
        if isinstance(cv_raw, (int, float, complex, bool, np.number, np.bool_)):
            cvs = [(cv_raw, cv_raw)] * arr.ndim
        else:
            cv_list = list(cv_raw)
            if len(cv_list) == 2 and builtins.all(isinstance(v, (int, float, complex, bool, np.number, np.bool_)) for v in cv_list):
                cvs = [(cv_list[0], cv_list[1])] * arr.ndim
            elif len(cv_list) == 1 and isinstance(cv_list[0], (int, float, complex, bool, np.number, np.bool_)):
                cvs = [(cv_list[0], cv_list[0])] * arr.ndim
            elif len(cv_list) == arr.ndim:
                cvs = []
                for item in cv_list:
                    if isinstance(item, (int, float, complex, bool, np.number, np.bool_)):
                        cvs.append((item, item))
                    else:
                        cvs.append((item[0], item[1]))
            else:
                return NotImplemented
        res = arr
        for ax, ((before, after), (vl, vr)) in enumerate(zip(pairs, cvs)):
            if before == 0 and after == 0:
                continue
            pieces = []
            if before > 0:
                sl = list(res.shape)
                sl[ax] = before
                pieces.append(full(tuple(sl), vl, dtype=res.dtype, device=res.device))
            pieces.append(res)
            if after > 0:
                sr = list(res.shape)
                sr[ax] = after
                pieces.append(full(tuple(sr), vr, dtype=res.dtype, device=res.device))
            res = concat(pieces, axis=ax)
        return res

    res = arr
    for ax, (before, after) in enumerate(pairs):
        if before == 0 and after == 0:
            continue
        idx = asarray(_pad_index_1d(res.shape[ax], before, after, mode), dtype=int32, device=res.device)
        res = take(res, idx, axis=ax)
    return res


def _einsum_reduce_single(arr: Array, sub: list[str], out_sub: list[str]) -> Array:
    """Collapse repeated indices (diagonal/trace) and sum axes not in out_sub."""
    # First collapse repeated labels in sub one pair at a time.
    cur = arr
    labels = list(sub)
    seen: dict[str, int] = {}
    i = 0
    while i < len(labels):
        lbl = labels[i]
        if lbl in seen:
            ax1 = seen[lbl]
            ax2 = i
            if cur.shape[ax1] != cur.shape[ax2]:
                raise ValueError(
                    f"dimensions in operand for collapsing index '{lbl}' don't match "
                    f"({cur.shape[ax1]} != {cur.shape[ax2]})"
                )
            # Move ax1, ax2 to the end so diagonal(..., axis1=-2, axis2=-1) keeps lbl at the end.
            keep = [k for k in range(cur.ndim) if k not in (ax1, ax2)]
            cur = permute_dims(cur, tuple(keep + [ax1, ax2]))
            cur = diagonal(cur, offset=0, axis1=-2, axis2=-1)
            new_labels = [labels[k] for k in keep] + [lbl]
            labels = new_labels
            seen = {}
            i = 0
        else:
            seen[lbl] = i
            i += 1

    # Sum over labels not in out_sub.
    drop = tuple(idx for idx, lbl in enumerate(labels) if lbl not in out_sub)
    if drop:
        cur = sum(cur, axis=drop)
        labels = [lbl for idx, lbl in enumerate(labels) if idx not in drop]

    # Permute to match out_sub order.
    if labels != out_sub:
        perm = tuple(labels.index(lbl) for lbl in out_sub)
        cur = permute_dims(cur, perm)
    return cur


def _einsum_contract_pair(
    a: Array, sub_a: list[str], b: Array, sub_b: list[str], keep_labels: list[str]
) -> tuple[Array, list[str]]:
    # Collapse internal repeats and sum indices appearing only in one operand and not in keep_labels.
    keep_set = set(keep_labels)
    a_keep = [lbl for lbl in dict.fromkeys(sub_a) if lbl in keep_set or lbl in sub_b]
    b_keep = [lbl for lbl in dict.fromkeys(sub_b) if lbl in keep_set or lbl in sub_a]
    a = _einsum_reduce_single(a, sub_a, a_keep)
    b = _einsum_reduce_single(b, sub_b, b_keep)

    set_a = set(a_keep)
    set_b = set(b_keep)
    batch = [lbl for lbl in a_keep if lbl in set_b and lbl in keep_set]
    contract = [lbl for lbl in a_keep if lbl in set_b and lbl not in keep_set]
    left = [lbl for lbl in a_keep if lbl not in set_b]
    right = [lbl for lbl in b_keep if lbl not in set_a]

    if not contract:
        # Pure broadcast multiply (no contracted axes).
        out_labels = batch + left + right
        a_perm = tuple(a_keep.index(lbl) for lbl in batch + left)
        b_perm = tuple(b_keep.index(lbl) for lbl in batch + right)
        a_p = permute_dims(a, a_perm) if a_perm != tuple(range(a.ndim)) else a
        b_p = permute_dims(b, b_perm) if b_perm != tuple(range(b.ndim)) else b
        a_shape = a_p.shape + (1,) * len(right)
        b_shape = tuple(b_p.shape[: len(batch)]) + (1,) * len(left) + tuple(b_p.shape[len(batch) :])
        return reshape(a_p, a_shape) * reshape(b_p, b_shape), out_labels

    # Permute to (batch, left, contract) x (batch, contract, right) and call GPU matmul.
    a_ord = batch + left + contract
    b_ord = batch + contract + right
    a_p = permute_dims(a, tuple(a_keep.index(lbl) for lbl in a_ord))
    b_p = permute_dims(b, tuple(b_keep.index(lbl) for lbl in b_ord))

    batch_shape = tuple(a_p.shape[: len(batch)])
    left_shape = tuple(a_p.shape[len(batch) : len(batch) + len(left)])
    right_shape = tuple(b_p.shape[len(batch) + len(contract) :])
    k_dim = math.prod(a_p.shape[len(batch) + len(left) :]) if contract else 1
    m_dim = math.prod(left_shape) if left else 1
    n_dim = math.prod(right_shape) if right else 1
    b_dim = math.prod(batch_shape) if batch else 1

    a_3d = reshape(a_p, (b_dim, m_dim, k_dim))
    b_3d = reshape(b_p, (b_dim, k_dim, n_dim))
    c_3d = matmul(a_3d, b_3d)
    out_labels = batch + left + right
    out_shape = batch_shape + left_shape + right_shape
    return reshape(c_3d, out_shape), out_labels


def _expand_einsum_ellipsis(spec: str, ndim: int) -> tuple[list[str], int, bool]:
    spec = spec.replace(" ", "")
    if "..." in spec:
        if spec.count("...") > 1:
            raise ValueError("more than one ellipsis in einsum subscript")
        left, right = spec.split("...", 1)
        n_ell = ndim - (len(left) + len(right))
        if n_ell < 0:
            raise ValueError(f"operand has {ndim} dims, expected at least {len(left) + len(right)}")
        return list(left), n_ell, True
    if len(spec) != ndim:
        raise ValueError(f"operand has {ndim} dimensions, but subscript '{spec}' specifies {len(spec)}")
    return list(spec), 0, False


@_implements(np.einsum)
def _np_einsum(*operands, out=None, casting="safe", optimize=False, **kwargs):
    if kwargs or (out is not None and not isinstance(out, Array)):
        return NotImplemented
    if not operands or not isinstance(operands[0], str):
        return NotImplemented
    subscripts = operands[0].replace(" ", "")
    raw_ops = operands[1:]
    if not raw_ops:
        return NotImplemented

    dev = next((op.device for op in raw_ops if isinstance(op, Array)), None)
    ops = [_as_gpu(op, device=dev) for op in raw_ops]

    has_arrow = "->" in subscripts
    if has_arrow:
        lhs, rhs = subscripts.split("->", 1)
        in_specs = lhs.split(",")
    else:
        in_specs = subscripts.split(",")
        rhs = None

    if len(in_specs) != len(ops):
        raise ValueError(f"expected {len(in_specs)} operands, got {len(ops)}")

    raw_parsed: list[tuple[list[str], list[str], int, builtins.bool]] = []
    ell_len = 0
    for spec, op in zip(in_specs, ops):
        clean = spec.replace(" ", "")
        left_part, n_ell, has_ell = _expand_einsum_ellipsis(clean, op.ndim)
        right_part = list(clean.split("...", 1)[1]) if has_ell else []
        ell_len = builtins.max(ell_len, n_ell)
        raw_parsed.append((left_part, right_part, n_ell, has_ell))

    # Right-align ellipsis labels so mismatched batch ranks (e.g. (b1,b2,i,j) x (b2,j,k)) broadcast cleanly.
    in_labels: list[list[str]] = []
    for left_part, right_part, n_ell, has_ell in raw_parsed:
        if has_ell:
            start = ell_len - n_ell
            ell_labels = [f"__e{i}" for i in range(start, ell_len)]
            in_labels.append(left_part + ell_labels + right_part)
        else:
            in_labels.append(left_part)

    if rhs is not None:
        if "..." in rhs:
            rl, rr = rhs.split("...", 1)
            out_labels = list(rl) + [f"__e{i}" for i in range(ell_len)] + list(rr)
        else:
            if ell_len > 0:
                raise ValueError(
                    "output has more dimensions than subscripts given in einstein sum, "
                    "but no '...' ellipsis provided to broadcast the extra dimensions."
                )
            out_labels = list(rhs)
    else:
        counts: dict[str, int] = {}
        for lbls in in_labels:
            for c in lbls:
                counts[c] = counts.get(c, 0) + 1
        ell_out = [f"__e{i}" for i in range(ell_len)]
        non_ell = sorted(c for c, cnt in counts.items() if cnt == 1 and not c.startswith("__e"))
        out_labels = ell_out + non_ell

    if len(set(out_labels)) != len(out_labels):
        raise ValueError("einstein sum subscripts string includes output subscript multiple times")
    input_label_set = {c for lbls in in_labels for c in lbls}
    if not set(out_labels).issubset(input_label_set):
        raise ValueError("einstein sum subscripts string included output subscript which never appeared in an input")

    # Broadcast size-1 dims across shared ellipsis/explicit labels where needed.
    label_dims: dict[str, int] = {}
    for lbls, op in zip(in_labels, ops):
        for c, d in zip(lbls, op.shape):
            if c in label_dims:
                if label_dims[c] != d:
                    if label_dims[c] == 1:
                        label_dims[c] = d
                    elif d != 1:
                        raise ValueError(
                            f"operands could not be broadcast together for label '{c}': {label_dims[c]} vs {d}"
                        )
            else:
                label_dims[c] = d

    bcast_ops: list[Array] = []
    for lbls, op in zip(in_labels, ops):
        target_shape = tuple(label_dims[c] for c in lbls)
        bcast_ops.append(broadcast_to(op, target_shape) if op.shape != target_shape else op)
    ops = bcast_ops

    if len(ops) == 1:
        res = _einsum_reduce_single(ops[0], in_labels[0], out_labels)
        return _maybe_out(res, out, casting=casting)

    cur_arr, cur_labels = ops[0], in_labels[0]
    for i in range(1, len(ops)):
        future = set(out_labels)
        for j in range(i + 1, len(ops)):
            future.update(in_labels[j])
        cur_arr, cur_labels = _einsum_contract_pair(cur_arr, cur_labels, ops[i], in_labels[i], list(future))

    res = _einsum_reduce_single(cur_arr, cur_labels, out_labels)
    return _maybe_out(res, out, casting=casting)


# ---------------------------------------------------------------------------
# Additional numeric NEP-18 handlers (shape/index zero-download & staged ops)
# ---------------------------------------------------------------------------

def _first_device(*objs: Any) -> Any:
    for obj in objs:
        if isinstance(obj, Array):
            return obj.device
        if isinstance(obj, (tuple, list)):
            found = _first_device(*obj)
            if found is not None:
                return found
        elif isinstance(obj, dict):
            found = _first_device(*obj.values())
            if found is not None:
                return found
    return None


def _dummy_shape_array(a: Array) -> np.ndarray:
    """Zero-byte broadcast dummy ndarray matching ``a.shape`` and ``a.dtype`` (zero host download)."""
    return np.broadcast_to(np.empty((), dtype=a.dtype), a.shape)


@_implements(np.einsum_path)
def _np_einsum_path(*operands, optimize="greedy", einsum_call=False):
    if not operands or not isinstance(operands[0], str):
        return NotImplemented
    conv = [_dummy_shape_array(op) if isinstance(op, Array) else op for op in operands[1:]]
    return np.einsum_path(operands[0], *conv, optimize=optimize, einsum_call=einsum_call)


@_implements(np.min_scalar_type)
def _np_min_scalar_type(a):
    if not isinstance(a, Array):
        return NotImplemented
    if a.ndim == 0:
        return np.min_scalar_type(a.to_numpy().reshape(()))
    return a.dtype


@_implements(np.diag_indices_from)
def _np_diag_indices_from(arr):
    if not isinstance(arr, Array):
        return NotImplemented
    idx_tuple = np.diag_indices_from(_dummy_shape_array(arr))
    return tuple(asarray(i, dtype=i.dtype, device=arr.device) for i in idx_tuple)


@_implements(np.tril_indices_from)
def _np_tril_indices_from(arr, k=0):
    if not isinstance(arr, Array):
        return NotImplemented
    idx_tuple = np.tril_indices_from(_dummy_shape_array(arr), k=k)
    return tuple(asarray(i, dtype=i.dtype, device=arr.device) for i in idx_tuple)


@_implements(np.triu_indices_from)
def _np_triu_indices_from(arr, k=0):
    if not isinstance(arr, Array):
        return NotImplemented
    idx_tuple = np.triu_indices_from(_dummy_shape_array(arr), k=k)
    return tuple(asarray(i, dtype=i.dtype, device=arr.device) for i in idx_tuple)


@_implements(np.ix_)
def _np_ix(*args):
    dev = _first_device(*args)
    if dev is None:
        return NotImplemented
    ndim = len(args)
    out = []
    for k, arg in enumerate(args):
        a = arg if isinstance(arg, Array) else asarray(np.asarray(arg), device=dev)
        if a.ndim != 1:
            raise ValueError("Cross index must be 1 dimensional")
        if a.dtype == bool_:
            (a,) = nonzero(a)
        elif not np.issubdtype(a.dtype, np.integer):
            raise TypeError(f"ix_ indices must be integer or bool (got {a.dtype})")
        sh = [1] * ndim
        sh[k] = a.shape[0]
        out.append(a.reshape(tuple(sh)))
    return tuple(out)


@_implements(np.place)
def _np_place(arr, mask, vals):
    if not isinstance(arr, Array):
        return NotImplemented
    if not arr._writeable:
        raise ValueError("assignment destination is read-only")
    arr_np = arr.to_numpy().copy()
    mask_np = _unwrap_arrays(mask)
    vals_np = _unwrap_arrays(vals)
    arr.device._record_staged("place")
    np.place(arr_np, mask_np, vals_np)
    _write_into(arr, _array_from_numpy_staged(arr_np, arr.dtype, arr.device), casting="unsafe")
    return None


@_implements(np.putmask)
def _np_putmask(a, mask, values):
    if not isinstance(a, Array):
        return NotImplemented
    if not a._writeable:
        raise ValueError("assignment destination is read-only")
    a_np = a.to_numpy().copy()
    mask_np = _unwrap_arrays(mask)
    vals_np = _unwrap_arrays(values)
    a.device._record_staged("putmask")
    np.putmask(a_np, mask_np, vals_np)
    _write_into(a, _array_from_numpy_staged(a_np, a.dtype, a.device), casting="unsafe")
    return None


@_implements(np.choose)
def _np_choose(a, choices, out=None, mode="raise"):
    if out is not None and not isinstance(out, Array):
        return NotImplemented
    dev = _first_device(a, choices, out)
    if dev is None:
        return NotImplemented
    res = _stage_np_call(dev, "choose", np.choose, (a, choices), {"mode": mode}, allow_f64_stage=_is_cpu_fallback_enabled())
    return _maybe_out(res, out)


def _make_staged_handler(np_func: Callable[..., Any], op_name: str):
    def handler(*args, **kwargs):
        dev = _first_device(args, kwargs)
        if dev is None:
            return NotImplemented
        return _stage_np_call(
            dev, op_name, np_func, args, kwargs, allow_f64_stage=_is_cpu_fallback_enabled()
        )
    return handler


def _make_staged_space_handler(np_func: Callable[..., Any], op_name: str):
    def handler(*args, **kwargs):
        dev = _first_device(args, kwargs)
        if dev is None:
            return NotImplemented
        req_dev = kwargs.get("device")
        if req_dev is not None and req_dev is not dev:
            return NotImplemented
        return _stage_np_call(
            dev, op_name, np_func, args, kwargs, allow_f64_stage=_is_cpu_fallback_enabled()
        )
    return handler


for _fn_obj, _fn_name in (
    (np.block, "block"),
    (np.convolve, "convolve"),
    (np.correlate, "correlate"),
    (np.delete, "delete"),
    (np.insert, "insert"),
    (np.interp, "interp"),
    (np.unwrap, "unwrap"),
    (np.lexsort, "lexsort"),
    (np.sort_complex, "sort_complex"),
    (np.resize, "resize"),
    (np.trim_zeros, "trim_zeros"),
    (np.vander, "vander"),
    (np.unravel_index, "unravel_index"),
    (np.ravel_multi_index, "ravel_multi_index"),
    (np.histogram_bin_edges, "histogram_bin_edges"),
    (np.histogram2d, "histogram2d"),
    (np.histogramdd, "histogramdd"),
    (np.packbits, "packbits"),
    (np.unpackbits, "unpackbits"),
    (np.i0, "i0"),
    (np.piecewise, "piecewise"),
):
    _implements(_fn_obj)(_make_staged_handler(_fn_obj, _fn_name))

for _sp_obj, _sp_name in (
    (np.linspace, "linspace"),
    (np.logspace, "logspace"),
    (np.geomspace, "geomspace"),
):
    _implements(_sp_obj)(_make_staged_space_handler(_sp_obj, _sp_name))


@_implements(np.lib.stride_tricks.sliding_window_view)
def _np_sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    if not isinstance(x, Array):
        return NotImplemented
    win = (int(window_shape),) if isinstance(window_shape, (int, np.integer)) else tuple(int(w) for w in window_shape)
    if builtins.any(w < 0 for w in win):
        raise ValueError("`window_shape` cannot contain negative values")
    if axis is None:
        if len(win) != x.ndim:
            raise ValueError(
                f"Since axis is `None`, must provide window_shape for all dimensions of `x`; "
                f"got {len(win)} window_shape elements and `x.ndim` is {x.ndim}."
            )
        axes = tuple(range(x.ndim))
    else:
        raw_axes = (int(axis),) if isinstance(axis, (int, np.integer)) else tuple(int(a) for a in axis)
        norm_axes = []
        for a in raw_axes:
            ax = a + x.ndim if a < 0 else a
            if ax < 0 or ax >= x.ndim:
                raise ValueError(f"axis {a} is out of bounds for array of dimension {x.ndim}")
            norm_axes.append(ax)
        axes = tuple(norm_axes)
        if len(win) != len(axes):
            raise ValueError(
                f"`window_shape` and `axis` must have the same length; got {len(win)} and {len(axes)}"
            )
    out_shape = list(x.shape)
    for ax, w in zip(axes, win):
        out_shape[ax] -= w - 1
        if out_shape[ax] < 0:
            raise ValueError("window shape cannot be larger than input array shape")
    full_shape = tuple(out_shape) + win
    full_strides = tuple(x._elem_strides) + tuple(x._elem_strides[ax] for ax in axes)
    off = 0 if 0 in full_shape else x._offset
    return x._make_view(full_shape, full_strides, off, writeable=builtins.bool(writeable))

for _fn_obj, _fn_name in (
    (np.apply_along_axis, "apply_along_axis"),
    (np.apply_over_axes, "apply_over_axes"),
    (np.linalg.tensorinv, "linalg.tensorinv"),
    (np.linalg.tensorsolve, "linalg.tensorsolve"),
):
    _implements(_fn_obj)(_make_staged_handler(_fn_obj, _fn_name))

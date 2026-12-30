"""_array_indexing — split out of pahoe.array (internal module)."""

from __future__ import annotations

import builtins
import struct
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ._array_core import (
    _ALL_INT_DTYPES,
    _INT_OP_CODES,
    _NO_VALUE,
    _SLICE_SET_DTYPES,
    Array,
    _alloc_out,
    _array_from_numpy,
    _as_gpu,
    _broadcast_shapes,
    _broadcast_strides,
    _can_gpu_int,
    _cast,
    _copy_buffer_gpu,
    _dtype_code,
    _has_int64,
    _i64_dispatch,
    _int_dispatch,
    _int_nwords,
    _is_64bit_dtype,
    _is_complex_dtype,
    _is_host_int_dtype,
    _is_int64_dtype,
    _is_scalar,
    _normalize_axis,
    _pad4,
    _pad_buffer_shape,
    _peer_device,
    _prod,
    _promote,
    _require_float64,
    _row_major_strides,
    _scalar_dtype,
    all,
    any,
    arange,
    asarray,
    astype,
    bool_,
    broadcast_to,
    complex64,
    complex128,
    copy,
    cumsum,
    default_device,
    expand_dims,
    float32,
    float64,
    full,
    int32,
    int64,
    ravel,
    uint32,
    uint64,
    zeros,
)
from ._array_ufuncs import (
    _c64_dispatch,
    _c128_shape_kernel,
    _c128_shape_push,
    abs,
    clip,
    hypot,
    imag,
    isfinite,
    isinf,
    isnan,
    logical_and,
    logical_not,
    logical_or,
    real,
    remainder,
)
from .runtime import Buffer, Device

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

        from ._array_order import argsort, searchsorted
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

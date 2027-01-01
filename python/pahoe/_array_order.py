"""_array_order — split out of pahoe.array (internal module)."""

from __future__ import annotations

import builtins
import collections
import math
import struct
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ._array_core import (
    _SCAN_TILE,
    Array,
    _alloc_out,
    _array_from_numpy,
    _as_gpu,
    _axis_slice,
    _cast,
    _is_complex_dtype,
    _is_host_int_dtype,
    _normalize_axis,
    _peer_device,
    _prod,
    _promote,
    _require_float64,
    _scan_buffer,
    _scan_impl,
    _storage_dtype,
    any,
    arange,
    asarray,
    bool_,
    cumsum,
    default_device,
    diff,
    expand_dims,
    flip,
    float32,
    float64,
    full,
    int32,
    linspace,
    max,
    min,
    permute_dims,
    sum,
    zeros,
)
from ._array_indexing import (
    concat,
    where,
)
from ._array_ufuncs import (
    bitwise_invert,
    equal,
    isnan,
    less,
    logical_not,
    minimum,
    negative,
)
from .runtime import Buffer, Device

# ---------------------------------------------------------------------------
# GPU sort / select / rank / quantile / searchsorted / bincount / histogram
# ---------------------------------------------------------------------------

_KEY_MAPS = {float32: "KeyF32", int32: "KeyI32", bool_: "KeyBool"}
_KEY_MAPS_EQ = {float32: "KeyF32Eq", int32: "KeyI32", bool_: "KeyBool"}
_KEY_MAPS_64 = {float64: "KeyF64"}
_KEY_MAPS_EQ_64 = {float64: "KeyF64Eq"}
_QUANTILE_METHODS = {
    "linear": 0,
    "lower": 1,
    "higher": 2,
    "midpoint": 3,
    "nearest": 4,
    "inverted_cdf": 6,
    "averaged_inverted_cdf": 7,
    "closest_observation": 8,
    "interpolated_inverted_cdf": 9,
    "hazen": 10,
    "weibull": 11,
    "median_unbiased": 12,
    "normal_unbiased": 13,
}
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
    x2 = x2.contiguous()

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
    x: Array,
    axis: Optional[int],
    *,
    carry_indices: builtins.bool,
    want_values: builtins.bool = True,
    equality_keys: builtins.bool = False,
) -> Tuple[Optional[Array], Optional[Array]]:
    x = _as_gpu(x)
    if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype):
        x.device._record_staged("sort" if want_values else "argsort")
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
        vals2, idxs2 = _sort_2d(x.reshape((1, x.size)), carry_indices=carry_indices, want_values=want_values, equality_keys=equality_keys)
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
    vals2, idxs2 = _sort_2d(x2, carry_indices=carry_indices, want_values=want_values, equality_keys=equality_keys)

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
    if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype):
        x.device._record_staged("sort")
        arr = x.to_numpy()
        kind = "stable" if stable else "quicksort"
        if _is_complex_dtype(x.dtype):
            res = np.sort(arr, axis=axis, kind=kind)
            if descending:
                res = np.flip(res, axis=0 if axis is None else _normalize_axis(axis, x.ndim))
            return _array_from_numpy(res, x.dtype, x.device)
        key = np.invert(arr) if descending else arr
        res = np.sort(key, axis=axis, kind=kind)
        if descending:
            res = np.invert(res)
        return _array_from_numpy(res, x.dtype, x.device)
    if descending and x.dtype in (float32, float64):
        vals, _ = _sort_axis_core(negative(x), axis, carry_indices=False, want_values=True)
        assert vals is not None
        return negative(vals)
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
        if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype):
            x.device._record_staged("argsort")
            arr = x.to_numpy()
            key = -arr if _is_complex_dtype(x.dtype) else np.invert(arr)
            idx_np = np.argsort(key, axis=axis, kind="stable")
            return _array_from_numpy(idx_np, int32, x.device)
        if x.dtype in (float32, float64):
            key = negative(x)
            _, idxs = _sort_axis_core(key, axis, carry_indices=True, want_values=False, equality_keys=True)
            assert idxs is not None
            return idxs
        if x.dtype in (int32, bool_):
            key = bitwise_invert(x)
            _, idxs = _sort_axis_core(key, axis, carry_indices=True, want_values=False)
            assert idxs is not None
            return idxs
        x.device._record_staged("argsort")
        arr = x.to_numpy()
        key = -arr if np.issubdtype(arr.dtype, np.floating) else np.invert(arr)
        idx_np = np.argsort(key, axis=axis, kind="stable")
        return _array_from_numpy(idx_np, int32, x.device)
    if _is_host_int_dtype(x.dtype) or _is_complex_dtype(x.dtype):
        x.device._record_staged("argsort")
        arr = x.to_numpy()
        kind = "stable" if stable else "quicksort"
        if _is_complex_dtype(x.dtype):
            idx_np = np.argsort(arr, axis=axis, kind=kind)
            if descending:
                idx_np = np.flip(idx_np, axis=0 if axis is None else _normalize_axis(axis, x.ndim))
            return _array_from_numpy(idx_np, int32, x.device)
        key = np.invert(arr) if descending else arr
        idx_np = np.argsort(key, axis=axis, kind=kind)
        return _array_from_numpy(idx_np, int32, x.device)
    _, idxs = _sort_axis_core(
        x,
        axis,
        carry_indices=True,
        want_values=False,
        equality_keys=x.dtype in (float32, float64),
    )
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
        sorted_te = sorted_te.contiguous()
        safe = safe.contiguous()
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
            a = a.contiguous()
            s_arr = s_arr.contiguous()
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
        a = a.contiguous()
        v_flat = v_arr.reshape((n_v,)).contiguous()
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
        return res.reshape(())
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
    sorted_vals = sorted_vals.contiguous()
    sorted_idx = sorted_idx.contiguous()
    mapped = dev.buffer((n,), np.uint32)
    _ops_dispatch(dev, "map_keys", [keymap], [sorted_vals.buffer, None, None, mapped], n, _pack_ops_pc(n=n))
    flags_buf = _alloc_out(dev, (n,), int32)
    _ops_dispatch(dev, "adjacent_flags", [], [mapped, None, None, flags_buf], n, _pack_ops_pc(n=n))
    flags = Array(flags_buf, (n,), dtype=int32)
    rank = _scan_impl(flags, "add", None, int32).contiguous()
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

    x2 = x2.contiguous()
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
    rank = _scan_impl(flags, "add", None, int32).contiguous()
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
    median_mode: builtins.bool = False,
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
        counts_arr = counts_arr.contiguous()
        counts_buf = counts_arr.buffer
        use_counts = 1

    method_code = 5 if median_mode else _QUANTILE_METHODS[method]
    sorted_rows = sorted_rows.contiguous()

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
    return _quantile_impl(a, 0.5, axis=axis, method="linear", keepdims=keepdims, median_mode=True)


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
    return _quantile_impl(a, 0.5, axis=axis, method="linear", keepdims=keepdims, nan_aware=True, median_mode=True)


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
    x_int = x_int.contiguous()
    if w_arr is not None:
        w_arr = w_arr.contiguous()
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
                if not (math.isfinite(lo) and math.isfinite(hi)) or builtins.bool(any(isnan(x_flat)).to_numpy()):
                    raise ValueError(f"autodetected range of [{lo}, {hi}] is not finite")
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
        edges_out = edges
    else:
        if isinstance(bins, Array):
            edges_out = _as_gpu(bins, device=dev)
        else:
            edges_out = asarray(np.asarray(bins), device=dev)
        edges = edges_out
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

    x_flat = x_flat.contiguous()
    edges = edges.contiguous()
    if w_arr is not None:
        w_arr = w_arr.contiguous()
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
                w_masked = where(less(bin_ids, 0), 0.0, w_flat).contiguous()
                order_1d = order_1d.contiguous()
                sorted_w_buf = _alloc_out(dev, (n,), float64)
                _rank_ops_dispatch_64(
                    dev,
                    "gather_f64",
                    [w_masked.buffer, order_1d.buffer, None, sorted_w_buf],
                    n,
                    n=n,
                )
                prefix = cumsum(Array(sorted_w_buf, (n,), dtype=float64), include_initial=True).contiguous()
                queries = arange(0, nb, dtype=int32, device=dev)
                starts = searchsorted(sorted_bins_1d, queries, side="left").contiguous()
                ends = searchsorted(sorted_bins_1d, queries, side="right").contiguous()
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
            return h, edges_out
        return out, edges_out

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
        return h, edges_out
    return out, edges_out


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
        x.device._record_staged("rankdata")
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
    sorted_vals = sorted_vals.contiguous()
    sorted_idx = sorted_idx.contiguous()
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
        dense = _scan_impl(flags, "add", -1, int32).contiguous()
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

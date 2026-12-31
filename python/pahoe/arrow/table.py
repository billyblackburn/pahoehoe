"""GPU-accelerated Arrow Table built on ``pahoe.arrow.Column`` and ``pahoe.array``.

Provides relational & analytics operations with zero required dependencies beyond NumPy:
- ``Table`` construction and Arrow / Polars / pandas / dict interop
- ``filter`` (Kleene null -> drop), ``take`` (with ``-1`` -> NULL sentinel), ``sort_values``
- ``drop_duplicates`` / ``unique``, ``nunique``, ``value_counts``, ``isin``
- ``groupby(by).agg(...)`` / ``table_group_by(...)`` (GPU key hashing + exact sorted-group
  GPU aggregations: ``sum``, ``mean``, ``min``, ``max``, ``count``, ``size``, ``std``,
  ``var``, ``first``, ``last``, ``nunique``)
- ``join(..., how="inner"|"left"|"semi"|"anti")`` (GPU key hashing + exact collision-safe
  probe + null-preserving ``take``)
- Window helpers: ``shift``, ``diff``, ``cumsum``, ``rolling_sum``, ``rolling_mean``, ``pct_change``
"""

from __future__ import annotations

import builtins
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..array import (
    Array,
    arange,
    argsort,
    asarray,
    default_device,
    flatnonzero,
)
from ..array import bool_ as arr_bool
from ..array import cumsum as gpu_cumsum
from ..array import float32 as arr_f32
from ..array import float64 as arr_f64
from ..array import int32 as arr_i32
from ..array import sqrt as gpu_sqrt
from ..array import take as gpu_take
from ..array import where as gpu_where
from ..array import zeros as arr_zeros
from ..cache import shader_path
from ..runtime import Buffer, Device
from .cdata import (
    HostArrowData,
    export_schema_capsule,
    export_stream_capsule,
    import_from_arrow_c,
    nbytes_for_bits,
    pack_bool_array,
)
from .column import Column
from .ops import utf8_hash
from .schema import ArrowField, ArrowType, bool_, float64, int32, int64, struct_, utf8

_TABLE_SHADER = "arrow/table.slang"
_TABLE_F64_SHADER = "arrow/table_f64.slang"

_32BIT_PRIMS = ("int32", "uint32", "float32", "date32")
_64BIT_PRIMS = ("int64", "uint64", "float64", "date64", "timestamp")


def _grid1d(n: int, block: int = 256) -> Tuple[int, int, int]:
    return (builtins.max(1, (n + block - 1) // block), 1, 1)


def _num_words(n: int) -> int:
    return builtins.max(1, (n + 31) // 32)


def _pack_table_pc(
    n: int,
    num_words: int = 0,
    has_valid: int = 0,
    seed: int = 0,
    col_len: int = 0,
    mode: int = 0,
) -> bytes:
    return struct.pack("<8I", int(n), int(num_words), int(has_valid), int(seed), int(col_len), int(mode), 0, 0)


def _unpack_validity_to_i32(col: Column) -> Array:
    dev = col.device
    n = col.length
    if n == 0:
        return arr_zeros((0,), dtype=arr_i32, device=dev)
    out = dev.buffer((n,), np.int32)
    kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="unpack_bits_to_i32", num_buffers=4, push_bytes=32)
    val_buf = col.validity if col.validity is not None else col._dummy_u32()
    push = _pack_table_pc(n, num_words=_num_words(n), has_valid=1 if col.validity is not None else 0)
    kern.dispatch([val_buf, val_buf, val_buf, out], _grid1d(n), push=push)
    return Array(out, (n,), dtype=arr_i32)


def _pack_i32_to_validity(flags: Array, dev: Device) -> Tuple[Optional[Buffer], int]:
    n = flags.size
    if n == 0:
        return None, 0
    nw = _num_words(n)
    out_v = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="pack_i32_to_bits", num_buffers=4, push_bytes=32)
    f_i32 = (flags if flags.dtype == arr_i32 else flags.astype(arr_i32)).contiguous()
    push = _pack_table_pc(n, num_words=nw)
    kern.dispatch([f_i32.buffer, f_i32.buffer, f_i32.buffer, out_v], _grid1d(nw), push=push)
    return out_v, -1


def _take_validity_bits(col: Column, idx_gpu: Array, dev: Device) -> Tuple[Optional[Buffer], int]:
    m = idx_gpu.size
    if m == 0:
        return None, 0
    idx_gpu = idx_gpu.contiguous()
    nw = _num_words(m)
    out_v = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="take_validity_bits", num_buffers=4, push_bytes=32)
    val_buf = col.validity if col.validity is not None else col._dummy_u32()
    push = _pack_table_pc(m, num_words=nw, has_valid=1 if col.validity is not None else 0, col_len=col.length)
    kern.dispatch([val_buf, idx_gpu.buffer, val_buf, out_v], _grid1d(nw), push=push)
    return out_v, -1


def _column_from_i32_or_f32_or_f64(
    arr: Array,
    *,
    name: str,
    arrow_dtype: ArrowType,
    validity: Optional[Buffer] = None,
    null_count: int = 0,
    metadata: Optional[Mapping[str, str]] = None,
) -> Column:
    fld = ArrowField.make(name, arrow_dtype, nullable=True, metadata=metadata)
    arr = arr.contiguous()
    itemsize = np.dtype(arr.dtype).itemsize
    return Column(
        fld,
        arr.size,
        device=arr.device,
        null_count=null_count if validity is not None else 0,
        validity=validity,
        values=arr.buffer,
        values_nbytes=arr.size * itemsize,
    )


def _column_to_key_tuple_list(col: Column) -> List[Any]:
    """Host key list with canonical float equality (-0.0 == +0.0, NaNs equal) for collision checks."""
    vals = col.to_list()
    if col.dtype.name in ("float32", "float64"):
        out: List[Any] = []
        for v in vals:
            if v is None:
                out.append((0, 0))
            elif np.isnan(v):
                out.append((2, 0))
            else:
                out.append((1, 0.0 if v == 0.0 else float(v)))
        return out
    return [None if v is None else v for v in vals]


def _hash_columns_gpu(cols: Sequence[Column], dev: Device) -> Array:
    """Compute a 32-bit GPU hash combining all key columns (null-safe, zero shaderInt64)."""
    if not cols:
        raise ValueError("At least one key column is required")
    n = cols[0].length
    if n == 0:
        return arr_zeros((0,), dtype=arr_i32, device=dev)

    h_buf = dev.buffer((n,), np.int32)
    k32 = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="hash_combine_32", num_buffers=4, push_bytes=32)
    k64 = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="hash_combine_64", num_buffers=4, push_bytes=32)
    dummy = cols[0]._dummy_u32()

    for step, col in enumerate(cols):
        seed = 0 if step == 0 else 1
        dt_name = col.dtype.name
        has_v = 1 if col.validity is not None else 0
        v_buf = col.validity if col.validity is not None else dummy
        if dt_name in _32BIT_PRIMS:
            mode = 1 if dt_name == "float32" else 0
            assert col.values is not None
            k32.dispatch(
                [h_buf, col.values, v_buf, h_buf],
                _grid1d(n),
                push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=mode),
            )
        elif dt_name in _64BIT_PRIMS:
            mode = 1 if dt_name == "float64" else 0
            assert col.values is not None
            k64.dispatch(
                [h_buf, col.values, v_buf, h_buf],
                _grid1d(n),
                push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=mode),
            )
        elif col.dtype.is_boolean:
            assert col.values is not None
            tmp = dev.buffer((n,), np.int32)
            kb = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="unpack_bits_to_i32", num_buffers=4, push_bytes=32)
            kb.dispatch([col.values, col.values, col.values, tmp], _grid1d(n), push=_pack_table_pc(n, has_valid=1))
            k32.dispatch(
                [h_buf, tmp, v_buf, h_buf],
                _grid1d(n),
                push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=0),
            )
        elif dt_name in ("utf8", "large_utf8"):
            uh = utf8_hash(col)
            assert uh.values is not None
            k64.dispatch(
                [h_buf, uh.values, v_buf, h_buf],
                _grid1d(n),
                push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=0),
            )
        else:
            # Narrow integer types (int8/uint8/int16/uint16) or binary: widen to int32 / hash bytes.
            if col.dtype.is_primitive and col.dtype.numpy_dtype is not None:
                raw_np = col.values.to_numpy()[:n].astype(np.int32) if col.values is not None else np.zeros((n,), np.int32)
                tmp_buf = dev.from_numpy(np.ascontiguousarray(raw_np))
                k32.dispatch(
                    [h_buf, tmp_buf, v_buf, h_buf],
                    _grid1d(n),
                    push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=0),
                )
            else:
                vals = col.to_list()
                hashes = np.array(
                    [0 if v is None else (hash(v) & 0xFFFFFFFF) for v in vals],
                    dtype=np.uint32,
                )
                tmp_buf = dev.from_numpy(hashes)
                k32.dispatch(
                    [h_buf, tmp_buf, v_buf, h_buf],
                    _grid1d(n),
                    push=_pack_table_pc(n, has_valid=has_v, seed=seed, mode=0),
                )

    return Array(h_buf, (n,), dtype=arr_i32)


def _group_rows_collision_safe(
    key_cols: Sequence[Column],
    dev: Device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group rows by GPU hash + exact key verification within hash-equal buckets.

    Returns ``(first_row_per_group, row_gids, order_by_gid, starts, ends)`` as ``int32`` NumPy arrays.
    """
    n = key_cols[0].length
    if n == 0:
        empty = np.empty((0,), dtype=np.int32)
        return empty, empty, empty, empty, empty

    h_arr = _hash_columns_gpu(key_cols, dev)
    h_order = argsort(h_arr).to_numpy()
    h_np = h_arr.to_numpy()

    # Exact verification within equal-hash runs (handles rare 32-bit hash collisions cleanly).
    key_lists = [_column_to_key_tuple_list(c) for c in key_cols]
    n_keys = len(key_lists)

    def _key_at(r: int) -> Tuple[Any, ...]:
        if n_keys == 1:
            return (key_lists[0][r],)
        return tuple(kl[r] for kl in key_lists)

    row_gids = np.empty((n,), dtype=np.int32)
    first_rows: List[int] = []
    # Map (key_tuple -> gid) only within the current equal-hash bucket (O(1) per row typically).
    i = 0
    while i < n:
        r0 = int(h_order[i])
        hv = h_np[r0]
        j = i + 1
        while j < n and h_np[int(h_order[j])] == hv:
            j += 1
        if j == i + 1:
            gid = len(first_rows)
            first_rows.append(r0)
            row_gids[r0] = gid
        else:
            bucket: Dict[Tuple[Any, ...], int] = {}
            for pos in range(i, j):
                r = int(h_order[pos])
                kt = _key_at(r)
                gid = bucket.get(kt, -1)
                if gid == -1:
                    gid = len(first_rows)
                    bucket[kt] = gid
                    first_rows.append(r)
                row_gids[r] = gid
        i = j

    # Re-number groups in deterministic first-occurrence order.
    order_first = np.argsort(np.array(first_rows, dtype=np.int32), kind="stable")
    remap = np.empty((len(first_rows),), dtype=np.int32)
    remap[order_first] = np.arange(len(first_rows), dtype=np.int32)
    row_gids = remap[row_gids]
    first_arr = np.array(first_rows, dtype=np.int32)[order_first]

    order_by_gid = np.argsort(row_gids, kind="stable").astype(np.int32)
    sorted_gids = row_gids[order_by_gid]
    n_groups = int(first_arr.shape[0])
    counts = np.bincount(sorted_gids, minlength=n_groups).astype(np.int32)
    starts = np.zeros((n_groups,), dtype=np.int32)
    if n_groups > 1:
        starts[1:] = np.cumsum(counts[:-1], dtype=np.int32)
    ends = starts + counts
    return first_arr, row_gids, order_by_gid, starts, ends


def _take_column(col: Column, idx_gpu: Array, dev: Device) -> Column:
    """Gather rows of ``col`` using signed ``int32`` ``idx_gpu`` (``-1`` -> NULL)."""
    m = idx_gpu.size
    dt = col.dtype
    dt_name = dt.name
    nullable = col.field.nullable or True
    new_field = ArrowField(name=col.name, dtype=dt, nullable=nullable, metadata=col.field.metadata)

    if m == 0:
        if dt.is_primitive and dt.numpy_dtype is not None:
            return Column(
                new_field,
                0,
                device=dev,
                null_count=0,
                values=dev.buffer((1,), dt.numpy_dtype),
                values_nbytes=0,
            )
        if dt.is_boolean:
            return Column(new_field, 0, device=dev, null_count=0, values=dev.buffer((1,), np.uint32), values_nbytes=0)
        if dt.is_varlen_bytes:
            assert dt.offset_dtype is not None
            return Column(
                new_field,
                0,
                device=dev,
                null_count=0,
                values=dev.buffer((1,), np.uint32),
                offsets=dev.from_numpy(np.zeros((1,), dtype=dt.offset_dtype)),
                values_nbytes=0,
            )

    if dt_name in _32BIT_PRIMS:
        assert col.values is not None and dt.numpy_dtype is not None
        idx_gpu = idx_gpu.contiguous()
        out_vals = dev.buffer((m,), dt.numpy_dtype)
        kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="gather_col_32", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [col.values, idx_gpu.buffer, col.values, out_vals],
            _grid1d(m),
            push=_pack_table_pc(m, col_len=col.length),
        )
        val_buf, nc = _take_validity_bits(col, idx_gpu, dev)
        return Column(
            new_field, m, device=dev, null_count=nc, validity=val_buf, values=out_vals, values_nbytes=m * 4
        )

    if dt_name in _64BIT_PRIMS:
        assert col.values is not None and dt.numpy_dtype is not None
        idx_gpu = idx_gpu.contiguous()
        out_vals = dev.buffer((m,), dt.numpy_dtype)
        kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="gather_col_64", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [col.values, idx_gpu.buffer, col.values, out_vals],
            _grid1d(m),
            push=_pack_table_pc(m, col_len=col.length),
        )
        val_buf, nc = _take_validity_bits(col, idx_gpu, dev)
        return Column(
            new_field, m, device=dev, null_count=nc, validity=val_buf, values=out_vals, values_nbytes=m * 8
        )

    if dt.is_boolean:
        assert col.values is not None
        idx_gpu = idx_gpu.contiguous()
        tmp_buf = dev.buffer((m,), np.int32)
        kern = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="gather_bool_to_i32", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [col.values, idx_gpu.buffer, col.values, tmp_buf],
            _grid1d(m),
            push=_pack_table_pc(m, col_len=col.length),
        )
        packed_vals, _ = _pack_i32_to_validity(Array(tmp_buf, (m,), dtype=arr_i32), dev)
        val_buf, nc = _take_validity_bits(col, idx_gpu, dev)
        return Column(
            new_field,
            m,
            device=dev,
            null_count=nc,
            validity=val_buf,
            values=packed_vals,
            values_nbytes=nbytes_for_bits(m),
        )

    # Fallback for narrow integer primitives and varlen utf8/binary columns.
    idx_np = idx_gpu.to_numpy()
    src_vals = col.to_list()
    gathered = [None if (int(r) < 0 or int(r) >= col.length) else src_vals[int(r)] for r in idx_np]
    return _column_from_python_list(gathered, name=col.name, arrow_type=dt, metadata=col.field.metadata, device=dev)


def _column_from_python_list(
    values: Sequence[Any],
    *,
    name: str,
    arrow_type: ArrowType,
    metadata: Optional[Mapping[str, str]] = None,
    device: Device,
) -> Column:
    n = len(values)
    valid = np.array([v is not None for v in values], dtype=np.bool_)
    null_count = int((~valid).sum())
    val_bytes = pack_bool_array(valid) if null_count > 0 else None
    fld = ArrowField.make(name, arrow_type, nullable=True, metadata=metadata)

    if arrow_type.is_boolean:
        arr = np.array([bool(v) if v is not None else False for v in values], dtype=np.bool_)
        host = HostArrowData(fld, n, null_count, val_bytes, pack_bool_array(arr), None)
        return Column._from_host_data(host, device)

    if arrow_type.is_primitive and arrow_type.numpy_dtype is not None:
        fill = 0.0 if np.issubdtype(arrow_type.numpy_dtype, np.floating) else 0
        arr = np.array([fill if v is None else v for v in values], dtype=arrow_type.numpy_dtype)
        host = HostArrowData(fld, n, null_count, val_bytes, arr.tobytes(), None)
        return Column._from_host_data(host, device)

    if arrow_type.is_varlen_bytes:
        off_dt = arrow_type.offset_dtype
        assert off_dt is not None
        is_str = arrow_type.name in ("utf8", "large_utf8")
        chunks: List[bytes] = []
        offsets = [0]
        cur = 0
        for v in values:
            if v is None:
                offsets.append(cur)
                continue
            b = v.encode("utf-8") if is_str else bytes(v)
            chunks.append(b)
            cur += len(b)
            offsets.append(cur)
        raw = b"".join(chunks)
        off_bytes = np.array(offsets, dtype=off_dt).tobytes()
        host = HostArrowData(fld, n, null_count, val_bytes, raw, off_bytes)
        return Column._from_host_data(host, device)

    raise NotImplementedError(f"Unsupported column dtype {arrow_type} in Table")


def _infer_column(name: str, data: Any, dev: Device) -> Column:
    if isinstance(data, Column):
        if data.device is not dev:
            raise ValueError(f"Column {name!r} is on a different Device than the Table")
        if data.name != name:
            return Column(
                ArrowField(name=name, dtype=data.dtype, nullable=data.field.nullable, metadata=data.field.metadata),
                data.length,
                device=dev,
                null_count=data._null_count,
                validity=data.validity,
                values=data.values,
                offsets=data.offsets,
                values_nbytes=data._values_nbytes,
                children=data.children,
                dictionary=data.dictionary,
            )
        return data
    if isinstance(data, Array):
        np_arr = data.to_numpy()
        return Column.from_numpy(np_arr, name=name, device=dev)
    if isinstance(data, np.ndarray):
        return Column.from_numpy(data, name=name, device=dev)
    if isinstance(data, (list, tuple)):
        non_null = [v for v in data if v is not None]
        if not non_null:
            return _column_from_python_list(data, name=name, arrow_type=float64, device=dev)
        if all(isinstance(v, bool) for v in non_null):
            return _column_from_python_list(data, name=name, arrow_type=bool_, device=dev)
        if all(isinstance(v, str) for v in non_null):
            return _column_from_python_list(data, name=name, arrow_type=utf8, device=dev)
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in non_null):
            return _column_from_python_list(data, name=name, arrow_type=int64, device=dev)
        if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in non_null):
            return _column_from_python_list(data, name=name, arrow_type=float64, device=dev)
        raise TypeError(f"Cannot infer Arrow type for column {name!r}")
    return Column.from_arrow(data, device=dev)


def _column_as_gpu_array(col: Column) -> Tuple[Array, Array]:
    """Return ``(values_array, valid_i32_flags)`` for a primitive/bool GPU ``Column``."""
    dev = col.device
    n = col.length
    valid = _unpack_validity_to_i32(col)
    dt_name = col.dtype.name
    if dt_name == "float32":
        assert col.values is not None
        return Array(col.values, (n,), dtype=arr_f32), valid
    if dt_name == "float64":
        assert col.values is not None
        return Array(col.values, (n,), dtype=arr_f64), valid
    if dt_name == "int32":
        assert col.values is not None
        return Array(col.values, (n,), dtype=arr_i32), valid
    if col.dtype.is_boolean:
        assert col.values is not None
        tmp = dev.buffer((n,), np.int32)
        kb = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="unpack_bits_to_i32", num_buffers=4, push_bytes=32)
        kb.dispatch([col.values, col.values, col.values, tmp], _grid1d(n), push=_pack_table_pc(n, has_valid=1))
        return Array(tmp, (n,), dtype=arr_i32), valid
    # Widen/convert remaining numeric types (int64/uint32/uint64/int8/int16/...) to float64 or int32.
    vals_np = col.to_list()
    arr_np = np.array([0.0 if v is None else v for v in vals_np], dtype=np.float64)
    return asarray(arr_np, dtype=arr_f64, device=dev), valid


def _seg_sum_gpu(vals: Array, valid_i32: Array, starts: Array, ends: Array) -> Array:
    """Exact atomic-free segmented sum using GPU prefix sum + ``starts``/``ends`` lookup."""
    dev = vals.device
    dt = vals.dtype
    zero_i = arr_zeros((), dtype=arr_i32, device=dev)
    zero_v = arr_zeros((), dtype=dt, device=dev)
    masked = gpu_where(valid_i32 != 0, vals, zero_v)
    prefix = gpu_cumsum(masked)
    safe_end = gpu_where(ends > 0, ends - 1, zero_i)
    safe_start = gpu_where(starts > 0, starts - 1, zero_i)
    p_end = gpu_take(prefix, safe_end, axis=None, mode="wrap")
    p_start = gpu_where(starts > 0, gpu_take(prefix, safe_start, axis=None, mode="wrap"), zero_v)
    return gpu_where(ends > starts, p_end - p_start, zero_v)


def _seg_minmax_gpu(col_sorted: Column, valid_sorted: Array, spans_buf: Buffer, n_groups: int, mode: int) -> Array:
    dev = col_sorted.device
    dt_name = col_sorted.dtype.name
    has_v = 1 if col_sorted.validity is not None else 0
    valid_sorted = valid_sorted.contiguous()
    if dt_name == "float32":
        out = dev.buffer((n_groups,), np.float32)
        k = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="seg_minmax_f32", num_buffers=4, push_bytes=32)
        assert col_sorted.values is not None
        k.dispatch(
            [col_sorted.values, valid_sorted.buffer, spans_buf, out],
            _grid1d(n_groups),
            push=_pack_table_pc(n_groups, has_valid=has_v, mode=mode),
        )
        return Array(out, (n_groups,), dtype=arr_f32)
    if dt_name == "int32":
        out = dev.buffer((n_groups,), np.int32)
        k = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="seg_minmax_i32", num_buffers=4, push_bytes=32)
        assert col_sorted.values is not None
        k.dispatch(
            [col_sorted.values, valid_sorted.buffer, spans_buf, out],
            _grid1d(n_groups),
            push=_pack_table_pc(n_groups, has_valid=has_v, mode=mode),
        )
        return Array(out, (n_groups,), dtype=arr_i32)
    if dt_name == "uint32":
        out = dev.buffer((n_groups,), np.uint32)
        k = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="seg_minmax_u32", num_buffers=4, push_bytes=32)
        assert col_sorted.values is not None
        k.dispatch(
            [col_sorted.values, valid_sorted.buffer, spans_buf, out],
            _grid1d(n_groups),
            push=_pack_table_pc(n_groups, has_valid=has_v, mode=mode),
        )
        return Array(out, (n_groups,), dtype=np.dtype(np.uint32))
    if dt_name == "float64":
        if not dev.info().has_float64:
            raise RuntimeError(f"Device {dev.name!r} does not support Vulkan shaderFloat64 for float64 min/max")
        out = dev.buffer((n_groups,), np.float64)
        k = dev.cached_kernel(shader_path(_TABLE_F64_SHADER), entry="seg_minmax_f64", num_buffers=4, push_bytes=32)
        assert col_sorted.values is not None
        k.dispatch(
            [col_sorted.values, valid_sorted.buffer, spans_buf, out],
            _grid1d(n_groups),
            push=_pack_table_pc(n_groups, has_valid=has_v, mode=mode),
        )
        return Array(out, (n_groups,), dtype=arr_f64)
    # Fallback for int64/uint64/utf8/narrow types
    vals = col_sorted.to_list()
    spans_np = spans_buf.to_numpy().reshape((n_groups, 2))
    res: List[Any] = []
    for g in range(n_groups):
        s, e = int(spans_np[g, 0]), int(spans_np[g, 1])
        chunk = [v for v in vals[s:e] if v is not None]
        if not chunk:
            res.append(None)
        else:
            res.append(builtins.min(chunk) if mode == 0 else builtins.max(chunk))
    return res  # type: ignore[return-value]


def _normalize_col_list(by: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(by, str):
        return [by]
    cols = [str(c) for c in by]
    if not cols:
        raise ValueError("At least one column name is required")
    return cols


class GroupBy:
    """Lazy group-by handle returned by ``Table.groupby(by)``."""

    def __init__(self, table: "Table", by: List[str]):
        self.table = table
        self.by = by

    def agg(self, aggregations: Mapping[str, Any]) -> "Table":
        return table_group_by(self.table, self.by, aggregations)

    def sum(self, columns: Optional[Sequence[str]] = None) -> "Table":
        cols = list(columns) if columns is not None else [c for c in self.table.column_names if c not in self.by]
        return self.agg({c: "sum" for c in cols})

    def mean(self, columns: Optional[Sequence[str]] = None) -> "Table":
        cols = list(columns) if columns is not None else [c for c in self.table.column_names if c not in self.by]
        return self.agg({c: "mean" for c in cols})

    def min(self, columns: Optional[Sequence[str]] = None) -> "Table":
        cols = list(columns) if columns is not None else [c for c in self.table.column_names if c not in self.by]
        return self.agg({c: "min" for c in cols})

    def max(self, columns: Optional[Sequence[str]] = None) -> "Table":
        cols = list(columns) if columns is not None else [c for c in self.table.column_names if c not in self.by]
        return self.agg({c: "max" for c in cols})

    def count(self, columns: Optional[Sequence[str]] = None) -> "Table":
        cols = list(columns) if columns is not None else [c for c in self.table.column_names if c not in self.by]
        return self.agg({c: "count" for c in cols})

    def size(self) -> "Table":
        first = self.by[0]
        return self.agg({"size": (first, "size")})


class Table:
    """GPU-resident columnar Arrow Table backed by ``pahoe.arrow.Column`` objects."""

    def __init__(self, columns: Mapping[str, Column], *, device: Optional[Device] = None):
        if not columns:
            raise ValueError("Table requires at least one column")
        first = next(iter(columns.values()))
        dev = device or first.device
        norm: Dict[str, Column] = {}
        expected_len: Optional[int] = None
        for name, col in columns.items():
            if not isinstance(col, Column):
                raise TypeError(f"Column {name!r} must be a pahoe.arrow.Column, got {type(col).__name__}")
            if col.device is not dev:
                raise ValueError(f"Column {name!r} is on a different Device than the Table")
            if expected_len is None:
                expected_len = col.length
            elif col.length != expected_len:
                raise ValueError(
                    f"Column {name!r} length ({col.length}) does not match Table length ({expected_len})"
                )
            norm[str(name)] = col
        self._columns: Dict[str, Column] = norm
        self.device: Device = dev
        self._num_rows: int = expected_len if expected_len is not None else 0

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def num_columns(self) -> int:
        return len(self._columns)

    @property
    def column_names(self) -> List[str]:
        return list(self._columns.keys())

    @property
    def columns(self) -> Dict[str, Column]:
        return dict(self._columns)

    @property
    def schema(self) -> Dict[str, ArrowType]:
        return {k: v.dtype for k, v in self._columns.items()}

    def __len__(self) -> int:
        return self._num_rows

    def __getitem__(self, name: str) -> Column:
        if name not in self._columns:
            raise KeyError(f"Unknown column {name!r}; available: {self.column_names}")
        return self._columns[name]

    def __repr__(self) -> str:
        cols = ", ".join(f"{k}: {v.dtype}" for k, v in self._columns.items())
        return f"pahoe.arrow.Table(rows={self._num_rows}, cols=[{cols}])"

    # ------------------------------------------------------------------
    # Constructors & Ecosystem Interop
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, device: Optional[Device] = None) -> "Table":
        dev = device or default_device()
        cols = {str(k): _infer_column(str(k), v, dev) for k, v in data.items()}
        return cls(cols, device=dev)

    def _schema_field(self) -> ArrowField:
        fields = [
            ArrowField(
                name=name,
                dtype=col.field.dtype,
                nullable=col.field.nullable,
                metadata=col.field.metadata,
            )
            for name, col in self._columns.items()
        ]
        return ArrowField(name="", dtype=struct_(fields), nullable=False)

    def __arrow_c_schema__(self) -> Any:
        return export_schema_capsule(self._schema_field())

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        if requested_schema is not None:
            raise NotImplementedError(
                "pahoe.arrow.Table.__arrow_c_stream__ does not support requested_schema casting; "
                "cast columns explicitly before exporting."
            )
        field = self._schema_field()
        children = []
        for (name, col), cf in zip(self._columns.items(), field.dtype.fields):
            ch = col._to_host_data()
            if ch.field.name != name:
                ch = HostArrowData(
                    field=cf,
                    length=ch.length,
                    null_count=ch.null_count,
                    validity_bytes=ch.validity_bytes,
                    values_bytes=ch.values_bytes,
                    offsets_bytes=ch.offsets_bytes,
                    children=ch.children,
                    dictionary=ch.dictionary,
                )
            children.append(ch)
        batch = HostArrowData(
            field=field,
            length=self.num_rows,
            null_count=0,
            validity_bytes=None,
            values_bytes=None,
            offsets_bytes=None,
            children=tuple(children),
        )
        return export_stream_capsule(field, [batch])

    @classmethod
    def from_arrow(cls, obj: Any, *, device: Optional[Device] = None) -> "Table":
        """Import a Table from any Arrow C Stream or struct C Data producer (zero PyArrow dep)."""
        dev = device or default_device()
        host = import_from_arrow_c(obj)
        if not host.field.dtype.is_struct:
            raise TypeError(
                f"Table.from_arrow expects a struct ('+s') schema from __arrow_c_stream__ or "
                f"__arrow_c_array__, got {host.field.dtype.name!r} ({host.field.dtype.format!r})."
            )
        if host.null_count != 0:
            raise ValueError("Arrow Table/RecordBatch stream cannot contain top-level struct nulls")
        cols = {
            child.field.name: Column._from_host_data(child, dev)
            for child in host.children
        }
        return cls(cols, device=dev)

    @classmethod
    def from_pyarrow(cls, tbl: Any, *, device: Optional[Device] = None) -> "Table":
        dev = device or default_device()
        if hasattr(tbl, "combine_chunks"):
            tbl = tbl.combine_chunks()
        cols: Dict[str, Column] = {}
        for name in tbl.column_names:
            col_arr = tbl.column(name)
            if hasattr(col_arr, "combine_chunks"):
                col_arr = col_arr.combine_chunks()
            cols[name] = Column.from_arrow(col_arr, device=dev)
        return cls(cols, device=dev)

    @classmethod
    def from_polars(cls, df: Any, *, device: Optional[Device] = None) -> "Table":
        dev = device or default_device()
        cols: Dict[str, Column] = {}
        for name in df.columns:
            s = df.get_column(name)
            if hasattr(s, "rechunk"):
                s = s.rechunk()
            cols[name] = Column.from_arrow(s, device=dev)
        return cls(cols, device=dev)

    @classmethod
    def from_pandas(cls, df: Any, *, device: Optional[Device] = None) -> "Table":
        dev = device or default_device()
        cols = {str(name): Column.from_pandas(df[name], name=str(name), device=dev) for name in df.columns}
        return cls(cols, device=dev)

    def to_pyarrow(self) -> Any:
        import pyarrow as pa

        return pa.table({k: v.to_pyarrow() for k, v in self._columns.items()})

    def to_polars(self) -> Any:
        import polars as pl

        return pl.DataFrame({k: v.to_polars(k) for k, v in self._columns.items()})

    def to_pandas(self) -> Any:
        import pandas as pd

        try:
            return self.to_pyarrow().to_pandas()
        except (ImportError, AttributeError, TypeError):
            return pd.DataFrame({k: v.to_list() for k, v in self._columns.items()})

    def to_dict(self) -> Dict[str, List[Any]]:
        return {k: v.to_list() for k, v in self._columns.items()}

    def select(self, names: Sequence[str]) -> "Table":
        cols: Dict[str, Column] = {}
        for n in names:
            if n not in self._columns:
                raise KeyError(f"Unknown column {n!r}; available: {self.column_names}")
            cols[n] = self._columns[n]
        return Table(cols, device=self.device)

    def with_column(self, name: str, col: Any) -> "Table":
        new_cols = dict(self._columns)
        new_cols[name] = _infer_column(name, col, self.device)
        return Table(new_cols, device=self.device)

    def drop(self, names: Union[str, Sequence[str]]) -> "Table":
        drop_set = set(_normalize_col_list(names))
        keep = {k: v for k, v in self._columns.items() if k not in drop_set}
        return Table(keep, device=self.device)

    # ------------------------------------------------------------------
    # Row ops: take, filter, sort_values, drop_duplicates, nunique, value_counts, isin
    # ------------------------------------------------------------------

    def take(self, indices: Union[Array, np.ndarray, Sequence[int]]) -> "Table":
        """Gather rows by signed ``int32`` indices (``-1`` produces a NULL row)."""
        if isinstance(indices, Array):
            idx_gpu = indices if indices.dtype == arr_i32 else indices.astype(arr_i32)
        else:
            arr_np = np.asarray(indices, dtype=np.int32)
            idx_gpu = asarray(arr_np, dtype=arr_i32, device=self.device)
        return Table({k: _take_column(c, idx_gpu, self.device) for k, c in self._columns.items()}, device=self.device)

    def filter(self, mask: Union[Column, Array, np.ndarray, Sequence[builtins.bool]]) -> "Table":
        """Filter rows by boolean mask; NULL entries in Arrow ``bool`` Column are dropped (Kleene False)."""
        dev = self.device
        if isinstance(mask, Column):
            if not mask.dtype.is_boolean:
                raise TypeError(f"filter mask Column must be bool, got {mask.dtype}")
            if mask.length != self._num_rows:
                raise ValueError(f"mask length ({mask.length}) does not match Table length ({self._num_rows})")
            if self._num_rows == 0:
                return self.take(np.empty((0,), dtype=np.int32))
            assert mask.values is not None
            val_i32 = dev.buffer((self._num_rows,), np.int32)
            kb = dev.cached_kernel(shader_path(_TABLE_SHADER), entry="unpack_bits_to_i32", num_buffers=4, push_bytes=32)
            kb.dispatch(
                [mask.values, mask.values, mask.values, val_i32],
                _grid1d(self._num_rows),
                push=_pack_table_pc(self._num_rows, has_valid=1),
            )
            flags = Array(val_i32, (self._num_rows,), dtype=arr_i32)
            if mask.validity is not None:
                valid = _unpack_validity_to_i32(mask)
                flags = flags * valid
        else:
            m_arr = mask if isinstance(mask, Array) else asarray(np.asarray(mask, dtype=np.bool_), dtype=arr_bool, device=dev)
            if m_arr.ndim != 1 or m_arr.size != self._num_rows:
                raise ValueError(f"mask shape {m_arr.shape} does not match Table length {self._num_rows}")
            flags = m_arr if m_arr.dtype == arr_bool else m_arr.astype(arr_bool)

        keep_idx = flatnonzero(flags)
        return self.take(keep_idx)

    def sort_values(self, by: Union[str, Sequence[str]], *, ascending: builtins.bool = True) -> "Table":
        """Sort table rows by one or more columns (GPU ``argsort`` for single primitive keys)."""
        key_names = _normalize_col_list(by)
        for name in key_names:
            if name not in self._columns:
                raise KeyError(f"Unknown column {name!r}; available: {self.column_names}")
        if self._num_rows <= 1:
            return self
        if len(key_names) == 1:
            col = self._columns[key_names[0]]
            if col.validity is None and col.dtype.name in ("float32", "float64", "int32"):
                arr, _ = _column_as_gpu_array(col)
                order = argsort(arr, descending=not ascending)
                return self.take(order)

        # General multi-column / nullable stable sort (nulls last matching pandas/Polars).
        idx = list(range(self._num_rows))
        for name in reversed(key_names):
            vals = self._columns[name].to_list()
            non_null = [i for i in idx if vals[i] is not None]
            nulls = [i for i in idx if vals[i] is None]
            non_null.sort(key=lambda i: vals[i], reverse=not ascending)
            idx = non_null + nulls
        return self.take(np.array(idx, dtype=np.int32))

    def drop_duplicates(
        self,
        subset: Optional[Union[str, Sequence[str]]] = None,
        *,
        keep: str = "first",
    ) -> "Table":
        """Drop duplicate rows based on ``subset`` (all columns if ``None``)."""
        if keep not in ("first", "last"):
            raise ValueError(f"keep must be 'first' or 'last', got {keep!r}")
        key_names = self.column_names if subset is None else _normalize_col_list(subset)
        key_cols = [self[n] for n in key_names]
        if self._num_rows <= 1:
            return self
        first_rows, _, order_by_gid, starts, ends = _group_rows_collision_safe(key_cols, self.device)
        if keep == "first":
            pick = first_rows
        else:
            last_rows = order_by_gid[ends - 1]
            pick = np.sort(last_rows).astype(np.int32)
        return self.take(pick)

    def unique(self, subset: Optional[Union[str, Sequence[str]]] = None) -> "Table":
        return self.drop_duplicates(subset=subset, keep="first")

    def nunique(self, column: Optional[Union[str, Sequence[str]]] = None) -> int:
        key_names = self.column_names if column is None else _normalize_col_list(column)
        key_cols = [self[n] for n in key_names]
        if self._num_rows == 0:
            return 0
        first_rows, _, _, _, _ = _group_rows_collision_safe(key_cols, self.device)
        return int(first_rows.shape[0])

    def value_counts(
        self,
        column: str,
        *,
        sort: builtins.bool = True,
        ascending: builtins.bool = False,
    ) -> "Table":
        """Return a two-column Table ``(column, 'count')`` of distinct values and frequencies."""
        col = self[column]
        if self._num_rows == 0:
            return Table(
                {
                    column: _take_column(col, arr_zeros((0,), dtype=arr_i32, device=self.device), self.device),
                    "count": Column.from_numpy(np.empty((0,), dtype=np.int32), name="count", device=self.device),
                },
                device=self.device,
            )
        first_rows, _, _, starts, ends = _group_rows_collision_safe([col], self.device)
        counts = (ends - starts).astype(np.int32)
        if sort:
            order = np.argsort(counts, kind="stable")
            if not ascending:
                order = order[::-1]
            first_rows = first_rows[order]
            counts = counts[order]
        keys_out = _take_column(col, asarray(first_rows, dtype=arr_i32, device=self.device), self.device)
        cnt_out = Column.from_numpy(counts, name="count", device=self.device)
        return Table({column: keys_out, "count": cnt_out}, device=self.device)

    def isin(self, column: str, values: Union[Column, Sequence[Any], np.ndarray]) -> Column:
        """Return a non-null Arrow ``bool`` Column indicating membership of ``column`` in ``values``."""
        col = self[column]
        dev = self.device
        if self._num_rows == 0:
            return Column.from_numpy(np.empty((0,), dtype=np.bool_), name=column, device=dev)
        v_col = values if isinstance(values, Column) else _infer_column(column, list(values), dev)
        if v_col.length == 0:
            return Column.from_numpy(np.zeros((self._num_rows,), dtype=np.bool_), name=column, device=dev)

        lh = _hash_columns_gpu([col], dev).to_numpy()
        rh = _hash_columns_gpu([v_col], dev).to_numpy()
        r_order = np.argsort(rh, kind="stable")
        rh_sorted = rh[r_order]
        l_keys = _column_to_key_tuple_list(col)
        r_keys = _column_to_key_tuple_list(v_col)

        left_pos = np.searchsorted(rh_sorted, lh, side="left")
        right_pos = np.searchsorted(rh_sorted, lh, side="right")
        out = np.zeros((self._num_rows,), dtype=np.bool_)
        for i in range(self._num_rows):
            lo, hi = int(left_pos[i]), int(right_pos[i])
            if lo == hi:
                continue
            lk = l_keys[i]
            for pos in range(lo, hi):
                if r_keys[int(r_order[pos])] == lk:
                    out[i] = True
                    break
        return Column.from_numpy(out, name=column, device=dev)

    # ------------------------------------------------------------------
    # Group-by & Joins
    # ------------------------------------------------------------------

    def groupby(self, by: Union[str, Sequence[str]]) -> GroupBy:
        names = _normalize_col_list(by)
        for n in names:
            _ = self[n]
        return GroupBy(self, names)

    def join(
        self,
        other: "Table",
        on: Optional[Union[str, Sequence[str]]] = None,
        *,
        left_on: Optional[Union[str, Sequence[str]]] = None,
        right_on: Optional[Union[str, Sequence[str]]] = None,
        how: str = "inner",
        suffix: str = "_right",
        nulls_equal: builtins.bool = False,
    ) -> "Table":
        """Hash join two GPU Arrow Tables (``inner``, ``left``, ``semi``, ``anti``)."""
        if how not in ("inner", "left", "semi", "anti"):
            raise ValueError(f"Unsupported join how={how!r}; expected 'inner', 'left', 'semi', or 'anti'")
        if other.device is not self.device:
            raise ValueError("Cannot join Tables on different Devices")
        if on is not None:
            l_names = _normalize_col_list(on)
            r_names = list(l_names)
        elif left_on is not None and right_on is not None:
            l_names = _normalize_col_list(left_on)
            r_names = _normalize_col_list(right_on)
            if len(l_names) != len(r_names):
                raise ValueError(f"left_on ({len(l_names)}) and right_on ({len(r_names)}) must have same length")
        else:
            raise ValueError("Provide either on=... or both left_on=... and right_on=...")

        l_keys = [self[n] for n in l_names]
        r_keys = [other[n] for n in r_names]
        n_l = self._num_rows
        n_r = other._num_rows
        dev = self.device

        if n_l == 0 or (n_r == 0 and how in ("inner", "semi")):
            empty_idx = np.empty((0,), dtype=np.int32)
            out_cols: Dict[str, Column] = {
                k: _take_column(c, asarray(empty_idx, dtype=arr_i32, device=dev), dev)
                for k, c in self._columns.items()
            }
            if how in ("inner", "left"):
                for k, c in other._columns.items():
                    if k in r_names:
                        continue
                    out_name = f"{k}{suffix}" if k in out_cols else k
                    out_cols[out_name] = _take_column(c, asarray(empty_idx, dtype=arr_i32, device=dev), dev)
            return Table(out_cols, device=dev)

        if n_r == 0:
            # left or anti with empty right
            if how == "anti":
                return self
            out_cols = dict(self._columns)
            neg1 = asarray(np.full((n_l,), -1, dtype=np.int32), dtype=arr_i32, device=dev)
            for k, c in other._columns.items():
                if k in r_names:
                    continue
                out_name = f"{k}{suffix}" if k in out_cols else k
                out_cols[out_name] = _take_column(c, neg1, dev)
            return Table(out_cols, device=dev)

        # GPU hash both sides & sort right hashes for fast probe
        lh = _hash_columns_gpu(l_keys, dev).to_numpy()
        rh = _hash_columns_gpu(r_keys, dev).to_numpy()
        r_order = np.argsort(rh, kind="stable")
        rh_sorted = rh[r_order]
        l_key_lists = [_column_to_key_tuple_list(c) for c in l_keys]
        r_key_lists = [_column_to_key_tuple_list(c) for c in r_keys]

        def _row_key(lists: List[List[Any]], r: int) -> Tuple[Any, ...]:
            if len(lists) == 1:
                return (lists[0][r],)
            return tuple(lst[r] for lst in lists)

        def _has_null(kt: Tuple[Any, ...]) -> bool:
            return any(v is None or v == (0, 0) for v in kt)

        left_pos = np.searchsorted(rh_sorted, lh, side="left")
        right_pos = np.searchsorted(rh_sorted, lh, side="right")

        out_l: List[int] = []
        out_r: List[int] = []
        for i in range(n_l):
            lk = _row_key(l_key_lists, i)
            matched: List[int] = []
            if nulls_equal or not _has_null(lk):
                lo, hi = int(left_pos[i]), int(right_pos[i])
                for pos in range(lo, hi):
                    rj = int(r_order[pos])
                    if _row_key(r_key_lists, rj) == lk:
                        matched.append(rj)
            if how == "semi":
                if matched:
                    out_l.append(i)
            elif how == "anti":
                if not matched:
                    out_l.append(i)
            elif how == "inner":
                for rj in matched:
                    out_l.append(i)
                    out_r.append(rj)
            else:  # left
                if matched:
                    for rj in matched:
                        out_l.append(i)
                        out_r.append(rj)
                else:
                    out_l.append(i)
                    out_r.append(-1)

        l_idx_gpu = asarray(np.array(out_l, dtype=np.int32), dtype=arr_i32, device=dev)
        out_cols = {k: _take_column(c, l_idx_gpu, dev) for k, c in self._columns.items()}
        if how in ("inner", "left"):
            r_idx_gpu = asarray(np.array(out_r, dtype=np.int32), dtype=arr_i32, device=dev)
            r_key_set = set(r_names)
            for k, c in other._columns.items():
                if k in r_key_set:
                    continue
                out_name = f"{k}{suffix}" if k in out_cols else k
                out_cols[out_name] = _take_column(c, r_idx_gpu, dev)
        return Table(out_cols, device=dev)

    # ------------------------------------------------------------------
    # Window / time-series helpers (GPU-accelerated)
    # ------------------------------------------------------------------

    def shift(self, column: str, periods: int = 1) -> Column:
        col = self[column]
        n = self._num_rows
        if n == 0:
            return col
        p = int(periods)
        idx = np.arange(n, dtype=np.int32) - p
        idx = np.where((idx >= 0) & (idx < n), idx, -1).astype(np.int32)
        return _take_column(col, asarray(idx, dtype=arr_i32, device=self.device), self.device)

    def cumsum(self, column: str) -> Column:
        col = self[column]
        if self._num_rows == 0:
            return col
        vals, valid = _column_as_gpu_array(col)
        zero_v = arr_zeros((), dtype=vals.dtype, device=self.device)
        clean = gpu_where(valid != 0, vals, zero_v)
        cs = gpu_cumsum(clean)
        val_buf = col.validity
        nc = col._null_count
        arrow_dt = col.dtype if col.dtype.name in ("float32", "float64", "int32") else float64
        return _column_from_i32_or_f32_or_f64(
            cs, name=column, arrow_dtype=arrow_dt, validity=val_buf, null_count=nc, metadata=col.field.metadata
        )

    def diff(self, column: str, periods: int = 1) -> Column:
        col = self[column]
        n = self._num_rows
        if n == 0:
            return col
        shifted = self.shift(column, periods=periods)
        a_arr, a_val = _column_as_gpu_array(col)
        b_arr, b_val = _column_as_gpu_array(shifted)
        out_arr = a_arr - b_arr
        both_valid = (a_val != 0) * (b_val != 0)
        val_buf, nc = _pack_i32_to_validity(both_valid.astype(arr_i32), self.device)
        arrow_dt = col.dtype if col.dtype.name in ("float32", "float64", "int32") else float64
        return _column_from_i32_or_f32_or_f64(out_arr, name=column, arrow_dtype=arrow_dt, validity=val_buf, null_count=nc)

    def rolling_sum(self, column: str, window: int, *, min_periods: Optional[int] = None) -> Column:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        mp = window if min_periods is None else int(min_periods)
        col = self[column]
        n = self._num_rows
        dev = self.device
        if n == 0:
            return col
        vals, valid = _column_as_gpu_array(col)
        zero_v = arr_zeros((), dtype=vals.dtype, device=dev)
        zero_i = arr_zeros((), dtype=arr_i32, device=dev)
        v_clean = gpu_where(valid != 0, vals, zero_v)
        p_val = gpu_cumsum(v_clean)
        p_cnt = gpu_cumsum(valid)
        idx = arange(0, n, dtype=arr_i32, device=dev)
        lo = idx - window
        safe_lo = gpu_where(lo >= 0, lo, zero_i)
        sub_val = gpu_where(lo >= 0, gpu_take(p_val, safe_lo, axis=None, mode="wrap"), zero_v)
        sub_cnt = gpu_where(lo >= 0, gpu_take(p_cnt, safe_lo, axis=None, mode="wrap"), zero_i)
        r_sum = p_val - sub_val
        r_cnt = p_cnt - sub_cnt
        ok = (r_cnt >= mp).astype(arr_i32)
        val_buf, nc = _pack_i32_to_validity(ok, dev)
        arrow_dt = col.dtype if col.dtype.name in ("float32", "float64", "int32") else float64
        return _column_from_i32_or_f32_or_f64(r_sum, name=column, arrow_dtype=arrow_dt, validity=val_buf, null_count=nc)

    def rolling_mean(self, column: str, window: int, *, min_periods: Optional[int] = None) -> Column:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        mp = window if min_periods is None else int(min_periods)
        col = self[column]
        n = self._num_rows
        dev = self.device
        if n == 0:
            return col
        vals, valid = _column_as_gpu_array(col)
        f_dt = arr_f64 if vals.dtype == arr_f64 else arr_f32
        f_vals = vals if vals.dtype == f_dt else vals.astype(f_dt)
        zero_v = arr_zeros((), dtype=f_dt, device=dev)
        zero_i = arr_zeros((), dtype=arr_i32, device=dev)
        p_val = gpu_cumsum(gpu_where(valid != 0, f_vals, zero_v))
        p_cnt = gpu_cumsum(valid)
        idx = arange(0, n, dtype=arr_i32, device=dev)
        lo = idx - window
        safe_lo = gpu_where(lo >= 0, lo, zero_i)
        r_sum = p_val - gpu_where(lo >= 0, gpu_take(p_val, safe_lo, axis=None, mode="wrap"), zero_v)
        r_cnt = p_cnt - gpu_where(lo >= 0, gpu_take(p_cnt, safe_lo, axis=None, mode="wrap"), zero_i)
        safe_cnt = gpu_where(r_cnt > 0, r_cnt.astype(f_dt), asarray(np.ones((), dtype=f_dt), dtype=f_dt, device=dev))
        r_mean = r_sum / safe_cnt
        ok = (r_cnt >= mp).astype(arr_i32)
        val_buf, nc = _pack_i32_to_validity(ok, dev)
        out_arrow = float64 if f_dt == arr_f64 else col.dtype
        if out_arrow.name not in ("float32", "float64"):
            from .schema import float32 as a_f32

            out_arrow = a_f32
        return _column_from_i32_or_f32_or_f64(r_mean, name=column, arrow_dtype=out_arrow, validity=val_buf, null_count=nc)

    def pct_change(self, column: str, periods: int = 1) -> Column:
        col = self[column]
        n = self._num_rows
        dev = self.device
        if n == 0:
            return col
        prev = self.shift(column, periods=periods)
        a_arr, a_val = _column_as_gpu_array(col)
        b_arr, b_val = _column_as_gpu_array(prev)
        f_dt = arr_f64 if (a_arr.dtype == arr_f64 or b_arr.dtype == arr_f64) else arr_f32
        af = a_arr if a_arr.dtype == f_dt else a_arr.astype(f_dt)
        bf = b_arr if b_arr.dtype == f_dt else b_arr.astype(f_dt)
        one_v = asarray(np.ones((), dtype=f_dt), dtype=f_dt, device=dev)
        safe_b = gpu_where(bf != 0.0, bf, one_v)
        pct = (af - bf) / safe_b
        ok = (a_val != 0) * (b_val != 0) * (bf != 0.0).astype(arr_i32)
        val_buf, nc = _pack_i32_to_validity(ok.astype(arr_i32), dev)
        from .schema import float32 as a_f32

        out_arrow = float64 if f_dt == arr_f64 else a_f32
        return _column_from_i32_or_f32_or_f64(pct, name=column, arrow_dtype=out_arrow, validity=val_buf, null_count=nc)


def _normalize_agg_specs(
    aggregations: Mapping[str, Any],
) -> List[Tuple[str, str, str]]:
    """Expand ``{col: 'sum'}``, ``{col: ['sum', 'mean']}``, or ``{out: (col, 'sum')}``."""
    specs: List[Tuple[str, str, str]] = []
    for key, spec in aggregations.items():
        if isinstance(spec, str):
            specs.append((str(key), str(key), spec))
        elif isinstance(spec, (list, tuple)) and len(spec) == 2 and isinstance(spec[0], str) and isinstance(spec[1], str):
            # Disambiguate {"val": ["sum", "mean"]} vs {"out_name": ("val", "sum")}.
            if isinstance(spec, tuple) and spec[0] not in _VALID_AGGS:
                specs.append((str(key), spec[0], spec[1]))
            elif isinstance(spec, tuple) and spec[1] in _VALID_AGGS and spec[0] in _VALID_AGGS:
                # Both are agg names inside a tuple -> treat as list of aggs for column `key`.
                for fn in spec:
                    specs.append((f"{key}_{fn}", str(key), fn))
            elif isinstance(spec, list):
                for fn in spec:
                    specs.append((f"{key}_{fn}", str(key), str(fn)))
            else:
                specs.append((str(key), spec[0], spec[1]))
        elif isinstance(spec, (list, tuple)):
            for fn in spec:
                specs.append((f"{key}_{fn}", str(key), str(fn)))
        else:
            raise ValueError(f"Unsupported aggregation spec for {key!r}: {spec!r}")
    return specs


_VALID_AGGS = frozenset({"sum", "mean", "min", "max", "count", "size", "std", "var", "first", "last", "nunique"})


def table_group_by(
    table: Table,
    by: Union[str, Sequence[str]],
    aggregations: Mapping[str, Any],
) -> Table:
    """Group ``table`` by ``by`` and compute null-aware GPU aggregations."""
    dev = table.device
    by_cols = _normalize_col_list(by)
    key_cols = [table[n] for n in by_cols]
    specs = _normalize_agg_specs(aggregations)
    for out_name, col_name, fn in specs:
        if fn not in _VALID_AGGS:
            raise ValueError(f"Unknown aggregation {fn!r} for {out_name!r}; expected one of {sorted(_VALID_AGGS)}")
        if fn != "size":
            _ = table[col_name]

    if table.num_rows == 0:
        empty_idx = arr_zeros((0,), dtype=arr_i32, device=dev)
        out_cols: Dict[str, Column] = {n: _take_column(table[n], empty_idx, dev) for n in by_cols}
        for out_name, col_name, fn in specs:
            if fn in ("count", "size", "nunique"):
                out_cols[out_name] = Column.from_numpy(np.empty((0,), dtype=np.int32), name=out_name, device=dev)
            else:
                src = table[col_name]
                out_cols[out_name] = _take_column(src, empty_idx, dev)
                out_cols[out_name].field = ArrowField(out_name, out_cols[out_name].dtype, True)
        return Table(out_cols, device=dev)

    first_rows, row_gids, order_by_gid, starts_np, ends_np = _group_rows_collision_safe(key_cols, dev)
    n_groups = int(first_rows.shape[0])
    first_gpu = asarray(first_rows, dtype=arr_i32, device=dev)
    order_gpu = asarray(order_by_gid, dtype=arr_i32, device=dev)
    starts_gpu = asarray(starts_np, dtype=arr_i32, device=dev)
    ends_gpu = asarray(ends_np, dtype=arr_i32, device=dev)
    spans_np = np.column_stack([starts_np, ends_np]).astype(np.uint32)
    spans_buf = dev.from_numpy(np.ascontiguousarray(spans_np))
    gid_gpu = asarray(row_gids[order_by_gid], dtype=arr_i32, device=dev)

    out_cols = {n: _take_column(table[n], first_gpu, dev) for n in by_cols}

    # Cache sorted columns & their GPU arrays across multiple aggs on the same column.
    sorted_cache: Dict[str, Column] = {}
    arr_cache: Dict[str, Tuple[Array, Array]] = {}
    cnt_cache: Dict[str, Array] = {}

    def _get_sorted(col_name: str) -> Column:
        if col_name not in sorted_cache:
            sorted_cache[col_name] = _take_column(table[col_name], order_gpu, dev)
        return sorted_cache[col_name]

    def _get_arr_and_valid(col_name: str) -> Tuple[Array, Array]:
        if col_name not in arr_cache:
            arr_cache[col_name] = _column_as_gpu_array(_get_sorted(col_name))
        return arr_cache[col_name]

    def _get_valid_counts(col_name: str) -> Array:
        if col_name not in cnt_cache:
            _, valid_s = _get_arr_and_valid(col_name)
            cnt_cache[col_name] = _seg_sum_gpu(valid_s, valid_s, starts_gpu, ends_gpu).astype(arr_i32)
        return cnt_cache[col_name]

    for out_name, col_name, fn in specs:
        if fn == "size":
            sizes = (ends_np - starts_np).astype(np.int32)
            out_cols[out_name] = Column.from_numpy(sizes, name=out_name, device=dev)
            continue

        if fn == "count":
            vc = _get_valid_counts(col_name)
            out_cols[out_name] = _column_from_i32_or_f32_or_f64(vc, name=out_name, arrow_dtype=int32)
            continue

        if fn == "first":
            c_out = _take_column(_get_sorted(col_name), starts_gpu, dev)
            c_out.field = ArrowField(out_name, c_out.dtype, True, c_out.field.metadata)
            out_cols[out_name] = c_out
            continue

        if fn == "last":
            last_idx = ends_gpu - 1
            c_out = _take_column(_get_sorted(col_name), last_idx, dev)
            c_out.field = ArrowField(out_name, c_out.dtype, True, c_out.field.metadata)
            out_cols[out_name] = c_out
            continue

        if fn == "nunique":
            sc = _get_sorted(col_name)
            keys_s = _column_to_key_tuple_list(sc)
            uniq_cnt = np.empty((n_groups,), dtype=np.int32)
            for g in range(n_groups):
                s, e = int(starts_np[g]), int(ends_np[g])
                seen = set()
                for idx_i in range(s, e):
                    kv = keys_s[idx_i]
                    if kv is not None and kv != (0, 0):
                        seen.add(kv)
                uniq_cnt[g] = len(seen)
            out_cols[out_name] = Column.from_numpy(uniq_cnt, name=out_name, device=dev)
            continue

        if fn in ("min", "max"):
            sc = _get_sorted(col_name)
            _, valid_s = _get_arr_and_valid(col_name)
            vc = _get_valid_counts(col_name)
            mode = 0 if fn == "min" else 1
            res = _seg_minmax_gpu(sc, valid_s, spans_buf, n_groups, mode)
            if isinstance(res, list):
                out_cols[out_name] = _column_from_python_list(
                    res, name=out_name, arrow_type=sc.dtype, metadata=sc.field.metadata, device=dev
                )
            else:
                val_buf, nc = _pack_i32_to_validity((vc > 0).astype(arr_i32), dev)
                out_cols[out_name] = _column_from_i32_or_f32_or_f64(
                    res, name=out_name, arrow_dtype=sc.dtype, validity=val_buf, null_count=nc, metadata=sc.field.metadata
                )
            continue

        vals_s, valid_s = _get_arr_and_valid(col_name)
        vc = _get_valid_counts(col_name)
        f_dt = arr_f64 if vals_s.dtype == arr_f64 else arr_f32
        from .schema import float32 as a_f32

        if fn == "sum":
            s_gpu = _seg_sum_gpu(vals_s, valid_s, starts_gpu, ends_gpu)
            val_buf, nc = _pack_i32_to_validity((vc > 0).astype(arr_i32), dev)
            out_arrow = float64 if s_gpu.dtype == arr_f64 else (int32 if s_gpu.dtype == arr_i32 else a_f32)
            out_cols[out_name] = _column_from_i32_or_f32_or_f64(
                s_gpu, name=out_name, arrow_dtype=out_arrow, validity=val_buf, null_count=nc
            )
        elif fn == "mean":
            vf = vals_s if vals_s.dtype == f_dt else vals_s.astype(f_dt)
            s_gpu = _seg_sum_gpu(vf, valid_s, starts_gpu, ends_gpu)
            one_v = asarray(np.ones((), dtype=f_dt), dtype=f_dt, device=dev)
            safe_vc = gpu_where(vc > 0, vc.astype(f_dt), one_v)
            m_gpu = s_gpu / safe_vc
            val_buf, nc = _pack_i32_to_validity((vc > 0).astype(arr_i32), dev)
            out_cols[out_name] = _column_from_i32_or_f32_or_f64(
                m_gpu, name=out_name, arrow_dtype=float64 if f_dt == arr_f64 else a_f32, validity=val_buf, null_count=nc
            )
        else:  # var / std (centered two-pass, ddof=1 matching pandas/DuckDB)
            vf = vals_s if vals_s.dtype == f_dt else vals_s.astype(f_dt)
            s_gpu = _seg_sum_gpu(vf, valid_s, starts_gpu, ends_gpu)
            one_v = asarray(np.ones((), dtype=f_dt), dtype=f_dt, device=dev)
            safe_vc = gpu_where(vc > 0, vc.astype(f_dt), one_v)
            m_gpu = s_gpu / safe_vc
            row_mean = gpu_take(m_gpu, gid_gpu, axis=None, mode="wrap")
            diff = vf - row_mean
            ss_gpu = _seg_sum_gpu(diff * diff, valid_s, starts_gpu, ends_gpu)
            denom_i = vc - 1
            safe_d = gpu_where(denom_i > 0, denom_i.astype(f_dt), one_v)
            var_gpu = ss_gpu / safe_d
            out_arr = var_gpu if fn == "var" else gpu_sqrt(var_gpu)
            val_buf, nc = _pack_i32_to_validity((vc > 1).astype(arr_i32), dev)
            out_cols[out_name] = _column_from_i32_or_f32_or_f64(
                out_arr, name=out_name, arrow_dtype=float64 if f_dt == arr_f64 else a_f32, validity=val_buf, null_count=nc
            )

    return Table(out_cols, device=dev)


__all__ = ["GroupBy", "Table", "table_group_by"]

"""GPU Slang operations over Arrow-layout `Column`s with exact Kleene null semantics."""

from __future__ import annotations

import builtins
import math
import struct
from typing import Any, Optional

import numpy as np

from ..cache import shader_path
from ..runtime import Buffer
from .cdata import nbytes_for_bits
from .column import (
    Column,
    _check_matching_dtype,
    _check_same_device_len,
)
from .schema import ArrowField, bool_, int32, int64, uint64

_VALIDITY_SHADER = "arrow/validity.slang"
_NUMERIC_SHADER = "arrow/numeric.slang"
_OFFSETS_SHADER = "arrow/offsets.slang"

_NUMERIC_SUFFIX = {
    "float32": "f32",
    "float64": "f64",
    "int32": "i32",
    "int64": "i64",
    "uint32": "u32",
    "uint64": "u64",
}

_BINARY_OP_CODE = {"add": 0, "sub": 1, "mul": 2, "div": 3, "floor_div": 4}
_CMP_OP_CODE = {"eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5}
_INT_DTYPES = ("int32", "int64", "uint32", "uint64")
_FLOAT_DTYPES = ("float32", "float64")


def _num_words(n: int) -> int:
    return builtins.max(1, (n + 31) // 32)


def _grid1d(n: int, block: int = 256) -> tuple[int, int, int]:
    return (builtins.max(1, (n + block - 1) // block), 1, 1)


def _require_64bit_if_needed(col: Column) -> None:
    name = col.dtype.name
    if name == "float64" and not col.device.info().has_float64:
        raise RuntimeError(f"Device {col.device.name!r} does not support Vulkan shaderFloat64 for float64 kernels")
    if name in ("int64", "uint64") and not col.device.info().has_int64:
        raise RuntimeError(f"Device {col.device.name!r} does not support Vulkan shaderInt64 for {name} kernels")


def _combine_validity(a: Column, b: Column, *, entry: str = "validity_and") -> tuple[Optional[Buffer], int]:
    """Compute word-wise validity intersection (AND) or union (OR) on GPU (lazy null_count=-1, zero sync)."""
    n = a.length
    if n == 0:
        return None, 0
    if entry == "validity_and" and a.validity is None and b.validity is None:
        return None, 0
    if entry == "validity_or" and (a.validity is None or b.validity is None):
        return None, 0

    dev = a.device
    nw = _num_words(n)
    out_v = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_VALIDITY_SHADER), entry=entry, num_buffers=3, push_bytes=16)
    va = a.validity if a.validity is not None else a._dummy_u32()
    vb = b.validity if b.validity is not None else b._dummy_u32()
    push = struct.pack("<IIII", n, nw, 1 if a.validity is not None else 0, 1 if b.validity is not None else 0)
    kern.dispatch([va, vb, out_v], _grid1d(nw), push=push)
    return out_v, -1


# ---------------------------------------------------------------------------
# Validity & Kleene 3-valued boolean logic
# ---------------------------------------------------------------------------

def is_null(col: Column) -> Column:
    """Return a non-null Arrow `bool` Column where True indicates null entries."""
    dev = col.device
    n = col.length
    fld = ArrowField(name=col.name, dtype=bool_, nullable=False)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint32), values_nbytes=0)
    nw = _num_words(n)
    out_bits = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_VALIDITY_SHADER), entry="is_null_bits", num_buffers=3, push_bytes=16)
    va = col.validity if col.validity is not None else col._dummy_u32()
    push = struct.pack("<IIII", n, nw, 1 if col.validity is not None else 0, 0)
    kern.dispatch([va, col._dummy_u32(), out_bits], _grid1d(nw), push=push)
    return Column(fld, n, device=dev, null_count=0, validity=None, values=out_bits, values_nbytes=nbytes_for_bits(n))


def is_not_null(col: Column) -> Column:
    """Return a non-null Arrow `bool` Column where True indicates valid entries."""
    dev = col.device
    n = col.length
    fld = ArrowField(name=col.name, dtype=bool_, nullable=False)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint32), values_nbytes=0)
    nw = _num_words(n)
    out_bits = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_VALIDITY_SHADER), entry="is_not_null_bits", num_buffers=3, push_bytes=16)
    va = col.validity if col.validity is not None else col._dummy_u32()
    push = struct.pack("<IIII", n, nw, 1 if col.validity is not None else 0, 0)
    kern.dispatch([va, col._dummy_u32(), out_bits], _grid1d(nw), push=push)
    return Column(fld, n, device=dev, null_count=0, validity=None, values=out_bits, values_nbytes=nbytes_for_bits(n))


def _kleene_binary(a: Column, b: Column, entry: str) -> Column:
    _check_same_device_len(a, b, entry)
    if not (a.dtype.is_boolean and b.dtype.is_boolean):
        raise TypeError(f"{entry} requires bool Columns, got {a.dtype} and {b.dtype}")
    dev = a.device
    n = a.length
    fld = ArrowField(name=a.name, dtype=bool_, nullable=True)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint32), values_nbytes=0)
    nw = _num_words(n)
    out_bits = dev.buffer((nw,), np.uint32)
    out_val = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_VALIDITY_SHADER), entry=entry, num_buffers=6, push_bytes=16)
    va = a.validity if a.validity is not None else a._dummy_u32()
    vb = b.validity if b.validity is not None else b._dummy_u32()
    assert a.values is not None and b.values is not None
    push = struct.pack("<IIII", n, nw, 1 if a.validity is not None else 0, 1 if b.validity is not None else 0)
    kern.dispatch([a.values, va, b.values, vb, out_bits, out_val], _grid1d(nw), push=push)
    has_any_v = a.validity is not None or b.validity is not None
    return Column(
        fld,
        n,
        device=dev,
        null_count=-1 if has_any_v else 0,
        validity=out_val if has_any_v else None,
        values=out_bits,
        values_nbytes=nbytes_for_bits(n),
    )


def kleene_and(a: Column, b: Column) -> Column:
    """Kleene 3-valued logical AND (False & NULL == False, matching Arrow/Polars/DuckDB)."""
    return _kleene_binary(a, b, "kleene_and")


def kleene_or(a: Column, b: Column) -> Column:
    """Kleene 3-valued logical OR (True | NULL == True, matching Arrow/Polars/DuckDB)."""
    return _kleene_binary(a, b, "kleene_or")


def kleene_not(a: Column) -> Column:
    """Kleene 3-valued logical NOT (~NULL == NULL)."""
    if not a.dtype.is_boolean:
        raise TypeError(f"kleene_not requires a bool Column, got {a.dtype}")
    dev = a.device
    n = a.length
    fld = ArrowField(name=a.name, dtype=bool_, nullable=True)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint32), values_nbytes=0)
    nw = _num_words(n)
    out_bits = dev.buffer((nw,), np.uint32)
    out_val = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(shader_path(_VALIDITY_SHADER), entry="kleene_not", num_buffers=6, push_bytes=16)
    va = a.validity if a.validity is not None else a._dummy_u32()
    assert a.values is not None
    push = struct.pack("<IIII", n, nw, 1 if a.validity is not None else 0, 0)
    kern.dispatch([a.values, va, a._dummy_u32(), a._dummy_u32(), out_bits, out_val], _grid1d(nw), push=push)
    has_v = a.validity is not None
    return Column(
        fld,
        n,
        device=dev,
        null_count=a._null_count if has_v else 0,
        validity=out_val if has_v else None,
        values=out_bits,
        values_nbytes=nbytes_for_bits(n),
    )


# ---------------------------------------------------------------------------
# Numeric binary arithmetic & comparisons
# ---------------------------------------------------------------------------

def _numeric_binary(a: Column, b: Column, op: str) -> Column:
    _check_same_device_len(a, b, op)
    _check_matching_dtype(a, b, op)
    suffix = _NUMERIC_SUFFIX.get(a.dtype.name)
    if suffix is None:
        raise TypeError(f"{op}: unsupported Arrow dtype {a.dtype}; supported: {tuple(_NUMERIC_SUFFIX)}")
    _require_64bit_if_needed(a)

    dev = a.device
    n = a.length
    assert a.dtype.numpy_dtype is not None
    fld = ArrowField(name=a.name, dtype=a.dtype, nullable=True, metadata=a.field.metadata)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), a.dtype.numpy_dtype), values_nbytes=0)

    out_v, nc = _combine_validity(a, b, entry="validity_and")
    out_vals = dev.buffer((n,), a.dtype.numpy_dtype)
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"binary_{suffix}", num_buffers=5, push_bytes=16
    )
    va = a.validity if a.validity is not None else a._dummy_u32()
    vb = b.validity if b.validity is not None else b._dummy_u32()
    assert a.values is not None and b.values is not None
    push = struct.pack(
        "<IIII", n, _BINARY_OP_CODE[op], 1 if a.validity is not None else 0, 1 if b.validity is not None else 0
    )
    kern.dispatch([a.values, va, b.values, vb, out_vals], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=nc,
        validity=out_v,
        values=out_vals,
        values_nbytes=n * a.dtype.numpy_dtype.itemsize,
    )


def add(a: Column, b: Column) -> Column:
    return _numeric_binary(a, b, "add")


def sub(a: Column, b: Column) -> Column:
    return _numeric_binary(a, b, "sub")


def mul(a: Column, b: Column) -> Column:
    return _numeric_binary(a, b, "mul")


def div(a: Column, b: Column) -> Column:
    """True floating-point division (float32/float64 only; no silent int->float cast)."""
    if a.dtype.name not in _FLOAT_DTYPES:
        raise TypeError(
            f"div (/) is only defined for floating-point Arrow columns ({_FLOAT_DTYPES}), got {a.dtype}. "
            f"Cast explicitly to float or use floor_div (//) for integer floor division."
        )
    return _numeric_binary(a, b, "div")


def floor_div(a: Column, b: Column) -> Column:
    """Floor division toward -inf matching Polars/Python (integer div-by-zero produces null)."""
    _check_same_device_len(a, b, "floor_div")
    _check_matching_dtype(a, b, "floor_div")
    suffix = _NUMERIC_SUFFIX.get(a.dtype.name)
    if suffix is None:
        raise TypeError(f"floor_div: unsupported Arrow dtype {a.dtype}; supported: {tuple(_NUMERIC_SUFFIX)}")
    _require_64bit_if_needed(a)

    dev = a.device
    n = a.length
    assert a.dtype.numpy_dtype is not None
    fld = ArrowField(name=a.name, dtype=a.dtype, nullable=True, metadata=a.field.metadata)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), a.dtype.numpy_dtype), values_nbytes=0)

    va = a.validity if a.validity is not None else a._dummy_u32()
    vb = b.validity if b.validity is not None else b._dummy_u32()
    assert a.values is not None and b.values is not None

    if a.dtype.name in _INT_DTYPES:
        # Clear validity bit wherever divisor b == 0 (Polars/Arrow semantics), zero CPU sync
        nw = _num_words(n)
        out_v: Optional[Buffer] = dev.buffer((nw,), np.uint32)
        vkern = dev.cached_kernel(
            shader_path(_NUMERIC_SHADER), entry=f"validity_nonzero_{suffix}", num_buffers=5, push_bytes=16
        )
        vpush = struct.pack("<IIII", n, 0, 1 if a.validity is not None else 0, 1 if b.validity is not None else 0)
        vkern.dispatch([a.values, va, b.values, vb, out_v], _grid1d(nw), push=vpush)
        nc = -1
    else:
        out_v, nc = _combine_validity(a, b, entry="validity_and")

    out_vals = dev.buffer((n,), a.dtype.numpy_dtype)
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"binary_{suffix}", num_buffers=5, push_bytes=16
    )
    push = struct.pack(
        "<IIII", n, _BINARY_OP_CODE["floor_div"], 1 if a.validity is not None else 0, 1 if b.validity is not None else 0
    )
    kern.dispatch([a.values, va, b.values, vb, out_vals], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=nc,
        validity=out_v,
        values=out_vals,
        values_nbytes=n * a.dtype.numpy_dtype.itemsize,
    )


def _numeric_compare(a: Column, b: Column, op: str) -> Column:
    _check_same_device_len(a, b, op)
    _check_matching_dtype(a, b, op)
    suffix = _NUMERIC_SUFFIX.get(a.dtype.name)
    if suffix is None:
        raise TypeError(f"{op}: unsupported Arrow dtype {a.dtype}; supported: {tuple(_NUMERIC_SUFFIX)}")
    _require_64bit_if_needed(a)

    dev = a.device
    n = a.length
    fld = ArrowField(name=a.name, dtype=bool_, nullable=True)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint32), values_nbytes=0)

    out_v, nc = _combine_validity(a, b, entry="validity_and")
    nw = _num_words(n)
    out_bits = dev.buffer((nw,), np.uint32)
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"compare_{suffix}", num_buffers=5, push_bytes=16
    )
    va = a.validity if a.validity is not None else a._dummy_u32()
    vb = b.validity if b.validity is not None else b._dummy_u32()
    assert a.values is not None and b.values is not None
    push = struct.pack(
        "<IIII", n, _CMP_OP_CODE[op], 1 if a.validity is not None else 0, 1 if b.validity is not None else 0
    )
    kern.dispatch([a.values, va, b.values, vb, out_bits], _grid1d(nw), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=nc,
        validity=out_v,
        values=out_bits,
        values_nbytes=nbytes_for_bits(n),
    )


def eq(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "eq")


def ne(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "ne")


def lt(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "lt")


def le(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "le")


def gt(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "gt")


def ge(a: Column, b: Column) -> Column:
    return _numeric_compare(a, b, "ge")


# ---------------------------------------------------------------------------
# Null filling & coalescing
# ---------------------------------------------------------------------------

def fill_null(col: Column, value: Any) -> Column:
    """Replace null entries with a typed scalar `value`, producing a non-null Column."""
    suffix = _NUMERIC_SUFFIX.get(col.dtype.name)
    if suffix is None:
        raise TypeError(f"fill_null: unsupported Arrow dtype {col.dtype}; supported: {tuple(_NUMERIC_SUFFIX)}")
    _require_64bit_if_needed(col)

    dev = col.device
    n = col.length
    assert col.dtype.numpy_dtype is not None
    fld = ArrowField(name=col.name, dtype=col.dtype, nullable=False, metadata=col.field.metadata)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), col.dtype.numpy_dtype), values_nbytes=0)

    scalar_buf = dev.from_numpy(np.array([value], dtype=col.dtype.numpy_dtype))
    out_vals = dev.buffer((n,), col.dtype.numpy_dtype)
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"fill_null_{suffix}", num_buffers=4, push_bytes=16
    )
    va = col.validity if col.validity is not None else col._dummy_u32()
    assert col.values is not None
    push = struct.pack("<IIII", n, 0, 1 if col.validity is not None else 0, 0)
    kern.dispatch([col.values, va, scalar_buf, out_vals], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=0,
        validity=None,
        values=out_vals,
        values_nbytes=n * col.dtype.numpy_dtype.itemsize,
    )


def coalesce(a: Column, b: Column) -> Column:
    """Return `a` where valid, otherwise `b` (output validity is `valid(a) | valid(b)`)."""
    _check_same_device_len(a, b, "coalesce")
    _check_matching_dtype(a, b, "coalesce")
    suffix = _NUMERIC_SUFFIX.get(a.dtype.name)
    if suffix is None:
        raise TypeError(f"coalesce: unsupported Arrow dtype {a.dtype}; supported: {tuple(_NUMERIC_SUFFIX)}")
    _require_64bit_if_needed(a)

    dev = a.device
    n = a.length
    assert a.dtype.numpy_dtype is not None
    fld = ArrowField(name=a.name, dtype=a.dtype, nullable=True, metadata=a.field.metadata)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), a.dtype.numpy_dtype), values_nbytes=0)

    out_v, nc = _combine_validity(a, b, entry="validity_or")
    out_vals = dev.buffer((n,), a.dtype.numpy_dtype)
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"coalesce_{suffix}", num_buffers=4, push_bytes=16
    )
    va = a.validity if a.validity is not None else a._dummy_u32()
    assert a.values is not None and b.values is not None
    push = struct.pack("<IIII", n, 0, 1 if a.validity is not None else 0, 0)
    kern.dispatch([a.values, va, b.values, out_vals], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=nc,
        validity=out_v,
        values=out_vals,
        values_nbytes=n * a.dtype.numpy_dtype.itemsize,
    )


# ---------------------------------------------------------------------------
# Null-ignoring GPU reductions (sum, min, max, mean, count)
# ---------------------------------------------------------------------------

def count(col: Column) -> int:
    """Return the number of non-null (valid) elements in `col`."""
    return col.length - col.null_count


def _reduce_numeric(col: Column, op_code: int) -> tuple[Any, int]:
    name = col.dtype.name
    if name not in ("float32", "float64", "int32", "int64", "uint32"):
        raise TypeError(f"Reduction not supported for Arrow dtype {col.dtype}")
    if not col.device.info().has_float64 and name in ("float32", "float64"):
        raise RuntimeError(f"Device {col.device.name!r} does not support shaderFloat64 for reduction")
    if not col.device.info().has_int64 and name in ("int32", "int64", "uint32"):
        raise RuntimeError(f"Device {col.device.name!r} does not support shaderInt64 for reduction")

    n = col.length
    if n == 0 or col.null_count == n:
        return None, 0

    dev = col.device
    num_wg = (n + 255) // 256
    if name in ("float32", "float64"):
        out_dt = np.float64
    elif name in ("int32", "int64"):
        out_dt = np.int64
    else:
        out_dt = np.uint64

    partial_vals = dev.buffer((num_wg,), out_dt)
    partial_cnt = dev.buffer((num_wg,), np.uint32)
    suffix = _NUMERIC_SUFFIX[name]
    kern = dev.cached_kernel(
        shader_path(_NUMERIC_SHADER), entry=f"reduce_{suffix}", num_buffers=4, push_bytes=16
    )
    va = col.validity if col.validity is not None else col._dummy_u32()
    assert col.values is not None
    push = struct.pack("<IIII", n, op_code, 1 if col.validity is not None else 0, 0)
    kern.dispatch([col.values, va, partial_vals, partial_cnt], (num_wg, 1, 1), push=push)

    pvals = partial_vals.to_numpy()
    pcnts = partial_cnt.to_numpy()
    mask = pcnts > 0
    total_cnt = int(pcnts.sum())
    if total_cnt == 0:
        return None, 0
    valid_vals = pvals[mask]

    if op_code == 0:  # sum
        if name in ("float32", "float64"):
            return float(np.sum(valid_vals)), total_cnt
        return int(np.sum(valid_vals)), total_cnt
    if op_code == 1:  # min (Polars/PyArrow NaN-ignoring min)
        if name in ("float32", "float64"):
            non_nan = valid_vals[~np.isnan(valid_vals)]
            val = float(np.min(non_nan)) if non_nan.size > 0 else float("nan")
            return val, total_cnt
        return int(np.min(valid_vals)), total_cnt
    # max (Polars/PyArrow NaN-ignoring max)
    if name in ("float32", "float64"):
        non_nan = valid_vals[~np.isnan(valid_vals)]
        val = float(np.max(non_nan)) if non_nan.size > 0 else float("nan")
        return val, total_cnt
    return int(np.max(valid_vals)), total_cnt


def sum(col: Column) -> Any:
    """Null-ignoring sum on GPU (returns None if empty or all-null)."""
    val, cnt = _reduce_numeric(col, 0)
    if cnt == 0:
        return None
    return val


def min(col: Column) -> Any:
    """Null-ignoring min on GPU (returns None if empty or all-null; ignores NaN like Polars/Arrow)."""
    val, cnt = _reduce_numeric(col, 1)
    if cnt == 0:
        return None
    return val


def max(col: Column) -> Any:
    """Null-ignoring max on GPU (returns None if empty or all-null; ignores NaN like Polars/Arrow)."""
    val, cnt = _reduce_numeric(col, 2)
    if cnt == 0:
        return None
    return val


def mean(col: Column) -> Optional[float]:
    """Null-ignoring arithmetic mean on GPU (returns None if empty or all-null)."""
    val, cnt = _reduce_numeric(col, 0)
    if cnt == 0:
        return None
    if isinstance(val, float) and math.isnan(val):
        return float("nan")
    return float(val) / float(cnt)


# ---------------------------------------------------------------------------
# Offset-layout GPU kernels (utf8, binary, list)
# ---------------------------------------------------------------------------

def _offset_lengths(col: Column, op_name: str) -> Column:
    off_dt = col.dtype.offset_dtype
    if off_dt is None or col.offsets is None:
        raise TypeError(f"{op_name} requires an offset-based Arrow column (utf8/binary/list), got {col.dtype}")
    is_large = off_dt == np.dtype(np.int64)
    if is_large and not col.device.info().has_int64:
        raise RuntimeError(f"Device {col.device.name!r} does not support shaderInt64 for {col.dtype}")

    dev = col.device
    n = col.length
    out_arrow_dt = int64 if is_large else int32
    fld = ArrowField(name=col.name, dtype=out_arrow_dt, nullable=col.field.nullable)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), off_dt), values_nbytes=0)

    out_vals = dev.buffer((n,), off_dt)
    entry = "offset_lengths_i64" if is_large else "offset_lengths_i32"
    kern = dev.cached_kernel(shader_path(_OFFSETS_SHADER), entry=entry, num_buffers=3, push_bytes=8)
    va = col.validity if col.validity is not None else col._dummy_u32()
    push = struct.pack("<II", n, 1 if col.validity is not None else 0)
    kern.dispatch([col.offsets, va, out_vals], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=col.null_count,
        validity=col.validity,
        values=out_vals,
        values_nbytes=n * off_dt.itemsize,
    )


def byte_lengths(col: Column) -> Column:
    """Compute byte lengths of each entry in a `utf8`/`large_utf8`/`binary`/`large_binary` Column on GPU."""
    if not col.dtype.is_varlen_bytes:
        raise TypeError(f"byte_lengths requires utf8/binary Column, got {col.dtype}")
    return _offset_lengths(col, "byte_lengths")


def list_lengths(col: Column) -> Column:
    """Compute element counts of each entry in a `list`/`large_list` Column on GPU."""
    if col.dtype.kind not in ("list", "large_list"):
        raise TypeError(f"list_lengths requires list/large_list Column, got {col.dtype}")
    return _offset_lengths(col, "list_lengths")


def utf8_hash(col: Column) -> Column:
    """Compute 64-bit FNV-1a hash per string/binary entry directly on GPU `(offsets, bytes, validity)`."""
    if not col.dtype.is_varlen_bytes:
        raise TypeError(f"utf8_hash requires utf8/large_utf8/binary/large_binary Columns, got {col.dtype}")
    if not col.device.info().has_int64:
        raise RuntimeError(f"Device {col.device.name!r} does not support shaderInt64 for utf8_hash")

    dev = col.device
    n = col.length
    fld = ArrowField(name=col.name, dtype=uint64, nullable=col.field.nullable)
    if n == 0:
        return Column(fld, 0, device=dev, values=dev.buffer((1,), np.uint64), values_nbytes=0)

    assert col.offsets is not None and col.values is not None
    out_hash = dev.buffer((n,), np.uint64)
    entry = "bytes_hash_fnv1a_i64" if col.dtype.kind in ("large_utf8", "large_binary") else "bytes_hash_fnv1a_i32"
    kern = dev.cached_kernel(
        shader_path(_OFFSETS_SHADER), entry=entry, num_buffers=4, push_bytes=8
    )
    va = col.validity if col.validity is not None else col._dummy_u32()
    push = struct.pack("<II", n, 1 if col.validity is not None else 0)
    kern.dispatch([col.offsets, col.values, va, out_hash], _grid1d(n), push=push)
    return Column(
        fld,
        n,
        device=dev,
        null_count=col.null_count,
        validity=col.validity,
        values=out_hash,
        values_nbytes=n * 8,
    )

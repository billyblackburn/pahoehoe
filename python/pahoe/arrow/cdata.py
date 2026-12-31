"""Arrow C Data Interface & PyCapsule import/export (zero PyArrow dependency).

Implements the canonical `ArrowSchema` and `ArrowArray` C structs and the
Arrow PyCapsule protocol (`"arrow_schema"` / `"arrow_array"`), enabling
zero-copy interop with PyArrow, Polars, DuckDB, GeoArrow, and Nanoarrow.
"""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schema import (
    ARROW_FLAG_NULLABLE,
    ArrowField,
    encode_arrow_metadata,
    parse_arrow_format,
)

# ---------------------------------------------------------------------------
# Arrow C Data Interface struct definitions
# ---------------------------------------------------------------------------

_RELEASE_SCHEMA_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_RELEASE_ARRAY_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_STREAM_GET_SCHEMA_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_STREAM_GET_NEXT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_STREAM_RELEASE_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
# IMPORTANT: must use c_void_p (NOT py_object) so ctypes does not INCREF/DECREF a dying PyCapsule!
_CAPSULE_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class ArrowSchema(ctypes.Structure):
    pass


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_void_p),  # binary (contains embedded NUL bytes!)
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    pass


ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class ArrowArrayStream(ctypes.Structure):
    _fields_ = [
        ("get_schema", ctypes.c_void_p),
        ("get_next", ctypes.c_void_p),
        ("get_last_error", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


# ---------------------------------------------------------------------------
# CPython PyCapsule C API bindings
# ---------------------------------------------------------------------------

# NOTE: `ctypes.pythonapi` caches one function object per symbol, so `pahoe.dlpack`
# shares this exact `_PyCapsule_New` object. Keep the destructor argtype as `c_void_p`
# in both modules and pass an explicit pointer cast here, otherwise whichever module
# imports last silently overwrites the other's argtypes.
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_IsValid.restype = ctypes.c_int

# Raw-pointer variants for use inside PyCapsule destructors (when ob_refcnt == 0)
_PyCapsule_GetPointer_Raw = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer, ctypes.c_void_p).value
)
_PyCapsule_IsValid_Raw = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ctypes.cast(ctypes.pythonapi.PyCapsule_IsValid, ctypes.c_void_p).value
)

_SCHEMA_CAP_NAME = b"arrow_schema"
_ARRAY_CAP_NAME = b"arrow_array"
_STREAM_CAP_NAME = b"arrow_array_stream"


# ---------------------------------------------------------------------------
# Host-side decoded Arrow payload (intermediate representation)
# ---------------------------------------------------------------------------

@dataclass
class HostArrowData:
    """Normalized (offset=0) Arrow array payload extracted from a C Data Interface struct."""

    field: ArrowField
    length: int
    null_count: int
    validity_bytes: Optional[bytes]  # LSB-packed ceil(length/8) bytes, or None if all valid
    values_bytes: Optional[bytes]  # Primary values buffer (primitives, bool bits, utf8 bytes, dict indices)
    offsets_bytes: Optional[bytes]  # int32 or int64 offsets (length + 1 elements) for varlen/list
    children: Tuple["HostArrowData", ...] = ()
    dictionary: Optional["HostArrowData"] = None


# ---------------------------------------------------------------------------
# Bit-packing helpers (Arrow LSB bit ordering)
# ---------------------------------------------------------------------------

def nbytes_for_bits(n_bits: int) -> int:
    return (n_bits + 7) // 8


def slice_bitmap(buf_ptr: int, bit_offset: int, bit_length: int) -> bytes:
    """Extract `bit_length` LSB-packed bits starting at `bit_offset`."""
    if bit_length == 0:
        return b""
    out_nbytes = nbytes_for_bits(bit_length)
    if bit_offset % 8 == 0:
        byte_off = bit_offset // 8
        raw = bytearray(ctypes.string_at(buf_ptr + byte_off, out_nbytes))
    else:
        src_start = bit_offset // 8
        src_end = (bit_offset + bit_length + 7) // 8
        src = np.frombuffer(ctypes.string_at(buf_ptr + src_start, src_end - src_start), dtype=np.uint8)
        bits = np.unpackbits(src, bitorder="little")
        rem = bit_offset % 8
        sliced = bits[rem : rem + bit_length]
        raw = bytearray(np.packbits(sliced, bitorder="little").tobytes())
    # Mask trailing unused bits in final byte to 0 for clean deterministic buffers
    rem_bits = bit_length % 8
    if rem_bits != 0:
        raw[-1] &= (1 << rem_bits) - 1
    return bytes(raw)


def count_valid_bits(bitmap: bytes, length: int) -> int:
    if length == 0:
        return 0
    arr = np.frombuffer(bitmap, dtype=np.uint8)
    bits = np.unpackbits(arr, bitorder="little")[:length]
    return int(bits.sum())


def pack_bool_array(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr, dtype=np.bool_).view(np.uint8)
    if b.size == 0:
        return b""
    return np.packbits(b, bitorder="little").tobytes()


def unpack_bool_array(bitmap: bytes, length: int) -> np.ndarray:
    if length == 0:
        return np.empty((0,), dtype=np.bool_)
    arr = np.frombuffer(bitmap, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="little")[:length].astype(np.bool_)


# ---------------------------------------------------------------------------
# Import: ArrowSchema + ArrowArray -> HostArrowData
# ---------------------------------------------------------------------------

def _read_metadata_ptr(meta_ptr: int) -> Tuple[Tuple[str, str], ...]:
    if not meta_ptr:
        return ()
    (num_pairs,) = struct.unpack("<i", ctypes.string_at(meta_ptr, 4))
    pos = 4
    out: List[Tuple[str, str]] = []
    for _ in range(num_pairs):
        (klen,) = struct.unpack("<i", ctypes.string_at(meta_ptr + pos, 4))
        pos += 4
        key = ctypes.string_at(meta_ptr + pos, klen).decode("utf-8", errors="replace")
        pos += klen
        (vlen,) = struct.unpack("<i", ctypes.string_at(meta_ptr + pos, 4))
        pos += 4
        val = ctypes.string_at(meta_ptr + pos, vlen).decode("utf-8", errors="replace")
        pos += vlen
        out.append((key, val))
    return tuple(out)


def _parse_c_schema(schema: ArrowSchema) -> Tuple[ArrowField, str]:
    fmt = schema.format.decode("utf-8") if schema.format else ""
    name = schema.name.decode("utf-8", errors="replace") if schema.name else ""
    nullable = bool(schema.flags & ARROW_FLAG_NULLABLE)
    metadata = _read_metadata_ptr(schema.metadata or 0)

    children: List[ArrowField] = []
    for i in range(int(schema.n_children)):
        cf, _ = _parse_c_schema(schema.children[i].contents)
        children.append(cf)

    dict_field: Optional[ArrowField] = None
    if schema.dictionary:
        dict_field, _ = _parse_c_schema(schema.dictionary.contents)

    dtype = parse_arrow_format(fmt, children=tuple(children), dictionary_field=dict_field)
    return ArrowField(name=name, dtype=dtype, nullable=nullable, metadata=metadata), fmt


def _extract_binary_view(arr: ArrowArray, total_offset: int, length: int) -> Tuple[bytes, bytes]:
    """Decode Arrow utf8_view ('vu') / binary_view ('vz') 16-byte view structs into (offsets_i32, payload_bytes)."""
    views_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
    if length == 0 or not views_ptr:
        return np.zeros((length + 1,), dtype=np.int32).tobytes(), b""

    raw_views = ctypes.string_at(views_ptr + total_offset * 16, length * 16)
    offsets = np.empty((length + 1,), dtype=np.int32)
    offsets[0] = 0
    chunks: List[bytes] = []
    pos = 0
    for i in range(length):
        base = i * 16
        (slen,) = struct.unpack_from("<i", raw_views, base)
        if slen <= 0:
            chunks.append(b"")
        elif slen <= 12:
            chunks.append(raw_views[base + 4 : base + 4 + slen])
        else:
            buf_idx, buf_off = struct.unpack_from("<ii", raw_views, base + 8)
            data_ptr = int(arr.buffers[2 + buf_idx])
            chunks.append(ctypes.string_at(data_ptr + buf_off, slen))
        pos += max(0, slen)
        offsets[i + 1] = pos
    return offsets.tobytes(), b"".join(chunks)


def _extract_c_array(
    field: ArrowField,
    arr: ArrowArray,
    *,
    raw_format: str = "",
    extra_offset: int = 0,
    override_length: Optional[int] = None,
) -> HostArrowData:
    dtype = field.dtype
    total_offset = int(arr.offset) + int(extra_offset)
    length = int(arr.length) if override_length is None else int(override_length)

    # Buffer 0: validity bitmap (may be NULL -> all valid)
    val_ptr = arr.buffers[0] if arr.n_buffers >= 1 and arr.buffers else None
    validity_bytes: Optional[bytes] = None
    if val_ptr:
        validity_bytes = slice_bitmap(int(val_ptr), total_offset, length)
        valid_count = count_valid_bits(validity_bytes, length)
        null_count = length - valid_count
        if null_count == 0:
            # Normalize: if all bits are valid, keep validity_bytes=None for fast paths
            validity_bytes = None
    else:
        null_count = 0

    values_bytes: Optional[bytes] = None
    offsets_bytes: Optional[bytes] = None
    children: Tuple[HostArrowData, ...] = ()
    dictionary_data: Optional[HostArrowData] = None

    if dtype.is_dictionary:
        # Dictionary indices are stored as primitive integers in buffer 1
        idx_dt = dtype.index_type
        assert idx_dt is not None and idx_dt.numpy_dtype is not None
        itemsize = idx_dt.numpy_dtype.itemsize
        data_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
        if length > 0 and data_ptr:
            values_bytes = ctypes.string_at(data_ptr + total_offset * itemsize, length * itemsize)
        else:
            values_bytes = b""
        if not arr.dictionary:
            raise ValueError(f"Dictionary column {field.name!r} has NULL dictionary array")
        assert dtype.value_type is not None
        dict_field = ArrowField(name="dictionary", dtype=dtype.value_type, nullable=True)
        dictionary_data = _extract_c_array(dict_field, arr.dictionary.contents)

    elif dtype.is_boolean:
        data_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
        values_bytes = slice_bitmap(data_ptr, total_offset, length) if (length > 0 and data_ptr) else b""

    elif dtype.is_primitive:
        assert dtype.numpy_dtype is not None
        itemsize = dtype.numpy_dtype.itemsize
        data_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
        if length > 0 and data_ptr:
            values_bytes = ctypes.string_at(data_ptr + total_offset * itemsize, length * itemsize)
        else:
            values_bytes = b""

    elif raw_format in ("vu", "vz"):
        offsets_bytes, values_bytes = _extract_binary_view(arr, total_offset, length)

    elif dtype.is_varlen_bytes:
        off_dt = dtype.offset_dtype
        assert off_dt is not None
        off_itemsize = off_dt.itemsize
        off_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
        data_ptr = int(arr.buffers[2]) if arr.n_buffers >= 3 and arr.buffers[2] else 0
        if off_ptr:
            raw_off = ctypes.string_at(off_ptr + total_offset * off_itemsize, (length + 1) * off_itemsize)
            off_arr = np.frombuffer(raw_off, dtype=off_dt).copy()
            base = int(off_arr[0])
            end = int(off_arr[-1])
            if base != 0:
                off_arr -= base
            offsets_bytes = off_arr.tobytes()
            byte_len = end - base
            values_bytes = ctypes.string_at(data_ptr + base, byte_len) if (byte_len > 0 and data_ptr) else b""
        else:
            offsets_bytes = np.zeros((length + 1,), dtype=off_dt).tobytes()
            values_bytes = b""

    elif dtype.kind in ("list", "large_list"):
        off_dt = dtype.offset_dtype
        assert off_dt is not None and dtype.value_field is not None
        off_itemsize = off_dt.itemsize
        off_ptr = int(arr.buffers[1]) if arr.n_buffers >= 2 and arr.buffers[1] else 0
        if off_ptr:
            raw_off = ctypes.string_at(off_ptr + total_offset * off_itemsize, (length + 1) * off_itemsize)
            off_arr = np.frombuffer(raw_off, dtype=off_dt).copy()
            base = int(off_arr[0])
            end = int(off_arr[-1])
            if base != 0:
                off_arr -= base
            offsets_bytes = off_arr.tobytes()
            child = _extract_c_array(
                dtype.value_field,
                arr.children[0].contents,
                extra_offset=base,
                override_length=end - base,
            )
            children = (child,)
        else:
            offsets_bytes = np.zeros((length + 1,), dtype=off_dt).tobytes()
            child = _extract_c_array(dtype.value_field, arr.children[0].contents, override_length=0)
            children = (child,)

    elif dtype.kind == "fixed_size_list":
        assert dtype.list_size is not None and dtype.value_field is not None
        ls = dtype.list_size
        child = _extract_c_array(
            dtype.value_field,
            arr.children[0].contents,
            extra_offset=total_offset * ls,
            override_length=length * ls,
        )
        children = (child,)

    elif dtype.is_struct:
        child_list = []
        for i, cf in enumerate(dtype.fields):
            child_list.append(
                _extract_c_array(
                    cf,
                    arr.children[i].contents,
                    extra_offset=total_offset,
                    override_length=length,
                )
            )
        children = tuple(child_list)

    else:
        raise NotImplementedError(f"Unsupported ArrowType kind {dtype.kind!r}")

    return HostArrowData(
        field=field,
        length=length,
        null_count=null_count,
        validity_bytes=validity_bytes,
        values_bytes=values_bytes,
        offsets_bytes=offsets_bytes,
        children=children,
        dictionary=dictionary_data,
    )


def _host_data_equal(a: HostArrowData, b: HostArrowData) -> bool:
    return (
        a.field == b.field
        and a.length == b.length
        and a.null_count == b.null_count
        and a.validity_bytes == b.validity_bytes
        and a.values_bytes == b.values_bytes
        and a.offsets_bytes == b.offsets_bytes
        and len(a.children) == len(b.children)
        and all(_host_data_equal(ca, cb) for ca, cb in zip(a.children, b.children))
        and (
            (a.dictionary is None and b.dictionary is None)
            or (a.dictionary is not None and b.dictionary is not None and _host_data_equal(a.dictionary, b.dictionary))
        )
    )


def _merge_validity_chunks(chunks: List[HostArrowData]) -> tuple[Optional[bytes], int]:
    if all(c.validity_bytes is None for c in chunks):
        return None, 0
    bits = []
    for c in chunks:
        if c.length == 0:
            continue
        if c.validity_bytes is None:
            bits.append(np.ones(c.length, dtype=np.bool_))
        else:
            bits.append(unpack_bool_array(c.validity_bytes, c.length))
    if not bits:
        return None, 0
    combined = np.concatenate(bits)
    null_count = int(combined.size - int(np.count_nonzero(combined)))
    if null_count == 0:
        return None, 0
    return pack_bool_array(combined), null_count


def _merge_offsets_chunks(chunks: List[HostArrowData], off_dt: np.dtype) -> tuple[bytes, int]:
    parts = []
    running = 0
    for c in chunks:
        if c.length == 0:
            continue
        off = np.frombuffer(c.offsets_bytes or b"", dtype=off_dt).astype(off_dt, copy=True)
        if not parts:
            parts.append(off)
        else:
            parts.append((off[1:] + running).astype(off_dt, copy=True))
        running += int(off[-1] - off[0])
    if not parts:
        return np.zeros((1,), dtype=off_dt).tobytes(), 0
    return np.concatenate(parts).tobytes(), running


def _concat_host_arrow_chunks(chunks: List[HostArrowData], raw_format: str = "") -> HostArrowData:
    """Merge same-schema Arrow chunks from an `__arrow_c_stream__` into one HostArrowData."""
    if len(chunks) == 1:
        return chunks[0]
    field = chunks[0].field
    dtype = field.dtype
    total_length = sum(c.length for c in chunks)
    validity_bytes, null_count = _merge_validity_chunks(chunks)

    values_bytes: Optional[bytes] = None
    offsets_bytes: Optional[bytes] = None
    children: Tuple[HostArrowData, ...] = ()
    dictionary_data: Optional[HostArrowData] = None

    if dtype.is_dictionary:
        first_dict = chunks[0].dictionary
        assert first_dict is not None
        for c in chunks[1:]:
            if c.dictionary is None or not _host_data_equal(first_dict, c.dictionary):
                raise NotImplementedError(
                    "ArrowArrayStream chunks have differing dictionary contents; "
                    "unify/cast the dictionary before importing."
                )
        values_bytes = b"".join(c.values_bytes or b"" for c in chunks if c.length > 0)
        dictionary_data = first_dict
    elif dtype.is_boolean:
        bits = []
        for c in chunks:
            if c.length > 0:
                bits.append(unpack_bool_array(c.values_bytes or b"", c.length))
        values_bytes = pack_bool_array(np.concatenate(bits)) if bits else b""
    elif dtype.is_primitive:
        values_bytes = b"".join(c.values_bytes or b"" for c in chunks if c.length > 0)
    elif raw_format in ("vu", "vz") or dtype.is_varlen_bytes:
        off_dt = dtype.offset_dtype
        assert off_dt is not None
        offsets_bytes, _ = _merge_offsets_chunks(chunks, off_dt)
        values_bytes = b"".join(c.values_bytes or b"" for c in chunks if c.length > 0)
    elif dtype.kind in ("list", "large_list"):
        off_dt = dtype.offset_dtype
        assert off_dt is not None
        offsets_bytes, _ = _merge_offsets_chunks(chunks, off_dt)
        children = (_concat_host_arrow_chunks([c.children[0] for c in chunks]),)
    elif dtype.kind == "fixed_size_list":
        children = (_concat_host_arrow_chunks([c.children[0] for c in chunks]),)
    elif dtype.is_struct:
        children = tuple(
            _concat_host_arrow_chunks([c.children[i] for c in chunks])
            for i in range(len(dtype.fields))
        )
    else:
        raise NotImplementedError(f"Unsupported ArrowType kind {dtype.kind!r}")

    return HostArrowData(
        field=field,
        length=total_length,
        null_count=null_count,
        validity_bytes=validity_bytes,
        values_bytes=values_bytes,
        offsets_bytes=offsets_bytes,
        children=children,
        dictionary=dictionary_data,
    )


def _empty_host_arrow_data(field: ArrowField) -> HostArrowData:
    """Construct a valid length-0 HostArrowData matching ``field`` (recursive for nested/dict)."""
    dtype = field.dtype
    offsets_bytes: Optional[bytes] = None
    values_bytes: Optional[bytes] = None
    children: Tuple[HostArrowData, ...] = ()
    dictionary_data: Optional[HostArrowData] = None

    if dtype.is_dictionary:
        assert dtype.value_type is not None
        values_bytes = b""
        dictionary_data = _empty_host_arrow_data(ArrowField(name="", dtype=dtype.value_type, nullable=True))
    elif dtype.is_boolean or dtype.is_primitive:
        values_bytes = b""
    elif dtype.is_varlen_bytes:
        off_dt = dtype.offset_dtype
        assert off_dt is not None
        offsets_bytes = np.zeros((1,), dtype=off_dt).tobytes()
        values_bytes = b""
    elif dtype.kind in ("list", "large_list"):
        off_dt = dtype.offset_dtype
        assert off_dt is not None and dtype.value_field is not None
        offsets_bytes = np.zeros((1,), dtype=off_dt).tobytes()
        children = (_empty_host_arrow_data(dtype.value_field),)
    elif dtype.kind == "fixed_size_list":
        assert dtype.value_field is not None
        children = (_empty_host_arrow_data(dtype.value_field),)
    elif dtype.is_struct:
        children = tuple(_empty_host_arrow_data(cf) for cf in dtype.fields)

    return HostArrowData(
        field=field,
        length=0,
        null_count=0,
        validity_bytes=None,
        values_bytes=values_bytes,
        offsets_bytes=offsets_bytes,
        children=children,
        dictionary=dictionary_data,
    )


def _import_from_arrow_c_stream(obj: Any) -> HostArrowData:
    """Import an Arrow array from any `__arrow_c_stream__` producer (merging chunks if needed)."""
    src = obj.rechunk() if hasattr(obj, "rechunk") else obj
    stream_cap = src.__arrow_c_stream__()
    if not _PyCapsule_IsValid(stream_cap, _STREAM_CAP_NAME):
        raise ValueError("Invalid 'arrow_array_stream' PyCapsule returned by __arrow_c_stream__")
    stream_ptr = _PyCapsule_GetPointer(stream_cap, _STREAM_CAP_NAME)
    c_stream = ctypes.cast(stream_ptr, ctypes.POINTER(ArrowArrayStream)).contents
    if not c_stream.release:
        raise ValueError("ArrowArrayStream has already been released")

    get_schema = _STREAM_GET_SCHEMA_CB(c_stream.get_schema)
    get_next = _STREAM_GET_NEXT_CB(c_stream.get_next)

    c_schema = ArrowSchema()
    rc = get_schema(stream_ptr, ctypes.byref(c_schema))
    if rc != 0:
        raise RuntimeError(f"ArrowArrayStream.get_schema failed with errno={rc}")
    try:
        field, raw_fmt = _parse_c_schema(c_schema)
    finally:
        if c_schema.release:
            _RELEASE_SCHEMA_CB(c_schema.release)(ctypes.addressof(c_schema))

    chunks: List[HostArrowData] = []
    while True:
        c_arr = ArrowArray()
        rc = get_next(stream_ptr, ctypes.byref(c_arr))
        if rc != 0:
            raise RuntimeError(f"ArrowArrayStream.get_next failed with errno={rc}")
        if not c_arr.release:
            break
        try:
            chunks.append(_extract_c_array(field, c_arr, raw_format=raw_fmt))
        finally:
            if c_arr.release:
                _RELEASE_ARRAY_CB(c_arr.release)(ctypes.addressof(c_arr))

    if len(chunks) == 0:
        return _empty_host_arrow_data(field)
    return _concat_host_arrow_chunks(chunks, raw_fmt)


def import_from_arrow_c(obj: Any) -> HostArrowData:
    """Import an Arrow array from any `__arrow_c_array__` or `__arrow_c_stream__` producer."""
    if hasattr(obj, "__arrow_c_array__"):
        schema_cap, array_cap = obj.__arrow_c_array__()
        if not _PyCapsule_IsValid(schema_cap, _SCHEMA_CAP_NAME):
            raise ValueError("Invalid 'arrow_schema' PyCapsule returned by __arrow_c_array__")
        if not _PyCapsule_IsValid(array_cap, _ARRAY_CAP_NAME):
            raise ValueError("Invalid 'arrow_array' PyCapsule returned by __arrow_c_array__")

        schema_ptr = _PyCapsule_GetPointer(schema_cap, _SCHEMA_CAP_NAME)
        array_ptr = _PyCapsule_GetPointer(array_cap, _ARRAY_CAP_NAME)
        c_schema = ctypes.cast(schema_ptr, ctypes.POINTER(ArrowSchema)).contents
        c_array = ctypes.cast(array_ptr, ctypes.POINTER(ArrowArray)).contents

        field, raw_fmt = _parse_c_schema(c_schema)
        return _extract_c_array(field, c_array, raw_format=raw_fmt)

    if hasattr(obj, "__arrow_c_stream__"):
        return _import_from_arrow_c_stream(obj)

    raise TypeError(
        f"Object of type {type(obj).__name__!r} does not implement the Arrow C Data Interface "
        f"(__arrow_c_array__ or __arrow_c_stream__). Pass a PyArrow Array, Polars Series, DuckDB Arrow array, or pahoe.arrow.Column."
    )


# ---------------------------------------------------------------------------
# Export: HostArrowData -> PyCapsule pair ("arrow_schema", "arrow_array")
# ---------------------------------------------------------------------------

_LIVE_SCHEMA_EXPORTS: Dict[int, Any] = {}
_LIVE_ARRAY_EXPORTS: Dict[int, Any] = {}
_SCHEMA_CAPSULE_OWNERS: Dict[int, ArrowSchema] = {}
_ARRAY_CAPSULE_OWNERS: Dict[int, ArrowArray] = {}

_PY_INCREF = ctypes.pythonapi.Py_IncRef
_PY_INCREF.argtypes = [ctypes.py_object]
_PY_INCREF.restype = None


def _pin_callback(callback: Any) -> Any:
    """Keep a ctypes callback alive for the process lifetime.

    External Arrow consumers (PyArrow, DuckDB, Ibis, ...) can retain exported
    arrays past module teardown. Their raw C ``release`` pointers must stay
    callable even after Python clears this module's globals at interpreter
    shutdown, so the callback itself is pinned and captures its state in
    closure cells instead of relying on module globals.
    """
    _PY_INCREF(callback)
    return callback


def _make_release_schema(
    cast: Any = ctypes.cast,
    ptr_type: Any = ctypes.POINTER(ArrowSchema),
    live: Dict[int, Any] = _LIVE_SCHEMA_EXPORTS,
) -> Any:
    @_RELEASE_SCHEMA_CB
    def release_schema(ptr: int) -> None:
        if not ptr:
            return
        c_schema = cast(ptr, ptr_type).contents
        c_schema.release = None
        key = c_schema.private_data
        c_schema.private_data = None
        if key:
            live.pop(int(key), None)

    return release_schema


def _make_release_array(
    cast: Any = ctypes.cast,
    ptr_type: Any = ctypes.POINTER(ArrowArray),
    live: Dict[int, Any] = _LIVE_ARRAY_EXPORTS,
) -> Any:
    @_RELEASE_ARRAY_CB
    def release_array(ptr: int) -> None:
        if not ptr:
            return
        c_array = cast(ptr, ptr_type).contents
        c_array.release = None
        key = c_array.private_data
        c_array.private_data = None
        if key:
            live.pop(int(key), None)

    return release_array


def _make_schema_capsule_destructor(
    is_valid: Any = _PyCapsule_IsValid_Raw,
    get_pointer: Any = _PyCapsule_GetPointer_Raw,
    cap_name: bytes = _SCHEMA_CAP_NAME,
    owners: Dict[int, ArrowSchema] = _SCHEMA_CAPSULE_OWNERS,
    release_cb_type: Any = _RELEASE_SCHEMA_CB,
) -> Any:
    @_CAPSULE_DESTRUCTOR
    def schema_capsule_destructor(capsule_ptr: int) -> None:
        if is_valid(capsule_ptr, cap_name):
            ptr = get_pointer(capsule_ptr, cap_name)
            if ptr:
                c_schema = owners.pop(int(ptr), None)
                if c_schema is not None and c_schema.release:
                    fn = release_cb_type(c_schema.release)
                    fn(ptr)

    return schema_capsule_destructor


def _make_array_capsule_destructor(
    is_valid: Any = _PyCapsule_IsValid_Raw,
    get_pointer: Any = _PyCapsule_GetPointer_Raw,
    cap_name: bytes = _ARRAY_CAP_NAME,
    owners: Dict[int, ArrowArray] = _ARRAY_CAPSULE_OWNERS,
    release_cb_type: Any = _RELEASE_ARRAY_CB,
) -> Any:
    @_CAPSULE_DESTRUCTOR
    def array_capsule_destructor(capsule_ptr: int) -> None:
        if is_valid(capsule_ptr, cap_name):
            ptr = get_pointer(capsule_ptr, cap_name)
            if ptr:
                c_array = owners.pop(int(ptr), None)
                if c_array is not None and c_array.release:
                    fn = release_cb_type(c_array.release)
                    fn(ptr)

    return array_capsule_destructor


_release_schema = _pin_callback(_make_release_schema())
_release_array = _pin_callback(_make_release_array())
_schema_capsule_destructor = _pin_callback(_make_schema_capsule_destructor())
_array_capsule_destructor = _pin_callback(_make_array_capsule_destructor())

_RELEASE_SCHEMA_ADDR = ctypes.cast(_release_schema, ctypes.c_void_p).value
_RELEASE_ARRAY_ADDR = ctypes.cast(_release_array, ctypes.c_void_p).value


def _build_c_schema(field: ArrowField, keepalive: List[Any]) -> ArrowSchema:
    dtype = field.dtype
    fmt_b = ctypes.create_string_buffer(dtype.format.encode("utf-8"))
    name_b = ctypes.create_string_buffer(field.name.encode("utf-8"))
    keepalive.extend([fmt_b, name_b])

    meta_bytes = encode_arrow_metadata(field.metadata)
    meta_ptr = None
    if meta_bytes is not None:
        meta_buf = ctypes.create_string_buffer(meta_bytes, len(meta_bytes))
        keepalive.append(meta_buf)
        meta_ptr = ctypes.addressof(meta_buf)

    child_fields: Tuple[ArrowField, ...] = ()
    if dtype.is_list and dtype.value_field is not None:
        child_fields = (dtype.value_field,)
    elif dtype.is_struct:
        child_fields = dtype.fields

    n_children = len(child_fields)
    children_ptr = None
    if n_children > 0:
        child_ptrs = (ctypes.POINTER(ArrowSchema) * n_children)()
        for i, cf in enumerate(child_fields):
            cs = _build_c_schema(cf, keepalive)
            keepalive.append(cs)
            child_ptrs[i] = ctypes.pointer(cs)
        keepalive.append(child_ptrs)
        children_ptr = child_ptrs

    dict_ptr = None
    if dtype.is_dictionary:
        assert dtype.value_type is not None
        ds = _build_c_schema(ArrowField(name="", dtype=dtype.value_type, nullable=True), keepalive)
        keepalive.append(ds)
        dict_ptr = ctypes.pointer(ds)

    s = ArrowSchema()
    s.format = ctypes.cast(fmt_b, ctypes.c_char_p)
    s.name = ctypes.cast(name_b, ctypes.c_char_p)
    s.metadata = meta_ptr
    s.flags = ARROW_FLAG_NULLABLE if field.nullable else 0
    s.n_children = n_children
    s.children = children_ptr
    s.dictionary = dict_ptr
    s.release = _RELEASE_SCHEMA_ADDR
    s.private_data = None
    return s


def _bytes_to_c_ptr(data: Optional[bytes], keepalive: List[Any]) -> Optional[int]:
    if data is None:
        return None
    if len(data) == 0:
        # Non-NULL sentinel buffer for empty non-null data buffers (Arrow spec allows non-NULL or NULL)
        buf = ctypes.create_string_buffer(1)
        keepalive.append(buf)
        return ctypes.addressof(buf)
    buf = ctypes.create_string_buffer(data, len(data))
    keepalive.append(buf)
    return ctypes.addressof(buf)


def _build_c_array(data: HostArrowData, keepalive: List[Any]) -> ArrowArray:
    dtype = data.field.dtype
    val_ptr = _bytes_to_c_ptr(data.validity_bytes, keepalive)

    buf_list: List[Optional[int]]
    if dtype.is_primitive or dtype.is_dictionary:
        buf_list = [val_ptr, _bytes_to_c_ptr(data.values_bytes or b"", keepalive)]
    elif dtype.is_varlen_bytes:
        buf_list = [
            val_ptr,
            _bytes_to_c_ptr(data.offsets_bytes or b"", keepalive),
            _bytes_to_c_ptr(data.values_bytes or b"", keepalive),
        ]
    elif dtype.kind in ("list", "large_list"):
        buf_list = [val_ptr, _bytes_to_c_ptr(data.offsets_bytes or b"", keepalive)]
    elif dtype.kind in ("fixed_size_list", "struct"):
        buf_list = [val_ptr]
    else:
        raise NotImplementedError(f"Unsupported ArrowType kind {dtype.kind!r} for export")

    n_bufs = len(buf_list)
    buf_arr = (ctypes.c_void_p * n_bufs)(*(p if p is not None else 0 for p in buf_list))
    keepalive.append(buf_arr)

    n_children = len(data.children)
    children_ptr = None
    if n_children > 0:
        child_ptrs = (ctypes.POINTER(ArrowArray) * n_children)()
        for i, ch in enumerate(data.children):
            ca = _build_c_array(ch, keepalive)
            keepalive.append(ca)
            child_ptrs[i] = ctypes.pointer(ca)
        keepalive.append(child_ptrs)
        children_ptr = child_ptrs

    dict_ptr = None
    if data.dictionary is not None:
        da = _build_c_array(data.dictionary, keepalive)
        keepalive.append(da)
        dict_ptr = ctypes.pointer(da)

    a = ArrowArray()
    a.length = int(data.length)
    a.null_count = int(data.null_count)
    a.offset = 0
    a.n_buffers = n_bufs
    a.n_children = n_children
    a.buffers = buf_arr
    a.children = children_ptr
    a.dictionary = dict_ptr
    a.release = _RELEASE_ARRAY_ADDR
    a.private_data = None
    return a


def export_schema_capsule(field: ArrowField) -> Any:
    """Export an ArrowField as an `"arrow_schema"` PyCapsule."""
    keepalive: List[Any] = []
    c_schema = _build_c_schema(field, keepalive)
    key = id(keepalive)
    c_schema.private_data = ctypes.c_void_p(key)
    _LIVE_SCHEMA_EXPORTS[key] = keepalive
    ptr = ctypes.addressof(c_schema)
    _SCHEMA_CAPSULE_OWNERS[ptr] = c_schema
    return _PyCapsule_New(
        ptr, _SCHEMA_CAP_NAME, ctypes.cast(_schema_capsule_destructor, ctypes.c_void_p)
    )


def export_array_capsules(data: HostArrowData) -> Tuple[Any, Any]:
    """Export a HostArrowData as an `("arrow_schema", "arrow_array")` PyCapsule pair."""
    schema_cap = export_schema_capsule(data.field)
    keepalive: List[Any] = []
    c_array = _build_c_array(data, keepalive)
    key = id(keepalive)
    c_array.private_data = ctypes.c_void_p(key)
    _LIVE_ARRAY_EXPORTS[key] = keepalive
    ptr = ctypes.addressof(c_array)
    _ARRAY_CAPSULE_OWNERS[ptr] = c_array
    array_cap = _PyCapsule_New(
        ptr, _ARRAY_CAP_NAME, ctypes.cast(_array_capsule_destructor, ctypes.c_void_p)
    )
    return schema_cap, array_cap


# ---------------------------------------------------------------------------
# Export: ArrowField + Sequence[HostArrowData] -> "arrow_array_stream" PyCapsule
# ---------------------------------------------------------------------------

_STREAM_GET_LAST_ERROR_CB = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)
_LIVE_STREAM_EXPORTS: Dict[int, Dict[str, Any]] = {}
_STREAM_CAPSULE_OWNERS: Dict[int, ArrowArrayStream] = {}


def _make_stream_get_schema(
    cast: Any = ctypes.cast,
    stream_ptr_type: Any = ctypes.POINTER(ArrowArrayStream),
    memmove: Any = ctypes.memmove,
    addressof: Any = ctypes.addressof,
    sizeof: Any = ctypes.sizeof,
    live_streams: Dict[int, Dict[str, Any]] = _LIVE_STREAM_EXPORTS,
    live_schemas: Dict[int, Any] = _LIVE_SCHEMA_EXPORTS,
    build_schema: Any = _build_c_schema,
) -> Any:
    @_STREAM_GET_SCHEMA_CB
    def stream_get_schema(stream_ptr: int, out_ptr: int) -> int:
        if not stream_ptr or not out_ptr:
            return 22  # EINVAL
        c_stream = cast(stream_ptr, stream_ptr_type).contents
        key = c_stream.private_data
        state = live_streams.get(int(key)) if key else None
        if state is None:
            return 22
        keepalive: List[Any] = []
        cs = build_schema(state["field"], keepalive)
        sk = id(keepalive)
        cs.private_data = ctypes.c_void_p(sk)
        live_schemas[sk] = keepalive
        memmove(out_ptr, addressof(cs), sizeof(cs))
        return 0

    return stream_get_schema


def _make_stream_get_next(
    cast: Any = ctypes.cast,
    stream_ptr_type: Any = ctypes.POINTER(ArrowArrayStream),
    memmove: Any = ctypes.memmove,
    memset: Any = ctypes.memset,
    addressof: Any = ctypes.addressof,
    sizeof: Any = ctypes.sizeof,
    live_streams: Dict[int, Dict[str, Any]] = _LIVE_STREAM_EXPORTS,
    live_arrays: Dict[int, Any] = _LIVE_ARRAY_EXPORTS,
    build_array: Any = _build_c_array,
    empty_array_cls: Any = ArrowArray,
) -> Any:
    @_STREAM_GET_NEXT_CB
    def stream_get_next(stream_ptr: int, out_ptr: int) -> int:
        if not stream_ptr or not out_ptr:
            return 22  # EINVAL
        c_stream = cast(stream_ptr, stream_ptr_type).contents
        key = c_stream.private_data
        state = live_streams.get(int(key)) if key else None
        if state is None:
            return 22
        idx = state["index"]
        batches = state["batches"]
        if idx >= len(batches):
            memset(out_ptr, 0, sizeof(empty_array_cls))
            return 0
        state["index"] = idx + 1
        keepalive: List[Any] = []
        ca = build_array(batches[idx], keepalive)
        ak = id(keepalive)
        ca.private_data = ctypes.c_void_p(ak)
        live_arrays[ak] = keepalive
        memmove(out_ptr, addressof(ca), sizeof(ca))
        return 0

    return stream_get_next


def _make_stream_get_last_error() -> Any:
    @_STREAM_GET_LAST_ERROR_CB
    def stream_get_last_error(stream_ptr: int) -> Optional[bytes]:
        del stream_ptr
        return None

    return stream_get_last_error


def _make_stream_release(
    cast: Any = ctypes.cast,
    stream_ptr_type: Any = ctypes.POINTER(ArrowArrayStream),
    live_streams: Dict[int, Dict[str, Any]] = _LIVE_STREAM_EXPORTS,
) -> Any:
    @_STREAM_RELEASE_CB
    def stream_release(stream_ptr: int) -> None:
        if not stream_ptr:
            return
        c_stream = cast(stream_ptr, stream_ptr_type).contents
        c_stream.release = None
        key = c_stream.private_data
        c_stream.private_data = None
        if key:
            live_streams.pop(int(key), None)

    return stream_release


def _make_stream_capsule_destructor(
    is_valid: Any = _PyCapsule_IsValid_Raw,
    get_pointer: Any = _PyCapsule_GetPointer_Raw,
    cap_name: bytes = _STREAM_CAP_NAME,
    owners: Dict[int, ArrowArrayStream] = _STREAM_CAPSULE_OWNERS,
    release_cb_type: Any = _STREAM_RELEASE_CB,
) -> Any:
    @_CAPSULE_DESTRUCTOR
    def stream_capsule_destructor(capsule_ptr: int) -> None:
        if is_valid(capsule_ptr, cap_name):
            ptr = get_pointer(capsule_ptr, cap_name)
            if ptr:
                c_stream = owners.pop(int(ptr), None)
                if c_stream is not None and c_stream.release:
                    fn = release_cb_type(c_stream.release)
                    fn(ptr)

    return stream_capsule_destructor


_stream_get_schema = _pin_callback(_make_stream_get_schema())
_stream_get_next = _pin_callback(_make_stream_get_next())
_stream_get_last_error = _pin_callback(_make_stream_get_last_error())
_stream_release = _pin_callback(_make_stream_release())
_stream_capsule_destructor = _pin_callback(_make_stream_capsule_destructor())

_STREAM_GET_SCHEMA_ADDR = ctypes.cast(_stream_get_schema, ctypes.c_void_p).value
_STREAM_GET_NEXT_ADDR = ctypes.cast(_stream_get_next, ctypes.c_void_p).value
_STREAM_GET_LAST_ERROR_ADDR = ctypes.cast(_stream_get_last_error, ctypes.c_void_p).value
_STREAM_RELEASE_ADDR = ctypes.cast(_stream_release, ctypes.c_void_p).value


def export_stream_capsule(field: ArrowField, batches: Sequence[HostArrowData]) -> Any:
    """Export an Arrow schema + sequence of record-batch HostArrowData as an ``arrow_array_stream`` PyCapsule."""
    state: Dict[str, Any] = {
        "field": field,
        "batches": tuple(batches),
        "index": 0,
    }
    key = id(state)
    _LIVE_STREAM_EXPORTS[key] = state
    c_stream = ArrowArrayStream()
    c_stream.get_schema = _STREAM_GET_SCHEMA_ADDR
    c_stream.get_next = _STREAM_GET_NEXT_ADDR
    c_stream.get_last_error = _STREAM_GET_LAST_ERROR_ADDR
    c_stream.release = _STREAM_RELEASE_ADDR
    c_stream.private_data = ctypes.c_void_p(key)
    ptr = ctypes.addressof(c_stream)
    _STREAM_CAPSULE_OWNERS[ptr] = c_stream
    return _PyCapsule_New(
        ptr, _STREAM_CAP_NAME, ctypes.cast(_stream_capsule_destructor, ctypes.c_void_p)
    )

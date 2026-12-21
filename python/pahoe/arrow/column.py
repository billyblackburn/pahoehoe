"""GPU-resident Arrow-layout Column for pahoehoe.

Represents any Arrow array as typed Vulkan buffers `(values, validity, offsets)`
plus recursive `children` (for list / fixed_size_list / struct) and `dictionary`
(for dictionary-encoded columns), preserving `ArrowField` metadata (such as
GeoArrow CRS/PROJJSON or units) verbatim.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ..array import default_device
from ..runtime import Buffer, Device
from .cdata import (
    HostArrowData,
    count_valid_bits,
    export_array_capsules,
    export_schema_capsule,
    import_from_arrow_c,
    nbytes_for_bits,
    pack_bool_array,
    unpack_bool_array,
)
from .schema import (
    ArrowField,
    ArrowType,
    arrow_type_from_numpy,
)


def _pad_to_u32_words(data: bytes) -> bytes:
    """Pad raw bytes to a multiple of 4 bytes (minimum 4 bytes) for Vulkan uint32 SSBO binding."""
    n = len(data)
    target = max(4, ((n + 3) // 4) * 4)
    if n == target:
        return data
    return data + bytes(target - n)


class Column:
    """Arrow-compatible columnar array backed by Vulkan `pahoe.Buffer`s."""

    def __init__(
        self,
        field: ArrowField,
        length: int,
        *,
        device: Device,
        null_count: int = 0,
        validity: Optional[Buffer] = None,
        values: Optional[Buffer] = None,
        offsets: Optional[Buffer] = None,
        values_nbytes: int = 0,
        children: Tuple["Column", ...] = (),
        dictionary: Optional["Column"] = None,
    ):
        self.field = field
        self.length = int(length)
        self.device = device
        self._null_count = int(null_count)
        self.validity = validity  # uint32-padded LSB validity bitmap Buffer, or None if all valid
        self.values = values      # typed values Buffer (or uint8/uint32 bytes for bool/utf8/binary)
        self.offsets = offsets    # int32 or int64 Buffer of length (length + 1)
        self._values_nbytes = int(values_nbytes)
        self.children = tuple(children)
        self.dictionary = dictionary

    @property
    def dtype(self) -> ArrowType:
        return self.field.dtype

    @property
    def name(self) -> str:
        return self.field.name

    @property
    def metadata(self) -> Dict[str, str]:
        return self.field.metadata_dict()

    @property
    def null_count(self) -> int:
        if self._null_count < 0:
            self._null_count = _count_nulls_from_gpu_bitmap(self.validity, self.length)
        return self._null_count

    @property
    def has_nulls(self) -> bool:
        if self.validity is None:
            return False
        return self.null_count > 0

    def __len__(self) -> int:
        return self.length

    def _dummy_u32(self) -> Buffer:
        """Return a tiny 4-byte placeholder uint32 buffer for optional validity bindings."""
        dummy = getattr(self.device, "_arrow_dummy_u32", None)
        if dummy is None or not dummy._ptr:
            dummy = self.device.from_numpy(np.zeros((1,), dtype=np.uint32))
            self.device._arrow_dummy_u32 = dummy
        return dummy

    # ------------------------------------------------------------------
    # Constructors: Arrow C Data Interface, NumPy, HostArrowData
    # ------------------------------------------------------------------

    @classmethod
    def _from_host_data(cls, data: HostArrowData, device: Device) -> "Column":
        dtype = data.field.dtype
        length = data.length

        validity_buf: Optional[Buffer] = None
        if data.validity_bytes is not None:
            padded = _pad_to_u32_words(data.validity_bytes)
            arr_u32 = np.frombuffer(padded, dtype=np.uint32)
            validity_buf = device.from_numpy(arr_u32)

        values_buf: Optional[Buffer] = None
        offsets_buf: Optional[Buffer] = None
        values_nbytes = 0

        if dtype.is_dictionary:
            idx_dt = dtype.index_type
            assert idx_dt is not None and idx_dt.numpy_dtype is not None
            raw = data.values_bytes or b""
            values_nbytes = len(raw)
            if length > 0:
                arr = np.frombuffer(raw, dtype=idx_dt.numpy_dtype)
                values_buf = device.from_numpy(arr)
            else:
                values_buf = device.from_numpy(np.zeros((1,), dtype=idx_dt.numpy_dtype))

        elif dtype.is_boolean:
            raw = data.values_bytes or b""
            values_nbytes = nbytes_for_bits(length)
            padded = _pad_to_u32_words(raw[:values_nbytes])
            values_buf = device.from_numpy(np.frombuffer(padded, dtype=np.uint32))

        elif dtype.is_primitive:
            assert dtype.numpy_dtype is not None
            raw = data.values_bytes or b""
            values_nbytes = len(raw)
            if length > 0:
                arr = np.frombuffer(raw, dtype=dtype.numpy_dtype)
                values_buf = device.from_numpy(arr)
            else:
                values_buf = device.from_numpy(np.zeros((1,), dtype=dtype.numpy_dtype))

        elif dtype.is_varlen_bytes:
            off_dt = dtype.offset_dtype
            assert off_dt is not None
            off_arr = np.frombuffer(data.offsets_bytes or b"", dtype=off_dt)
            offsets_buf = device.from_numpy(off_arr)
            raw = data.values_bytes or b""
            values_nbytes = len(raw)
            padded = _pad_to_u32_words(raw)
            values_buf = device.from_numpy(np.frombuffer(padded, dtype=np.uint32))

        elif dtype.kind in ("list", "large_list"):
            off_dt = dtype.offset_dtype
            assert off_dt is not None
            off_arr = np.frombuffer(data.offsets_bytes or b"", dtype=off_dt)
            offsets_buf = device.from_numpy(off_arr)

        elif dtype.kind in ("fixed_size_list", "struct"):
            pass

        else:
            raise NotImplementedError(f"Unsupported ArrowType kind {dtype.kind!r}")

        children = tuple(cls._from_host_data(ch, device) for ch in data.children)
        dict_col = cls._from_host_data(data.dictionary, device) if data.dictionary is not None else None

        return cls(
            field=data.field,
            length=length,
            device=device,
            null_count=data.null_count,
            validity=validity_buf,
            values=values_buf,
            offsets=offsets_buf,
            values_nbytes=values_nbytes,
            children=children,
            dictionary=dict_col,
        )

    @classmethod
    def from_arrow(cls, obj: Any, *, device: Optional[Device] = None) -> "Column":
        """Import any Arrow C Data Interface array (PyArrow Array, Polars Series, DuckDB, etc.)."""
        dev = device or default_device()
        if isinstance(obj, Column):
            if obj.device is dev:
                return obj
            return cls._from_host_data(obj._to_host_data(), dev)
        host = import_from_arrow_c(obj)
        return cls._from_host_data(host, dev)

    @classmethod
    def from_pandas(cls, series: Any, *, name: Optional[str] = None, device: Optional[Device] = None) -> "Column":
        """Import a `pandas.Series` into a GPU `Column` (prefers Arrow when real pandas + pyarrow exist)."""
        dev = device or default_device()
        col_name = name if name is not None else (getattr(series, "name", None) or "")
        import sys

        pd_mod = sys.modules.get("pandas")
        if pd_mod is not None and hasattr(pd_mod, "__version__"):
            try:
                import pyarrow as pa

                pa_arr = pa.array(series, from_pandas=True)
                col = cls.from_arrow(pa_arr, device=dev)
                if col_name and col.name != col_name:
                    col.field = ArrowField(
                        name=str(col_name),
                        dtype=col.field.dtype,
                        nullable=col.field.nullable,
                        metadata=col.field.metadata,
                    )
                return col
            except (ImportError, AttributeError, TypeError):
                pass

        raw_vals = series.to_numpy() if hasattr(series, "to_numpy") else series
        arr = np.asarray(raw_vals)
        if arr.dtype == object:
            # Handle Python lists/object Series containing None (e.g. nullable float/int/bool stubs)
            non_null = [v for v in arr.tolist() if v is not None]
            if not non_null:
                return cls.from_numpy(
                    np.zeros((arr.size,), dtype=np.float64),
                    validity=np.zeros((arr.size,), dtype=np.bool_),
                    name=str(col_name),
                    device=dev,
                )
            if all(isinstance(v, bool) for v in non_null):
                dt = np.bool_
                fill = False
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
                dt = np.int64
                fill = 0
            else:
                dt = np.float64
                fill = 0.0
            vals = np.array([fill if v is None else v for v in arr.tolist()], dtype=dt)
            valid = np.array([v is not None for v in arr.tolist()], dtype=np.bool_)
            return cls.from_numpy(vals, validity=valid, name=str(col_name), device=dev)
        return cls.from_numpy(arr, name=str(col_name), device=dev)

    @classmethod
    def from_numpy(
        cls,
        values: np.ndarray,
        *,
        validity: Optional[np.ndarray] = None,
        name: str = "",
        metadata: Optional[Mapping[str, str]] = None,
        device: Optional[Device] = None,
    ) -> "Column":
        """Create a primitive or boolean Column from a 1D NumPy array and optional bool validity mask."""
        dev = device or default_device()
        arr = np.ascontiguousarray(values)
        if arr.ndim != 1:
            raise ValueError(f"Column.from_numpy expects a 1D array, got shape {arr.shape}")
        dtype = arrow_type_from_numpy(arr.dtype)
        length = int(arr.shape[0])

        val_bytes: Optional[bytes] = None
        null_count = 0
        if validity is not None:
            v_arr = np.ascontiguousarray(validity, dtype=np.bool_)
            if v_arr.shape != (length,):
                raise ValueError(f"validity shape {v_arr.shape} does not match values length {length}")
            null_count = int((~v_arr).sum())
            if null_count > 0:
                val_bytes = pack_bool_array(v_arr)

        if dtype.is_boolean:
            raw_values = pack_bool_array(arr)
        else:
            raw_values = arr.tobytes()

        fld = ArrowField.make(name, dtype, nullable=True, metadata=metadata)
        host = HostArrowData(
            field=fld,
            length=length,
            null_count=null_count,
            validity_bytes=val_bytes,
            values_bytes=raw_values,
            offsets_bytes=None,
        )
        return cls._from_host_data(host, dev)

    # ------------------------------------------------------------------
    # Export: Arrow C Data Interface PyCapsules + convenience converters
    # ------------------------------------------------------------------

    def _to_host_data(self) -> HostArrowData:
        dtype = self.dtype
        val_nbytes = nbytes_for_bits(self.length)
        validity_bytes: Optional[bytes] = None
        if self.validity is not None and self._null_count != 0:
            validity_bytes = self.validity.to_bytes(val_nbytes)

        values_bytes: Optional[bytes] = None
        offsets_bytes: Optional[bytes] = None

        if dtype.is_dictionary:
            if self.values is not None and self.length > 0:
                values_bytes = self.values.to_bytes(self._values_nbytes)
            else:
                values_bytes = b""
        elif dtype.is_boolean:
            nb = nbytes_for_bits(self.length)
            values_bytes = self.values.to_bytes(nb) if (self.values is not None and nb > 0) else b""
        elif dtype.is_primitive:
            assert dtype.numpy_dtype is not None
            nb = self.length * dtype.numpy_dtype.itemsize
            values_bytes = self.values.to_bytes(nb) if (self.values is not None and nb > 0) else b""
        elif dtype.is_varlen_bytes:
            assert dtype.offset_dtype is not None
            off_nb = (self.length + 1) * dtype.offset_dtype.itemsize
            offsets_bytes = self.offsets.to_bytes(off_nb) if self.offsets is not None else b""
            values_bytes = (
                self.values.to_bytes(self._values_nbytes)
                if (self.values is not None and self._values_nbytes > 0)
                else b""
            )
        elif dtype.kind in ("list", "large_list"):
            assert dtype.offset_dtype is not None
            off_nb = (self.length + 1) * dtype.offset_dtype.itemsize
            offsets_bytes = self.offsets.to_bytes(off_nb) if self.offsets is not None else b""
        elif dtype.kind in ("fixed_size_list", "struct"):
            pass

        children_host = tuple(ch._to_host_data() for ch in self.children)
        dict_host = self.dictionary._to_host_data() if self.dictionary is not None else None

        return HostArrowData(
            field=self.field,
            length=self.length,
            null_count=self._null_count if validity_bytes is not None else 0,
            validity_bytes=validity_bytes,
            values_bytes=values_bytes,
            offsets_bytes=offsets_bytes,
            children=children_host,
            dictionary=dict_host,
        )

    def __arrow_c_schema__(self) -> Any:
        return export_schema_capsule(self.field)

    def __arrow_c_array__(self, requested_schema: Any = None) -> Tuple[Any, Any]:
        if requested_schema is not None:
            raise NotImplementedError("requested_schema casting is not supported; cast explicitly instead")
        return export_array_capsules(self._to_host_data())

    def to_pyarrow(self) -> Any:
        import pyarrow as pa
        return _host_to_pyarrow(self._to_host_data(), pa)

    def to_polars(self, name: Optional[str] = None) -> Any:
        import polars as pl
        s = pl.from_arrow(self)
        if name is not None:
            s = s.rename(name)
        elif self.name:
            s = s.rename(self.name)
        return s

    def to_pandas(self, name: Optional[str] = None) -> Any:
        """Export this Column as a `pandas.Series` (preserves nulls and optional name)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_pandas() requires optional dependency 'pandas'. Install with: pip install pandas"
            ) from exc
        col_name = name if name is not None else (self.name or None)
        if hasattr(pd, "__version__"):
            try:
                s = self.to_pyarrow().to_pandas()
                if col_name is not None and hasattr(s, "rename"):
                    s = s.rename(col_name)
                return s
            except (ImportError, AttributeError, TypeError):
                pass
        return pd.Series(self.to_list(), name=col_name)

    def to_numpy(self, *, zero_copy_only: bool = False) -> np.ndarray:
        """Download primitive/bool values to a 1D NumPy array (raises if nulls exist)."""
        if zero_copy_only:
            raise ValueError("GPU Column cannot be exported zero-copy to host NumPy; download copies to host")
        if self.has_nulls:
            raise ValueError(
                f"Column {self.name!r} ({self.dtype}) has {self.null_count} nulls; "
                f"call fill_null(...) or to_pyarrow()/to_list() instead of to_numpy()."
            )
        if self.dtype.is_boolean:
            nb = nbytes_for_bits(self.length)
            raw = self.values.to_bytes(nb) if (self.values is not None and nb > 0) else b""
            return unpack_bool_array(raw, self.length)
        if self.dtype.is_primitive:
            assert self.dtype.numpy_dtype is not None
            if self.length == 0:
                return np.empty((0,), dtype=self.dtype.numpy_dtype)
            assert self.values is not None
            return self.values.to_numpy()[: self.length].copy()
        raise TypeError(f"to_numpy() is only defined for primitive/bool Columns, got {self.dtype}")

    def to_list(self) -> list[Any]:
        """Download to a Python list with `None` for null entries."""
        host = self._to_host_data()
        return _host_to_pylist(host)

    # ------------------------------------------------------------------
    # Structured introspection (agent-friendly)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": str(self.dtype),
            "format": self.dtype.format,
            "length": self.length,
            "null_count": self.null_count,
            "nullable": self.field.nullable,
            "metadata": self.metadata,
            "device": self.device.name,
            "has_validity_buffer": self.validity is not None,
            "has_offsets_buffer": self.offsets is not None,
            "children": [c.to_dict() for c in self.children],
            "dictionary": self.dictionary.to_dict() if self.dictionary is not None else None,
        }

    def describe(self) -> str:
        meta = f" meta={self.metadata}" if self.metadata else ""
        label = f"{self.name}: " if self.name else ""
        return f"Column({label}{self.dtype}, len={self.length}, nulls={self.null_count}{meta})"

    def __repr__(self) -> str:
        return self.describe()

    # ------------------------------------------------------------------
    # Operator overloads delegating to pahoe.arrow.ops
    # ------------------------------------------------------------------

    def __add__(self, other: "Column") -> "Column":
        from . import ops
        return ops.add(self, other)

    def __sub__(self, other: "Column") -> "Column":
        from . import ops
        return ops.sub(self, other)

    def __mul__(self, other: "Column") -> "Column":
        from . import ops
        return ops.mul(self, other)

    def __truediv__(self, other: "Column") -> "Column":
        from . import ops
        return ops.div(self, other)

    def __floordiv__(self, other: "Column") -> "Column":
        from . import ops
        return ops.floor_div(self, other)

    def __and__(self, other: "Column") -> "Column":
        from . import ops
        return ops.kleene_and(self, other)

    def __or__(self, other: "Column") -> "Column":
        from . import ops
        return ops.kleene_or(self, other)

    def __invert__(self) -> "Column":
        from . import ops
        return ops.kleene_not(self)

    def is_null(self) -> "Column":
        from . import ops
        return ops.is_null(self)

    def is_not_null(self) -> "Column":
        from . import ops
        return ops.is_not_null(self)

    def fill_null(self, value: Any) -> "Column":
        from . import ops
        return ops.fill_null(self, value)

    def sum(self) -> Any:
        from . import ops
        return ops.sum(self)

    def min(self) -> Any:
        from . import ops
        return ops.min(self)

    def max(self) -> Any:
        from . import ops
        return ops.max(self)

    def mean(self) -> Any:
        from . import ops
        return ops.mean(self)

    def count(self) -> int:
        from . import ops
        return ops.count(self)


def _arrow_type_to_pyarrow(dtype: ArrowType, pa: Any) -> Any:
    """Convert an internal ArrowType to a native PyArrow DataType."""
    if dtype.is_primitive:
        if dtype.kind == "timestamp":
            return pa.timestamp(dtype.unit, tz=dtype.tz)
        factories = {
            "bool": pa.bool_,
            "int8": pa.int8,
            "uint8": pa.uint8,
            "int16": pa.int16,
            "uint16": pa.uint16,
            "int32": pa.int32,
            "uint32": pa.uint32,
            "int64": pa.int64,
            "uint64": pa.uint64,
            "float32": pa.float32,
            "float64": pa.float64,
            "date32": pa.date32,
            "date64": pa.date64,
        }
        if dtype.name not in factories:
            raise NotImplementedError(f"to_pyarrow() unsupported Arrow type {dtype.name!r}")
        return factories[dtype.name]()
    if dtype.is_string:
        return pa.large_string() if dtype.kind == "large_utf8" else pa.string()
    if dtype.is_binary:
        return pa.large_binary() if dtype.kind == "large_binary" else pa.binary()
    if dtype.kind == "list":
        return pa.list_(_arrow_field_to_pyarrow(dtype.value_field, pa))
    if dtype.kind == "large_list":
        return pa.large_list(_arrow_field_to_pyarrow(dtype.value_field, pa))
    if dtype.kind == "fixed_size_list":
        return pa.list_(_arrow_field_to_pyarrow(dtype.value_field, pa), dtype.list_size)
    if dtype.is_struct:
        return pa.struct([_arrow_field_to_pyarrow(f, pa) for f in dtype.fields])
    if dtype.is_dictionary:
        return pa.dictionary(
            _arrow_type_to_pyarrow(dtype.index_type, pa),
            _arrow_type_to_pyarrow(dtype.value_type, pa),
        )
    raise NotImplementedError(f"to_pyarrow() unsupported Arrow type {dtype.name!r}")


def _arrow_field_to_pyarrow(field: ArrowField, pa: Any) -> Any:
    return pa.field(field.name, _arrow_type_to_pyarrow(field.dtype, pa), nullable=field.nullable)


def _host_to_pyarrow(host: HostArrowData, pa: Any) -> Any:
    """Build a PyArrow-owned Array from decoded host buffers (no ctypes callbacks).

    ``pa.array(Column)`` goes through the Arrow C Data Interface and leaves PyArrow
    holding a foreign buffer whose release callback is a Python/ctypes function. If an
    external engine (DuckDB/Ibis, Polars, ...) retains that array until interpreter
    shutdown, the callback can run after Python has begun finalizing. Constructing the
    PyArrow buffers directly makes the result self-owned and safe to retain anywhere.
    """
    dtype = host.field.dtype
    n = host.length
    pa_type = _arrow_type_to_pyarrow(dtype, pa)
    validity = pa.py_buffer(host.validity_bytes) if host.validity_bytes is not None else None
    null_count = 0 if host.validity_bytes is None else n - count_valid_bits(host.validity_bytes, n)

    def _buffer(data: Optional[bytes]) -> Any:
        return pa.py_buffer(data or b"")

    if dtype.is_boolean or dtype.is_primitive:
        return pa.Array.from_buffers(
            pa_type, n, [validity, _buffer(host.values_bytes)], null_count=null_count
        )
    if dtype.is_varlen_bytes:
        return pa.Array.from_buffers(
            pa_type,
            n,
            [validity, _buffer(host.offsets_bytes), _buffer(host.values_bytes)],
            null_count=null_count,
        )
    if dtype.kind in ("list", "large_list"):
        child = _host_to_pyarrow(host.children[0], pa)
        return pa.Array.from_buffers(
            pa_type, n, [validity, _buffer(host.offsets_bytes)], null_count=null_count, children=[child]
        )
    if dtype.kind == "fixed_size_list":
        child = _host_to_pyarrow(host.children[0], pa)
        return pa.Array.from_buffers(
            pa_type, n, [validity], null_count=null_count, children=[child]
        )
    if dtype.is_struct:
        children = [_host_to_pyarrow(ch, pa) for ch in host.children]
        return pa.Array.from_buffers(
            pa_type, n, [validity], null_count=null_count, children=children
        )
    if dtype.is_dictionary:
        assert host.dictionary is not None
        indices_type = _arrow_type_to_pyarrow(dtype.index_type, pa)
        indices = pa.Array.from_buffers(
            indices_type, n, [validity, _buffer(host.values_bytes)], null_count=null_count
        )
        dictionary = _host_to_pyarrow(host.dictionary, pa)
        return pa.DictionaryArray.from_arrays(indices, dictionary)
    raise NotImplementedError(f"to_pyarrow() not implemented for {dtype}")


def _host_to_pylist(host: HostArrowData) -> list[Any]:
    dtype = host.field.dtype
    n = host.length
    valid = (
        unpack_bool_array(host.validity_bytes, n)
        if host.validity_bytes is not None
        else np.ones((n,), dtype=np.bool_)
    )

    if dtype.is_boolean:
        vals = unpack_bool_array(host.values_bytes or b"", n)
        return [bool(vals[i]) if valid[i] else None for i in range(n)]

    if dtype.is_primitive:
        assert dtype.numpy_dtype is not None
        vals = np.frombuffer(host.values_bytes or b"", dtype=dtype.numpy_dtype)[:n]
        return [vals[i].item() if valid[i] else None for i in range(n)]

    if dtype.is_varlen_bytes:
        assert dtype.offset_dtype is not None
        offs = np.frombuffer(host.offsets_bytes or b"", dtype=dtype.offset_dtype)
        raw = host.values_bytes or b""
        out = []
        for i in range(n):
            if not valid[i]:
                out.append(None)
            else:
                chunk = raw[int(offs[i]) : int(offs[i + 1])]
                out.append(chunk.decode("utf-8") if dtype.is_string else bytes(chunk))
        return out

    if dtype.kind in ("list", "large_list"):
        assert dtype.offset_dtype is not None
        offs = np.frombuffer(host.offsets_bytes or b"", dtype=dtype.offset_dtype)
        child_list = _host_to_pylist(host.children[0])
        return [
            child_list[int(offs[i]) : int(offs[i + 1])] if valid[i] else None
            for i in range(n)
        ]

    if dtype.kind == "fixed_size_list":
        assert dtype.list_size is not None
        ls = dtype.list_size
        child_list = _host_to_pylist(host.children[0])
        return [child_list[i * ls : (i + 1) * ls] if valid[i] else None for i in range(n)]

    if dtype.is_struct:
        child_lists = [_host_to_pylist(ch) for ch in host.children]
        names = [f.name for f in dtype.fields]
        return [
            {names[j]: child_lists[j][i] for j in range(len(names))} if valid[i] else None
            for i in range(n)
        ]

    if dtype.is_dictionary:
        assert dtype.index_type is not None and dtype.index_type.numpy_dtype is not None
        assert host.dictionary is not None
        idxs = np.frombuffer(host.values_bytes or b"", dtype=dtype.index_type.numpy_dtype)[:n]
        dict_vals = _host_to_pylist(host.dictionary)
        return [dict_vals[int(idxs[i])] if valid[i] else None for i in range(n)]

    raise NotImplementedError(f"to_list() not implemented for {dtype}")


def _count_nulls_from_gpu_bitmap(buf: Optional[Buffer], length: int) -> int:
    if buf is None or length == 0:
        return 0
    raw = buf.to_bytes(nbytes_for_bits(length))
    return length - count_valid_bits(raw, length)


def _check_same_device_len(a: Column, b: Column, op_name: str) -> None:
    if a.device is not b.device:
        raise ValueError(f"{op_name}: columns belong to different Vulkan Devices")
    if a.length != b.length:
        raise ValueError(f"{op_name}: length mismatch ({a.length} vs {b.length})")


def _check_matching_dtype(a: Column, b: Column, op_name: str) -> None:
    if a.dtype != b.dtype:
        raise TypeError(
            f"{op_name}: strict Arrow dtype mismatch ({a.dtype} vs {b.dtype}). "
            f"pahoehoe does not silently cast Arrow columns."
        )
    if a.field.extension_name != b.field.extension_name or a.field.extension_metadata != b.field.extension_metadata:
        raise ValueError(
            f"{op_name}: extension metadata mismatch "
            f"({a.field.extension_name!r}/{a.field.extension_metadata!r} vs "
            f"{b.field.extension_name!r}/{b.field.extension_metadata!r}). "
            f"CRS/unit metadata is never silently dropped or transformed."
        )

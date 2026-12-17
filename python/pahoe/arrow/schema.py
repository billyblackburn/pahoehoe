"""Arrow data type and field metadata model for pahoehoe.

Implements the Arrow C Data Interface format strings and metadata encoding
without requiring PyArrow at runtime. Preserves extension metadata (e.g.
GeoArrow CRS/PROJJSON, units) verbatim — never silently strips or transforms it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

# ArrowSchema.flags bitmask (per Arrow C Data Interface spec)
ARROW_FLAG_DICTIONARY_ORDERED = 1
ARROW_FLAG_NULLABLE = 2
ARROW_FLAG_MAP_KEYS_SORTED = 4

# Primitive format string -> (name, numpy dtype, bit width)
_PRIMITIVE_FORMATS: Dict[str, Tuple[str, np.dtype, int]] = {
    "b": ("bool", np.dtype(np.bool_), 1),
    "c": ("int8", np.dtype(np.int8), 8),
    "C": ("uint8", np.dtype(np.uint8), 8),
    "s": ("int16", np.dtype(np.int16), 16),
    "S": ("uint16", np.dtype(np.uint16), 16),
    "i": ("int32", np.dtype(np.int32), 32),
    "I": ("uint32", np.dtype(np.uint32), 32),
    "l": ("int64", np.dtype(np.int64), 64),
    "L": ("uint64", np.dtype(np.uint64), 64),
    "f": ("float32", np.dtype(np.float32), 32),
    "g": ("float64", np.dtype(np.float64), 64),
    "tdD": ("date32", np.dtype(np.int32), 32),
    "tdm": ("date64", np.dtype(np.int64), 64),
}

_TS_UNITS = {"s": "s", "m": "ms", "u": "us", "n": "ns"}
_TS_UNIT_TO_CODE = {v: k for k, v in _TS_UNITS.items()}


@dataclass(frozen=True)
class ArrowType:
    """Immutable Arrow logical/physical data type."""

    kind: str  # primitive | timestamp | utf8 | large_utf8 | binary | large_binary | list | large_list | fixed_size_list | struct | dictionary
    format: str  # Arrow C Data Interface format string (index format for dictionary)
    name: str  # Human-readable name (e.g. 'float64', 'timestamp[us, tz=UTC]', 'list<float32>')
    # Optional type parameters
    numpy_dtype: Optional[np.dtype] = None
    bit_width: int = 0
    unit: Optional[str] = None
    tz: Optional[str] = None
    list_size: Optional[int] = None
    value_field: Optional["ArrowField"] = None
    fields: Tuple["ArrowField", ...] = ()
    index_type: Optional["ArrowType"] = None
    value_type: Optional["ArrowType"] = None

    @property
    def is_primitive(self) -> bool:
        return self.kind in ("primitive", "timestamp")

    @property
    def is_numeric(self) -> bool:
        return self.kind == "primitive" and self.name in (
            "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
            "float32", "float64",
        )

    @property
    def is_boolean(self) -> bool:
        return self.kind == "primitive" and self.name == "bool"

    @property
    def is_string(self) -> bool:
        return self.kind in ("utf8", "large_utf8")

    @property
    def is_binary(self) -> bool:
        return self.kind in ("binary", "large_binary")

    @property
    def is_varlen_bytes(self) -> bool:
        return self.kind in ("utf8", "large_utf8", "binary", "large_binary")

    @property
    def is_list(self) -> bool:
        return self.kind in ("list", "large_list", "fixed_size_list")

    @property
    def is_struct(self) -> bool:
        return self.kind == "struct"

    @property
    def is_dictionary(self) -> bool:
        return self.kind == "dictionary"

    @property
    def offset_dtype(self) -> Optional[np.dtype]:
        if self.kind in ("utf8", "binary", "list"):
            return np.dtype(np.int32)
        if self.kind in ("large_utf8", "large_binary", "large_list"):
            return np.dtype(np.int64)
        return None

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class ArrowField:
    """Arrow schema field: name, ArrowType, nullability, and verbatim metadata."""

    name: str
    dtype: ArrowType
    nullable: bool = True
    metadata: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)

    @classmethod
    def make(
        cls,
        name: str,
        dtype: ArrowType,
        *,
        nullable: bool = True,
        metadata: Optional[Mapping[str, str]] = None,
    ) -> "ArrowField":
        items = tuple((str(k), str(v)) for k, v in (metadata or {}).items())
        return cls(name=str(name), dtype=dtype, nullable=bool(nullable), metadata=items)

    def metadata_dict(self) -> Dict[str, str]:
        return dict(self.metadata)

    @property
    def extension_name(self) -> Optional[str]:
        for k, v in self.metadata:
            if k == "ARROW:extension:name":
                return v
        return None

    @property
    def extension_metadata(self) -> Optional[str]:
        for k, v in self.metadata:
            if k == "ARROW:extension:metadata":
                return v
        return None


# Canonical primitive singleton constructors
bool_ = ArrowType("primitive", "b", "bool", numpy_dtype=np.dtype(np.bool_), bit_width=1)
int8 = ArrowType("primitive", "c", "int8", numpy_dtype=np.dtype(np.int8), bit_width=8)
uint8 = ArrowType("primitive", "C", "uint8", numpy_dtype=np.dtype(np.uint8), bit_width=8)
int16 = ArrowType("primitive", "s", "int16", numpy_dtype=np.dtype(np.int16), bit_width=16)
uint16 = ArrowType("primitive", "S", "uint16", numpy_dtype=np.dtype(np.uint16), bit_width=16)
int32 = ArrowType("primitive", "i", "int32", numpy_dtype=np.dtype(np.int32), bit_width=32)
uint32 = ArrowType("primitive", "I", "uint32", numpy_dtype=np.dtype(np.uint32), bit_width=32)
int64 = ArrowType("primitive", "l", "int64", numpy_dtype=np.dtype(np.int64), bit_width=64)
uint64 = ArrowType("primitive", "L", "uint64", numpy_dtype=np.dtype(np.uint64), bit_width=64)
float32 = ArrowType("primitive", "f", "float32", numpy_dtype=np.dtype(np.float32), bit_width=32)
float64 = ArrowType("primitive", "g", "float64", numpy_dtype=np.dtype(np.float64), bit_width=64)
date32 = ArrowType("primitive", "tdD", "date32", numpy_dtype=np.dtype(np.int32), bit_width=32)
date64 = ArrowType("primitive", "tdm", "date64", numpy_dtype=np.dtype(np.int64), bit_width=64)
utf8 = ArrowType("utf8", "u", "utf8")
large_utf8 = ArrowType("large_utf8", "U", "large_utf8")
binary = ArrowType("binary", "z", "binary")
large_binary = ArrowType("large_binary", "Z", "large_binary")


def timestamp(unit: str = "us", tz: Optional[str] = None) -> ArrowType:
    if unit not in _TS_UNIT_TO_CODE:
        raise ValueError(f"Unsupported timestamp unit {unit!r}; expected one of {tuple(_TS_UNIT_TO_CODE)}")
    code = _TS_UNIT_TO_CODE[unit]
    tz_str = tz or ""
    fmt = f"ts{code}:{tz_str}"
    label = f"timestamp[{unit}, tz={tz}]" if tz else f"timestamp[{unit}]"
    return ArrowType(
        kind="timestamp",
        format=fmt,
        name=label,
        numpy_dtype=np.dtype(np.int64),
        bit_width=64,
        unit=unit,
        tz=tz if tz else None,
    )


def list_(value_type: ArrowType, *, item_name: str = "item", nullable: bool = True) -> ArrowType:
    vf = ArrowField(name=item_name, dtype=value_type, nullable=nullable)
    return ArrowType(kind="list", format="+l", name=f"list<{value_type.name}>", value_field=vf)


def large_list(value_type: ArrowType, *, item_name: str = "item", nullable: bool = True) -> ArrowType:
    vf = ArrowField(name=item_name, dtype=value_type, nullable=nullable)
    return ArrowType(kind="large_list", format="+L", name=f"large_list<{value_type.name}>", value_field=vf)


def fixed_size_list(
    value_type: ArrowType,
    list_size: int,
    *,
    item_name: str = "item",
    nullable: bool = True,
) -> ArrowType:
    if list_size <= 0:
        raise ValueError(f"fixed_size_list requires list_size > 0, got {list_size}")
    vf = ArrowField(name=item_name, dtype=value_type, nullable=nullable)
    return ArrowType(
        kind="fixed_size_list",
        format=f"+w:{int(list_size)}",
        name=f"fixed_size_list<{value_type.name}, {int(list_size)}>",
        list_size=int(list_size),
        value_field=vf,
    )


def struct_(fields: Tuple[ArrowField, ...] | list[ArrowField]) -> ArrowType:
    f_tup = tuple(fields)
    desc = ", ".join(f"{f.name}: {f.dtype.name}" for f in f_tup)
    return ArrowType(kind="struct", format="+s", name=f"struct<{desc}>", fields=f_tup)


def dictionary(index_type: ArrowType, value_type: ArrowType) -> ArrowType:
    if index_type.name not in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        raise TypeError(f"Dictionary index_type must be an integer ArrowType, got {index_type.name}")
    return ArrowType(
        kind="dictionary",
        format=index_type.format,
        name=f"dictionary<{index_type.name}, {value_type.name}>",
        numpy_dtype=index_type.numpy_dtype,
        bit_width=index_type.bit_width,
        index_type=index_type,
        value_type=value_type,
    )


def parse_arrow_format(
    fmt: str,
    *,
    children: Tuple[ArrowField, ...] = (),
    dictionary_field: Optional[ArrowField] = None,
) -> ArrowType:
    """Parse an Arrow C Data Interface format string into an ArrowType."""
    if dictionary_field is not None:
        idx_type = parse_arrow_format(fmt)
        return dictionary(idx_type, dictionary_field.dtype)

    if fmt in _PRIMITIVE_FORMATS:
        name, np_dt, bits = _PRIMITIVE_FORMATS[fmt]
        return ArrowType("primitive", fmt, name, numpy_dtype=np_dt, bit_width=bits)

    if fmt.startswith("ts") and len(fmt) >= 4 and fmt[3] == ":":
        unit_code = fmt[2]
        if unit_code not in _TS_UNITS:
            raise ValueError(f"Unsupported Arrow timestamp format {fmt!r}")
        tz_raw = fmt[4:]
        return timestamp(_TS_UNITS[unit_code], tz_raw if tz_raw else None)

    if fmt in ("u", "vu"):
        return utf8
    if fmt == "U":
        return large_utf8
    if fmt in ("z", "vz"):
        return binary
    if fmt == "Z":
        return large_binary

    if fmt == "+l":
        if len(children) != 1:
            raise ValueError(f"Arrow list ('+l') requires 1 child field, got {len(children)}")
        return ArrowType("list", "+l", f"list<{children[0].dtype.name}>", value_field=children[0])

    if fmt == "+L":
        if len(children) != 1:
            raise ValueError(f"Arrow large_list ('+L') requires 1 child field, got {len(children)}")
        return ArrowType("large_list", "+L", f"large_list<{children[0].dtype.name}>", value_field=children[0])

    if fmt.startswith("+w:"):
        if len(children) != 1:
            raise ValueError(f"Arrow fixed_size_list ({fmt!r}) requires 1 child field, got {len(children)}")
        n = int(fmt[3:])
        return ArrowType(
            "fixed_size_list",
            fmt,
            f"fixed_size_list<{children[0].dtype.name}, {n}>",
            list_size=n,
            value_field=children[0],
        )

    if fmt == "+s":
        return struct_(children)

    raise NotImplementedError(
        f"Unsupported Arrow C Data Interface format {fmt!r}. "
        f"Supported: primitives (b,c,C,s,S,i,I,l,L,f,g,tdD,tdm), timestamps (ts*:), "
        f"utf8/binary (u,U,z,Z), lists (+l,+L,+w:N), struct (+s), dictionary."
    )


def encode_arrow_metadata(metadata: Tuple[Tuple[str, str], ...]) -> Optional[bytes]:
    """Encode Arrow C Data Interface binary metadata buffer."""
    if not metadata:
        return None
    parts = [struct.pack("<i", len(metadata))]
    for k, v in metadata:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        parts.append(struct.pack("<i", len(kb)))
        parts.append(kb)
        parts.append(struct.pack("<i", len(vb)))
        parts.append(vb)
    return b"".join(parts)


def decode_arrow_metadata(ptr_bytes: Optional[bytes]) -> Tuple[Tuple[str, str], ...]:
    """Decode Arrow C Data Interface binary metadata buffer."""
    if not ptr_bytes:
        return ()
    if len(ptr_bytes) < 4:
        return ()
    (num_pairs,) = struct.unpack_from("<i", ptr_bytes, 0)
    pos = 4
    out = []
    for _ in range(num_pairs):
        (klen,) = struct.unpack_from("<i", ptr_bytes, pos)
        pos += 4
        key = ptr_bytes[pos : pos + klen].decode("utf-8", errors="replace")
        pos += klen
        (vlen,) = struct.unpack_from("<i", ptr_bytes, pos)
        pos += 4
        val = ptr_bytes[pos : pos + vlen].decode("utf-8", errors="replace")
        pos += vlen
        out.append((key, val))
    return tuple(out)


def arrow_type_from_numpy(dtype: object) -> ArrowType:
    dt = np.dtype(dtype)
    mapping = {
        np.dtype(np.bool_): bool_,
        np.dtype(np.int8): int8,
        np.dtype(np.uint8): uint8,
        np.dtype(np.int16): int16,
        np.dtype(np.uint16): uint16,
        np.dtype(np.int32): int32,
        np.dtype(np.uint32): uint32,
        np.dtype(np.int64): int64,
        np.dtype(np.uint64): uint64,
        np.dtype(np.float32): float32,
        np.dtype(np.float64): float64,
    }
    if dt not in mapping:
        raise TypeError(f"Unsupported NumPy dtype {dt} for Arrow conversion")
    return mapping[dt]

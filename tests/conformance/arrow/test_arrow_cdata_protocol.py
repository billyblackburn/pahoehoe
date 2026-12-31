"""Arrow C Data Interface protocol conformance tests for pahoe.arrow."""

from __future__ import annotations

import gc
import math

import numpy as np
import pahoe
import pytest
from pahoe import arrow as pa_gpu

pa = pytest.importorskip("pyarrow")

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_arrow_c_schema_and_array_capsule_contract(dev):
    col = pa_gpu.from_arrow(
        pa.array([1.25, None, -3.5, 4.0], type=pa.float32()),
        device=dev,
    )
    schema_cap = col.__arrow_c_schema__()
    pa_field = pa.Field._import_from_c_capsule(schema_cap)
    assert pa_field.type == pa.float32()

    s_cap, a_cap = col.__arrow_c_array__()
    pa_arr = pa.Array._import_from_c_capsule(s_cap, a_cap)
    assert pa_arr.type == pa.float32()
    assert pa_arr.null_count == 1
    assert pa_arr.to_pylist() == [1.25, None, -3.5, 4.0]


def test_arrow_cdata_primitive_roundtrip_and_edge_cases(dev):
    cases = [
        pa.array([1.5, None, -0.0, float("nan"), float("inf"), -float("inf")], type=pa.float32()),
        pa.array([1.234567890123, None, -9.876543210987, float("nan")], type=pa.float64()),
        pa.array([-(2**31), -1, 0, None, 2**31 - 1], type=pa.int32()),
        pa.array([-(2**63), -42, None, 2**63 - 1], type=pa.int64()),
        pa.array([0, 1, None, 2**32 - 1], type=pa.uint32()),
        pa.array([True, False, None, True, False, True, None, False, True], type=pa.bool_()),
        pa.array([], type=pa.float32()),
        pa.array([None, None, None], type=pa.int32()),
    ]
    for src in cases:
        col = pa_gpu.from_arrow(src, device=dev)
        got = pa.array(col)
        assert got.type == src.type
        assert got.null_count == src.null_count
        for g, e in zip(got.to_pylist(), src.to_pylist()):
            if e is None:
                assert g is None
            elif isinstance(e, float) and math.isnan(e):
                assert isinstance(g, float) and math.isnan(g)
            else:
                assert g == e


def test_arrow_cdata_nonzero_offset_slices(dev):
    bools = pa.array([i % 3 == 0 if i % 5 != 0 else None for i in range(97)], type=pa.bool_())
    sliced_bool = bools.slice(7, 65)  # non-byte-aligned bit offset
    col_b = pa_gpu.from_arrow(sliced_bool, device=dev)
    assert pa.array(col_b).equals(sliced_bool)

    strs = pa.array([f"row_{i}" if i % 4 != 0 else None for i in range(32)], type=pa.string())
    sliced_str = strs.slice(5, 19)
    col_s = pa_gpu.from_arrow(sliced_str, device=dev)
    assert pa.array(col_s).equals(sliced_str)


def test_arrow_extension_metadata_preserved(dev):
    meta = {
        "ARROW:extension:name": "geoarrow.point",
        "ARROW:extension:metadata": '{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    col = pa_gpu.from_numpy(
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        name="lon",
        metadata=meta,
        device=dev,
    )
    schema_cap, _ = col.__arrow_c_array__()
    pa_field = pa.Field._import_from_c_capsule(schema_cap)
    decoded = {k.decode(): v.decode() for k, v in (pa_field.metadata or {}).items()}
    assert decoded == meta


def test_arrow_kleene_three_valued_null_semantics(dev):
    a = pa_gpu.from_arrow(pa.array([True, True, True, False, False, False, None, None, None]), device=dev)
    b = pa_gpu.from_arrow(pa.array([True, False, None, True, False, None, True, False, None]), device=dev)
    assert (a & b).to_pyarrow().to_pylist() == [True, False, None, False, False, False, None, False, None]
    assert (a | b).to_pyarrow().to_pylist() == [True, True, True, True, False, None, True, None, None]


def test_arrow_cdata_capsule_lifetime_after_source_deleted(dev):
    src = pa.array([1.0, None, 3.0, 4.0], type=pa.float32())
    col = pa_gpu.from_arrow(src, device=dev)
    s_cap, a_cap = col.__arrow_c_array__()
    del col
    gc.collect()
    imported = pa.Array._import_from_c_capsule(s_cap, a_cap)
    assert imported.to_pylist() == [1.0, None, 3.0, 4.0]


def test_arrow_cdata_requested_schema_contract(dev):
    col = pa_gpu.from_arrow(pa.array([1, 2, 3], type=pa.int32()), device=dev)
    # Default requested_schema=None succeeds; explicit requested_schema raises loudly.
    s_cap, a_cap = col.__arrow_c_array__(requested_schema=None)
    assert pa.Array._import_from_c_capsule(s_cap, a_cap).to_pylist() == [1, 2, 3]
    with pytest.raises(NotImplementedError, match="requested_schema"):
        col.__arrow_c_array__(requested_schema=pa.field("x", pa.string()).__arrow_c_schema__())


def test_arrow_cdata_accepts_arbitrary_protocol_producers(dev):
    class ArrayOnly:
        def __init__(self, arr):
            self._arr = arr

        def __arrow_c_array__(self, requested_schema=None):
            return self._arr.__arrow_c_array__(requested_schema)

    src = pa.array([2.0, None, -1.5], type=pa.float32())
    col = pa_gpu.from_arrow(ArrayOnly(src), device=dev)
    assert pa.array(col).equals(src)

    class StreamOnly:
        def __init__(self, chunked):
            self._chunked = chunked

        def __arrow_c_stream__(self, requested_schema=None):
            return self._chunked.__arrow_c_stream__(requested_schema)

    chunked_cases = [
        pa.chunked_array([[1, 2], [None, 4]], type=pa.int32()),
        pa.chunked_array([[True, None], [False]], type=pa.bool_()),
        pa.chunked_array([["a", None], ["bc"]], type=pa.string()),
        pa.chunked_array([[[1, 2], None], [[3]]], type=pa.list_(pa.int32())),
    ]
    for chunked in chunked_cases:
        col2 = pa_gpu.from_arrow(StreamOnly(chunked), device=dev)
        assert pa.array(col2).equals(chunked.combine_chunks())


# ---------------------------------------------------------------------------
# Arrow C Data format-code manifest & Table __arrow_c_stream__ protocol
# ---------------------------------------------------------------------------

def test_arrow_cdata_format_code_manifest(dev):
    """Machine-checked manifest of supported vs explicitly rejected Arrow C Data format strings."""
    import ctypes

    from pahoe.arrow import cdata, schema

    # Supported primitive, date, timestamp, varlen, view, nested, and dictionary formats.
    supported_roundtrip_arrays = {
        "b": pa.array([True, None, False], type=pa.bool_()),
        "c": pa.array([-1, None, 12], type=pa.int8()),
        "C": pa.array([0, None, 255], type=pa.uint8()),
        "s": pa.array([-1000, None, 2000], type=pa.int16()),
        "S": pa.array([0, None, 60000], type=pa.uint16()),
        "i": pa.array([-10, None, 42], type=pa.int32()),
        "I": pa.array([0, None, 99], type=pa.uint32()),
        "l": pa.array([-(1 << 40), None, 1 << 40], type=pa.int64()),
        "L": pa.array([0, None, 1 << 41], type=pa.uint64()),
        "f": pa.array([1.5, None, -2.25], type=pa.float32()),
        "g": pa.array([1.5, None, -2.25], type=pa.float64()),
        "tdD": pa.array([1, None, 100], type=pa.date32()),
        "tdm": pa.array([86400000, None, 172800000], type=pa.date64()),
        "tss:": pa.array([10, None, 20], type=pa.timestamp("s")),
        "tsm:": pa.array([10, None, 20], type=pa.timestamp("ms")),
        "tsu:": pa.array([10, None, 20], type=pa.timestamp("us")),
        "tsn:": pa.array([10, None, 20], type=pa.timestamp("ns")),
        "tsu:UTC": pa.array([10, None, 20], type=pa.timestamp("us", tz="UTC")),
        "u": pa.array(["alpha", None, "gamma"], type=pa.string()),
        "U": pa.array(["alpha", None, "gamma"], type=pa.large_string()),
        "z": pa.array([b"ab", None, b"cde"], type=pa.binary()),
        "Z": pa.array([b"ab", None, b"cde"], type=pa.large_binary()),
        "+l": pa.array([[1, 2], None, [3]], type=pa.list_(pa.int32())),
        "+L": pa.array([[1, 2], None, [3]], type=pa.large_list(pa.int32())),
        "+w:2": pa.array([[1, 2], None, [3, 4]], type=pa.list_(pa.int32(), 2)),
        "+s": pa.array([{"x": 1, "y": "a"}, None, {"x": 2, "y": "b"}]),
        "dict(i,u)": pa.array(["red", "blue", None, "red"]).dictionary_encode(),
    }
    for label, pa_arr in supported_roundtrip_arrays.items():
        col = pa_gpu.from_arrow(pa_arr, device=dev)
        got = pa.array(col)
        assert got.equals(pa_arr), f"Arrow roundtrip mismatch for {label}: {got} != {pa_arr}"

    # String/binary view formats ('vu', 'vz'): parse & import supported (exported as canonical u/z).
    for fmt, pa_arr, expected_fmt in (
        ("vu", pa.array(["short", None, "a_longer_string_over_12_bytes"], type=pa.string_view()), "u"),
        ("vz", pa.array([b"hi", None, b"0123456789abcdef"], type=pa.binary_view()), "z"),
    ):
        assert schema.parse_arrow_format(fmt).format == expected_fmt
        col_v = pa_gpu.from_arrow(pa_arr, device=dev)
        assert col_v.to_list() == pa_arr.to_pylist()

    # Explicitly unsupported Arrow C Data format strings must fail loudly with NotImplementedError
    # both in parse_arrow_format() and via raw ArrowSchema C capsule import.
    unsupported_formats = (
        "n", "e", "d:10,2", "d:10,2,256",
        "tts", "ttm", "ttu", "ttn",
        "tDs", "tDm", "tDu", "tDn",
        "tiM", "tiD", "tin",
        "w:4", "+m", "+ud:0,1", "+us:0,1", "+r", "+vl", "+vL",
    )

    class _RawUnsupportedSchema:
        def __init__(self, fmt_str: str):
            self._fmt_b = ctypes.create_string_buffer(fmt_str.encode("utf-8"))
            self._s = cdata.ArrowSchema()
            self._s.format = ctypes.cast(self._fmt_b, ctypes.c_char_p)
            self._a = cdata.ArrowArray()
            self._a.length = 0
            self._a.null_count = 0
            self._a.offset = 0
            self._a.n_buffers = 0
            self._a.n_children = 0

        def __arrow_c_array__(self, requested_schema=None):
            s_cap = cdata._PyCapsule_New(ctypes.addressof(self._s), b"arrow_schema", None)
            a_cap = cdata._PyCapsule_New(ctypes.addressof(self._a), b"arrow_array", None)
            return s_cap, a_cap

    for fmt in unsupported_formats:
        with pytest.raises(NotImplementedError):
            schema.parse_arrow_format(fmt)
        with pytest.raises(NotImplementedError):
            pa_gpu.from_arrow(_RawUnsupportedSchema(fmt), device=dev)


def test_arrow_table_c_stream_protocol_and_multibatch(dev):
    """pahoe.arrow.Table implements __arrow_c_schema__, __arrow_c_stream__, and Table.from_arrow."""
    from pahoe.arrow import Table, cdata

    # Build Table with mixed dtypes, nulls, utf8, and column metadata (plus dict key != col.name).
    c_id = pa_gpu.Column.from_numpy(np.array([10, 20, 30, 40], dtype=np.int32), name="orig", device=dev)
    c_val_base = pa_gpu.Column.from_arrow(
        pa.array([1.25, None, -3.5, 4.75], type=pa.float64()), device=dev
    )
    c_val = pa_gpu.Column(
        pa_gpu.ArrowField.make("val", c_val_base.dtype, nullable=True, metadata={"unit": "m/s"}),
        c_val_base.length,
        device=dev,
        null_count=c_val_base.null_count,
        validity=c_val_base.validity,
        values=c_val_base.values,
        values_nbytes=c_val_base._values_nbytes,
    )
    c_tag = pa_gpu.Column.from_arrow(pa.array(["a", None, "gamma", "d"], type=pa.string()), device=dev)
    tbl = Table({"id": c_id, "val": c_val, "tag": c_tag}, device=dev)

    # __arrow_c_schema__ returns valid "arrow_schema" capsule with +s struct schema.
    sc = tbl.__arrow_c_schema__()
    assert type(sc).__name__ == "PyCapsule"
    pa_schema = pa.schema(tbl)
    assert pa_schema.names == ["id", "val", "tag"]
    assert pa_schema.field("val").metadata == {b"unit": b"m/s"}

    # __arrow_c_stream__ -> Table.from_arrow roundtrip + PyArrow pa.table(tbl) zero-boilerplate interop.
    roundtrip = Table.from_arrow(tbl, device=dev)
    assert roundtrip.column_names == ["id", "val", "tag"]
    assert roundtrip.num_rows == 4
    assert roundtrip.to_dict() == tbl.to_dict()
    assert roundtrip["val"].metadata == {"unit": "m/s"}

    pa_tbl = pa.table(tbl)
    assert pa_tbl.column_names == ["id", "val", "tag"]
    assert pa_tbl.to_pydict() == tbl.to_dict()

    # Capsule lifetime: stream stays valid after deleting source Table.
    stream_cap = tbl.__arrow_c_stream__()
    del tbl, c_id, c_val, c_tag
    gc.collect()

    class _CapWrapper:
        def __init__(self, cap):
            self._cap = cap

        def __arrow_c_stream__(self, requested_schema=None):
            return self._cap

    wrapper = _CapWrapper(stream_cap)
    del stream_cap
    after_del = Table.from_arrow(wrapper, device=dev)
    del wrapper
    gc.collect()
    assert after_del.column_names == ["id", "val", "tag"]
    assert after_del.num_rows == 4
    assert after_del["val"].to_list() == [1.25, None, -3.5, 4.75]

    # Multi-batch custom pure-Python __arrow_c_stream__ producer (2 RecordBatches).
    b1 = pa.record_batch({"k": pa.array([1, 2], type=pa.int32()), "s": pa.array(["x", None], type=pa.string())})
    b2 = pa.record_batch({"k": pa.array([3, None, 5], type=pa.int32()), "s": pa.array(["yy", "z", "w"], type=pa.string())})
    multi_pa = pa.Table.from_batches([b1, b2])

    class _StreamProducer:
        def __init__(self, t):
            self._t = t

        def __arrow_c_stream__(self, requested_schema=None):
            return self._t.__arrow_c_stream__(requested_schema)

    multi_gpu = Table.from_arrow(_StreamProducer(multi_pa), device=dev)
    assert multi_gpu.num_rows == 5
    assert multi_gpu.to_dict() == {"k": [1, 2, 3, None, 5], "s": ["x", None, "yy", "z", "w"]}

    # Empty 0-batch stream preserves schema and num_rows == 0.
    empty_pa = pa.table({"k": pa.array([], type=pa.int32()), "s": pa.array([], type=pa.string())})
    empty_gpu = Table.from_arrow(_StreamProducer(empty_pa), device=dev)
    assert empty_gpu.column_names == ["k", "s"]
    assert empty_gpu.num_rows == 0
    assert empty_gpu["k"].dtype.name == "int32"
    assert empty_gpu["s"].dtype.name == "utf8"

    # requested_schema rejected loudly; non-struct rejected with TypeError.
    with pytest.raises(NotImplementedError, match="requested_schema"):
        after_del.__arrow_c_stream__(requested_schema=pa.schema([]).__arrow_c_schema__())
    with pytest.raises(TypeError, match="struct"):
        Table.from_arrow(pa_gpu.Column.from_numpy(np.array([1, 2], dtype=np.int32), device=dev), device=dev)
    gc.collect()
    assert cdata._LIVE_STREAM_EXPORTS == {}

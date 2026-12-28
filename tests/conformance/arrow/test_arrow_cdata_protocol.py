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

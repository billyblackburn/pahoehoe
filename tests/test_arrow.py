"""Differential correctness tests for pahoe.arrow against PyArrow, Polars, and DuckDB."""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from pahoe import arrow as pa_gpu

pa = pytest.importorskip("pyarrow")
pl = pytest.importorskip("polars")
duckdb = pytest.importorskip("duckdb")


def _fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _assert_arrow_list_equal(got: list, expected: list, *, rtol: float = 1e-6) -> None:
    assert len(got) == len(expected), f"length mismatch: {len(got)} vs {len(expected)}"
    for i, (g, e) in enumerate(zip(got, expected)):
        if e is None:
            assert g is None, f"index {i}: expected None, got {g!r}"
        elif isinstance(e, float) and math.isnan(e):
            assert isinstance(g, float) and math.isnan(g), f"index {i}: expected NaN, got {g!r}"
        elif isinstance(e, float):
            if math.isinf(e):
                assert g == e, f"index {i}: expected {e}, got {g}"
            else:
                assert math.isclose(g, e, rel_tol=rtol, abs_tol=1e-6), f"index {i}: {g} != {e}"
        else:
            assert g == e, f"index {i}: {g!r} != {e!r}"


def test_arrow_cdata_roundtrip_all_dtypes_and_slices(device):
    """Round-trip all Arrow layouts (primitives, timestamps, utf8, dict, list, fixed_size_list, struct, slices)."""
    cases = [
        pa.array([1.5, None, -0.0, float("nan"), float("inf"), -float("inf"), 42.25], type=pa.float32()),
        pa.array([1.234567890123456, None, -9.876543210987654, float("nan"), 0.0], type=pa.float64()),
        pa.array([-(2**31), -1, 0, None, 1, 2**31 - 1], type=pa.int32()),
        pa.array([-(2**63), -42, 0, None, 2**63 - 1], type=pa.int64()),
        pa.array([0, 1, None, 2**32 - 1], type=pa.uint32()),
        pa.array([0, 1, None, 2**64 - 1], type=pa.uint64()),
        pa.array([True, False, None, True, False, True, None, False, True, True], type=pa.bool_()),
        pa.array([1700000000_000000, None, 1700003600_123456], type=pa.timestamp("us", tz="UTC")),
        pa.array([1000, None, 2000], type=pa.timestamp("ns")),
        pa.array(["", "lava", None, "pāhoehoe 🌋", "火山", "hello world"], type=pa.string()),
        pa.array(["large", None, "utf8 🔥", ""], type=pa.large_string()),
        pa.array([b"", b"\x00\x01\xff", None, b"abc"], type=pa.binary()),
        pa.array(["cat", "dog", None, "cat", "bird", "dog"], type=pa.string()).dictionary_encode(),
        pa.array([[1.0, 2.0], None, [], [3.5, None, 4.5]], type=pa.list_(pa.float32())),
        pa.array([[10, 20], None, [30]], type=pa.large_list(pa.int64())),
        pa.array([[1.0, 2.0], None, [3.0, 4.0]], type=pa.list_(pa.float64(), 2)),
        pa.array(
            [{"x": 1.5, "y": 2.5, "tag": "a"}, None, {"x": None, "y": -3.0, "tag": "🌋"}],
            type=pa.struct([("x", pa.float64()), ("y", pa.float64()), ("tag", pa.string())]),
        ),
        # Empty and all-null edge cases
        pa.array([], type=pa.float64()),
        pa.array([None, None, None], type=pa.int64()),
    ]

    for arr in cases:
        col = pa_gpu.from_arrow(arr, device=device)
        back = col.to_pyarrow()
        assert back.type == arr.type, f"dtype changed: {back.type} != {arr.type}"
        assert back.null_count == arr.null_count
        _assert_arrow_list_equal(back.to_pylist(), arr.to_pylist())
        if col.dtype.kind != "timestamp":
            _assert_arrow_list_equal(col.to_list(), arr.to_pylist())

    # Test non-zero bit-unaligned offset slices across Polars & PyArrow
    big_bool = pa.array([i % 3 == 0 if i % 5 != 0 else None for i in range(97)], type=pa.bool_())
    sliced_bool = big_bool.slice(7, 65)  # offset=7 (non-byte-aligned), length=65 (spans >2 u32 words)
    col_sb = pa_gpu.from_arrow(sliced_bool, device=device)
    assert col_sb.to_pyarrow().equals(sliced_bool)

    big_str = pa.array([f"item_{i}_🌋" if i % 4 != 0 else None for i in range(40)], type=pa.string())
    sliced_str = big_str.slice(5, 21)
    col_ss = pa_gpu.from_arrow(sliced_str, device=device)
    assert col_ss.to_pyarrow().equals(sliced_str)

    big_list = pa.array([[float(j) for j in range(i % 4)] if i % 3 != 0 else None for i in range(25)], type=pa.list_(pa.float32()))
    sliced_list = big_list.slice(3, 13)
    col_sl = pa_gpu.from_arrow(sliced_list, device=device)
    assert col_sl.to_pyarrow().equals(sliced_list)

    # Polars Series -> pahoe.arrow.Column -> Polars Series & DuckDB
    pl_s = pl.Series("temp_c", [20.5, None, -4.25, 100.0, None], dtype=pl.Float64)
    col_pl = pa_gpu.from_arrow(pl_s, device=device)
    assert col_pl.to_polars("temp_c").equals(pl_s)
    tbl = pa.table({"temp_c": col_pl})  # noqa: F841
    duck_vals = [r[0] for r in duckdb.sql("SELECT temp_c FROM tbl").fetchall()]
    _assert_arrow_list_equal(duck_vals, pl_s.to_list())


def test_arrow_extension_metadata_preserved_and_checked(device):
    """GeoArrow CRS/PROJJSON metadata survives round-trip verbatim and mismatches fail loudly."""
    crs_meta = {
        "ARROW:extension:name": "geoarrow.point",
        "ARROW:extension:metadata": '{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    coords_a = pa_gpu.from_numpy(
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        name="lon",
        metadata=crs_meta,
        device=device,
    )
    # Round-trip via Arrow C Data Interface schema capsule
    schema_cap, _ = coords_a.__arrow_c_array__()
    pa_field = pa.Field._import_from_c_capsule(schema_cap)
    meta_decoded = {k.decode(): v.decode() for k, v in (pa_field.metadata or {}).items()}
    assert meta_decoded == crs_meta

    # Mismatched CRS metadata must raise ValueError (never silently drop/transform!)
    coords_b = pa_gpu.from_numpy(
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        name="lon",
        metadata={
            "ARROW:extension:name": "geoarrow.point",
            "ARROW:extension:metadata": '{"crs":{"id":{"authority":"EPSG","code":3857}}}',
        },
        device=device,
    )
    with pytest.raises(ValueError, match="extension metadata mismatch"):
        _ = coords_a + coords_b

    # Mismatched dtypes must raise TypeError (no silent cast!)
    c_f32 = pa_gpu.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=device)
    with pytest.raises(TypeError, match="strict Arrow dtype mismatch"):
        _ = coords_a + c_f32


def test_kleene_three_valued_logic_differential_vs_polars_and_duckdb(device):
    """Verify Kleene AND/OR/NOT and is_null/is_not_null against Polars and DuckDB."""
    # Exhaustive 9-case truth table + 128 randomized elements crossing 32-bit word boundaries
    rng = np.random.default_rng(2026)
    base_a = [True, True, True, False, False, False, None, None, None]
    base_b = [True, False, None, True, False, None, True, False, None]
    choices = [True, False, None]
    a_list = base_a + [choices[i] for i in rng.integers(0, 3, size=128)]
    b_list = base_b + [choices[i] for i in rng.integers(0, 3, size=128)]

    sa = pl.Series("a", a_list, dtype=pl.Boolean)
    sb = pl.Series("b", b_list, dtype=pl.Boolean)
    ca = pa_gpu.from_arrow(sa, device=device)
    cb = pa_gpu.from_arrow(sb, device=device)

    got_and = (ca & cb).to_list()
    got_or = (ca | cb).to_list()
    got_not = (~ca).to_list()
    got_null = ca.is_null().to_list()
    got_not_null = ca.is_not_null().to_list()

    # Differential check vs Polars
    assert got_and == (sa & sb).to_list()
    assert got_or == (sa | sb).to_list()
    assert got_not == (~sa).to_list()
    assert got_null == sa.is_null().to_list()
    assert got_not_null == sa.is_not_null().to_list()

    # Differential check vs DuckDB SQL
    tbl = pa.table({"a": sa.to_arrow(), "b": sb.to_arrow()})  # noqa: F841
    duck_rows = duckdb.sql(
        "SELECT (a AND b), (a OR b), (NOT a), (a IS NULL), (a IS NOT NULL) FROM tbl"
    ).fetchall()
    assert got_and == [r[0] for r in duck_rows]
    assert got_or == [r[1] for r in duck_rows]
    assert got_not == [r[2] for r in duck_rows]
    assert got_null == [r[3] for r in duck_rows]
    assert got_not_null == [r[4] for r in duck_rows]


@pytest.mark.parametrize(
    "pa_type,pl_type,np_type",
    [
        (pa.float32(), pl.Float32, np.float32),
        (pa.float64(), pl.Float64, np.float64),
        (pa.int32(), pl.Int32, np.int32),
        (pa.int64(), pl.Int64, np.int64),
        (pa.uint32(), pl.UInt32, np.uint32),
    ],
)
def test_numeric_ops_comparisons_and_reductions_vs_polars_and_duckdb(device, pa_type, pl_type, np_type):
    """Differential test for binary ops, comparisons, fill_null, coalesce, and reductions across dtypes."""
    rng = np.random.default_rng(77)
    n = 300  # > 256 so multi-workgroup reductions are exercised

    if np.issubdtype(np_type, np.floating):
        raw_a = rng.uniform(-50.0, 50.0, size=n).astype(np_type)
        raw_b = rng.uniform(1.0, 20.0, size=n).astype(np_type)
        raw_a[0] = np_type(-0.0)
        raw_b[0] = np_type(0.0)
        # Put an equal pair to exercise ==, <=, >=
        raw_b[5] = raw_a[5]
    elif np.issubdtype(np_type, np.unsignedinteger):
        raw_a = rng.integers(10, 500, size=n, dtype=np_type)
        raw_b = rng.integers(1, 10, size=n, dtype=np_type)
        raw_b[5] = raw_a[5]
    else:
        raw_a = rng.integers(-500, 500, size=n, dtype=np_type)
        raw_b = rng.integers(1, 20, size=n, dtype=np_type)
        raw_b[5] = raw_a[5]

    mask_a = rng.random(n) > 0.2
    mask_b = rng.random(n) > 0.2
    a_list = [raw_a[i].item() if mask_a[i] else None for i in range(n)]
    b_list = [raw_b[i].item() if mask_b[i] else None for i in range(n)]

    sa = pl.Series("a", a_list, dtype=pl_type)
    sb = pl.Series("b", b_list, dtype=pl_type)
    ca = pa_gpu.from_arrow(sa, device=device)
    cb = pa_gpu.from_arrow(sb, device=device)

    # Arithmetic
    _assert_arrow_list_equal((ca + cb).to_list(), (sa + sb).to_list(), rtol=1e-5)
    _assert_arrow_list_equal((ca - cb).to_list(), (sa - sb).to_list(), rtol=1e-5)
    _assert_arrow_list_equal((ca * cb).to_list(), (sa * sb).to_list(), rtol=1e-5)
    if np.issubdtype(np_type, np.floating):
        _assert_arrow_list_equal((ca / cb).to_list(), (sa / sb).to_list(), rtol=1e-5)

    # Comparisons vs Polars
    assert pa_gpu.eq(ca, cb).to_list() == (sa == sb).to_list()
    assert pa_gpu.ne(ca, cb).to_list() == (sa != sb).to_list()
    assert pa_gpu.lt(ca, cb).to_list() == (sa < sb).to_list()
    assert pa_gpu.le(ca, cb).to_list() == (sa <= sb).to_list()
    assert pa_gpu.gt(ca, cb).to_list() == (sa > sb).to_list()
    assert pa_gpu.ge(ca, cb).to_list() == (sa >= sb).to_list()

    # fill_null and coalesce vs Polars & DuckDB
    fill_val = 7 if not np.issubdtype(np_type, np.floating) else 7.5
    filled = ca.fill_null(fill_val)
    assert not filled.has_nulls
    _assert_arrow_list_equal(filled.to_list(), sa.fill_null(fill_val).to_list(), rtol=1e-5)
    np.testing.assert_allclose(filled.to_numpy(), sa.fill_null(fill_val).to_numpy(), rtol=1e-5)

    with pytest.raises(ValueError, match="has .* nulls"):
        _ = ca.to_numpy()

    coal = pa_gpu.coalesce(ca, cb)
    tbl = pa.table({"a": sa.to_arrow(), "b": sb.to_arrow()})  # noqa: F841
    duck_coal = [r[0] for r in duckdb.sql("SELECT COALESCE(a, b) FROM tbl").fetchall()]
    _assert_arrow_list_equal(coal.to_list(), duck_coal, rtol=1e-5)

    # Reductions vs Polars & DuckDB
    assert ca.count() == sa.count()
    duck_agg = duckdb.sql("SELECT count(a), sum(a), min(a), max(a), avg(a) FROM tbl").fetchall()[0]
    assert ca.count() == duck_agg[0]
    assert math.isclose(ca.sum(), float(duck_agg[1]), rel_tol=1e-5, abs_tol=1e-4)
    assert math.isclose(ca.min(), float(duck_agg[2]), rel_tol=1e-5, abs_tol=1e-4)
    assert math.isclose(ca.max(), float(duck_agg[3]), rel_tol=1e-5, abs_tol=1e-4)
    assert math.isclose(ca.mean(), float(duck_agg[4]), rel_tol=1e-5, abs_tol=1e-4)


def test_reductions_all_null_empty_and_nan(device):
    """Edge cases: empty, all-null, and NaN reductions match Polars semantics."""
    c_empty = pa_gpu.from_arrow(pa.array([], type=pa.float64()), device=device)
    assert c_empty.count() == 0
    assert c_empty.sum() is None
    assert c_empty.min() is None
    assert c_empty.max() is None
    assert c_empty.mean() is None

    c_all_null = pa_gpu.from_arrow(pa.array([None, None, None], type=pa.int64()), device=device)
    assert c_all_null.count() == 0
    assert c_all_null.sum() is None
    assert c_all_null.min() is None
    assert c_all_null.max() is None
    assert c_all_null.mean() is None

    # NaN handling: sum/mean propagate NaN, min/max ignore NaN (matching Polars & PyArrow)
    s_nan = pl.Series("x", [1.0, float("nan"), None, 3.0], dtype=pl.Float64)
    c_nan = pa_gpu.from_arrow(s_nan, device=device)
    assert math.isnan(c_nan.sum())
    assert math.isnan(c_nan.mean())
    assert c_nan.min() == s_nan.min() == 1.0
    assert c_nan.max() == s_nan.max() == 3.0


def test_offset_layout_gpu_kernels_utf8_and_list(device):
    """Verify GPU byte_lengths, list_lengths, and FNV-1a utf8_hash on Unicode & nested lists."""
    strings = ["", "a", "pāhoehoe", None, "🌋🔥", "火山", "Vulkan + Slang + Arrow"]
    s_str = pl.Series("s", strings, dtype=pl.String)
    # PyArrow 32-bit utf8 for utf8_hash + byte_lengths
    c_utf8 = pa_gpu.from_arrow(pa.array(strings, type=pa.string()), device=device)
    got_lens = pa_gpu.byte_lengths(c_utf8).to_list()
    exp_lens = s_str.str.len_bytes().to_list()
    assert got_lens == exp_lens

    got_hashes = pa_gpu.utf8_hash(c_utf8).to_list()
    exp_hashes = [_fnv1a_64(x.encode("utf-8")) if x is not None else None for x in strings]
    assert got_hashes == exp_hashes

    # 64-bit large_utf8 byte_lengths & GPU utf8_hash
    c_large = pa_gpu.from_arrow(pa.array(strings, type=pa.large_string()), device=device)
    assert pa_gpu.byte_lengths(c_large).to_list() == exp_lens
    assert pa_gpu.utf8_hash(c_large).to_list() == exp_hashes

    # Polars 2.x String Series uses Arrow utf8_view ('vu') over __arrow_c_stream__
    c_pl_str = pa_gpu.from_arrow(s_str, device=device)
    assert c_pl_str.to_list() == strings
    assert pa_gpu.utf8_hash(c_pl_str).to_list() == exp_hashes

    # List lengths
    lists = [[1.0, 2.0, 3.0], None, [], [4.0]]
    c_list = pa_gpu.from_arrow(pa.array(lists, type=pa.list_(pa.float32())), device=device)
    assert pa_gpu.list_lengths(c_list).to_list() == [3, None, 0, 1]

    # Structured introspection
    info = c_utf8.to_dict()
    assert info["dtype"] == "utf8"
    assert info["length"] == len(strings)
    assert info["null_count"] == 1
    assert info["has_offsets_buffer"] is True
    assert "utf8" in c_utf8.describe()


def test_lazy_null_count_and_floor_div_semantics_vs_polars(device):
    """Verify lazy null_count (-1) zero-sync chaining, float-only div, and Polars-exact floor_div."""
    # 1. Lazy null_count = -1 after GPU binary op (no host sync until explicitly accessed)
    sa = pl.Series("a", [-7, 7, -7, -6, 10, None, 5, 0], dtype=pl.Int32)
    sb = pl.Series("b", [2, -2, -2, 2, 0, 3, None, 0], dtype=pl.Int32)
    ca = pa_gpu.from_arrow(sa, device=device)
    cb = pa_gpu.from_arrow(sb, device=device)

    summed = ca + cb
    assert summed._null_count == -1  # lazy, zero GPU->CPU sync on op
    # Arrow C Data Interface export succeeds with null_count=-1
    pa_sum = summed.to_pyarrow()
    assert pa_sum.to_pylist() == (sa + sb).to_list()
    assert summed.null_count == 2  # computed and cached on demand
    assert summed._null_count == 2

    # 2. div (/) is float-only (no silent int->float promotion)
    with pytest.raises(TypeError, match="floating-point Arrow columns"):
        _ = ca / cb

    # 3. floor_div (//) on signed int32/int64: floors toward -inf, div-by-zero -> null (matches Polars!)
    for pl_dt in (pl.Int32, pl.Int64):
        s1 = pl.Series("a", [-7, 7, -7, -6, 10, None, 5, 0, -1, 1], dtype=pl_dt)
        s2 = pl.Series("b", [2, -2, -2, 2, 0, 3, None, 0, 2, -2], dtype=pl_dt)
        c1 = pa_gpu.from_arrow(s1, device=device)
        c2 = pa_gpu.from_arrow(s2, device=device)
        q = c1 // c2
        assert q._null_count == -1  # lazy validity_nonzero kernel, zero sync
        assert q.to_list() == (s1 // s2).to_list()
        assert q.to_pyarrow().to_pylist() == (s1 // s2).to_list()

    # 4. floor_div on unsigned uint32 with div-by-zero -> null
    u1 = pl.Series("a", [10, 9, 5, None, 0], dtype=pl.UInt32)
    u2 = pl.Series("b", [3, 0, 2, 1, 0], dtype=pl.UInt32)
    uq = pa_gpu.from_arrow(u1, device=device) // pa_gpu.from_arrow(u2, device=device)
    assert uq.to_list() == (u1 // u2).to_list()

    # 5. floor_div on float64
    f1 = pl.Series("a", [-7.5, 7.5, -7.5, None, 6.0], dtype=pl.Float64)
    f2 = pl.Series("b", [2.0, -2.0, -2.0, 2.0, 2.0], dtype=pl.Float64)
    fq = pa_gpu.from_arrow(f1, device=device) // pa_gpu.from_arrow(f2, device=device)
    _assert_arrow_list_equal(fq.to_list(), (f1 // f2).to_list())


def test_to_pyarrow_returns_owned_array_without_cdata_exports(device):
    """to_pyarrow() builds PyArrow-owned buffers safe to retain in DuckDB/Ibis at shutdown."""
    from pahoe.arrow import cdata as arrow_cdata

    src = pa.table(
        {
            "a": pa.array([1.0, None, 3.0], type=pa.float64()),
            "b": pa.array([2.0, 4.0, None], type=pa.float64()),
        }
    )
    col = pa_gpu.div(
        pa_gpu.Column.from_arrow(src["a"], device=device),
        pa_gpu.Column.from_arrow(src["b"], device=device),
    )
    before = set(arrow_cdata._LIVE_ARRAY_EXPORTS)
    out = col.to_pyarrow()
    assert out.to_pylist() == [0.5, None, None]
    assert set(arrow_cdata._LIVE_ARRAY_EXPORTS) == before


def test_arrow_cdata_release_callback_survives_module_globals_clear():
    """C Data release callbacks must stay callable after Python clears module globals."""
    script = textwrap.dedent(
        """
        import gc
        import pyarrow as pa
        import pahoe
        from pahoe import arrow as pa_gpu
        import pahoe.arrow.cdata as cd

        dev = pahoe.default_device()
        src = pa.table({
            "a": pa.array([1.0, None, 3.0], type=pa.float64()),
            "b": pa.array([2.0, 4.0, None], type=pa.float64()),
        })
        col = pa_gpu.div(
            pa_gpu.Column.from_arrow(src["a"], device=dev),
            pa_gpu.Column.from_arrow(src["b"], device=dev),
        )
        arr = pa.array(col)  # exercises __arrow_c_array__ / C Data release callback
        assert arr.to_pylist() == [0.5, None, None]
        # Simulate interpreter shutdown clearing module globals before an external
        # consumer (DuckDB, Ibis, ...) releases its retained Arrow buffer.
        for key in list(vars(cd)):
            if not key.startswith("__"):
                vars(cd).pop(key, None)
        del arr
        gc.collect()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

# Arrow C Data Interface conformance surface

**Status:** implemented in `pahoe.arrow` as an optional, lazily imported plugin (`pyarrow`, `polars`, `duckdb`, and `pandas` are never required core dependencies).

## Entry points & contract

- **PyCapsule protocol:** `Column.__arrow_c_schema__()` and `Column.__arrow_c_array__(requested_schema=None)` implement the Arrow C Data Interface for importing/exporting schemas, validity bitmaps, offsets, nested/encoded types, and extension metadata (e.g. GeoArrow CRS/PROJJSON).
- **Generic protocol producers:** `Column.from_arrow(obj)` accepts any object implementing `__arrow_c_array__` or `__arrow_c_stream__` (not just PyArrow/Polars/DuckDB/pandas). Multi-chunk streams are merged into one `Column` for primitive/timestamp/bool/utf8/binary/list/large_list/fixed_size_list/struct and dictionary columns; differing dictionaries across chunks fail loudly.
- **Capsule lifetime:** exported capsules keep their backing storage valid even after the source `pahoe.arrow.Column` is deleted.
- **Kleene null semantics:** GPU Slang kernels over Arrow columns evaluate three-valued Kleene null logic directly alongside validity bitmaps.
- **Optional bridges built on top:** `Column.to_pyarrow()` / `Column.from_arrow()`, Polars `polars_expr`, DuckDB `register_duckdb_udf`, pandas `pandas_apply`, GeoArrow/GeoParquet helpers, and `pahoe.arrow.Table` joins/groupby/windows.

## Known limitations

- **`requested_schema` casting is rejected loudly:** passing any non-`None` `requested_schema` to `__arrow_c_array__()` raises `NotImplementedError` rather than silently casting. Cast explicitly before exporting.
- **Optional ecosystem packages:** `pyarrow`, `polars`, `duckdb`, `pandas`, and GeoArrow libraries are lazy adapters — `import pahoe` only requires `numpy`.

## Reproduce / verify

```bash
# Focused Arrow C Data protocol conformance suite
pytest -v tests/conformance/arrow/

# Full Arrow & multi-engine integration suites
pytest -v tests/test_arrow.py tests/test_arrow_table.py tests/test_interop.py
```

`tests/conformance/arrow/test_arrow_cdata_protocol.py` verifies capsule contracts, primitive/empty/all-null round-trips, non-byte-aligned offset slices, extension metadata preservation, Kleene nulls, capsule lifetime after source deletion, and explicit `requested_schema` rejection.

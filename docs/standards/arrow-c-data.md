# Arrow C Data Interface conformance surface

**Status:** implemented in `pahoe.arrow` as an optional, lazily imported plugin (PyArrow is
never a runtime dependency).

Covered contract:
- Arrow C Data Interface import/export (`__arrow_c_array__` / `__arrow_c_schema__`),
  validity bitmaps, offsets, nested/encoded types, extension metadata (GeoArrow CRS/PROJJSON).
- GPU Slang kernels with Kleene three-valued null semantics over Arrow columns.
- Bridges on top of Arrow: `Column.to_pyarrow` / `Column.from_arrow`, Polars
  `polars_expr`, DuckDB `register_duckdb_udf`, pandas `pandas_apply`, GeoArrow/GeoParquet,
  and `pahoe.arrow.Table` joins/groupby/windows.

Conformance and integration tests live in:
- `tests/test_arrow.py`
- `tests/test_arrow_table.py`
- `tests/test_interop.py` (DuckDB/Polars/pandas/GeoArrow/PyArrow round-trips)

Planned conformance directory: `tests/conformance/arrow/` (PyArrow capsule round-trips,
null/validity semantics, schema/extension metadata, error paths for malformed buffers).

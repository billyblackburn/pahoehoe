# Arrow C Data Interface conformance surface

**Status:** implemented in `pahoe.arrow` as an optional, lazily imported plugin (`pyarrow`, `polars`, `duckdb`, and `pandas` are never required core dependencies).

## Entry points & contract

- **PyCapsule protocol:**
  - `Column.__arrow_c_schema__()` and `Column.__arrow_c_array__(requested_schema=None)` implement the Arrow C Data Interface for importing/exporting schemas, validity bitmaps, offsets, nested/encoded types, and extension metadata (e.g. GeoArrow CRS/PROJJSON).
  - `Table.__arrow_c_schema__()`, `Table.__arrow_c_stream__(requested_schema=None)`, and `Table.from_arrow(obj)` implement the Arrow C Stream Interface for record-batch / table interchange (`+s` struct schema, multi-batch stream merging, 0-batch empty streams preserving schema, and lifetime-safe pinned ctypes callbacks — zero PyArrow dependency).
- **Format-code manifest (machine-checked in `test_arrow_cdata_format_code_manifest`):**
  - **Supported roundtrip:** primitives (`b`, `c`, `C`, `s`, `S`, `i`, `I`, `l`, `L`, `f`, `g`, `tdD`, `tdm`), timestamps (`tss:`, `tsm:`, `tsu:`, `tsn:`, optional tz), varlen (`u`, `U`, `z`, `Z`), nested (`+l`, `+L`, `+w:N`, `+s`), and dictionary (`int*` index). Views (`vu`, `vz`) are supported on import (exported canonically as `u`/`z`).
  - **Explicitly rejected (`NotImplementedError`):** `n` (null), `e` (float16), `d:*` (decimal128/256), `tt*` (time), `tD*`/`ti*` (duration/interval), `w:N` (fixed_size_binary), `+m` (map), `+ud:*`/`+us:*` (unions), `+r` (REE), `+vl`/`+vL` (list views).
- **Generic protocol producers:** `Column.from_arrow(obj)` accepts any object implementing `__arrow_c_array__` or `__arrow_c_stream__` (not just PyArrow/Polars/DuckDB/pandas). Multi-chunk streams are merged into one `Column` for primitive/timestamp/bool/utf8/binary/list/large_list/fixed_size_list/struct and dictionary columns; differing dictionaries across chunks fail loudly.
- **Capsule lifetime:** exported capsules keep their backing storage valid even after the source `pahoe.arrow.Column` is deleted.
- **Kleene null semantics:** GPU Slang kernels over Arrow columns evaluate three-valued Kleene null logic directly alongside validity bitmaps.
- **Optional bridges built on top:** `Column.to_pyarrow()` / `Column.from_arrow()`, Polars `polars_expr`, DuckDB `register_duckdb_udf`, pandas `pandas_apply`, GeoArrow/GeoParquet helpers, and `pahoe.arrow.Table` joins/groupby/windows.

## Known limitations

- **`requested_schema` casting is rejected loudly:** passing any non-`None` `requested_schema` to `__arrow_c_array__()` raises `NotImplementedError` rather than silently casting. Cast explicitly before exporting.
- **Optional ecosystem packages:** `pyarrow`, `polars`, `duckdb`, `pandas`, and GeoArrow libraries are lazy adapters — `import pahoe` only requires `numpy`.

## Native C SDK example (no Python)

[`examples/c/arrow_c_data.c`](../../examples/c/arrow_c_data.c) is a dependency-free C11
demonstration of the Arrow C Data ABI with the C SDK (`<pahoe/pahoe.h>`):

- inline canonical `ArrowSchema`/`ArrowArray` declarations with LP64 layout `_Static_assert`s;
- a producer builds a nullable `float32` column with non-zero offset (`3`), length `11`,
  validity bitmap (3 nulls), and metadata `pahoe:example=c-sdk`;
- the consumer reads `array->buffers` directly (no Arrow normalization copy), uploads raw values
  + bitmap into `PahoeBuffer`s, runs a Slang kernel that applies Arrow offset + validity bits +
  scale on the GPU, and downloads directly into the output `ArrowArray` values buffer;
- the output normalizes offset to 0 with a repacked validity bitmap (or `NULL`/`null_count=0`
  for an all-valid column), preserves schema metadata, and exercises move/release callbacks.

The Arrow structs are handed off without copying buffers; host↔Vulkan transfers remain explicit
`pahoe_buf_upload`/`pahoe_buf_download`. Build-tree target `pahoe_c_arrow_example` (requires
Slang for the in-process kernel), or compile directly with `cc -std=c11 arrow_c_data.c
$(pkg-config --cflags --libs pahoe)`. The automated C SDK test builds/runs it under
`-Wall -Wextra -Wpedantic -Werror` and imports the produced schema+array zero-copy through
`pyarrow.Array._import_from_c` when PyArrow is installed.

Scope: this C example intentionally supports a single non-nested nullable `float32` column with
explicit host↔device transfers; nested/variable-length/dictionary types remain covered by the
Python `pahoe.arrow` surface.

## Reproduce / verify

```bash
# Focused Arrow C Data protocol conformance suite
pytest -v tests/conformance/arrow/

# Full Arrow & multi-engine integration suites
pytest -v tests/test_arrow.py tests/test_arrow_table.py tests/test_interop.py

# Native C SDK Arrow C Data example (builds and runs pahoe_c_arrow_example, optional PyArrow import)
pytest -v tests/test_c_sdk.py
```

`tests/conformance/arrow/test_arrow_cdata_protocol.py` verifies capsule contracts, primitive/empty/all-null round-trips, non-byte-aligned offset slices, extension metadata preservation, Kleene nulls, capsule lifetime after source deletion, and explicit `requested_schema` rejection.

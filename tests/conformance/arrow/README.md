# Arrow C Data interface conformance

Focused Arrow C Data / Stream protocol conformance tests live here:

- [`test_arrow_cdata_protocol.py`](test_arrow_cdata_protocol.py) — `__arrow_c_schema__` /
  `__arrow_c_array__` capsule contracts, format-code manifest (`27` roundtrip + `2` view-import
  formats, `22` explicit `NotImplementedError` rejections), `Table.__arrow_c_schema__` /
  `__arrow_c_stream__` / `Table.from_arrow` multi-batch and 0-batch round-trips, non-byte-aligned
  offset slices, extension metadata preservation, Kleene three-valued null semantics, capsule
  lifetime after source deletion, and `requested_schema` handling.

Run directly with `pytest -v tests/conformance/arrow/`. Wider differential integration tests
against Polars and DuckDB remain in [`tests/test_arrow.py`](../../test_arrow.py),
[`tests/test_arrow_table.py`](../../test_arrow_table.py), and
[`tests/test_interop.py`](../../test_interop.py).

See [`docs/standards/arrow-c-data.md`](../../../docs/standards/arrow-c-data.md) for the full
contract and limitations.

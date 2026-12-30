"""DuckDB plugin: register a GPU Arrow UDF and call it from ordinary SQL.

DuckDB keeps ownership of SQL parsing, planning, joins, and output; only the call to the
registered ``gpu_div`` function routes Arrow column batches through Vulkan kernels.
NULL handling is ``"special"`` so SQL NULLs reach the GPU validity bitmaps and come back
as SQL NULLs instead of being replaced by a sentinel value.

Stepping in for: a scalar SQL function you would otherwise implement in Python and register
with DuckDB's ``con.create_function(..., type="arrow")``. ``register_duckdb_udf`` uses that same
vectorized Arrow UDF extension point, with a GPU kernel behind it; DuckDB's SQL engine, NULL
semantics, and query execution stay in DuckDB.

Requires optional DuckDB + PyArrow:
    pip install duckdb pyarrow

Run:
    python examples/integrations/arrow/duckdb_example.py
"""

from __future__ import annotations

import duckdb
import pahoe
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    # In-memory DuckDB connection; no database file is created.
    con = duckdb.connect()

    # Register a Python Column->Column GPU function as a vectorized Arrow UDF:
    # - SQL argument types: two DOUBLE parameters (x, y)
    # - SQL return type: DOUBLE
    # - fn receives GPU Columns and returns a GPU Column (pa_gpu.div preserves nulls)
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_div",
        lambda a, b: pa_gpu.div(a, b),
        ["DOUBLE", "DOUBLE"],
        "DOUBLE",
        device=dev,
    )

    # Call gpu_div from normal SQL over an inline VALUES relation:
    # ('a', 10, 2) -> 5.0; rows with NULL in either argument stay NULL.
    rows = con.execute(
        """
        SELECT name, gpu_div(x, y) AS ratio
        FROM (VALUES
            ('a', 10.0, 2.0),
            ('b', NULL, 4.0),
            ('c', 30.0, NULL)
        ) t(name, x, y)
        ORDER BY name
        """
    ).fetchall()

    # Convert SQL rows to a dict keyed by name for order-independent assertions.
    by_name = dict(rows)
    assert by_name["a"] == 5.0
    assert by_name["b"] is None
    assert by_name["c"] is None
    print("duckdb_example.py OK")


if __name__ == "__main__":
    main()

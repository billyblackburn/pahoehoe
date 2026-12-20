"""DuckDB plugin: register a GPU Arrow UDF and call it from ordinary SQL.

Requires optional DuckDB + PyArrow:
    pip install duckdb pyarrow

Run:
    python examples/plugins/duckdb_example.py
"""

from __future__ import annotations

import duckdb
import pahoe
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    con = duckdb.connect()
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_div",
        lambda a, b: pa_gpu.div(a, b),
        ["DOUBLE", "DOUBLE"],
        "DOUBLE",
        device=dev,
    )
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
    by_name = dict(rows)
    assert by_name["a"] == 5.0
    assert by_name["b"] is None
    assert by_name["c"] is None
    print("duckdb_example.py OK")


if __name__ == "__main__":
    main()

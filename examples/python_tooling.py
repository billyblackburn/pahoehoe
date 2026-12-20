"""Show pahoehoe plugins with traditional Python tooling: NumPy, PyArrow, Polars, DuckDB.

SciPy, pandas, PyTorch, ArviZ, GeoPandas, Lonboard, and IPython recipes live in
``examples/plugins/`` (their packages are optional and lazy-imported).

Run:
    python examples/python_tooling.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pahoe
import polars as pl
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()

    # 1. NumPy: standard ufuncs / NEP-18 functions on a pahoe.Array.
    x_np = np.arange(8, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_allclose(np.cumsum(x).to_numpy(), np.cumsum(x_np))
    np.testing.assert_array_equal(np.sort(x).to_numpy(), np.sort(x_np))

    # 2. PyArrow: Arrow C Data Interface around pahoe.arrow.Column.
    x_pa = pa.array([10.0, None, 30.0], type=pa.float64())
    y_pa = pa.array([2.0, 4.0, None], type=pa.float64())
    ratio_col = pa_gpu.div(
        pa_gpu.Column.from_arrow(x_pa, device=dev),
        pa_gpu.Column.from_arrow(y_pa, device=dev),
    )
    assert ratio_col.to_pyarrow().to_pylist() == [5.0, None, None]

    # 3. Polars: inline GPU plugin expression inside a normal LazyFrame.
    df = pl.DataFrame(
        {
            "name": ["a", "b", "c"],
            "x": [10.0, None, 30.0],
            "y": [2.0, 4.0, None],
        }
    )
    out = (
        df.lazy()
        .with_columns(
            pa_gpu.polars_expr(
                lambda a, b: pa_gpu.div(a, b),
                "x",
                "y",
                return_dtype=pl.Float64,
                device=dev,
            ).alias("ratio")
        )
        .filter(pl.col("ratio").is_not_null())
        .collect()
    )
    assert out["name"].to_list() == ["a"]
    assert float(out["ratio"][0]) == 5.0

    # 4. DuckDB: register a GPU Arrow UDF, then call it from ordinary SQL.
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

    print("python_tooling.py OK (NumPy, PyArrow, Polars, DuckDB plugins on Vulkan)")


if __name__ == "__main__":
    main()

"""Show pahoehoe plugins with traditional Python tooling: NumPy, PyArrow, Polars, DuckDB.

Stepping in for (same public calls in each library, GPU kernels underneath):
- NumPy's CPU ``np.cumsum`` / ``np.sort`` implementations.
- PyArrow's CPU elementwise divide (``pyarrow.compute.divide``) via a GPU ``Column``.
- A custom Polars column expression (the role of ``pl.Expr.map_batches`` / a Python UDF).
- A scalar DuckDB SQL function normally written via ``con.create_function(..., type="arrow")``.
Polars/DuckDB keep their own planner/SQL engine; only the kernel runs on Vulkan.

The Arrow/dataframe sections run the same NULL-preserving GPU ``x / y`` kernel inside
ordinary PyArrow, Polars, and DuckDB APIs; the NumPy section uses stock NumPy functions on
a Vulkan-backed ``pahoe.Array``. PyArrow/Polars/DuckDB are optional and imported only here,
never by top-level ``import pahoe``.

SciPy, pandas, DLPack, ArviZ, GeoPandas, Lonboard, and IPython recipes live in
``examples/integrations/`` (their packages are optional and lazy-imported).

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
    # Acquire one Vulkan device and share it across all bridges so every GPU Column/Array
    # belongs to the same device (required by binary ops).
    dev = pahoe.default_device()

    # 1. NumPy: standard ufuncs / NEP-18 functions dispatch through pahoe.Array.
    x_np = np.arange(8, dtype=np.float32)
    # The only pahoe-specific call is the upload; subsequent np.* calls stay standard NumPy.
    x = pahoe.asarray(x_np, device=dev)
    # Parallel prefix scan + stable GPU sort; copy results back to NumPy for reference checks.
    np.testing.assert_allclose(np.cumsum(x).to_numpy(), np.cumsum(x_np))
    np.testing.assert_array_equal(np.sort(x).to_numpy(), np.sort(x_np))

    # 2. PyArrow: Arrow C Data Interface around pahoe.arrow.Column.
    # Values and validity bitmaps are imported into GPU buffers; pa_gpu.div preserves nulls.
    x_pa = pa.array([10.0, None, 30.0], type=pa.float64())
    y_pa = pa.array([2.0, 4.0, None], type=pa.float64())
    ratio_col = pa_gpu.div(
        pa_gpu.Column.from_arrow(x_pa, device=dev),
        pa_gpu.Column.from_arrow(y_pa, device=dev),
    )
    # Row 0: 10/2=5.0; row 1 has a null numerator and row 2 a null denominator -> both null.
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
        df.lazy()  # build a lazy query plan; multiple optimizations can push into it
        .with_columns(
            # The callback receives Polars columns as GPU Columns; return_dtype tells Polars
            # the output schema up front, and alias() names the new expression.
            pa_gpu.polars_expr(
                lambda a, b: pa_gpu.div(a, b),
                "x",
                "y",
                return_dtype=pl.Float64,
                device=dev,
            ).alias("ratio")
        )
        # Filtering stays in native Polars; only row "a" has a non-null ratio (5.0).
        .filter(pl.col("ratio").is_not_null())
        .collect()
    )
    assert out["name"].to_list() == ["a"]
    assert float(out["ratio"][0]) == 5.0

    # 4. DuckDB: register a GPU Arrow UDF, then call it from ordinary SQL.
    con = duckdb.connect()
    # Register gpu_div as a vectorized Arrow UDF: DuckDB handles SQL typing/batching,
    # while each batch's columns are uploaded to GPU Columns and computed by pa_gpu.div.
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_div",
        lambda a, b: pa_gpu.div(a, b),
        ["DOUBLE", "DOUBLE"],  # SQL parameter types of (x, y)
        "DOUBLE",  # SQL return type
        device=dev,
    )
    # SQL NULLs (rows b and c) propagate through the GPU validity bitmaps and return NULL.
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
    assert by_name["a"] == 5.0  # only row with both inputs present
    assert by_name["b"] is None
    assert by_name["c"] is None

    print("python_tooling.py OK (NumPy, PyArrow, Polars, DuckDB plugins on Vulkan)")


if __name__ == "__main__":
    main()

"""Show pahoehoe plugins with traditional Python tooling: NumPy, PyArrow, Polars, DuckDB.

SciPy, pandas, PyTorch, ArviZ, GeoPandas, Lonboard, and IPython recipes live in
``docs/plugins.md`` (their packages are optional and lazy-imported).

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
from pahoe import eda


def main() -> None:
    dev = pahoe.default_device()

    # 1. NumPy: standard ufuncs / NEP-18 functions on a pahoe.Array.
    x_np = np.arange(8, dtype=np.float32)
    x = pahoe.asarray(x_np, device=dev)
    np.testing.assert_allclose(np.cumsum(x).to_numpy(), np.cumsum(x_np))
    np.testing.assert_array_equal(np.sort(x).to_numpy(), np.sort(x_np))

    # 2. PyArrow: Arrow C Data Interface around pahoe.arrow.Column.
    gen_pa = pa.array([87.6, None, 10.0, 20000.0], type=pa.float64())
    cap_pa = pa.array([100.0, 50.0, 0.0, 2000.0], type=pa.float64())
    cf_col = eda.capacity_factor(
        pa_gpu.from_arrow(gen_pa, device=dev),
        pa_gpu.from_arrow(cap_pa, device=dev),
        name="capacity_factor",
    )
    cf_pa = cf_col.to_pyarrow().to_pylist()
    assert abs(cf_pa[0] - 0.1) < 1e-6 and cf_pa[1] is None and cf_pa[2] == 0.0
    assert abs(cf_pa[3] - 20000.0 / (2000.0 * 8.76)) < 1e-6

    # 3. Polars: inline GPU plugin expression inside a LazyFrame, keeping the Polars planner.
    plants = pl.DataFrame(
        {
            "plant": ["solar", "missing", "zero", "nuclear"],
            "gen_gwh": [87.6, None, 10.0, 20000.0],
            "cap_mw": [100.0, 50.0, 0.0, 2000.0],
        }
    )
    audit = (
        plants.lazy()
        .with_columns(
            pa_gpu.polars_expr(
                lambda g, c: eda.capacity_factor(g, c),
                "gen_gwh",
                "cap_mw",
                return_dtype=pl.Float64,
                device=dev,
            ).alias("capacity_factor")
        )
        .filter(pl.col("capacity_factor") > 1.0)
        .collect()
    )
    assert audit["plant"].to_list() == ["nuclear"]
    assert abs(float(audit["capacity_factor"][0]) - 20000.0 / (2000.0 * 8.76)) < 1e-6
    assert isinstance(cf_col.to_polars("cf"), pl.Series)

    # 4. DuckDB: register a GPU Arrow UDF, then call it from ordinary SQL.
    con = duckdb.connect()
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_cf",
        lambda g, c: eda.capacity_factor(g, c),
        ["DOUBLE", "DOUBLE"],
        "DOUBLE",
        device=dev,
    )
    rows = con.execute(
        """
        SELECT plant, gpu_cf(gen_gwh, cap_mw) AS cf
        FROM (VALUES
            ('solar', 87.6, 100.0),
            ('missing', NULL, 50.0),
            ('zero', 10.0, 0.0),
            ('nuclear', 20000.0, 2000.0)
        ) t(plant, gen_gwh, cap_mw)
        ORDER BY plant
        """
    ).fetchall()
    by_plant = dict(rows)
    assert by_plant["missing"] is None
    assert by_plant["zero"] == 0.0
    assert abs(by_plant["nuclear"] - 20000.0 / (2000.0 * 8.76)) < 1e-6

    print("python_tooling.py OK (NumPy, PyArrow, Polars, DuckDB plugins on Vulkan)")


if __name__ == "__main__":
    main()

# Arrow C Data & Stream integrations (`pahoe.arrow`)

[Back to integrations](../README.md) · [Standard doc](../../../docs/standards/arrow-c-data.md) · [Conformance tests](../../../tests/conformance/arrow/)

Dataframe and SQL engines exchange nullable columns and multi-chunk streams with `pahoe.arrow` via the Arrow C Data Interface (`__arrow_c_array__` / `__arrow_c_stream__`) with Kleene null propagation.

## Quick start (PyArrow / Polars / DuckDB)

```python
import pahoe
import polars as pl
from pahoe import arrow as pa_gpu

dev = pahoe.default_device()
df = pl.LazyFrame({"x": [1.0, None, 4.0, 9.0]})
out = df.with_columns(
    pa_gpu.polars_expr("x", lambda c: pa_gpu.sqrt(c), device=dev).alias("sqrt_x")
).collect()
```

## Runnable scripts

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`pyarrow_example.py`](pyarrow_example.py) | Arrow `Column` import/export and GPU compute | `pyarrow` |
| [`polars_example.py`](polars_example.py) | `polars_expr` inline GPU expression in a `LazyFrame` | `polars`, `pyarrow` |
| [`duckdb_example.py`](duckdb_example.py) | `register_duckdb_udf` called directly from SQL | `duckdb`, `pyarrow` |
| [`arrow_stream_example.py`](arrow_stream_example.py) | Custom `__arrow_c_array__` / multi-chunk `__arrow_c_stream__` producers | `pyarrow` |
| [`pandas_example.py`](pandas_example.py) | `pandas_apply`, `Column.from_pandas` / `to_pandas` | `pandas`, `pyarrow` |
| [`narwhals_example.py`](narwhals_example.py) | Dataframe-agnostic GPU pipeline across pandas / Polars / PyArrow | `narwhals`, `polars`, `pyarrow` |
| [`ibis_example.py`](ibis_example.py) | Ibis join/group_by on DuckDB + GPU Arrow math + Parquet | `ibis-framework`, `duckdb`, `pyarrow` |
| [`datafusion_example.py`](datafusion_example.py) | DataFusion SQL plans over Arrow + GPU math + Parquet | `datafusion`, `pyarrow` |
| [`lance_example.py`](lance_example.py) | Versioned Lance dataset scan + GPU math + time travel | `pylance`, `pyarrow` |
| [`geoarrow_example.py`](geoarrow_example.py) | GeoArrow points and GeoParquet export | `pyarrow` |
| [`geopandas_example.py`](geopandas_example.py) | `to_geopandas` GeoDataFrame bridge | `geopandas`, `pyarrow` |
| [`lonboard_example.py`](lonboard_example.py) | `to_lonboard_layer` map layer bridge | `lonboard`, `pyarrow` |

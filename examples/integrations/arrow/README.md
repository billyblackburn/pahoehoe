# Arrow C Data & Stream integrations (`pahoe.arrow`)

[Back to integrations](../README.md) · [Standard doc](../../../docs/standards/arrow-c-data.md) · [Conformance tests](../../../tests/conformance/arrow/)

Dataframe and SQL engines exchange nullable columns and multi-chunk streams with `pahoe.arrow` via the Arrow C Data Interface (`__arrow_c_array__` / `__arrow_c_stream__`) with Kleene null propagation.

## Quick start (Polars + `pahoe.arrow`)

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

## Flagship scripts

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`pyarrow_example.py`](pyarrow_example.py) | Arrow `Column` import/export and GPU compute | `pyarrow` |
| [`pandas_example.py`](pandas_example.py) | `pandas_apply` GPU Series arithmetic + `Column.from_pandas`/`to_pandas` | `pandas`, `pyarrow` |
| [`polars_example.py`](polars_example.py) | `polars_expr` inline GPU expression in a `LazyFrame` | `polars`, `pyarrow` |
| [`duckdb_example.py`](duckdb_example.py) | `register_duckdb_udf` called directly from SQL | `duckdb`, `pyarrow` |
| [`arrow_stream_example.py`](arrow_stream_example.py) | Custom `__arrow_c_array__` / multi-chunk `__arrow_c_stream__` producers | `pyarrow` |
| [`geoarrow_example.py`](geoarrow_example.py) | GeoArrow points and GeoParquet export | `pyarrow` |

Other Arrow-compatible engines (pandas, Narwhals, Ibis, DataFusion, Lance, GeoPandas, Lonboard) share this exact same C Data / GeoArrow boundary — see [`../ecosystem_guide.md`](../ecosystem_guide.md).

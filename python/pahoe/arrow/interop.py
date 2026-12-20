"""Inline engine adapters for DuckDB (Arrow UDFs) and Polars (`map_batches` / `LazyFrame`).

Zero query-engine duplication: DuckDB and Polars keep their own SQL / lazy query
planners, Parquet readers, joins, and filters, handing Arrow batches across the
Arrow C Data Interface to `pahoe.arrow.Column` only for GPU Slang kernels.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Sequence, Union

from ..array import default_device
from ..runtime import Device
from .column import Column


def _to_gpu_column(arr: Any, dev: Device) -> Column:
    """Convert a PyArrow Array/ChunkedArray or Polars Series to a GPU `Column`."""
    if hasattr(arr, "combine_chunks"):
        arr = arr.combine_chunks()
    elif hasattr(arr, "rechunk"):
        arr = arr.rechunk()
    return Column.from_arrow(arr, device=dev)


def register_duckdb_udf(
    con: Any,
    name: str,
    fn: Callable[..., Column],
    param_types: Sequence[Any],
    return_type: Any,
    *,
    device: Optional[Device] = None,
    null_handling: str = "special",
) -> None:
    """Register a GPU `Column`-level function as a vectorized DuckDB Arrow UDF.

    Parameters
    ----------
    con:
        An active `duckdb.DuckDBPyConnection`.
    name:
        SQL function name (callable inline via `SELECT <name>(col1, col2) FROM ...`).
    fn:
        Callable taking one or more `pahoe.arrow.Column` arguments and returning a
        `pahoe.arrow.Column` of the same length.
    param_types:
        Sequence of DuckDB SQL types (e.g. `["DOUBLE", "DOUBLE"]`).
    return_type:
        DuckDB SQL return type (e.g. `"DOUBLE"`).
    device:
        Optional Vulkan `pahoe.Device` (defaults to `pahoe.default_device()`).
    null_handling:
        DuckDB null handling mode; defaults to `"special"` so NULLs flow through
        to `pahoe.arrow`'s GPU validity bitmaps with exact Kleene semantics.
    """
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(
            "register_duckdb_udf() requires 'pyarrow' for DuckDB Arrow UDF handoff."
        ) from exc

    dev = device or default_device()

    def _arrow_udf(*args: Any) -> Any:
        gpu_cols = [_to_gpu_column(a, dev) for a in args]
        out_col = fn(*gpu_cols)
        if not isinstance(out_col, Column):
            raise TypeError(
                f"DuckDB GPU UDF {name!r} must return a pahoe.arrow.Column, got {type(out_col).__name__}"
            )
        return pa.array(out_col)

    # DuckDB inspects the callable's positional arity against len(param_types).
    _arrow_udf.__signature__ = inspect.Signature(
        [
            inspect.Parameter(f"arg{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for i in range(len(param_types))
        ]
    )

    con.create_function(
        name,
        _arrow_udf,
        list(param_types),
        return_type,
        type="arrow",
        null_handling=null_handling,
    )


def polars_batch_fn(
    fn: Callable[[Column], Column],
    *,
    device: Optional[Device] = None,
) -> Callable[[Any], Any]:
    """Wrap a single-column GPU `fn(col) -> Column` for Polars `Expr.map_batches()`.

    Example
    -------
    ```python
    lf.with_columns(
        pl.col("x").map_batches(pahoe.arrow.polars_batch_fn(gpu_fn), return_dtype=pl.Float64)
    )
    ```
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars_batch_fn() requires optional dependency 'polars'.") from exc

    dev = device or default_device()

    def _batch(series: Any) -> Any:
        col = _to_gpu_column(series, dev)
        out_col = fn(col)
        if not isinstance(out_col, Column):
            raise TypeError(
                f"Polars GPU batch function must return a pahoe.arrow.Column, got {type(out_col).__name__}"
            )
        return pl.from_arrow(out_col)

    return _batch


def polars_expr(
    fn: Callable[..., Column],
    *exprs: Union[str, Any],
    return_dtype: Any = None,
    device: Optional[Device] = None,
) -> Any:
    """Build a Polars `Expr` that runs a single- or multi-column GPU `Column` kernel inline.

    Works on both `pl.DataFrame` and `pl.LazyFrame`, preserving Polars' lazy planner
    (predicate pushdown, projection pushdown, and streaming batches).

    Example
    -------
    ```python
    lf.with_columns(
        pahoe.arrow.polars_expr(gpu_cf, "gen_gwh", "cap_mw", return_dtype=pl.Float64).alias("cf")
    )
    ```
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars_expr() requires optional dependency 'polars'.") from exc

    if not exprs:
        raise ValueError("polars_expr() requires at least one column name or Polars Expr")

    dev = device or default_device()
    pl_exprs = [pl.col(e) if isinstance(e, str) else e for e in exprs]

    if len(pl_exprs) == 1:
        return pl_exprs[0].map_batches(
            polars_batch_fn(fn, device=dev),
            return_dtype=return_dtype,
        )

    # Alias inputs to deterministic positional names inside pl.struct() so expressions
    # with duplicate/unnamed outputs never collide.
    field_names = [f"__p{i}" for i in range(len(pl_exprs))]
    struct_expr = pl.struct([e.alias(name) for e, name in zip(pl_exprs, field_names)])

    def _multi_batch(struct_series: Any) -> Any:
        gpu_cols = [_to_gpu_column(struct_series.struct.field(name), dev) for name in field_names]
        out_col = fn(*gpu_cols)
        if not isinstance(out_col, Column):
            raise TypeError(
                f"Polars GPU expr function must return a pahoe.arrow.Column, got {type(out_col).__name__}"
            )
        return pl.from_arrow(out_col)

    return struct_expr.map_batches(_multi_batch, return_dtype=return_dtype)


def pandas_apply(
    fn: Callable[..., Column],
    *series: Any,
    name: Optional[str] = None,
    device: Optional[Device] = None,
) -> Any:
    """Apply a GPU `Column`-level function to one or more `pandas.Series` and return a `pandas.Series`.

    Example
    -------
    ```python
    df["ratio"] = pahoe.arrow.pandas_apply(pa_gpu.div, df["a"], df["b"], name="ratio")
    ```
    """
    if not series:
        raise ValueError("pandas_apply() requires at least one pandas.Series argument")
    dev = device or default_device()
    gpu_cols = [Column.from_pandas(s, device=dev) for s in series]
    out_col = fn(*gpu_cols)
    if not isinstance(out_col, Column):
        raise TypeError(
            f"pandas_apply() GPU function must return a pahoe.arrow.Column, got {type(out_col).__name__}"
        )
    return out_col.to_pandas(name=name)

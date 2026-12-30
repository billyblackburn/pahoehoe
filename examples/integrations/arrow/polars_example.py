"""Polars plugin: run a GPU kernel inline in a normal Polars LazyFrame expression.

Stepping in for: a custom Polars column expression (the role of
``pl.Expr.map_batches`` / a Python UDF), but executed by a Slang kernel on Vulkan inside the
normal ``with_columns`` plan. Polars still parses SQL/expressions, optimizes the lazy plan,
filters rows, and collects the result.

Requires optional Polars + PyArrow:
    pip install polars pyarrow

Run:
    python examples/integrations/arrow/polars_example.py
"""

from __future__ import annotations

import pahoe
import polars as pl
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()

    # Row "a" has both inputs; rows "b" and "c" each have one NULL to exercise propagation.
    df = pl.DataFrame({"name": ["a", "b", "c"], "x": [10.0, None, 30.0], "y": [2.0, 4.0, None]})

    out = (
        df.lazy()  # build a LazyFrame plan; execution is deferred until collect()
        .with_columns(
            # polars_expr turns a Column->Column Python callback into a native Polars Expr.
            # return_dtype tells the planner the schema up front without running the kernel;
            # alias() names the output column produced from x and y.
            pa_gpu.polars_expr(
                lambda a, b: pa_gpu.div(a, b),
                "x",
                "y",
                return_dtype=pl.Float64,
                device=dev,
            ).alias("ratio")
        )
        # Filtering remains native Polars: drop rows whose GPU ratio is NULL.
        .filter(pl.col("ratio").is_not_null())
        .collect()
    )
    # Only row "a" survives (10 / 2 = 5.0); rows "b" and "c" have a NULL input.
    assert out["name"].to_list() == ["a"]
    assert float(out["ratio"][0]) == 5.0
    print("polars_example.py OK")


if __name__ == "__main__":
    main()

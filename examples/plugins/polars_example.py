"""Polars plugin: run a GPU kernel inline in a normal Polars LazyFrame expression.

Requires optional Polars + PyArrow:
    pip install polars pyarrow

Run:
    python examples/plugins/polars_example.py
"""

from __future__ import annotations

import pahoe
import polars as pl
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    df = pl.DataFrame({"name": ["a", "b", "c"], "x": [10.0, None, 30.0], "y": [2.0, 4.0, None]})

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
    print("polars_example.py OK")


if __name__ == "__main__":
    main()

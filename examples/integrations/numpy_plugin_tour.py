import marimo

__generated_with = "0.26.1"
app = marimo.App(width="columns", app_title="pahoehoe — Python plugin tour")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pahoe

    return mo, np, pahoe


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.md(
        f"""
        # pahoehoe plugin tour

        **Vulkan device:** `{info.name}` — Vulkan API `{info.api_version}`
        **float64 support:** `{info.has_float64}`

        Move the sliders below, edit any cell, or open the examples in
        `examples/integrations/` to see the CPU-library bridge patterns.
        """
    )
    return dev, info


@app.cell
def _(mo):
    rows = mo.ui.slider(3, 10, value=6, label="matrix size")
    scale = mo.ui.slider(0.5, 2.5, step=0.25, value=1.25, label="scale")
    q = mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="quantile q")
    mo.hstack([rows, scale, q], justify="start", gap=1.0)
    return q, rows, scale


@app.cell
def _(dev, info, mo, np, pahoe, q, rows, scale):
    x_np = (
        (np.arange(rows.value * rows.value, dtype=np.float32).reshape(rows.value, rows.value) % 7) - 3.0
    ) * scale.value
    x = pahoe.asarray(x_np, device=dev)

    y_exp = np.exp(x)
    y_cumsum = np.cumsum(x, axis=1)
    y_sorted = np.sort(x, axis=1)
    y_order = np.argsort(x, axis=1)
    y_quant = np.quantile(x, q.value, axis=1)
    y_rfft = np.fft.rfft2(x)

    checks = {
        "np.exp": bool(np.allclose(y_exp.to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)),
        "np.cumsum": bool(np.allclose(y_cumsum.to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-5, atol=1e-4)),
        "np.sort": bool(np.allclose(y_sorted.to_numpy(), np.sort(x_np, axis=1))),
        "np.argsort": bool(np.array_equal(y_order.to_numpy(), np.argsort(x_np, axis=1, kind="stable"))),
        "np.quantile": bool(np.allclose(y_quant.to_numpy(), np.quantile(x_np, q.value, axis=1), rtol=2e-5, atol=2e-5)),
        "np.fft.rfft2": bool(np.allclose(y_rfft.to_numpy(), np.fft.rfft2(x_np), rtol=1e-3, atol=1e-3)),
    }
    table = "\n".join(f"| `{name}` | {'✅' if ok else '❌'} |" for name, ok in checks.items())
    mo.md(
        f"""
        ## NumPy plugin

        `pahoe.asarray` uploads a **{x.shape}** `{x.dtype}` array to `{info.name}`.
        Standard `np.*` calls stay unchanged through NEP-13/NEP-18 dispatch:

        | NumPy call | matches CPU NumPy |
        | --- | --- |
        {table}

        `np.quantile(x, {q.value}, axis=1)` first row: `{np.round(y_quant.to_numpy()[:1], 5)}`
        """
    )


@app.cell
def _(dev, mo, np, pahoe, q, rows, scale):
    f64_np = (
        (np.arange(rows.value * rows.value, dtype=np.float64).reshape(rows.value, rows.value) % 11) - 5.0
    ) * scale.value
    f64 = pahoe.asarray(f64_np, dtype=pahoe.float64, device=dev)
    f64_cumsum = pahoe.cumsum(f64, axis=1)
    f64_quant = pahoe.quantile(f64, [0.25, q.value, 0.75], axis=1)

    int_np = (np.arange(rows.value * rows.value, dtype=np.int32).reshape(rows.value, rows.value) % 4)
    int_dev = pahoe.asarray(int_np, device=dev)
    u_vals, u_idx, u_inv, u_cnt = pahoe.unique(
        int_dev,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )

    f64_ok = bool(np.allclose(f64_cumsum.to_numpy(), np.cumsum(f64_np, axis=1), rtol=1e-10, atol=1e-10))
    quant_ok = bool(np.allclose(f64_quant.to_numpy(), np.quantile(f64_np, [0.25, q.value, 0.75], axis=1), rtol=1e-10, atol=1e-10))
    mo.md(
        f"""
        ## Newer GPU parity features

        - **float64 prefix scan**: `pahoe.cumsum(f64, axis=1)` → `{f64_cumsum.dtype}`, matches CPU: **{f64_ok}**
        - **float64 quantiles**: `pahoe.quantile(f64, [...], axis=1)` → shape `{f64_quant.shape}`, matches CPU: **{quant_ok}**
        - **`unique(axis=0)`**: `{u_vals.shape[0]}` unique rows, counts `{u_cnt.to_numpy().tolist()}`, first indices `{u_idx.to_numpy().tolist()}`
        """
    )


@app.cell
def _(dev, mo, np, pahoe, rows, scale):
    n = rows.value
    base_np = (np.arange(n * n, dtype=np.float64).reshape(n, n) + 1.0) * scale.value
    base_gpu = pahoe.asarray(base_np, dtype=pahoe.float64, device=dev)

    dev.reset_stats()
    shifted = (base_gpu + 1.25) * 2.0
    pos = pahoe.where(shifted > 0.0, pahoe.sqrt(pahoe.abs(shifted)), 0.0)
    csum = pahoe.cumsum(pos, axis=1)
    row_means = pahoe.mean(csum, axis=1)
    mid = dev.stats()

    dev.reset_stats()
    out_np = row_means.to_numpy()
    dl = dev.stats()

    mo.md(
        f"""
        ## GPU residency proof (`Device.stats()`)

        Composed float64 pipeline (`add` → `mul` → `where`/`sqrt`/`abs` → `cumsum` → `mean`)
        on `{base_gpu.shape}` between initial upload and final `.to_numpy()`:

        | Phase | Dispatches | Host uploads | Host downloads |
        | --- | ---: | ---: | ---: |
        | Pipeline on GPU | `{mid.dispatches}` | `{mid.uploads}` (`{mid.upload_bytes}` B) | `{mid.downloads}` (`{mid.download_bytes}` B) |
        | Final `.to_numpy()` | `{dl.dispatches}` | `{dl.uploads}` | `{dl.downloads}` (`{dl.download_bytes}` B) |

        Result (`{out_np.dtype}`): `{np.round(out_np, 4).tolist()}` — set `PAHOE_TRACE=1` to log every transfer & dispatch to stderr.
        """
    )


@app.cell
def _(dev, mo):
    import importlib.util

    cards = []
    if importlib.util.find_spec("pyarrow") is not None:
        import pyarrow as pa
        from pahoe import arrow as pa_gpu

        col = pa_gpu.Column.from_arrow(pa.array([10.0, None, 30.0], type=pa.float64()), device=dev)
        filled = pa_gpu.fill_null(col, 0.0)
        cards.append(
            f"**PyArrow** — `Column.from_arrow` → `{col.to_pyarrow().to_pylist()}`; "
            f"GPU `fill_null(0)` → `{filled.to_pyarrow().to_pylist()}`"
        )
    else:
        cards.append("**PyArrow** — not installed (`pip install pyarrow`)")

    if importlib.util.find_spec("polars") is not None:
        import polars as pl
        from pahoe import arrow as pa_gpu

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
            .collect()
        )
        cards.append(f"**Polars** — lazy `with_columns` GPU divide, non-null rows: `{out.to_dicts()}`")
    else:
        cards.append("**Polars** — not installed (`pip install polars pyarrow`)")

    if importlib.util.find_spec("duckdb") is not None:
        import duckdb
        from pahoe import arrow as pa_gpu

        con = duckdb.connect()
        pa_gpu.register_duckdb_udf(
            con,
            "gpu_div",
            lambda a, b: pa_gpu.div(a, b),
            ["DOUBLE", "DOUBLE"],
            "DOUBLE",
            device=dev,
        )
        sql_rows = con.execute(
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
        cards.append(f"**DuckDB** — SQL `gpu_div(x, y)` UDF: `{sql_rows}`")
    else:
        cards.append("**DuckDB** — not installed (`pip install duckdb pyarrow`)")

    mo.md("## More Python-library plugins\n\n" + "\n\n".join(f"- {c}" for c in cards))


@app.cell
def _(mo):
    mo.md("""
    ### Try editing
    - Change the slider values and watch every cell react.
    - Edit the shader or NumPy expressions in a cell and run it.
    - Other examples live in `examples/integrations/` (`numpy_example.py`, `polars_example.py`,
      `pyarrow_example.py`, `duckdb_example.py`, `marimo_guide.md`, …).
    """)


if __name__ == "__main__":
    app.run()

"""Narwhals plugin: one dataframe-agnostic GPU column pipeline for pandas, Polars & PyArrow.

Stepping in for: maintaining a separate pahoe.arrow glue function per dataframe library.
Narwhals wraps pandas, Polars, and PyArrow frames with one API: export the frame through
Arrow once, run GPU elementwise, Kleene-null, and reduction ops in ``pahoe.arrow``, then
rebuild the result in the caller's native type via ``to_native()``.

Requires optional Narwhals + PyArrow (pandas and Polars are optional backends exercised
when installed):
    pip install narwhals pyarrow
    pip install pandas polars    # optional native frames

Run:
    python examples/integrations/arrow/narwhals_example.py
"""

from __future__ import annotations

import math

import pahoe


def gpu_enrich(native_frame, *, device):
    """Add GPU-computed columns to any Narwhals-supported frame and return its native type."""
    import narwhals as nw
    import pyarrow as pa
    from pahoe import arrow as pa_gpu

    # Wrap pandas / Polars / PyArrow with one dataframe-agnostic interface, then cross
    # the Arrow boundary once (PyCapsule-backed table) instead of branching per backend.
    df = nw.from_native(native_frame)
    table = df.to_arrow()

    # GPU column math: elementwise division with NULL propagation.
    x = pa_gpu.Column.from_arrow(table["x"], device=device)
    y = pa_gpu.Column.from_arrow(table["y"], device=device)
    ratio = pa_gpu.div(x, y)

    # GPU Kleene 3-valued logic: False & NULL -> False, True & NULL -> NULL.
    active = pa_gpu.Column.from_arrow(table["active"], device=device)
    enabled = pa_gpu.Column.from_arrow(table["enabled"], device=device)
    both = pa_gpu.kleene_and(active, enabled)

    # GPU reduction (null-skipping mean) feeding another GPU elementwise op.
    mean_x = pa_gpu.mean(x)
    mean_col = pa_gpu.Column.from_arrow(
        pa.array([mean_x] * table.num_rows, type=pa.float64()), device=device
    )
    x_share = pa_gpu.div(x, mean_col)

    result = (
        table.append_column("ratio", ratio.to_pyarrow())
        .append_column("both", both.to_pyarrow())
        .append_column("x_share", x_share.to_pyarrow())
    )
    # Reconstruct in the caller's backend and hand back its native dataframe type.
    return nw.from_arrow(result, backend=df.__native_namespace__()).to_native()


def main() -> None:
    # Check optional dependencies before allocating any GPU resources.
    try:
        import narwhals as nw
        import pyarrow as pa
    except ImportError as exc:
        raise SystemExit(
            "narwhals_example.py requires Narwhals + PyArrow: pip install narwhals pyarrow"
        ) from exc

    dev = pahoe.default_device()
    data = {
        "name": ["a", "b", "c", "d"],
        "x": [10.0, None, 30.0, 20.0],
        "y": [2.0, 4.0, None, 5.0],
        "active": [True, True, False, None],
        "enabled": [True, None, None, False],
    }

    # Build the same logical frame in each installed backend; PyArrow is always present.
    frames = []
    try:
        import pandas as pd

        frames.append(("pandas", pd.DataFrame(data)))
    except ImportError:
        pass
    try:
        import polars as pl

        frames.append(("polars", pl.DataFrame(data)))
    except ImportError:
        pass
    frames.append(
        (
            "pyarrow",
            pa.table(
                {
                    "name": pa.array(data["name"], type=pa.string()),
                    "x": pa.array(data["x"], type=pa.float64()),
                    "y": pa.array(data["y"], type=pa.float64()),
                    "active": pa.array(data["active"], type=pa.bool_()),
                    "enabled": pa.array(data["enabled"], type=pa.bool_()),
                }
            ),
        )
    )

    tested = []
    for backend, native in frames:
        result = gpu_enrich(native, device=dev)
        assert type(result) is type(native), f"{backend}: native type was not preserved"
        out = nw.from_native(result)
        # pandas represents nullable float nulls as NaN while Polars/PyArrow use None;
        # both are the backend's native null representation and compare equal here.
        def matches(values, expected):
            if len(values) != len(expected):
                return False
            return all(
                (got is None or (isinstance(got, float) and math.isnan(got)))
                if exp is None
                else got == exp
                for got, exp in zip(values, expected)
            )

        assert matches(out["ratio"].to_list(), [5.0, None, None, 4.0])
        assert out["both"].to_list() == [True, None, False, False]
        assert matches(out["x_share"].to_list(), [0.5, None, 1.5, 1.0])  # mean(x)=20 on GPU
        tested.append(backend)

    print(f"narwhals_example.py OK (backends={', '.join(tested)})")


if __name__ == "__main__":
    main()

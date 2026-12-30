"""Ibis plugin: relational plans in Ibis/DuckDB, GPU column math in pahoe.arrow.

Stepping in for: hand-written SQL strings around the DuckDB Arrow boundary. Ibis owns
joins, filters, group-by aggregates, and ordering on its default DuckDB backend; the
materialized PyArrow table crosses into ``pahoe.arrow`` for GPU elementwise/nulls/reduction
ops, then returns to Ibis via ``ibis.memtable(...)`` for downstream queries and Parquet I/O.

Requires optional Ibis with the DuckDB backend and PyArrow:
    pip install "ibis-framework[duckdb]" pyarrow

Run:
    python examples/integrations/arrow/ibis_example.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pahoe


def main() -> None:
    # Check optional dependencies before allocating any Vulkan resources.
    try:
        import ibis
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            'ibis_example.py requires Ibis + DuckDB + PyArrow: pip install "ibis-framework[duckdb]" pyarrow'
        ) from exc

    dev = pahoe.default_device()
    from pahoe import arrow as pa_gpu

    con = ibis.duckdb.connect()

    # In-memory tables; the relational work stays in Ibis expressions on DuckDB.
    plants = ibis.memtable(
        pa.table(
            {
                "plant": ["alpha", "beta", "gamma", "delta", "zero"],
                "region": ["west", "west", "east", "east", "west"],
                "mw": [100.0, 50.0, 200.0, 80.0, 0.0],
            }
        )
    )
    readings = ibis.memtable(
        pa.table(
            {
                "plant": ["alpha", "alpha", "beta", "gamma", "gamma", "delta", "zero"],
                "gwh": [200.0, 220.0, None, 300.0, 310.0, 190.0, 50.0],
            }
        )
    )
    grids = ibis.memtable(
        pa.table({"region": ["west", "east"], "grid": ["WECC", "ERCOT"]})
    )

    # Relational heavy lifting in Ibis: join, filter out zero-capacity plants, group_by and
    # sum readings per plant (DuckDB's SUM returns NULL for beta's all-null readings).
    expr = (
        readings.join(plants, "plant")
        .join(grids, "region")
        .filter(plants.mw > 0)
        .group_by(["plant", "region", "grid", "mw"])
        .aggregate(gwh=readings.gwh.sum())
        .order_by("plant")
    )
    table = con.to_pyarrow(expr)  # DuckDB -> Arrow boundary, keeping NULLs intact

    # GPU column math in pahoe.arrow: null-propagating division, null predicate, and a
    # null-skipping reduction feeding useful downstream data.
    mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
    gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
    gwh_per_mw = pa_gpu.div(gwh, mw)
    missing_generation = pa_gpu.is_null(gwh)
    total_gwh = pa_gpu.sum(gwh)
    assert math.isclose(total_gwh, 1220.0), f"unexpected GPU total_gwh={total_gwh}"

    gpu_table = table.append_column("gwh_per_mw", gwh_per_mw.to_pyarrow()).append_column(
        "missing_generation", missing_generation.to_pyarrow()
    )
    assert gpu_table["missing_generation"].to_pylist() == [False, True, False, False]
    ratios = gpu_table["gwh_per_mw"].to_pylist()
    assert ratios[1] is None
    assert math.isclose(ratios[0], 4.2) and math.isclose(ratios[2], 2.375)

    # Register the GPU-enriched Arrow table back in Ibis for downstream relational queries.
    gpu_plants = ibis.memtable(gpu_table)
    by_grid = (
        gpu_plants.group_by("grid")
        .aggregate(
            plants=gpu_plants.count(),
            total_mw=gpu_plants.mw.sum(),
            total_gwh=gpu_plants.gwh.sum(),
            mean_gwh_per_mw=gpu_plants.gwh_per_mw.mean(),
        )
        .order_by("grid")
    )
    rows = con.to_pyarrow(by_grid).to_pylist()
    assert [r["grid"] for r in rows] == ["ERCOT", "WECC"]
    assert rows[0]["plants"] == 2 and math.isclose(rows[0]["total_mw"], 280.0)
    assert math.isclose(rows[0]["total_gwh"], 800.0)
    assert math.isclose(rows[0]["mean_gwh_per_mw"], 2.7125)
    assert rows[1]["plants"] == 2 and math.isclose(rows[1]["total_mw"], 150.0)
    assert math.isclose(rows[1]["total_gwh"], 420.0)
    assert math.isclose(rows[1]["mean_gwh_per_mw"], 4.2)

    # The same GPU-enriched Ibis table writes directly to Parquet via DuckDB.
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "gpu_plants.parquet"
        gpu_plants.to_parquet(str(out_path))
        roundtrip = pq.read_table(out_path)
        assert roundtrip.column_names == gpu_table.column_names
        assert roundtrip.to_pylist() == gpu_table.to_pylist()

    print("ibis_example.py OK")


if __name__ == "__main__":
    main()

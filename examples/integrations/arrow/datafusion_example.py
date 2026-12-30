"""DataFusion plugin: SQL plans in DataFusion, GPU column math in pahoe.arrow.

Stepping in for: hand-written Python loops around Arrow tables for join/filter/group-by
work. DataFusion executes SQL over Arrow record batches (here a join, filter, group-by sum,
and ordering); the result crosses to ``pahoe.arrow`` for GPU division, null predicates, and
reductions, then returns as Arrow batches for downstream SQL and Parquet output.

Requires optional DataFusion + PyArrow:
    pip install datafusion pyarrow

Run:
    python examples/integrations/arrow/datafusion_example.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pahoe


def main() -> None:
    # Check optional dependencies before allocating any Vulkan resources.
    try:
        import datafusion
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "datafusion_example.py requires DataFusion + PyArrow: pip install datafusion pyarrow"
        ) from exc

    dev = pahoe.default_device()
    from pahoe import arrow as pa_gpu

    ctx = datafusion.SessionContext()
    plants = pa.table(
        {
            "plant": ["alpha", "beta", "gamma", "delta", "zero"],
            "region": ["west", "west", "east", "east", "west"],
            "mw": [100.0, 50.0, 200.0, 80.0, 0.0],
        }
    )
    readings = pa.table(
        {
            "plant": ["alpha", "alpha", "beta", "gamma", "gamma", "delta", "zero"],
            "gwh": [200.0, 220.0, None, 300.0, 310.0, 190.0, 50.0],
        }
    )
    ctx.register_record_batches("plants", [plants.to_batches()])
    ctx.register_record_batches("readings", [readings.to_batches()])

    # Relational heavy lifting in DataFusion SQL: join, filter, group_by sum, sort.
    table = ctx.sql(
        """
        SELECT r.plant, p.region, p.mw, SUM(r.gwh) AS gwh
        FROM readings r
        JOIN plants p ON r.plant = p.plant
        WHERE p.mw > 0
        GROUP BY r.plant, p.region, p.mw
        ORDER BY r.plant
        """
    ).to_arrow_table()

    # GPU column math in pahoe.arrow: null-propagating division, null predicate, reduction.
    mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
    gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
    gwh_per_mw = pa_gpu.div(gwh, mw)
    missing_generation = pa_gpu.is_null(gwh)
    total_gwh = pa_gpu.sum(gwh)
    assert math.isclose(total_gwh, 1220.0), f"unexpected GPU total_gwh={total_gwh}"
    assert missing_generation.to_pyarrow().to_pylist() == [False, True, False, False]

    gpu_table = table.append_column("gwh_per_mw", gwh_per_mw.to_pyarrow()).append_column(
        "missing_generation", missing_generation.to_pyarrow()
    )

    # Register the GPU-enriched Arrow table back in DataFusion and query it again.
    ctx.register_record_batches("gpu_plants", [gpu_table.to_batches()])
    summary = ctx.sql(
        """
        SELECT region,
               COUNT(*) AS plants,
               SUM(mw) AS total_mw,
               SUM(gwh) AS total_gwh,
               AVG(gwh_per_mw) AS mean_gwh_per_mw
        FROM gpu_plants
        GROUP BY region
        ORDER BY region
        """
    ).to_arrow_table()
    rows = summary.to_pylist()
    assert [r["region"] for r in rows] == ["east", "west"]
    assert rows[0]["plants"] == 2 and math.isclose(rows[0]["total_mw"], 280.0)
    assert math.isclose(rows[0]["total_gwh"], 800.0)
    assert math.isclose(rows[0]["mean_gwh_per_mw"], 2.7125)
    assert rows[1]["plants"] == 2 and math.isclose(rows[1]["total_mw"], 150.0)
    assert math.isclose(rows[1]["total_gwh"], 420.0)
    assert math.isclose(rows[1]["mean_gwh_per_mw"], 4.2)

    # DataFusion writes the enriched result to Parquet; verify with PyArrow.
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "gpu_plants.parquet"
        ctx.sql("SELECT * FROM gpu_plants ORDER BY plant").write_parquet(str(out_path))
        roundtrip = pq.read_table(out_path)
        assert roundtrip.to_pylist() == gpu_table.to_pylist()

    print("datafusion_example.py OK")


if __name__ == "__main__":
    main()

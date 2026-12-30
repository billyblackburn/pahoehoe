"""Lance plugin: versioned Lance dataset I/O with GPU column math in pahoe.arrow.

Stepping in for: loading a Lance dataset into NumPy/pandas just to transform columns. Lance
owns the versioned columnar store, Arrow schema, and scan/projection; rows cross into
``pahoe.arrow`` as one PyArrow table for GPU elementwise/nulls/reductions, and the enriched
table is written back as a new Lance version while prior versions stay readable.

Requires optional Lance (`pylance`) + PyArrow:
    pip install pylance pyarrow

Run:
    python examples/integrations/arrow/lance_example.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pahoe


def main() -> None:
    # Check optional dependencies before allocating any Vulkan resources.
    try:
        import lance
        import pyarrow as pa
    except ImportError as exc:
        raise SystemExit(
            "lance_example.py requires Lance + PyArrow: pip install pylance pyarrow"
        ) from exc

    dev = pahoe.default_device()
    from pahoe import arrow as pa_gpu

    source = pa.table(
        {
            "plant": pa.array(["alpha", "beta", "gamma"], type=pa.string()),
            "mw": pa.array([100.0, 50.0, 200.0], type=pa.float64()),
            "gwh": pa.array([420.0, None, 610.0], type=pa.float64()),
        }
    )

    with tempfile.TemporaryDirectory() as td:
        dataset_path = Path(td) / "plants.lance"
        ds = lance.write_dataset(source, str(dataset_path))
        assert ds.version == 1 and ds.count_rows() == 3

        # Lance scanner projects columns and returns a standard Arrow table for pahoe.arrow.
        table = ds.scanner(columns=["plant", "mw", "gwh"]).to_table()

        mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
        gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
        gwh_per_mw = pa_gpu.div(gwh, mw)
        missing_generation = pa_gpu.is_null(gwh)
        total_gwh = pa_gpu.sum(gwh)
        assert math.isclose(total_gwh, 1030.0), f"unexpected GPU total_gwh={total_gwh}"

        enriched = table.append_column("gwh_per_mw", gwh_per_mw.to_pyarrow()).append_column(
            "missing_generation", missing_generation.to_pyarrow()
        )
        ratios = enriched["gwh_per_mw"].to_pylist()
        assert ratios[1] is None
        assert math.isclose(ratios[0], 4.2) and math.isclose(ratios[2], 3.05)
        assert enriched["missing_generation"].to_pylist() == [False, True, False]

        # Commit the GPU-enriched table as Lance version 2; version 1 remains time-travelable.
        ds2 = lance.write_dataset(enriched, str(dataset_path), mode="overwrite")
        assert ds2.version == 2 and ds2.count_rows() == 3
        latest = ds2.to_table()
        assert latest.to_pylist() == enriched.to_pylist()

        original = lance.dataset(str(dataset_path), version=1).to_table()
        assert original.to_pylist() == source.to_pylist()

    print("lance_example.py OK")


if __name__ == "__main__":
    main()

"""GeoArrow plugin: build GeoArrow points and write GeoParquet with PyArrow.

Requires optional PyArrow:
    pip install pyarrow

Run:
    python examples/plugins/geoarrow_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe
import pyarrow as pa
import pyarrow.parquet as pq
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})

    with tempfile.TemporaryDirectory() as td:
        path = pa_gpu.to_geoparquet(
            table,
            Path(td) / "cities.parquet",
            bbox=[-155.09, 19.72, -122.33, 47.61],
        )
        schema_meta = pq.read_schema(path).metadata or {}
        assert b"geo" in schema_meta
    print("geoarrow_example.py OK")


if __name__ == "__main__":
    main()

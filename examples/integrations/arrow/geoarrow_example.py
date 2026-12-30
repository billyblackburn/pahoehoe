"""GeoArrow plugin: build GeoArrow points and write GeoParquet with PyArrow.

Builds a WGS84 point geometry column entirely on the GPU (as a pahoe.arrow.Column), wraps
it in an ordinary PyArrow table, and writes a GeoParquet 1.1.0 file with ``geo`` metadata
(including CRS and optional bounding box). Downstream readers such as GeoPandas, DuckDB
spatial, or Lonboard can consume the same GeoArrow layout.

Stepping in for: hand-building GeoArrow point arrays (for example with Shapely/GeoArrow helper
packages) and annotating Parquet output for GeoParquet consumers. The point column is built as a
GPU ``Column`` carrying ``geoarrow.point`` metadata; file I/O stays in PyArrow.

Requires optional PyArrow:
    pip install pyarrow

Run:
    python examples/integrations/arrow/geoarrow_example.py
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

    # Two WGS84 (EPSG:4326) lon/lat pairs: Hilo, HI and Seattle, WA. The helper creates a
    # geoarrow.point column: FixedSizeList<float64>[2] entries [lon, lat], with CRS metadata.
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )

    # Pair the GPU geometry Column with ordinary attribute columns in a PyArrow table.
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})

    with tempfile.TemporaryDirectory() as td:
        # Write GeoParquet with a [min_lon, min_lat, max_lon, max_lat] bbox; the writer stores
        # geometry encoding/type/CRS/bbox in the Parquet schema metadata under the "geo" key.
        path = pa_gpu.to_geoparquet(
            table,
            Path(td) / "cities.parquet",
            bbox=[-155.09, 19.72, -122.33, 47.61],
        )
        # Read only the Parquet schema metadata to confirm the GeoParquet footer was written.
        schema_meta = pq.read_schema(path).metadata or {}
        assert b"geo" in schema_meta
    # TemporaryDirectory cleans up cities.parquet on exit.
    print("geoarrow_example.py OK")


if __name__ == "__main__":
    main()

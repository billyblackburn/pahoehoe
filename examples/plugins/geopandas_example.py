"""GeoPandas plugin: convert a GeoArrow table into a geopandas.GeoDataFrame.

Requires optional GeoPandas + PyArrow:
    pip install geopandas pyarrow

Run:
    python examples/plugins/geopandas_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise SystemExit("geopandas_example.py requires GeoPandas: pip install geopandas") from exc

    dev = pahoe.default_device()
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})
    gdf = pa_gpu.to_geopandas(table)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert list(gdf["city"]) == ["Hilo", "Seattle"]
    print("geopandas_example.py OK")


if __name__ == "__main__":
    main()

"""GeoPandas plugin: convert a GeoArrow table into a geopandas.GeoDataFrame.

The table's point column uses GeoArrow metadata (``geoarrow.point`` + EPSG:4326), which
``pa_gpu.to_geopandas`` hands to GeoPandas' Arrow reader (or an in-memory GeoParquet
fallback) so geometry and CRS are reconstructed without manual WKB conversion.

Stepping in for: manually turning coordinate arrays into a ``geopandas.GeoDataFrame`` (for
example building ``shapely.Point`` objects). GeoPandas remains the consumer for geometry
operations and plotting.

Requires optional GeoPandas + PyArrow:
    pip install geopandas pyarrow

Run:
    python examples/integrations/arrow/geopandas_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    # Check the optional dependency before allocating a GPU device.
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise SystemExit("geopandas_example.py requires GeoPandas: pip install geopandas") from exc

    dev = pahoe.default_device()

    # Minimal GeoArrow table: two WGS84 lon/lat points with a city attribute.
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})

    # Convert to GeoPandas: the geometry column becomes the active geometry with its CRS,
    # while regular attribute columns and row order are preserved.
    gdf = pa_gpu.to_geopandas(table)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert list(gdf["city"]) == ["Hilo", "Seattle"]
    print("geopandas_example.py OK")


if __name__ == "__main__":
    main()

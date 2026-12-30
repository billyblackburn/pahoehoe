"""Lonboard plugin: hand a GeoArrow table to a Lonboard ScatterplotLayer.

``pa_gpu.to_lonboard_layer`` wraps the same Arrow table in a Lonboard ``ScatterplotLayer``
for zero-copy WebGL rendering in Jupyter/Lonboard. This standalone script only constructs
the layer and prints its type; notebook users would display the returned layer.

Stepping in for: manually constructing a ``lonboard.ScatterplotLayer`` from coordinate and
attribute arrays; ``to_lonboard_layer`` builds that layer from a GeoArrow table and leaves WebGL
rendering to Lonboard.

Requires optional Lonboard + PyArrow:
    pip install lonboard pyarrow

Run (in a script or Jupyter notebook):
    python examples/integrations/arrow/lonboard_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    # Check optional Lonboard before opening a Vulkan device so the error is immediate.
    try:
        import lonboard  # noqa: F401 - availability check; the helper imports it too
    except ImportError as exc:
        raise SystemExit("lonboard_example.py requires Lonboard: pip install lonboard") from exc

    dev = pahoe.default_device()

    # Minimal WGS84 GeoArrow table (two points) with a city attribute.
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})

    # Build the layer from the "geometry" GeoArrow column; radius_min_pixels keeps markers
    # visible at any zoom level in Lonboard's WebGL map.
    layer = pa_gpu.to_lonboard_layer(table, radius_min_pixels=2.5)
    print(f"lonboard_example.py OK ({type(layer).__name__})")


if __name__ == "__main__":
    main()

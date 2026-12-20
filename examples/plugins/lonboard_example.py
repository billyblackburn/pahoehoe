"""Lonboard plugin: hand a GeoArrow table to a Lonboard ScatterplotLayer.

Requires optional Lonboard + PyArrow:
    pip install lonboard pyarrow

Run (in a script or marimo/Jupyter notebook):
    python examples/plugins/lonboard_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    try:
        import lonboard  # noqa: F401
    except ImportError as exc:
        raise SystemExit("lonboard_example.py requires Lonboard: pip install lonboard") from exc

    dev = pahoe.default_device()
    geom = pa_gpu.points_from_lon_lat(
        np.array([-155.09, -122.33]),
        np.array([19.72, 47.61]),
        crs="EPSG:4326",
        device=dev,
    )
    table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})
    layer = pa_gpu.to_lonboard_layer(table, radius_min_pixels=2.5)
    print(f"lonboard_example.py OK ({type(layer).__name__})")


if __name__ == "__main__":
    main()

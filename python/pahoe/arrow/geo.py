"""GeoArrow, GeoParquet, and Lonboard interop helpers for `pahoe.arrow`.

Zero GIS duplication: constructs spec-compliant GeoArrow `geoarrow.point` columns
(explicit CRS metadata — never silently reprojected), writes GeoParquet 1.1.0 files
readable by DuckDB Spatial / QGIS / GeoPandas, and hands off zero-copy to Lonboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..array import default_device
from ..runtime import Device
from .column import Column
from .schema import ArrowField, fixed_size_list, float64

_WGS84_PROJJSON = {
    "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
    "type": "GeographicCRS",
    "name": "WGS 84",
    "id": {"authority": "EPSG", "code": 4326},
}


def _extract_f64_and_valid(arr: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extract float64 values and boolean validity mask from Column, PyArrow, Polars, or NumPy."""
    if isinstance(arr, Column):
        vals = np.asarray(arr.values.to_numpy()[: arr.length], dtype=np.float64) if arr.values else np.empty((0,), np.float64)
        if arr.validity is not None:
            from .cdata import unpack_bool_array

            n_words = (arr.length + 31) // 32
            valid = unpack_bool_array(arr.validity.to_bytes(n_words * 4), arr.length)
        else:
            valid = np.ones((arr.length,), dtype=np.bool_)
        return vals, valid & np.isfinite(vals)

    if hasattr(arr, "to_numpy") and hasattr(arr, "is_null"):  # Polars Series
        valid = ~arr.is_null().to_numpy()
        vals = arr.fill_null(np.nan).to_numpy().astype(np.float64, copy=False)
        return vals, valid & np.isfinite(vals)

    if hasattr(arr, "to_numpy") and hasattr(arr, "is_valid"):  # PyArrow Array/ChunkedArray
        if hasattr(arr, "combine_chunks"):
            arr = arr.combine_chunks()
        valid = arr.is_valid().to_numpy(zero_copy_only=False).astype(np.bool_)
        vals = arr.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        return vals, valid & np.isfinite(vals)

    vals = np.asarray(arr, dtype=np.float64).reshape(-1)
    return vals, np.isfinite(vals)


def points_from_lon_lat(
    lon: Any,
    lat: Any,
    *,
    crs: Union[str, Dict[str, Any]] = "EPSG:4326",
    name: str = "geometry",
    device: Optional[Device] = None,
) -> Column:
    """Build a GeoArrow `geoarrow.point` (`FixedSizeList[2]<float64>`) `Column` with explicit CRS metadata."""
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError("points_from_lon_lat() requires 'pyarrow'.") from exc

    xs, vx = _extract_f64_and_valid(lon)
    ys, vy = _extract_f64_and_valid(lat)
    if xs.shape != ys.shape:
        raise ValueError(f"lon and lat must have equal length, got {xs.shape} and {ys.shape}")

    n = int(xs.size)
    valid = vx & vy
    interleaved = np.empty((n * 2,), dtype=np.float64)
    interleaved[0::2] = np.where(valid, xs, 0.0)
    interleaved[1::2] = np.where(valid, ys, 0.0)

    ext_meta = json.dumps({"crs": _WGS84_PROJJSON if crs == "EPSG:4326" else crs})
    coord_arr = pa.array(interleaved, type=pa.float64())
    mask = pa.array(~valid, type=pa.bool_()) if not np.all(valid) else None
    pa_fsl = pa.FixedSizeListArray.from_arrays(coord_arr, 2, mask=mask)

    dev = device or default_device()
    col = Column.from_arrow(pa_fsl, device=dev)
    col.field = ArrowField(
        name=name,
        dtype=fixed_size_list(float64, 2),
        nullable=True,
        metadata=(
            ("ARROW:extension:name", "geoarrow.point"),
            ("ARROW:extension:metadata", ext_meta),
        ),
    )
    return col


def to_geoparquet(
    table: Any,
    path: Union[str, Path],
    *,
    geometry_col: str = "geometry",
    crs: Union[str, Dict[str, Any]] = "EPSG:4326",
    bbox: Optional[Sequence[float]] = None,
) -> Path:
    """Write a PyArrow Table / Polars DataFrame with a GeoArrow point column to GeoParquet 1.1.0."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("to_geoparquet() requires 'pyarrow'.") from exc

    if hasattr(table, "to_arrow"):
        pa_tbl = table.to_arrow()
    elif isinstance(table, pa.Table):
        pa_tbl = table
    elif isinstance(table, dict):
        pa_tbl = pa.table(table)
    else:
        raise TypeError(f"Unsupported table type {type(table).__name__} for to_geoparquet()")

    if geometry_col not in pa_tbl.column_names:
        raise KeyError(f"Geometry column {geometry_col!r} not found in table columns {pa_tbl.column_names}")

    geo_meta: Dict[str, Any] = {
        "version": "1.1.0",
        "primary_column": geometry_col,
        "columns": {
            geometry_col: {
                "encoding": "point",
                "geometry_types": ["Point"],
                "crs": _WGS84_PROJJSON if crs == "EPSG:4326" else crs,
            }
        },
    }
    if bbox is not None:
        geo_meta["columns"][geometry_col]["bbox"] = [float(v) for v in bbox]

    existing = dict(pa_tbl.schema.metadata or {})
    existing[b"geo"] = json.dumps(geo_meta).encode("utf-8")
    out_tbl = pa_tbl.replace_schema_metadata(existing)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_tbl, out_path)
    return out_path


def to_lonboard_layer(
    table: Any,
    *,
    geometry_col: str = "geometry",
    get_fill_color: Any = None,
    get_radius: Any = None,
    radius_min_pixels: float = 1.5,
    pickable: bool = True,
) -> Any:
    """Hand a GeoArrow table zero-copy to `lonboard.ScatterplotLayer` for WebGL maps in Jupyter/Lonboard."""
    try:
        import lonboard
    except ImportError as exc:
        raise ImportError(
            "to_lonboard_layer() requires optional dependency 'lonboard'. Install with: pip install lonboard"
        ) from exc

    if hasattr(table, "to_arrow"):
        table = table.to_arrow()
    if hasattr(table, "column_names") and geometry_col not in table.column_names:
        raise KeyError(
            f"Geometry column {geometry_col!r} not found in table columns {table.column_names}"
        )
    kwargs: Dict[str, Any] = {
        "table": table,
        "radius_min_pixels": radius_min_pixels,
        "pickable": pickable,
    }
    if get_fill_color is not None:
        kwargs["get_fill_color"] = get_fill_color
    if get_radius is not None:
        kwargs["get_radius"] = get_radius
    return lonboard.ScatterplotLayer(**kwargs)


def to_geopandas(
    table: Any,
    *,
    geometry_col: str = "geometry",
    crs: Union[str, Dict[str, Any]] = "EPSG:4326",
) -> Any:
    """Convert a GeoArrow table (PyArrow, Polars, or dict of Columns) to a `geopandas.GeoDataFrame`.

    Uses `GeoDataFrame.from_arrow()` (GeoPandas 1.0+) with zero temp files when available,
    falling back to an in-memory GeoParquet 1.1.0 handoff via `read_parquet()`.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "to_geopandas() requires optional dependency 'geopandas'. Install with: pip install geopandas"
        ) from exc

    if hasattr(table, "to_arrow"):
        pa_tbl = table.to_arrow()
    elif isinstance(table, dict):
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError("to_geopandas() requires 'pyarrow' for dict input.") from exc
        pa_tbl = pa.table(table)
    else:
        pa_tbl = table

    if hasattr(pa_tbl, "column_names") and geometry_col not in pa_tbl.column_names:
        raise KeyError(
            f"Geometry column {geometry_col!r} not found in table columns {pa_tbl.column_names}"
        )

    if hasattr(gpd, "GeoDataFrame") and hasattr(gpd.GeoDataFrame, "from_arrow"):
        return gpd.GeoDataFrame.from_arrow(pa_tbl)

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        pq_path = to_geoparquet(pa_tbl, Path(tmpdir) / "geo.parquet", geometry_col=geometry_col, crs=crs)
        return gpd.read_parquet(pq_path)

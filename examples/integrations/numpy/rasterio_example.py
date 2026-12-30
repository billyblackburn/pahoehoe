"""Rasterio / COG plugin: windowed GeoTIFF I/O with GPU NDVI and Cloud Optimized GeoTIFF output.

Stepping in for: the NumPy/CPU band-math step you would normally run after
``rasterio.read(window=...)`` (here ``NDVI = (nir - red) / (nir + red)``). Rasterio keeps
ownership of GeoTIFF windowing, CRS/transform metadata, band layout, and GDAL COG
(Cloud Optimized GeoTIFF) creation; pahoe.Array runs the arithmetic with existing Vulkan
ufunc/where kernels, so no new core dependency or raster kernel is added.

Requires optional Rasterio (bundles GDAL):
    pip install rasterio

Run:
    python examples/integrations/numpy/rasterio_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any GPU resources.
    try:
        import rasterio
        import rasterio.shutil
        from rasterio.transform import from_origin
        from rasterio.windows import Window
    except ImportError as exc:
        raise SystemExit("rasterio_example.py requires Rasterio: pip install rasterio") from exc

    dev = pahoe.default_device()

    # Synthetic 96x96 EPSG:4326 tile near Seattle with 0.001-degree pixels:
    # band 1 = red, band 2 = near-infrared (unitless surface reflectance, plausible 0..1).
    height = width = 96
    transform = from_origin(-122.5, 47.7, 0.001, 0.001)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    red = (0.12 + 0.04 * np.sin(xx / 9.0) + 0.02 * np.cos(yy / 7.0)).astype(np.float32)
    nir = (0.52 + 0.12 * np.cos(xx / 11.0) - 0.03 * np.sin(yy / 8.0)).astype(np.float32)

    win_w = win_h = 64
    window = Window(col_off=8, row_off=8, width=win_w, height=win_h)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src_path = tmp / "red_nir.tif"
        cog_path = tmp / "ndvi_cog.tif"

        # Stage an ordinary two-band GeoTIFF with explicit band descriptions and georeferencing.
        with rasterio.open(
            src_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=2,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            compress="deflate",
        ) as dst:
            dst.write(red, 1)
            dst.write(nir, 2)
            dst.set_band_description(1, "red")
            dst.set_band_description(2, "nir")

        # Windowed I/O: only the 64x64 subset is read, and its georeferencing is recovered
        # from the parent dataset (window offset shifts the affine origin by 8 pixels).
        with rasterio.open(src_path) as src:
            data = src.read(window=window)  # shape (2, 64, 64): [red, nir]
            win_transform = src.window_transform(window)

        red_win, nir_win = data[0], data[1]

        # Upload the two windowed bands once; keep intermediates in Vulkan memory.
        red_gpu = pahoe.asarray(red_win, device=dev)
        nir_gpu = pahoe.asarray(nir_win, device=dev)

        # NDVI on GPU. Guard zero denominator (masked/empty pixels) with pahoe.where so
        # they become 0.0 instead of NaN; copy only the final NDVI array back to NumPy.
        denom = nir_gpu + red_gpu
        safe_denom = pahoe.where(denom != 0.0, denom, 1.0)
        ndvi = pahoe.where(denom != 0.0, (nir_gpu - red_gpu) / safe_denom, 0.0).to_numpy()

        # CPU NumPy reference, used only to verify the GPU result.
        denom_np = nir_win + red_win
        ref = np.where(
            denom_np != 0.0,
            (nir_win - red_win) / np.where(denom_np != 0.0, denom_np, 1.0),
            0.0,
        )
        np.testing.assert_allclose(ndvi, ref, rtol=1e-5, atol=1e-5)
        assert -1.0 <= float(ndvi.min()) and float(ndvi.max()) <= 1.0

        # Write a georeferenced single-band GeoTIFF carrying the window's affine transform,
        # then use GDAL's COG CreateCopy driver (tiled 256x256 blocks, DEFLATE compression).
        staged_path = tmp / "ndvi.tif"
        with rasterio.open(
            staged_path,
            "w",
            driver="GTiff",
            height=win_h,
            width=win_w,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=win_transform,
            compress="deflate",
        ) as dst:
            dst.write(ndvi, 1)
        rasterio.shutil.copy(
            staged_path, cog_path, driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=256
        )

        # Verify COG structure metadata, CRS/transform preservation, and pixel round-trip.
        with rasterio.open(cog_path) as out:
            structure = out.tags(ns="IMAGE_STRUCTURE")
            assert structure.get("LAYOUT") == "COG"
            assert out.block_shapes == [(256, 256)]
            assert out.count == 1 and out.crs.to_epsg() == 4326
            assert out.transform == win_transform
            np.testing.assert_allclose(out.read(1), ndvi)

    print("rasterio_example.py OK")


if __name__ == "__main__":
    main()

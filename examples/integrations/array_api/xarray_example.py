"""Xarray plugin: keep dims, coords, and NetCDF I/O while pahoe.Array runs Vulkan compute.

Stepping in for: NumPy-backed xarray compute kernels — labeled arithmetic, reductions, and
functions applied with ``xr.apply_ufunc`` (including FFTs). Xarray keeps dimensions,
coordinates, alignment, and NetCDF/Zarr I/O; ``DataArray.data`` stays a ``pahoe.Array`` while
the array math runs on Vulkan, crossing to host only at explicit ``.values``/``.to_numpy()``
or file-I/O boundaries.

Requires optional Xarray plus a NetCDF backend (SciPy is sufficient):
    pip install xarray scipy

Run:
    python examples/integrations/array_api/xarray_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any GPU resources.
    try:
        import xarray as xr
    except ImportError as exc:
        raise SystemExit("xarray_example.py requires Xarray: pip install xarray") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # Labeled synthetic temperature field: dims (time, lat, lon) with host coordinates.
    time = np.array([0, 6, 12, 18], dtype=np.int32)
    lat = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
    lon = np.array([0.0, 5.0, 10.0, 15.0, 20.0], dtype=np.float32)
    raw = rng.normal(20.0, 3.0, size=(time.size, lat.size, lon.size)).astype(np.float32)

    # Xarray owns dims/coords/alignment; the payload is a single GPU Array.
    field = xr.DataArray(
        pahoe.asarray(raw, device=dev),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": lat, "lon": lon},
        name="temperature",
    )
    assert isinstance(field.data, pahoe.Array)

    # Labeled arithmetic and reductions stay on Vulkan: xarray aligns labels and dispatches
    # mean/subtract through the pahoe Array API namespace.
    anomaly = field - field.mean(dim="time")
    assert isinstance(anomaly.data, pahoe.Array)
    np.testing.assert_allclose(anomaly.to_numpy(), raw - raw.mean(axis=0), rtol=1e-5, atol=1e-5)
    assert anomaly.dims == ("time", "lat", "lon")

    warm = anomaly * np.float32(1.8) + np.float32(32.0)
    assert isinstance(warm.data, pahoe.Array)
    np.testing.assert_allclose(
        warm.to_numpy(), (raw - raw.mean(axis=0)) * 1.8 + 32.0, rtol=1e-5, atol=1e-5
    )

    # xr.apply_ufunc hands the pahoe Array to GPU Slang kernels and preserves non-core dims
    # and coordinates; the result stays GPU-backed.
    activated = xr.apply_ufunc(lambda block: pahoe.tanh(block), field)
    assert isinstance(activated.data, pahoe.Array)
    assert activated.dims == field.dims
    np.testing.assert_allclose(activated.to_numpy(), np.tanh(raw), rtol=1e-5, atol=1e-5)

    # FFT along a named core dimension: xarray slices along "lon", pahoe runs rfft on Vulkan,
    # and xarray wraps the spectrum with retained (time, lat) coords plus a new freq axis.
    def rfft_lon(block: pahoe.Array) -> pahoe.Array:
        return np.fft.rfft(block, axis=-1)

    spectrum = xr.apply_ufunc(
        rfft_lon,
        field,
        input_core_dims=[["lon"]],
        output_core_dims=[["freq"]],
        dask="forbidden",
        output_dtypes=[np.complex64],
    )
    spectrum = spectrum.assign_coords(freq=np.fft.rfftfreq(lon.size, d=5.0))
    assert isinstance(spectrum.data, pahoe.Array)
    assert spectrum.dims == ("time", "lat", "freq")
    np.testing.assert_allclose(spectrum.to_numpy(), np.fft.rfft(raw, axis=-1), rtol=1e-4, atol=1e-4)

    # Xarray's NetCDF wiring handles coordinates and file I/O; the backend copies the GPU
    # payload to host on write and returns a NumPy-backed DataArray on read.
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "temperature.nc"
        try:
            field.to_dataset(name="temperature").to_netcdf(path)
        except ValueError as exc:
            if "NetCDF" in str(exc) or "backend" in str(exc):
                raise SystemExit(
                    "xarray_example.py requires a NetCDF backend: pip install scipy "
                    "(or netCDF4 / h5netcdf)"
                ) from exc
            raise

        loaded = xr.open_dataarray(path)
        try:
            assert loaded.dims == field.dims and loaded.shape == field.shape
            assert loaded.name == "temperature"
            np.testing.assert_allclose(loaded.values, raw)
            for name, coord in field.coords.items():
                np.testing.assert_allclose(loaded.coords[name].values, coord.values)
        finally:
            loaded.close()

    print("xarray_example.py OK")


if __name__ == "__main__":
    main()

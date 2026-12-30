"""h5py plugin: slice an HDF5 dataset window, compute on Vulkan, and write it back.

Stepping in for: the CPU NumPy window math normally run after
``h5py.File(...)["temperature"][window]`` (here converting a Kelvin window to clipped
Celsius). h5py owns groups, chunked hyperslab reads/writes, gzip compression, and HDF5
attributes; ``pahoe.Array`` receives only the sliced window and runs the elementwise
Vulkan kernels before the result is written into the derived dataset's same window.

Requires optional h5py:
    pip install h5py

Run:
    python examples/integrations/numpy/h5py_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("h5py_example.py requires h5py: pip install h5py") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # Synthetic chunked Kelvin field; the window is deliberately not chunk-aligned.
    shape = (8, 128, 160)
    chunks = (2, 32, 48)
    window = (slice(None), slice(24, 88), slice(20, 116))
    raw = rng.normal(283.15, 15.0, size=shape).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "temperature.h5"
        dst_path = Path(td) / "derived.h5"

        with h5py.File(src_path, "w") as src:
            ds = src.create_dataset(
                "temperature",
                shape=shape,
                chunks=chunks,
                dtype="float32",
                compression="gzip",
                compression_opts=4,
            )
            ds.attrs["units"] = "K"
            ds.attrs["long_name"] = "temperature"
            ds[:] = raw

        with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
            src_ds = src["temperature"]
            block = src_ds[window]  # HDF5 hyperslab read: shape (8, 64, 96), float32
            assert block.shape == (8, 64, 96)

            block_gpu = pahoe.asarray(block, device=dev)
            celsius_gpu = pahoe.clip(block_gpu - 273.15, -60.0, 60.0)
            result = celsius_gpu.to_numpy()

            group = dst.create_group("derived")
            out_ds = group.create_dataset(
                "temperature_celsius",
                shape=shape,
                chunks=chunks,
                dtype="float32",
                compression="gzip",
                compression_opts=4,
                fillvalue=np.nan,
            )
            out_ds.attrs["units"] = "degC"
            out_ds.attrs["long_name"] = "windowed Kelvin -> clipped Celsius"
            out_ds.attrs["source_window"] = "[:, 24:88, 20:116]"
            out_ds[window] = result  # windowed write leaves outside pixels untouched

        expected = np.clip(
            raw[window] - np.float32(273.15), np.float32(-60.0), np.float32(60.0)
        ).astype(np.float32)

        with h5py.File(dst_path, "r") as out:
            out_ds = out["derived/temperature_celsius"]
            assert out_ds.shape == shape and out_ds.chunks == chunks
            assert out_ds.dtype == np.float32 and out_ds.compression == "gzip"
            assert out_ds.attrs["units"] == "degC"
            assert out_ds.attrs["source_window"] == "[:, 24:88, 20:116]"
            np.testing.assert_allclose(out_ds[window], expected, rtol=1e-5, atol=1e-5)
            assert bool(np.isnan(out_ds[0, 0, 0]))  # unwritten outside window keeps fill

    print("h5py_example.py OK")


if __name__ == "__main__":
    main()

# pahoehoe integrations

[Back to README](../../README.md) · [Standards & architecture](../../docs/standards/README.md) · [Broader ecosystem guide](ecosystem_guide.md)

`pahoehoe` requires only `numpy` + system `libvulkan`. Every integration below is **lazy/optional** and organized by the surface it uses — open only the folder you care about.

| Folder | Surface | Flagship tools |
| --- | --- | --- |
| [`array_api/`](array_api/README.md) | **Array API 2025.12** | SciPy 2.0, scikit-learn (`array_api_dispatch`), Xarray, Dask |
| [`arrow/`](arrow/README.md) | **Arrow C Data / Stream** | PyArrow, Polars, DuckDB, pandas, DataFusion, GeoArrow |
| [`dlpack/`](dlpack/README.md) | **DLPack & `vkinterop`** | `kDLVulkan`, PyTorch/Slang autograd, CUDA/EGL zero-copy, 5-stage showcase |
| [`numpy/`](numpy/README.md) | **NumPy NEP-13 / NEP-18** | NumPy drop-in, Pint, emcee, Optuna, HDF5, Rasterio, Pillow, skimage |
| [`media/`](media/README.md) | **`pahoe.Image` 2D / Media** | FFmpeg NV12, GStreamer NV12, Wayland/EGL, [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe), [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop) |
| [`plugins/`](plugins/README.md) | **Optional lazy plugins** | NetworkX (`backend="pahoe"`), Zarr v3 GPU codecs, Awkward Array 2.x |

For recipes beyond these runnable scripts (astropy, PyWavelets, Ray/Daft/chdb/ADBC, napari/pygfx, JAX/ONNX/ExecuTorch, ggml/llama.cpp, game engines, C++/nanobind), see [`ecosystem_guide.md`](ecosystem_guide.md).
For the community Slang landscape (SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec), see [`docs/slang-ecosystem.md`](../../docs/slang-ecosystem.md).

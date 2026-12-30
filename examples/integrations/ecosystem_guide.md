# How any library plugs into `pahoehoe`

[Back to integrations](README.md) · [Standards & architecture](../../docs/standards/README.md) · [pahoehoe README](../../README.md)

`pahoehoe` has **one required Python dependency (`numpy`)** plus the system Vulkan loader (`libvulkan.so.1`). It does **not** ship bespoke wrappers for every tool in the ecosystem — downstream libraries plug in lazily through **four open standards**, one **core 2D image primitive**, or the **native C11/C++20/Rust SDK**.

## Plug-in patterns

| Interface | When to use it | Flagship examples |
| --- | --- | --- |
| **Array API 2025.12** (`pahoe.array_api`) | Scientific/ML libraries with native Array API dispatch (SciPy 2.0, scikit-learn, Xarray, Dask, `array-api-extra`, etc.) | [`array_api/`](array_api/README.md) |
| **NumPy NEP-13 / NEP-18** (`__array_ufunc__` / `__array_function__`) | Drop-in `np.*` code, unit-aware arrays (Pint), samplers/optimizers (emcee, Optuna), or chunked scientific I/O (HDF5, Rasterio, Pillow) | [`numpy/`](numpy/README.md) |
| **Arrow C Data & Stream** (`__arrow_c_array__` / `__arrow_c_stream__`) | Columnar tables with Kleene nulls from any Arrow producer or SQL/dataframe engine (PyArrow, Polars, DuckDB, pandas, DataFusion, Ibis, Lance, ADBC, Daft, Ray Data) | [`arrow/`](arrow/README.md) |
| **DLPack & `vkinterop`** (`pahoe.dlpack`) | CPU-staged `(1, 0)` fallback or zero-copy `kDLVulkan` / `OPAQUE_FD` / `DMA_BUF` / `SYNC_FD` sharing with PyTorch, CUDA, ROCm HIP, EGL/OpenGL, and IPC workers | [`dlpack/`](dlpack/README.md) |
| **2D / NV12 media** (`pahoe.Image`) | Tiled 2D images, multi-plane `NV12`, DRM format modifiers, samplers, and GPU color/resize conversions for FFmpeg, GStreamer, Wayland, PipeWire, and OBS | [`media/`](media/README.md) · [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe) · [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop) |
| **Native SDKs** (C11, C++20, Rust) | Non-Python hosts, embedded plugins, and `nanobind`/`pybind11` extensions without Python runtime overhead | [`csrc/README.md`](../../csrc/README.md) · [`examples/c/`](../c/README.md) · [`examples/cpp/`](../cpp/README.md) · [`examples/rust/`](../rust/README.md) |

## Optional lazy entry-point plugins

Three domain adapters live in `pahoe` with **zero core dependencies** (imported only when explicitly requested by the upstream library):

- **NetworkX** (`backend="pahoe"`) — [`plugins/networkx_backend_example.py`](plugins/networkx_backend_example.py)
- **Zarr v3 GPU codecs** (`zarr.codecs`) — [`plugins/zarr_example.py`](plugins/zarr_example.py)
- **Awkward Array 2.x** (`pahoe.awkward`) — [`plugins/awkward_example.py`](plugins/awkward_example.py)

## Rules of thumb

1. **Stay on the GPU between calls.** Upload once (`pahoe.asarray`, `from_arrow`, `import_image`), chain operations, and pull back only at the final host boundary (`.to_numpy()`, `to_arrow()`, or zero-copy `DMA_BUF`/`SYNC_FD`).
2. **Mind the breakeven.** Each flushed dispatch+sync costs ~0.05–0.3 ms; keep tiny arrays and single-op roundtrips on CPU NumPy (see [`benchmarks/README.md`](../../benchmarks/README.md)).
3. **Never add core dependencies.** Upstream libraries own solvers, training frameworks, codecs, and UIs; `pahoehoe` stays the lean Vulkan + Slang compute and interop bridge.
4. **Slang ecosystem check.** For SlangPy, `slang-torch`, `slang-rhi`, `CoopMat`/`CoopVec`, and `slang.neural`, see [`docs/slang-ecosystem.md`](../../docs/slang-ecosystem.md).

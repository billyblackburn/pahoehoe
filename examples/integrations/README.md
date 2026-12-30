# pahoehoe integration guide — 51 tools & guides, 4 conformance surfaces + broader ecosystem map

`pahoehoe` has one required dependency (`numpy`). Every integration below stays lazily imported
and plugs into one of the **four conformance surfaces** documented in
[`docs/standards/README.md`](../../docs/standards/README.md) — pick your tool by name, or see
which standard carries it. Each entry links to a complete runnable script or guide. For
additional scientific Python, Arrow engines, visualization/video, ML runtimes, and C/C++
ecosystems beyond these surfaces, see the companion
[broader ecosystem guide](ecosystem_guide.md). For the community Slang landscape
(SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec, `slang.neural`/`neural.slang`, authoring
tools, NVIDIA neural SDKs) and when to use them instead of our in-tree bridge, see
[`docs/slang-ecosystem.md`](../../docs/slang-ecosystem.md).

> **Snippet convention:** code blocks in this guide are compact wiring sketches. They assume
> `dev = pahoe.default_device()` (or a device passed by your app) and application-provided
> fixtures such as `x0`, `bounds`, `raw_signals`, or `loss_and_grad_gpu`; the linked runnable
> example in each section shows the full imports, setup, and assertions.

### Array API 2025.12 (`pahoe.array_api`)
- [`scipy_example.py`](scipy_example.py) — SciPy 2.0 Array API dispatch + `scipy.optimize.minimize` over a GPU objective
- [`xarray_example.py`](xarray_example.py) — labeled DataArray compute, `apply_ufunc` FFT, NetCDF round-trip
- [`dask_example.py`](dask_example.py) — `map_blocks` chunk-by-chunk Vulkan compute for out-of-core arrays
- [`pypde_example.py`](pypde_example.py) — py-pde periodic diffusion parity check against GPU finite differences
- [`sklearn_array_api_example.py`](sklearn_array_api_example.py) — native scikit-learn `array_api_dispatch=True` (StandardScaler/Ridge/PCA/GaussianNB + metrics on `pahoe.Array`)
- [`einops_example.py`](einops_example.py) — `rearrange` / `reduce` / `repeat` on `pahoe.Array` via a tiny backend shim
- [`array_api_extra_example.py`](array_api_extra_example.py) — `one_hot` / `pad` / `cov` / `atleast_nd` / `isclose` from `array-api-extra`

### Arrow C Data & Stream (`pahoe.arrow`)
- [`pyarrow_example.py`](pyarrow_example.py) — Arrow `Column` import/export and GPU compute
- [`arrow_stream_example.py`](arrow_stream_example.py) — custom `__arrow_c_array__` / multi-chunk `__arrow_c_stream__` producers → GPU `Column` → Arrow export
- [`polars_example.py`](polars_example.py) — `polars_expr` inline GPU expression in a `LazyFrame`
- [`duckdb_example.py`](duckdb_example.py) — `register_duckdb_udf` called from SQL
- [`pandas_example.py`](pandas_example.py) — `pandas_apply`, `Column.from_pandas` / `to_pandas`
- [`narwhals_example.py`](narwhals_example.py) — dataframe-agnostic GPU pipeline for pandas / Polars / PyArrow
- [`ibis_example.py`](ibis_example.py) — Ibis join/group_by on DuckDB, GPU Arrow math, memtable + Parquet
- [`datafusion_example.py`](datafusion_example.py) — DataFusion SQL plans over Arrow, GPU column math, Parquet
- [`lance_example.py`](lance_example.py) — versioned Lance dataset scan, GPU column math, overwrite + time travel
- [`geoarrow_example.py`](geoarrow_example.py) — GeoArrow points and GeoParquet export
- [`geopandas_example.py`](geopandas_example.py) — `to_geopandas` GeoDataFrame bridge
- [`lonboard_example.py`](lonboard_example.py) — `to_lonboard_layer` map layer bridge

### DLPack & `vkinterop` external interop (`pahoe.dlpack`)
- [`dlpack_example.py`](dlpack_example.py) — standard CPU DLPack + zero-copy `kDLVulkan` (`vkinterop`) cross-device sharing
- [`torch_slang_autograd_example.py`](torch_slang_autograd_example.py) — PyTorch `autograd.Function` wrapping a `[Differentiable]` Slang forward + `bwd_diff()` backward, trained with `torch.optim.SGD`
- [`cuda_opaque_fd_example.py`](cuda_opaque_fd_example.py) — zero-copy `pahoe.Array` ↔ CUDA (`CUdeviceptr` / CuPy / PyTorch) via `OPAQUE_FD` buffer + timeline semaphore (`ctypes`, no SDK in core; verified live on NVIDIA RTX 3070)
- [`egl_dmabuf_sync_fd_example.py`](egl_dmabuf_sync_fd_example.py) — zero-copy `pahoe.Array` compute-to-EGL/OpenGL interop via `OPAQUE_FD` SSBO + `SYNC_FD` (`EGL_ANDROID_native_fence_sync`) + `DMA_BUF` export check (`ctypes`, no SDK in core; verified live on Steam Deck RADV ↔ `radeonsi` and NVIDIA RTX 3060 `615.71.09`)
- [`vulkan_compute_to_egl_texture.py`](vulkan_compute_to_egl_texture.py) — zero-copy 3-frame Vulkan compute -> EGL/OpenGL RGBA8 texture render (`OPAQUE_FD` PBO + `SYNC_FD` into offscreen FBO, using FFT blur + Sobel edges as the sample workload), asserting `Device.stats()` zero host transfers (verified live on Steam Deck RADV ↔ `radeonsi` and NVIDIA RTX 3060 `615.71.09`)
- [`zero_copy_pipeline_cuda_egl.py`](zero_copy_pipeline_cuda_egl.py) — 4-stage zero-copy Vulkan compute -> CUDA / PyTorch / CuPy (`__cuda_array_interface__` + timeline semaphores) -> optional EGL/OpenGL RGBA8 texture render, asserting `Device.stats()` zero host transfers (verified live on NVIDIA RTX 3060 `615.71.09` with PyTorch `2.6.0+cu124` and bare CUDA driver fallback)
- [`all_in_one_interop_showcase.py`](all_in_one_interop_showcase.py) — 5-stage zero-copy Linux showcase chaining `pahoe.Array` compute → spawned `SCM_RIGHTS` IPC worker (`SYNC_FD`) → `kDLVulkan` DLPack v1.0 → multi-plane `NV12` `DMA_BUF` (`pahoe.Image` M0–M2) → EGL/OpenGL 4.5 FBO render, asserting `uploads == 0, downloads == 0` across every context and worker (verified live on Steam Deck RADV ↔ `radeonsi` and Lavapipe stages 1–4)

### NumPy NEP-13 / NEP-18 (`__array_ufunc__` / `__array_function__`)
- [`numpy_example.py`](numpy_example.py) — NumPy ufuncs, `np.fft`, sort, cumsum, quantile
- [`numpy_gpu_demo.py`](numpy_gpu_demo.py) — “NumPy on Vulkan”: `np.sqrt`/`np.sin`/`np.exp` on `pahoe.Array` with parity/timing check and optional zero-copy OBS stream (Demo 1 flagship code-card video)
- [`pint_example.py`](pint_example.py) — Pint unit-aware physics arrays (`pahoe.Array` magnitudes, conversions, ufuncs/reductions, zero host transfers)
- [`emcee_example.py`](emcee_example.py) — vectorized `emcee.EnsembleSampler(..., vectorize=True)` evaluating all walkers' log-posterior in one GPU broadcast pass
- [`optuna_example.py`](optuna_example.py) — Optuna TPE curve-fit/hyperparameter search over a GPU-resident dataset with zero dataset re-uploads
- [`zarr_example.py`](zarr_example.py) — Zarr v3 GPU codecs (`pahoe.bitround`, `pahoe.fixed_scale_offset`, `pahoe.delta`, `pahoe.byte_shuffle`) + chunked Vulkan compute
- [`h5py_example.py`](h5py_example.py) — windowed HDF5 dataset read, GPU transform, windowed write
- [`rasterio_example.py`](rasterio_example.py) — windowed GeoTIFF read, GPU NDVI, and COG output
- [`pillow_example.py`](pillow_example.py) — PNG load/save with GPU luminance, FFT blur, and Sobel edges
- [`skimage_example.py`](skimage_example.py) — scikit-image camera/Otsu/labeling + GPU FFT blur and Sobel edges
- [`soundfile_example.py`](soundfile_example.py) — WAV I/O with GPU FFT low-pass filtering
- [`laspy_example.py`](laspy_example.py) — LAS point-cloud I/O with GPU radial coordinate math
- [`trimesh_example.py`](trimesh_example.py) — GPU vertex normalization on a trimesh mesh + PLY round-trip
- [`pyvista_example.py`](pyvista_example.py) — GPU height field + PyVista headless offscreen render
- [`sklearn_example.py`](sklearn_example.py) — GPU FFT features → NumPy handoff → native sklearn estimator
- [`sklearn_style_example.py`](sklearn_style_example.py) — `FeaturePipeline` fit/transform protocol
- [`arviz_example.py`](arviz_example.py) — GPU HMC → `to_arviz()` `InferenceData`
- [`safetensors_example.py`](safetensors_example.py) — zero-dep `.safetensors` save/load/metadata I/O

### Video, camera & display (pahoe.Image M3)
- [`ffmpeg_nv12_example.py`](ffmpeg_nv12_example.py) — FFmpeg NV12 frames → pahoe GPU `NV12→RGBA8→resize→NV12` → FFV1 lossless roundtrip + optional `h264_vulkan` hardware encode/decode
- [`gstreamer_nv12_example.py`](gstreamer_nv12_example.py) — GStreamer raw NV12 + `vulkanupload ! vulkanh264enc` / `vulkanh264dec ! vulkandownload` pipeline with pahoe GPU image stage and raw fallback
- [`wayland_nv12_presenter_example.py`](wayland_nv12_presenter_example.py) — GPU NV12 frames presented via GStreamer `waylandsink` (skips honestly on headless shells)
- [`m3_video_display.md`](m3_video_display.md) — FFmpeg/GStreamer DMA-BUF in-process recipes, [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe) GStreamer plugin, EGL/OpenGL zero-copy display path, PyAV/OpenCV/PipeWire/ROS 2 recipes, and `obs-vkinterop` handoff

### Domain plugin protocols (NetworkX backend, Zarr v3 codecs & Awkward Array)
- [`networkx_backend_example.py`](networkx_backend_example.py) — `backend="pahoe"` for `nx.pagerank`, `bfs_edges`/`bfs_layers`, unweighted/weighted shortest paths, and connected/weak/strong components on Vulkan via `pahoe.sparse` + cached Slang kernels (lazy entry point; `networkx` optional)
- [`zarr_example.py`](zarr_example.py) — official `zarr.codecs` entry points (`pahoe.bitround`, `pahoe.fixed_scale_offset`, `pahoe.delta`, `pahoe.byte_shuffle`) for Vulkan bitrounding, fixed-scale-offset quantization, lossless modular delta coding, and byte shuffling (bidirectionally lazy; `zarr>=3.0` optional)
- [`awkward_example.py`](awkward_example.py) — lazy Awkward Array 2.x bridge (`pahoe.awkward`) with segmented ragged Vulkan reductions, Welford var/std, broadcasting, softmax, cumsum, `map_leaves`, and custom behaviors over Arrow C Data (`awkward>=2.6` optional)

### Notebooks & Live Slang
- [`ipython_magic.md`](ipython_magic.md) — `%%slang` cell magic in Jupyter/IPython

### Broader ecosystem guide
- [`ecosystem_guide.md`](ecosystem_guide.md) — astropy/PyWavelets, HF datasets/Daft/Ray/chdb/Vortex/ADBC, napari/pygfx/rerun, PyAV/OpenCV/GStreamer/FFmpeg/PipeWire/libplacebo with NV12 DMA-BUF, JAX/ONNX/ExecuTorch, ggml/llama.cpp/ncnn, TensorRT/CUDA/HIP/Level Zero, desktop/game engines, nanobind/pybind11, Arrow C++/nanoarrow

Each runnable script's module docstring includes a **Stepping in for:** note naming the
upstream package function/API it replaces or accelerates and stating what still runs in the
original library (planner, optimizer, SQL engine, renderer, etc.).

Run any script directly, e.g. `python examples/integrations/polars_example.py`. The combined
CI-tested demo for installed packages is [`../python_tooling.py`](../python_tooling.py).

<details>
<summary>Optional package install commands</summary>

Install only the packages you actually use:

```bash
pip install pahoehoe                 # numpy + Vulkan/Slang runtime
pip install scipy pandas             # optional bridges
pip install pyarrow polars duckdb    # optional Arrow / dataframe bridges
pip install arviz geopandas lonboard ipython  # optional integrations
pip install torch                    # optional PyTorch/Slang autograd bridge (CPU-staged DLPack in milestone 1)
pip install scikit-learn scipy       # optional CPU handoff OR native array_api_dispatch=True estimators
pip install einops                   # optional rearrange/reduce/repeat on pahoe.Array (backend shim in example)
pip install array-api-extra          # optional Array API utilities (one_hot/pad/cov/isclose)
pip install xarray scipy             # optional labeled arrays + NetCDF I/O
pip install zarr                     # optional chunked N-D array I/O + Zarr v3 GPU codecs
pip install awkward                  # optional ragged/nested Awkward Array 2.x GPU bridge
pip install pint                     # optional unit-aware Quantity arrays over pahoe.Array
pip install emcee                    # optional ensemble MCMC with vectorized GPU log-posterior
pip install optuna                   # optional hyperparameter search over GPU-resident datasets
pip install h5py                     # optional HDF5 dataset window I/O
pip install rasterio                 # optional raster / Cloud Optimized GeoTIFF I/O
pip install pillow                   # optional image codecs / PNG/JPEG I/O
pip install narwhals                 # optional dataframe-agnostic API
pip install "ibis-framework[duckdb]" # optional Ibis expressions on DuckDB
pip install datafusion               # optional Arrow SQL engine
pip install pylance                  # optional Lance columnar datasets
pip install "dask[array]"            # optional chunked out-of-core arrays
pip install scikit-image             # optional image filtering / labeling
pip install soundfile                # optional audio codecs / WAV I/O
pip install laspy                    # optional LAS/LAZ point clouds
pip install trimesh                  # optional mesh geometry / I/O
pip install py-pde                   # optional PDE solver
pip install pyvista                  # optional headless 3-D rendering
```

</details>

`import pahoe` only loads the core (`array`, `runtime`, `cache`, `slang_rt`). Optional packages
are imported only when the matching bridge function is called.

---

## NumPy

**Stepping in for:** the CPU NumPy implementations of `np.exp`, `np.cumsum`, `np.argsort`,
`np.quantile`, `np.fft.rfft2` (and the other NEP-18 functions listed below).

Move data to Vulkan once, then keep calling normal NumPy:

```python
import numpy as np
import pahoe

x_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float32)
x = pahoe.asarray(x_np)          # only pahoe-specific call: upload to Vulkan

y = np.exp(x)                    # NEP-13 ufunc
s = np.cumsum(x, axis=1)         # NEP-18 array function
idx = np.argsort(x, axis=1)      # stable bitonic/radix sort
q = np.quantile(x, 0.5, axis=1)
h, edges = np.histogram(x, bins=32)
X = np.fft.rfft2(x)              # complex64 GPU FFT

assert s.shape == x_np.shape
np.testing.assert_allclose(s.to_numpy(), np.cumsum(x_np, axis=1), atol=2e-3)
```

Also available: `np.sort`, `np.argsort`, `np.unique`, `np.searchsorted`, `np.diff`,
`np.gradient`, `np.trapezoid`, `np.percentile`, `np.median`, `np.nanmedian`, `np.bincount`,
`np.digitize`, `np.where`, `np.clip`, linear algebra ops, reductions, and the Python Array API
2025.12 namespace (`x.__array_namespace__()`).

---

## SciPy

**Stepping in for:** the objective, residual, matrix-vector, and RHS callables you pass to
`scipy.optimize.minimize`, `scipy.optimize.least_squares`, `scipy.sparse.linalg` (`cg`/`eigsh`),
and `scipy.integrate.solve_ivp`, plus a `scipy.fft` backend through `scipy.fft.set_backend`.
SciPy still owns every solver loop.

Requires `pip install scipy`. SciPy owns the solver loop; `pahoehoe` adapts GPU callables to
SciPy's protocols. The adapter sketches below use placeholder callables/data (`loss_and_grad_gpu`,
`x0`, `bounds`, etc.); complete runnable scripts are
[`../scipy_quickstart.py`](../scipy_quickstart.py) and
[`scipy_example.py`](scipy_example.py).

### `scipy.optimize.minimize`

```python
from scipy.optimize import minimize
import pahoe

obj = pahoe.scipy_objective(loss_and_grad_gpu, shape=x0.shape, device=dev)
res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, bounds=bounds)
```

`loss_and_grad_gpu(x_gpu) -> (loss: float, grad: Array)` runs on Vulkan; `obj.fun` / `obj.jac`
share a one-entry cache so SciPy does not dispatch twice for the same point.

### `scipy.optimize.least_squares`

```python
from scipy.optimize import least_squares
import pahoe

rf = pahoe.scipy_residuals(res_and_jac_gpu, shape=x0.shape, device=dev)
res = least_squares(rf.fun, x0.ravel(), jac=rf.jac, method="trf", bounds=bounds)
```

### `scipy.sparse.linalg` (`cg`, `gmres`, `eigsh`, …)

```python
from scipy.sparse.linalg import cg
import pahoe

A = pahoe.linear_operator(
    matvec_gpu, shape=(N, N), grid_shape=(H, W), symmetric=True, device=dev
)
u, info = cg(A, b, rtol=1e-5, maxiter=200)
```

`linear_operator` returns a native `scipy.sparse.linalg.LinearOperator` when SciPy is installed
(and a zero-dep protocol-compatible object otherwise).

### `scipy.integrate.solve_ivp`

```python
from scipy.integrate import solve_ivp
import pahoe

rhs = pahoe.ode_rhs(heat_rhs_gpu, shape=(H, W), device=dev)
sol = solve_ivp(rhs, (0.0, 2.0), u0.ravel(), method="RK45", rtol=1e-4, atol=1e-6)
```

### `scipy.fft`

```python
import scipy.fft
import pahoe

with scipy.fft.set_backend(pahoe.fft.scipy_backend(device=dev)):
    X = scipy.fft.rfft2(x)
```

Shortcut wrappers `pahoe.minimize_slang`, `pahoe.least_squares_slang`, and
`pahoe.solve_ivp_slang` are also available.

Run [`../scipy_quickstart.py`](../scipy_quickstart.py) or this folder's
[`scipy_example.py`](scipy_example.py) for complete scripts.

---

## Xarray

**Stepping in for:** NumPy-backed `xr.DataArray` compute — labeled arithmetic, reductions, and
`xr.apply_ufunc` kernels such as FFTs. Xarray keeps dims, coordinates, alignment, and
NetCDF/Zarr I/O; `DataArray.data` stays a `pahoe.Array` while GPU ops run on Vulkan, crossing to
host only at `.values` / `.to_numpy()` and file-I/O boundaries.

Requires `pip install xarray scipy` (`scipy` supplies a NetCDF backend; `netCDF4` / `h5netcdf`
also work, and Zarr needs `zarr`).

```python
import numpy as np
import pahoe
import xarray as xr

da = xr.DataArray(
    pahoe.asarray(temp_np, device=dev),
    dims=("time", "lat", "lon"),
    coords={"time": times, "lat": lats, "lon": lons},
)
anomaly = da - da.mean(dim="time")          # labeled reduction/broadcast on Vulkan
assert isinstance(anomaly.data, pahoe.Array)

spectrum = xr.apply_ufunc(
    lambda block: np.fft.rfft(block, axis=-1),  # runs on Vulkan pahoe.Array
    da,
    input_core_dims=[["lon"]],
    output_core_dims=[["freq"]],
    dask="forbidden",
    output_dtypes=[np.complex64],
).assign_coords(freq=np.fft.rfftfreq(len(lons), d=5.0))

da.to_dataset(name="temperature").to_netcdf("temperature.nc")  # coords + dims preserved
```

The runnable [`xarray_example.py`](xarray_example.py) covers labeled mean/anomaly arithmetic,
`xr.apply_ufunc` with `pahoe.tanh`, GPU FFT along a named dimension, and a NetCDF write/read
verification.

---

## Zarr

**Stepping in for:** CPU Zarr v3 array/bytes codecs (`pahoe.bitround`, `pahoe.fixed_scale_offset`,
`pahoe.delta`, `pahoe.byte_shuffle`) and per-chunk transforms between `zarr` reads and writes —
decode one chunk, run elementwise or FFT math on `pahoe.Array`, write that chunk back. Zarr keeps
chunked storage, compression, attributes, and directory/object-store layout; GPU working memory
stays bounded by `chunks`, not the full N-D array.

Requires `pip install 'zarr>=3.0'`.

```python
import itertools
import pahoe
import zarr
from zarr import codecs as zarr_codecs
from pahoe import zarr_codecs as pahoe_codecs

src = zarr.create_array(
    "temperature.zarr",
    shape=(8, 96, 128),
    chunks=(2, 48, 64),
    dtype="float32",
    filters=[
        pahoe_codecs.BitroundCodec(keepbits=14),
        pahoe_codecs.FixedScaleOffsetCodec(offset=273.15, scale=100.0, dtype="float32", astype="int16"),
        pahoe_codecs.DeltaCodec(dtype="int16", axis=-1),
    ],
    serializer=zarr_codecs.BytesCodec(endian="little"),
    compressors=[pahoe_codecs.ByteShuffleCodec(elementsize=2), zarr_codecs.ZstdCodec(level=3)],
)
dst = zarr.open_array("warmth.zarr", mode="w", shape=src.shape, chunks=src.chunks, dtype="float32")
for start in itertools.product(*(range(0, n, c) for n, c in zip(src.shape, src.chunks))):
    sl = tuple(slice(s, min(s + c, n)) for s, c, n in zip(start, src.chunks, src.shape))
    block = src[sl]                                   # Zarr decodes only this chunk
    out_gpu = pahoe.tanh((pahoe.asarray(block, device=dev) - 273.15) / 20.0)
    dst[sl] = out_gpu.to_numpy()                      # write one chunk back
```

The runnable [`zarr_example.py`](zarr_example.py) walks all 16 chunks of a synthetic 3-D
temperature store, preserves chunk shape/dtype/attributes, and verifies the output against a
NumPy reference. The same stores open directly with Xarray (`xr.open_zarr`).

---

## HDF5 (h5py)

**Stepping in for:** CPU NumPy window math after `h5py.File(...)[...][window]` — read one
HDF5 hyperslab window, run elementwise Vulkan kernels on `pahoe.Array`, and write only that
window into a derived dataset. h5py keeps groups, chunk layout, gzip compression, fill
values, and attributes; host copies stay limited to the window instead of the full dataset.

Requires `pip install h5py`.

```python
import h5py
import numpy as np
import pahoe

window = (slice(None), slice(24, 88), slice(20, 116))
with h5py.File("temperature.h5", "r") as src, h5py.File("derived.h5", "w") as dst:
    source = src["temperature"]
    block_gpu = pahoe.asarray(source[window], device=dev)       # one hyperslab window
    celsius = pahoe.clip(block_gpu - 273.15, -60.0, 60.0).to_numpy()

    out = dst.create_dataset(
        "temperature_celsius",
        shape=source.shape,
        chunks=source.chunks,
        dtype="float32",
        compression="gzip",
        fillvalue=np.nan,
    )
    out[window] = celsius  # only this window is written; outside keeps the fill value
```

The runnable [`h5py_example.py`](h5py_example.py) writes a synthetic chunked 3-D Kelvin
dataset (gzip, non-aligned window), computes clipped Celsius on Vulkan, writes the same window
into a derived dataset, and verifies chunking, compression, attributes, the transformed
window, and untouched fill outside it.

---

## Dask

**Stepping in for:** a CPU NumPy function inside `dask.array.map_blocks`. Dask owns graph
construction, chunking, task scheduling, and result concatenation; each chunk is processed on
`pahoe.Array` on Vulkan and returned as float32 NumPy data, keeping VRAM bounded to one block.

Requires `pip install "dask[array]"`.

```python
import dask
import dask.array as da
import numpy as np
import pahoe

grid = da.from_array(raw_np, chunks=(4, 48, 64))

def gpu_block(block):
    x = pahoe.asarray(block, device=dev)
    return pahoe.tanh(x * np.float32(0.5)).to_numpy()

result = grid.map_blocks(gpu_block, dtype=np.float32)
with dask.config.set(scheduler="synchronous"):
    out = result.compute()
```

The runnable [`dask_example.py`](dask_example.py) walks all 16 chunks of a 3-D field and
verifies parity with the NumPy reference.

---

## Polars

**Stepping in for:** a custom Polars column expression (the role of `pl.Expr.map_batches` or a
Python UDF), executed as an inline GPU kernel. Polars keeps the lazy planner, filters, joins,
and I/O.

Requires `pip install polars` (plus `pyarrow` for the Arrow C Data handoff).

```python
import polars as pl
import pahoe
from pahoe import arrow as pa_gpu

df = pl.DataFrame({
    "name": ["a", "b", "c"],
    "x": [10.0, None, 30.0],
    "y": [2.0, 4.0, None],
})

out = (
    df.lazy()
    .with_columns(
        pa_gpu.polars_expr(
            lambda a, b: pa_gpu.div(a, b),     # GPU kernel, NULL-preserving
            "x",
            "y",
            return_dtype=pl.Float64,
            device=dev,
        ).alias("ratio")
    )
    .filter(pl.col("ratio").is_not_null())
    .collect()
)
print(out)  # only the row where both x and y are present: ratio == 5.0
```

Other Polars bridges:

```python
# Single-column plugin expression
lf.with_columns(
    pa_gpu.polars_expr(lambda col: pa_gpu.fill_null(col, 0.0), "x", return_dtype=pl.Float64).alias("x_filled")
)

# Column-level handoff Polars <-> GPU Arrow Column
col = pa_gpu.Column.from_arrow(df["x"], device=dev)
series = col.to_polars("x")
```

Your Polars query planner, joins, filters, and I/O stay in Polars; only the columns passed to
`polars_expr` / `polars_batch_fn` run on Vulkan. Polars' native
`collect(engine="gpu")` engine is CUDA/ROCm only (cuDF/hipDF), not Vulkan. EDA workflows
(profiling, drift/PSI, derived capacity-factor columns, Parquet I/O) stay in Polars/DuckDB;
`pahoe_workloads.eda` remains a repo-only internal reference helper (not shipped in the wheel, not a recommended EDA path).

---

## DuckDB

**Stepping in for:** a scalar SQL function you would otherwise register with
`con.create_function(..., type="arrow")`. DuckDB keeps SQL planning, NULL semantics, and query
execution; the registered function runs on Vulkan.

Requires `pip install duckdb` plus `pyarrow`.

```python
import duckdb
import pahoe
from pahoe import arrow as pa_gpu

con = duckdb.connect()
pa_gpu.register_duckdb_udf(
    con,
    "gpu_div",
    lambda a, b: pa_gpu.div(a, b),
    ["DOUBLE", "DOUBLE"],
    "DOUBLE",
    device=dev,
)

rows = con.execute("""
    SELECT name, gpu_div(x, y) AS ratio
    FROM (VALUES
        ('a', 10.0, 2.0),
        ('b', NULL, 4.0),
        ('c', 30.0, NULL)
    ) t(name, x, y)
    ORDER BY name
""").fetchall()
# [('a', 5.0), ('b', None), ('c', None)]
```

NULLs flow through DuckDB's Arrow UDF path into GPU validity bitmaps, so SQL NULL semantics are
preserved. The same pattern works with any `Column -> Column` function.

---

## Narwhals

**Stepping in for:** maintaining a separate `pahoe.arrow` glue function for each dataframe
library. Narwhals wraps pandas, Polars, and PyArrow with one API; export the frame through
Arrow once, run GPU elementwise / Kleene-null / reduction ops in `pahoe.arrow`, then rebuild
the result in the caller's native type via `to_native()`.

Requires `pip install narwhals pyarrow` (pandas and Polars are optional backends exercised
when installed).

```python
import narwhals as nw
import pahoe
from pahoe import arrow as pa_gpu

def gpu_enrich(native_frame, *, device):
    df = nw.from_native(native_frame)       # pandas / Polars / PyArrow
    table = df.to_arrow()                   # one Arrow boundary for all backends
    x = pa_gpu.Column.from_arrow(table["x"], device=device)
    y = pa_gpu.Column.from_arrow(table["y"], device=device)
    ratio = pa_gpu.div(x, y)                # GPU elementwise, NULL-preserving
    table = table.append_column("ratio", ratio.to_pyarrow())
    return nw.from_arrow(table, backend=df.__native_namespace__()).to_native()
```

The runnable [`narwhals_example.py`](narwhals_example.py) runs that one function on every
installed backend (pandas, Polars, PyArrow), adding GPU `ratio`, Kleene AND, and a
reduction-derived `x_share` column, then verifies the returned native types and values.

---

## Ibis

**Stepping in for:** hand-written SQL strings around the DuckDB Arrow boundary. Ibis expressions
own the relational plan (join, filter, group_by, order_by) on the default DuckDB backend;
results materialize via `con.to_pyarrow(expr)`, cross into `pahoe.arrow` for GPU column math,
and return via `ibis.memtable(pa_table)` for downstream queries or `to_parquet()`.

Requires `pip install "ibis-framework[duckdb]" pyarrow`.

```python
import ibis
import pahoe
from pahoe import arrow as pa_gpu

con = ibis.duckdb.connect()
expr = (
    readings.join(plants, "plant")
    .filter(plants.mw > 0)
    .group_by(["plant", "mw"])
    .aggregate(gwh=readings.gwh.sum())
)
table = con.to_pyarrow(expr)                # Ibis/DuckDB -> Arrow
gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
table = table.append_column("gwh_per_mw", pa_gpu.div(gwh, mw).to_pyarrow())
gpu_plants = ibis.memtable(table)           # back into Ibis for downstream queries / Parquet
gpu_plants.to_parquet("gpu_plants.parquet")
```

The runnable [`ibis_example.py`](ibis_example.py) covers a three-table join, filter, group_by
aggregate, GPU null-preserving division + null predicate + reduction, a downstream grouped
query on the returned memtable, and a Parquet round-trip check.

---

## DataFusion

**Stepping in for:** hand-written SQL orchestration around Arrow tables. DataFusion executes
joins, filters, group-by aggregates, and ordering on Arrow record batches; the result crosses
into `pahoe.arrow` for GPU elementwise/nulls/reductions, then returns as Arrow batches for
downstream SQL and Parquet output.

Requires `pip install datafusion pyarrow`.

```python
import datafusion
import pahoe
from pahoe import arrow as pa_gpu

ctx = datafusion.SessionContext()
ctx.register_record_batches("readings", [readings_arrow.to_batches()])
table = ctx.sql(
    "SELECT plant, mw, SUM(gwh) AS gwh FROM readings "
    "GROUP BY plant, mw ORDER BY plant"
).to_arrow_table()
mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
gpu_table = table.append_column("gwh_per_mw", pa_gpu.div(gwh, mw).to_pyarrow())
ctx.register_record_batches("gpu_plants", [gpu_table.to_batches()])
```

The runnable [`datafusion_example.py`](datafusion_example.py) runs a join + filter + group_by
SQL plan, verifies a grouped query on the returned Arrow batches, and writes Parquet through
DataFusion.

---

## Lance

**Stepping in for:** loading a Lance dataset into NumPy/pandas just to transform columns.
Lance owns the versioned columnar store, Arrow schema, and scanner projection;
`ds.scanner(...).to_table()` returns a PyArrow table for GPU math in `pahoe.arrow`, and
`lance.write_dataset(..., mode="overwrite")` commits a new version while earlier versions stay
readable.

Requires `pip install pylance pyarrow`.

```python
import lance
import pahoe
from pahoe import arrow as pa_gpu

ds = lance.write_dataset(source_arrow, "plants.lance")
table = ds.scanner(columns=["plant", "mw", "gwh"]).to_table()
mw = pa_gpu.Column.from_arrow(table["mw"], device=dev)
gwh = pa_gpu.Column.from_arrow(table["gwh"], device=dev)
enriched = table.append_column("gwh_per_mw", pa_gpu.div(gwh, mw).to_pyarrow())
ds2 = lance.write_dataset(enriched, "plants.lance", mode="overwrite")
original = lance.dataset("plants.lance", version=1).to_table()  # time travel
```

The runnable [`lance_example.py`](lance_example.py) verifies GPU null preservation, version 2
contents, and version-1 readback.

---

## PyArrow / GeoArrow / GeoParquet

**Stepping in for:** PyArrow CPU array compute on GPU `Column`s, hand-built GeoArrow point
arrays, and boilerplate GeoParquet metadata writing. PyArrow keeps table and Parquet file I/O.

Requires `pip install pyarrow` (add `geopandas` / `lonboard` for those exports).

```python
import pyarrow as pa
import polars as pl
from pahoe import arrow as pa_gpu

col = pa_gpu.Column.from_arrow(pa.array([1.0, None, 3.0], type=pa.float64()), device=dev)
assert col.to_pyarrow().to_pylist() == [1.0, None, 3.0]

geom = pa_gpu.points_from_lon_lat(
    pl.Series("lon", [-155.09, -122.33]),
    pl.Series("lat", [19.72, 47.61]),
    crs="EPSG:4326",
    device=dev,
)
table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})
pa_gpu.to_geoparquet(table, "cities.parquet", bbox=[-155.09, 19.72, -122.33, 47.61])

gdf = pa_gpu.to_geopandas(table)       # requires geopandas
layer = pa_gpu.to_lonboard_layer(table)  # requires lonboard (Jupyter/lonboard)
```

---

## Rasterio / COG

**Stepping in for:** the NumPy/CPU band-math step normally run after
`rasterio.read(window=...)` (for example NDVI); Rasterio still owns GeoTIFF windowing,
CRS/transform metadata, and Cloud Optimized GeoTIFF creation.

Requires `pip install rasterio` (bundles GDAL).

```python
import numpy as np
import pahoe
import rasterio
from rasterio.windows import Window

with rasterio.open("scene.tif") as src:
    win = Window(col_off=0, row_off=0, width=512, height=512)
    data = src.read(window=win)
    win_transform = src.window_transform(win)

red_gpu = pahoe.asarray(data[0], device=dev)   # band 1
nir_gpu = pahoe.asarray(data[1], device=dev)   # band 2
denom = nir_gpu + red_gpu
safe_denom = pahoe.where(denom != 0.0, denom, 1.0)
ndvi_gpu = pahoe.where(denom != 0.0, (nir_gpu - red_gpu) / safe_denom, 0.0)
ndvi = ndvi_gpu.to_numpy()

# Rasterio writes the georeferenced result and GDAL converts it to a tiled COG:
# rasterio.shutil.copy("ndvi.tif", "ndvi_cog.tif", driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=256)
```

The end-to-end runnable example (synthetic two-band GeoTIFF -> windowed read -> GPU NDVI ->
COG output -> structure/transform/pixel verification) is
[`rasterio_example.py`](rasterio_example.py). The same windowed handoff works for hillshade or
slope (`pahoe.gradient`, trig ufuncs), or custom Slang morphological filters compiled with
`pahoe.compile_kernel(...)`.

---

## Pillow (images)

**Stepping in for:** CPU NumPy float pixel loops and image filters after Pillow decodes an
image (here RGB -> luminance, FFT Gaussian blur, and Sobel edge magnitude). Pillow keeps
ownership of PNG/JPEG codecs, color modes, and image metadata; `pahoe.Array` receives one
`float32` image buffer and runs the filtering kernels on Vulkan before Pillow encodes the
result.

Requires `pip install pillow` (already included in the pixi environment for apps).

```python
import numpy as np
import pahoe
from PIL import Image

with Image.open("scene.png") as img:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / np.float32(255.0)
rgb_gpu = pahoe.asarray(rgb, device=dev)

gray = (
    np.float32(0.2126) * rgb_gpu[..., 0]
    + np.float32(0.7152) * rgb_gpu[..., 1]
    + np.float32(0.0722) * rgb_gpu[..., 2]
)
coords = np.arange(-4, 5, dtype=np.float32)
gauss = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * 1.6**2))
gauss_gpu = pahoe.asarray((gauss / gauss.sum()).astype(np.float32), device=dev)
sobel_x = pahoe.asarray(np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32), device=dev)
sobel_y = pahoe.asarray(np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32), device=dev)

blur = pahoe.fft.fftconvolve(gray, gauss_gpu, mode="same")
gx = pahoe.fft.fftconvolve(blur, sobel_x, mode="same")
gy = pahoe.fft.fftconvolve(blur, sobel_y, mode="same")
edges = pahoe.clip(pahoe.sqrt(gx * gx + gy * gy) * np.float32(3.0), 0.0, 1.0)
Image.fromarray(np.rint(edges.to_numpy() * 255.0).astype(np.uint8)).save("edges.png")
```

The runnable [`pillow_example.py`](pillow_example.py) draws a synthetic RGB PNG with Pillow,
runs luminance + Gaussian blur + Sobel edges on Vulkan, writes an `"L"` PNG with text
metadata, reopens it, and checks parity against a NumPy FFT reference plus exact lossless
pixel round-trip.

---

## scikit-image

**Stepping in for:** CPU `skimage.filters.gaussian` / Sobel loops on image arrays.
scikit-image owns the test image, Otsu threshold choice, connected-component labeling, and
imageio I/O; `pahoe.Array` runs the 2-D FFT Gaussian blur and Sobel magnitude on Vulkan.

Requires `pip install scikit-image`.

```python
from skimage import data, filters, io, measure
import numpy as np
import pahoe

image = np.asarray(data.camera(), dtype=np.float32) / np.float32(255.0)
blur = pahoe.fft.fftconvolve(
    pahoe.asarray(image, device=dev), pahoe.asarray(gauss, device=dev), mode="same"
)
gx = pahoe.fft.fftconvolve(blur, sobel_x_gpu, mode="same")
gy = pahoe.fft.fftconvolve(blur, sobel_y_gpu, mode="same")
mag = pahoe.sqrt(gx * gx + gy * gy)
threshold = filters.threshold_otsu(mag.to_numpy())
mask = pahoe.where(mag > threshold, 1.0, 0.0).to_numpy()
labels, n_regions = measure.label(mask > 0, connectivity=2, return_num=True)
```

The runnable [`skimage_example.py`](skimage_example.py) checks GPU edges against a NumPy FFT
reference, labels the Otsu mask with scikit-image, writes PNG via `skimage.io.imsave`, and
verifies readback.

---

## soundfile (audio)

**Stepping in for:** CPU NumPy/SciPy FFT filtering after `soundfile.read()`. soundfile owns
WAV/FLAC codecs, sample rate, channels, and float32 I/O; `pahoe.Array` runs rFFT -> frequency
mask -> inverse rFFT on Vulkan before writing filtered audio.

Requires `pip install soundfile`.

```python
import soundfile as sf
import numpy as np
import pahoe

samples, sr = sf.read("mixed.wav", dtype="float32")
audio_gpu = pahoe.asarray(samples, device=dev)
spectrum = pahoe.fft.rfft(audio_gpu)
freqs = pahoe.fft.rfftfreq(samples.size, d=1.0 / sr, device=dev)
mask = pahoe.where(freqs <= 2000.0, 1.0, 0.0)
filtered = pahoe.fft.irfft(spectrum * mask, n=samples.size).to_numpy()
sf.write("filtered.wav", filtered, sr, subtype="FLOAT")
```

The runnable [`soundfile_example.py`](soundfile_example.py) verifies parity with a NumPy FFT
reference, checks 440 Hz survives while 6 kHz is attenuated, and round-trips float32 WAV
metadata.

---

## laspy

**Stepping in for:** CPU NumPy point-attribute loops after `laspy.read()`. laspy owns LAS/LAZ
headers, point formats, scaling/offsets, and file I/O; `pahoe.Array` computes point math on
Vulkan and writes derived point fields back into a new LAS file.

Requires `pip install laspy`.

```python
import laspy
import numpy as np
import pahoe

src = laspy.read("scan.las")
x = np.asarray(src.x, dtype=np.float32)
y = np.asarray(src.y, dtype=np.float32)
x_gpu = pahoe.asarray(x, device=dev)
y_gpu = pahoe.asarray(y, device=dev)
radial = pahoe.sqrt((x_gpu - np.float32(x.mean())) ** 2 + (y_gpu - np.float32(y.mean())) ** 2)
score = radial.to_numpy() / radial.to_numpy().max()
out = laspy.create(point_format=src.header.point_format, file_version=src.header.version)
out.header.scales = src.header.scales
out.header.offsets = src.header.offsets
out.points = src.points.copy()
out.intensity = np.rint(score * 65535).astype(np.uint16)
out.write("scan_radial.las")
```

The runnable [`laspy_example.py`](laspy_example.py) checks radial distances against NumPy,
writes a derived LAS with preserved header/attributes, and verifies the round-trip.

---

## trimesh

**Stepping in for:** CPU NumPy vertex-coordinate transforms before rebuilding a trimesh mesh.
trimesh owns topology, face indexing, watertightness checks, centroids, and PLY/STL I/O;
`pahoe.Array` runs per-vertex normalization on Vulkan.

Requires `pip install trimesh`.

```python
import trimesh
import numpy as np
import pahoe

mesh = trimesh.creation.icosphere(subdivisions=2, radius=2.5)
verts = np.asarray(mesh.vertices, dtype=np.float32)
center = np.asarray(mesh.centroid, dtype=np.float32)
x_gpu = pahoe.asarray(verts[:, 0] - center[0], device=dev)
y_gpu = pahoe.asarray(verts[:, 1] - center[1], device=dev)
z_gpu = pahoe.asarray(verts[:, 2] - center[2], device=dev)
r = pahoe.sqrt(x_gpu * x_gpu + y_gpu * y_gpu + z_gpu * z_gpu)
unit = np.stack([(x_gpu / r).to_numpy(), (y_gpu / r).to_numpy(), (z_gpu / r).to_numpy()], axis=1)
normalized = trimesh.Trimesh(vertices=unit, faces=np.asarray(mesh.faces), process=False)
```

The runnable [`trimesh_example.py`](trimesh_example.py) verifies unit-sphere norms, preserves
watertightness and area scaling, and exports/reloads a PLY mesh.

---

## py-pde

**Stepping in for:** a fixed-grid explicit finite-difference diffusion inner loop. py-pde owns
`CartesianGrid`, `ScalarField`, `DiffusionPDE`, boundary conditions, and reference time
stepping; `pahoe.Array` runs the same periodic 5-point Laplacian + forward-Euler update on
Vulkan, with parity checked against py-pde's `solve()`.

Requires `pip install py-pde`.

```python
import numpy as np
import pahoe
import pde

grid = pde.CartesianGrid([[0.0, 1.0], [0.0, 1.0]], [64, 64], periodic=True)
field = pde.ScalarField(grid, data=initial, dtype=np.float64)
ref = pde.DiffusionPDE(diffusivity=0.1).solve(
    field, t_range=0.02, dt=0.0005, solver="euler", backend="numpy", tracker=None
).data

u = pahoe.asarray(initial.astype(np.float32), device=dev)
dx = float(grid.axes_coords[0][1] - grid.axes_coords[0][0])
factor = np.float32(0.1 * 0.0005 / (dx * dx))
for _ in range(40):
    lap = (
        pahoe.roll(u, 1, 0) + pahoe.roll(u, -1, 0)
        + pahoe.roll(u, 1, 1) + pahoe.roll(u, -1, 1)
        - 4.0 * u
    )
    u = u + factor * lap
```

The runnable [`pypde_example.py`](pypde_example.py) reports max absolute parity (~6e-8)
against py-pde over 40 Euler steps.

---

## PyVista

**Stepping in for:** CPU NumPy surface-height computation before creating a PyVista mesh.
PyVista/VTK owns `StructuredGrid`, point data, colormapping, camera, headless offscreen EGL
rendering, and PNG screenshots; `pahoe.Array` computes the height field on Vulkan.

Requires `pip install pyvista`.

```python
import os
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
import numpy as np
import pyvista as pv
import pahoe

xx, yy = np.meshgrid(
    np.linspace(-1, 1, 80, dtype=np.float32), np.linspace(-1, 1, 80, dtype=np.float32)
)
x_gpu = pahoe.asarray(xx, device=dev)
y_gpu = pahoe.asarray(yy, device=dev)
z = (
    pahoe.exp(-3.0 * (x_gpu * x_gpu + y_gpu * y_gpu))
    * pahoe.cos(np.float32(2 * np.pi) * x_gpu)
).to_numpy()
grid = pv.StructuredGrid(xx, yy, z)
plotter = pv.Plotter(off_screen=True, window_size=(320, 240))
plotter.add_mesh(grid, scalars=z.ravel(order="F"), cmap="viridis")
plotter.screenshot("surface.png")
plotter.close()
```

The runnable [`pyvista_example.py`](pyvista_example.py) selects
`VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow` on Linux, renders with no DISPLAY/Wayland, and
checks the screenshot is a non-blank PNG.

---

## pandas

**Stepping in for:** elementwise Series arithmetic (for example `df["a"] / df["b"]`) and
pandas-to-Column round trips. pandas remains the DataFrame/Series container and turns missing
results back into NaN.

Requires `pip install pandas` (and `pyarrow` for preferred Arrow handoff).

```python
import pandas as pd
import pahoe
from pahoe import arrow as pa_gpu

df = pd.DataFrame({"a": [10.0, None, 30.0], "b": [2.0, 4.0, None]})
df["ratio"] = pa_gpu.pandas_apply(pa_gpu.div, df["a"], df["b"], name="ratio")

col = pa_gpu.Column.from_pandas(df["ratio"], device=dev)
series = col.to_pandas(name="ratio")
```

`FeaturePipeline.transform(..., as_type="pandas")` returns a pandas DataFrame.

---

## DLPack (`kDLVulkan` & external handoff)

**Stepping in for:** framework-specific tensor wrappers. Any DLPack consumer (NumPy, CPU PyTorch
tensors, JAX, etc.) interoperates directly through `arr.__dlpack__()` / `pahoe.from_dlpack(x)`.
For custom differentiable Slang kernels, the optional lazy bridge `pahoe.torch_slang_op(...)`
wraps a forward + `bwd_diff()` backward pair as a `torch.autograd.Function`; milestone 1 stages
tensors through CPU DLPack and works with ordinary PyTorch training loops (runnable:
[`torch_slang_autograd_example.py`](torch_slang_autograd_example.py)). The zero-copy CUDA/ROCm
transfer path via vendored `vkinterop` builds on the same callable contract and the existing
CUDA/EGL examples. Framework-wide `nn.Module`/functional wrapper suites and ExecuTorch stay out of
scope. Note that DLPack gives GPU zero-copy only within the **same** GPU backend
(`kDLVulkan` ↔ `kDLVulkan`; mismatched backends such as Vulkan ↔ CUDA PyTorch stage through host memory).
Standalone cross-API zero-copy examples (Vulkan ↔ CUDA, OpenGL/EGL, GBM, Wayland, plus
SDK-gated ROCm/HIP and Level Zero scaffolds; see
[`docs/vendors.md`](https://github.com/billyblackburn/vkinterop/blob/main/docs/vendors.md))
live in [`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop).

Requires no optional packages beyond `numpy` and a Vulkan 1.2+ loader.

```python
import numpy as np
import pahoe
from pahoe import dlpack

# Default CPU-staged DLPack works with NumPy, CPU PyTorch tensors, etc.
x = pahoe.asarray(np.arange(8, dtype=np.float32), device=dev)
arr = np.from_dlpack(x)

# Zero-copy kDLVulkan (device_type = 7) across Vulkan device contexts via vkinterop
shared = dlpack.empty_shareable((8,), np.float32, device=dev)
cap = shared.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev.index), copy=False)
other = dlpack.import_vulkan_dlpack(cap, device=other_dev)
```

See [`dlpack_example.py`](dlpack_example.py), [`torch_slang_autograd_example.py`](torch_slang_autograd_example.py), [`cuda_opaque_fd_example.py`](cuda_opaque_fd_example.py), [`egl_dmabuf_sync_fd_example.py`](egl_dmabuf_sync_fd_example.py), and [`docs/standards/dlpack.md`](../../docs/standards/dlpack.md).

---

## scikit-learn

Scikit-learn stays the ML entry point on CPU while `pahoehoe` handles the heavy array work on
Vulkan. There are two tiers:

### Today — GPU feature prep → NumPy → sklearn (recommended)

**Stepping in for:** the CPU NumPy preprocessing step before `estimator.fit(...)` (FFT
magnitudes, log scaling, or a fitted `FeaturePipeline`), while scikit-learn owns the estimator
on CPU. Works with **every** scikit-learn estimator, not only the 22 tagged for Array API
dispatch, and requires no `array_api_dispatch=True` or `SCIPY_ARRAY_API=1` flag.

Requires `pip install scikit-learn` (plus `polars pyarrow` for the FeaturePipeline variant).

```python
import numpy as np
import pahoe
from sklearn.linear_model import Ridge

x_gpu = pahoe.asarray(raw_signals, device=dev)       # (n_samples, seq_len) on Vulkan
features_gpu = np.log1p(np.abs(np.fft.rfft(x_gpu, axis=1)))
features = features_gpu.to_numpy()                  # explicit GPU -> NumPy handoff

model = Ridge(alpha=0.1).fit(features, y)           # ordinary sklearn on CPU
```

Or hand off a fitted Arrow/GPU `FeaturePipeline` as a 2D NumPy matrix:

```python
from pahoe_workloads import features as feat

pipe = feat.FeaturePipeline([
    feat.NumericImputer(["mw"], strategy="mean", add_indicator=True),
    feat.StandardScaler(["mw"]),
    feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
])
pipe.fit(train_df, device=dev)
X_train = pipe.transform(train_df, as_type="numpy", device=dev)  # 2D float64 NumPy
X_test = pipe.transform(test_df, as_type="numpy", device=dev)
```

Runnable: [`sklearn_example.py`](sklearn_example.py) — GPU FFT/log feature prep followed by
CPU `StandardScaler` + `Ridge`, verified against R².

### `pahoe_workloads.features` — sklearn-style preprocessing without scikit-learn

**Stepping in for:** `SimpleImputer(strategy="mean", add_indicator=True)`, `StandardScaler`,
top-k `OneHotEncoder`-style category encoding, and `Pipeline` fit/transform usage. scikit-learn
is optional and never imported; `pahoe_workloads.features` adds `as_type` output selection.

`pahoe_workloads.features` implements sklearn-style `fit` / `transform` / `get_params` / `set_params`
without importing scikit-learn. It reads/writes Polars, PyArrow, pandas, DuckDB, and NumPy.

```python
from pahoe_workloads import features as feat

pipe = feat.FeaturePipeline([
    feat.NumericImputer(["mw"], strategy="mean", add_indicator=True),
    feat.StandardScaler(["mw"]),
    feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
])
pipe.fit(train_df, device=dev)
transformed = pipe.transform(test_df, as_type="polars", device=dev)  # or "pandas"/"pyarrow"/"numpy"
receipt_json = pipe.to_json()
restored = feat.FeaturePipeline.from_json(receipt_json)
```

Runnable: [`sklearn_style_example.py`](sklearn_style_example.py).

### Native Array API dispatch — runnable for tagged estimators

With `SCIPY_ARRAY_API=1` set **before** importing SciPy/scikit-learn and
`sklearn.config_context(array_api_dispatch=True)`, estimators tagged for Array API support
accept `pahoe.Array` inputs directly and return `pahoe.Array` outputs. The namespace now
covers the main paths used by `StandardScaler`, `Ridge`, `PCA`, `GaussianNB`, and
`r2_score` (including `xp.linalg` `svd`/`solve`/`diagonal`, reductions, `where`, and
complex/empty-shape fallbacks). scikit-learn still owns estimator logic; small scalar
control-flow readbacks are normal and untagged estimators may still fall back or need the
NumPy handoff above.

```python
import os
os.environ["SCIPY_ARRAY_API"] = "1"   # before importing sklearn/scipy
import numpy as np, pahoe
from sklearn import config_context
from sklearn.linear_model import Ridge

X = pahoe.asarray(X_np, device=dev)
y = pahoe.asarray(y_np, device=dev)
with config_context(array_api_dispatch=True):
    model = Ridge(alpha=0.1).fit(X, y)
    pred = model.predict(pahoe.asarray(X_test_np, device=dev))  # pahoe.Array
```

Runnable: [`sklearn_array_api_example.py`](sklearn_array_api_example.py) (requires
`pip install scikit-learn scipy`; verified parity against CPU `StandardScaler`/`Ridge`/
`PCA`/`GaussianNB`). For untagged estimators and CPU-only paths use the NumPy handoff above.

---

## einops

**Stepping in for:** manual `reshape`/`transpose`/`tile`/reduction chains used to express
attention head splits, patch merging, pooling, and repeat patterns. `einops` owns pattern
parsing and recipes; pahoehoe runs the resulting operations on Vulkan while keeping
`pahoe.Array` residency.

einops 0.8.x uses dedicated backends rather than generic Array API discovery, so
[`einops_example.py`](einops_example.py) registers a ~30-line `AbstractBackend` subclass
for `pahoe.Array`. Once registered, `rearrange`, `reduce`, and `repeat` operate directly on
pahoe arrays with zero host uploads/downloads:

```python
import pahoe
from einops import rearrange, reduce, repeat
# registered by examples/integrations/einops_example.py
x = pahoe.asarray(np.random.default_rng(0).normal(size=(2, 3, 4)).astype(np.float32), device=dev)
heads = rearrange(x, "b h w -> b w h")
pooled = reduce(x, "b h w -> b h", "mean")
expanded = repeat(x, "b h w -> b h (w 2)")
```

Runnable: [`einops_example.py`](einops_example.py) (requires `pip install einops`).

---

## array-api-extra

**Stepping in for:** bespoke one-hot encoding, padding, covariance, dimension promotion,
and tolerant comparison helpers. `array-api-extra` consumes the standard namespace via
`__array_namespace__`, so utilities run on `pahoe.Array` with no pahoe-specific adapter.

```python
import array_api_extra as xpx
encoded = xpx.one_hot(indices, num_classes=3)      # pahoe.Array
padded = xpx.pad(x, ((0, 0), (1, 2)))
cov = xpx.cov(x)
```

Runnable: [`array_api_extra_example.py`](array_api_extra_example.py) (requires
`pip install array-api-extra`).

---

## ArviZ / Bayesian HMC

**Stepping in for:** PyMC/NumPyro HMC posterior sampling (on Vulkan via Slang `bwd_diff`) and
the manual `az.from_dict` call (`InferenceResult.to_arviz()` wraps it). ArviZ still owns
diagnostics and plotting.

Requires `pip install arviz`.

```python
import numpy as np
import arviz as az
from pahoe_workloads import mcmc

x = np.linspace(-2.0, 2.0, 60).astype(np.float32)
y = (2.2 * x - 0.7 + np.random.default_rng(0).normal(0.0, 0.45, 60)).astype(np.float32)

res = mcmc.sample_hmc(
    "linear_regression", x=x, y=y,
    n_chains=128, n_warmup=150, n_draws=160, device=dev,
)
idata = res.to_arviz()
print(az.summary(idata))
```

For custom models, `pahoe_workloads.mcmc.sample_slang_hmc(logp_source, ["mu", "sigma"], data=obs, device=dev)`
accepts a `[Differentiable]` Slang `logp` function. `to_arviz()` uses `arviz.from_dict` exporting
the posterior in ArviZ/`xarray` layout; no direct PyMC import is required.

---

## Jupyter / IPython

**Stepping in for:** a manual `pahoe.compile_kernel(SLANG, entry=...)` call and variable
assignment; `%%slang` compiles the cell in-process and stores the `Kernel` in the namespace.

```python
%load_ext pahoe.magic

%%slang my_kernel --entry scale_bias --device dev
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float s; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(256, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.s;
}
```

The cell compiles in-process, prints reflected bindings/push fields, and stores the `Kernel` in
`my_kernel` in the notebook namespace.

---

## HuggingFace `.safetensors` (no extra package)

**Stepping in for:** `safetensors` tensor I/O (`save_file`, `load_file`, `safe_open` header
reads) with a zero-dependency reader/writer. Model runtimes and training stay in NumPy,
PyTorch, JAX, or whatever library owns the model; no `safetensors`, `transformers`, or
`huggingface_hub` install is needed.

```python
import pahoe
from pahoe_workloads import safetensors as pahoe_safetensors
path = pahoe_safetensors.save_safetensors({"weight": gpu_array}, "model.safetensors", metadata={"format": "pt"})
meta = pahoe_safetensors.read_safetensors_metadata(path)
loaded = pahoe_safetensors.load_safetensors(path, device=dev)  # dict[str, pahoe.Array]
```

---

## Honest scope notes

- **NumPy / SciPy / Polars / DuckDB / PyArrow / pandas** adapters bridge the operations listed in
  their sections above; they are not full reimplementations of every library feature on Vulkan.
  **Narwhals** and **Ibis** are dataframe-agnostic / relational front ends that meet pahoehoe at
  the same PyArrow boundary.
- **DLPack** defaults to CPU-staged `(1, 0)` for NumPy/Array API consumers and exposes zero-copy
  `kDLVulkan = 7` + raw `OPAQUE_FD` / `DMA_BUF` FDs via vendored `vkinterop`.
- **Polars GPU engine** (`engine="gpu"`) and **cuDF/hipDF** are NVIDIA/AMD-native engines, not
  Vulkan; `pahoehoe` plugs into Polars through inline expressions and Arrow columns instead.
- **SciPy** GPU calls require `scipy` to be installed; without it the corresponding bridge
  functions raise an actionable `ImportError`.
- **Broader ecosystem recipes** (astropy, PyWavelets, Hugging Face
  `datasets`, Daft, Ray Data, chdb, Vortex, ADBC, napari/pygfx/rerun, PyAV/OpenCV/
  GStreamer/FFmpeg/PipeWire/libplacebo, JAX/ONNX/ExecuTorch, ggml/llama.cpp/ncnn,
  TensorRT/CUDA/HIP/Level Zero, desktop/game engines, nanobind/pybind11, Arrow C++/
  nanoarrow) are documented with status labels in the
  [broader ecosystem guide](ecosystem_guide.md). They are **recipes / C-layer paths**
  unless a runnable script is linked; pahoehoe does not bundle those runtimes or add
  required dependencies.
- **Out-of-scope domain runtimes** are left to upstream tools: use FDTDX/Tidy3D/Meep for
  photonics FDTD, PyTorch/Transformers, llama.cpp, or ExecuTorch for LLM training/inference,
  and Polars/DuckDB over Parquet for EDA. `pahoe_workloads.mini_llama`, `pahoe_workloads.photonics.photonic_fdtd`, and
  `pahoe_workloads.eda` remain internal reference workloads for kernel/bridge tests, not recommended
  replacement APIs.

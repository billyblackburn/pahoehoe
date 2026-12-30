# Broader Python & C/C++ ecosystem guide

[Back to integration guide](README.md) · [Main README](../../README.md) ·
[DLPack / vkinterop contract](../../docs/standards/dlpack.md) ·
[Arrow C Data contract](../../docs/standards/arrow-c-data.md) ·
[Native runtime](../../csrc/README.md)

The [main integration guide](README.md) maps 51 tools & guides onto the four conformance surfaces
(Array API, NumPy protocol, Arrow C Data, DLPack/`vkinterop`). This companion guide goes
wider: it covers additional Python libraries and C/C++ ecosystems that fit naturally on
`pahoe.Array`/`pahoe.arrow` and the standalone [`vkinterop`](https://github.com/billyblackburn/vkinterop)
C library — including apps and runtimes that do not fit neatly under one surface.

**Status legend**

- **Runnable** — complete script in this folder, executed in local verification.
- **Recipe** — short wiring sketch using public `pahoe`/`vkinterop` APIs; the third-party
  package owns its own runtime, so install it explicitly.
- **C layer** — uses `vkinterop` (`libvkinterop`) or the pahoe native runtime directly;
  no framework-specific wrapper is shipped in pahoehoe's Python dependency footprint.

## Quick matrix

| Ecosystem | Best fit | Status / entry point |
| --- | --- | --- |
| **scikit-learn** (`array_api_dispatch=True`) | `pahoe.array_api` | **Runnable** — [`sklearn_array_api_example.py`](array_api/sklearn_array_api_example.py); CPU handoff for all estimators in [`sklearn_example.py`](numpy/sklearn_example.py) |
| **einops** (`rearrange`/`reduce`/`repeat`) | `pahoe.array_api` / Array methods | **Runnable** — [`einops_example.py`](array_api/einops_example.py) with a tiny backend shim for einops 0.8.x |
| **array-api-extra** | `pahoe.array_api` | **Runnable** — [`array_api_extra_example.py`](array_api/array_api_extra_example.py) |
| **Awkward Array 2.x** | `pahoe.awkward` (Arrow C Data + segmented ragged kernels) | **Runnable** — [`awkward_example.py`](plugins/awkward_example.py) |
| **Pint** (unit-aware arrays) | NumPy NEP-13/18 (`pint.Quantity` over `pahoe.Array`) | **Runnable** — [`pint_example.py`](numpy/pint_example.py) |
| **emcee** (ensemble MCMC) | Vectorized GPU log-posterior (`EnsembleSampler(..., vectorize=True)`) | **Runnable** — [`emcee_example.py`](numpy/emcee_example.py) |
| **Optuna** (hyperparameter search) | GPU-resident dataset & trial objective | **Runnable** — [`optuna_example.py`](numpy/optuna_example.py) |
| **astropy**, **PyWavelets** | Array API / NumPy protocol | **Recipe** below — keep domain logic upstream; move arrays onto Vulkan |
| **Hugging Face `datasets`** | Arrow C Data (`__arrow_c_array__`/`__arrow_c_stream__`) | **Recipe** — convert Arrow batches with `pahoe.arrow.Column.from_arrow` (multi-chunk streams merged; runnable [`arrow_stream_example.py`](arrow/arrow_stream_example.py)) |
| **Daft**, **Ray Data**, **chdb**, **Vortex** | Arrow C Data / Stream | **Recipe** — same protocol boundary; multi-chunk streams supported for primitive/bool/string/list/struct/dictionary |
| **ADBC drivers** (`postgresql`, `sqlite`, `flightsql`, …) | Arrow C Data | **Recipe** — fetch Arrow records/batches, hand the Arrow payloads to `pahoe.arrow` |
| **napari / vispy / pygfx / moderngl / rerun** | `vkinterop` `OPAQUE_FD`/`DMA_BUF` + `SYNC_FD` | **C layer / existing Python EGL recipes** — [`all_in_one_interop_showcase.py`](dlpack/all_in_one_interop_showcase.py), [`vulkan_compute_to_egl_texture.py`](dlpack/vulkan_compute_to_egl_texture.py), [`egl_dmabuf_sync_fd_example.py`](dlpack/egl_dmabuf_sync_fd_example.py) |
| **PyAV / OpenCV / GStreamer / FFmpeg / PipeWire / libplacebo** | `vkinterop` multi-plane **NV12** DMA-BUF + `SYNC_FD` | **Sister repos & C layer** — [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe) (in-process GStreamer 1.24+ plugin on `<pahoe/pahoe.hpp>`) and [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop); raw `vkinterop_export_image`/`vkinterop_import_image` + `vkinterop_sync_fd` |
| **PyTorch** (`autograd.Function` / Slang `bwd_diff()`) | DLPack + optional `pahoe.torch_slang_op` | **Runnable** — [`torch_slang_autograd_example.py`](dlpack/torch_slang_autograd_example.py); CPU-staged DLPack milestone 1, zero-copy CUDA/ROCm via `vkinterop` next |
| **JAX / ONNX Runtime / ExecuTorch** | DLPack (`__dlpack__`/`from_dlpack`) | **Recipe** — CPU-staged default `(1, 0)`; same-backend `kDLVulkan = 7` zero-copy; cross-API via `vkinterop` demos |
| **ggml / llama.cpp / ncnn** | Vulkan external memory / DLPack | **Recipe / C layer** — share buffers via `vkinterop` when both sides use the same Vulkan device or via CPU DLPack otherwise |
| **TensorRT / CUDA / ROCm HIP / Intel Level Zero** | `vkinterop` buffers + timeline/`SYNC_FD` | **C layer** — verified/scaffolded demos in [`vkinterop/examples`](https://github.com/billyblackburn/vkinterop/tree/main/examples); Python CUDA recipe in [`cuda_opaque_fd_example.py`](dlpack/cuda_opaque_fd_example.py) |
| **GTK4, Qt `QRhi`, SDL3, GLFW, Dear ImGui, Blender, Krita, Godot** | `vkinterop` on the app's existing `VkDevice` / EGL + Wayland DMA-BUF | **C layer** — app owns presentation; pahoe/vkinterop handles buffer/image sharing |
| **nanobind / pybind11** (`Eigen`, `xtensor`, `OpenCV C++`, `OpenVDB`/`NanoVDB`) | DLPack capsules (`dlpack.h`) | **Recipe** — expose tensors as DLPack in C++, import with `pahoe.from_dlpack`; or share external memory via `vkinterop` |
| **Apache Arrow C++ / nanoarrow** | Arrow C Data/Stream ABI | **Runnable (native C11)** — zero-copy `ArrowSchema`/`ArrowArray` C SDK handoff in [`examples/c/arrow_c_data.c`](../c/arrow_c_data.c) (optional PyArrow import verified); Python `pahoe.arrow.Column` implements `__arrow_c_array__` / `__arrow_c_schema__` and imports arbitrary Arrow protocol producers |

---

## Native Array API, ML & scientific Python

### scikit-learn (`array_api_dispatch=True`)

scikit-learn's tagged estimators can run directly on `pahoe.Array` when its Array API
support is enabled (`SCIPY_ARRAY_API=1` must be set **before** importing SciPy/scikit-learn,
then use `sklearn.config_context(array_api_dispatch=True)`). Estimators compute through
`pahoe.array_api` on Vulkan and return `pahoe.Array` objects. Small scalar control-flow
readbacks are normal; the bulk arrays stay on GPU.

```bash
pip install scikit-learn scipy
SCIPY_ARRAY_API=1 python examples/integrations/array_api/sklearn_array_api_example.py
```

[`sklearn_array_api_example.py`](array_api/sklearn_array_api_example.py) runs `StandardScaler`,
`Ridge`, `PCA`, `GaussianNB`, and `r2_score` on `pahoe.Array` inputs and verifies parity
against CPU scikit-learn. For untagged estimators, or when a library path still needs
NumPy-only ops, use the explicit GPU-feature-prep → `to_numpy()` handoff in
[`sklearn_example.py`](numpy/sklearn_example.py) and `pahoe_workloads.features.FeaturePipeline`.

### einops

`einops` owns pattern parsing and recipes (`rearrange`, `reduce`, `repeat`); pahoehoe
executes the resulting reshape/transpose/reduction/tile ops on Vulkan with zero host
roundtrips. einops 0.8.x does not yet auto-register generic Array API namespaces, so
[`einops_example.py`](array_api/einops_example.py) includes a small `AbstractBackend` subclass for
`pahoe.Array`; if a future einops release ships native Array API discovery, the shim can
be dropped.

```bash
pip install einops
python examples/integrations/array_api/einops_example.py
```

### array-api-extra

`array-api-extra` consumes the standard namespace via `__array_namespace__`, so utilities
work on `pahoe.Array` without glue. [`array_api_extra_example.py`](array_api/array_api_extra_example.py)
verifies `one_hot`, `pad`, `cov`, `atleast_nd`, and `isclose` with GPU-resident results.

```bash
pip install array-api-extra
python examples/integrations/array_api/array_api_extra_example.py
```

### Pint (unit-aware GPU arrays)

`pint.Quantity` wraps `pahoe.Array` directly over NumPy's NEP-13/18 protocols with zero
glue code. Pint enforces dimensionality checks and unit conversions; the underlying array
arithmetic, ufuncs (`np.sqrt`, `np.sin`, `np.exp`, `np.clip`), and reductions (`np.sum`,
`np.mean`, `np.max`) execute on Vulkan while keeping `float32` magnitudes GPU-resident.

```bash
pip install pint
python examples/integrations/numpy/pint_example.py
```

### Scientific Python recipes & runnable objectives (astropy, PyWavelets, emcee, Optuna)

These libraries keep ownership of FITS/WCS/coordinates, wavelet filter banks, MCMC
ensembles, and hyperparameter search; use pahoehoe at the array/objective boundary.
Runnable GPU-objective scripts: [`emcee_example.py`](numpy/emcee_example.py) (`vectorize=True`
batched log-posterior evaluating all walkers in one GPU broadcast pass) and
[`optuna_example.py`](numpy/optuna_example.py) (dataset uploaded once before `study.optimize()`).

```python
# astropy: FITS/WCS stays upstream; numeric image processing runs on Vulkan
from astropy.io import fits
import numpy as np, pahoe

raw = np.asarray(fits.getdata("frame.fits"), dtype=np.float32)
img = pahoe.asarray(raw)
denoised = pahoe.ndimage.gaussian_filter(img, sigma=2.0)   # GPU image filter
clean_np = denoised.to_numpy()
fits.writeto("clean.fits", clean_np, overwrite=True)
```

```python
# PyWavelets: PyWavelets owns DWT/IDWT semantics; use pahoe for heavy GPU filters/glue
import pywt, numpy as np, pahoe
arr = pahoe.asarray(np.random.default_rng(0).normal(size=4096).astype(np.float32))
# custom Slang/GPU convolution or analysis filter via pahoe.compile_kernel / pahoe.ndimage
# then hand explicit NumPy arrays to pywt.wavedec / pywt.waverec
```

```python
# emcee / Optuna: runnable scripts in emcee_example.py and optuna_example.py.
# Upload the dataset once before sampling/optimization; keep only scalar or per-walker
# scores crossing the host boundary:
#   pip install emcee optuna
#   python examples/integrations/numpy/emcee_example.py
#   python examples/integrations/numpy/optuna_example.py
#
# Or run GPU-native parallel-chain HMC:
# res = mcmc.sample_hmc("linear_regression", x=x_np, y=y_np, device=pahoe.default_device())
```

For SciPy optimizers/ODE solvers/linear operators, use `pahoe.scipy_objective`,
`pahoe.scipy_residuals`, `pahoe.linear_operator`, and `pahoe.ode_rhs` (see the
[Array API / SciPy integrations](array_api/README.md)); for Bayesian sampling, `pahoe_workloads.mcmc` (repo-only) provides
Slang `bwd_diff()` parallel-chain HMC.

---

## Arrow C Data & columnar engines

Any Python object implementing the Arrow PyCapsule protocol works without a dedicated
adapter:

- `obj.__arrow_c_array__()` → single `pahoe.arrow.Column`
- `obj.__arrow_c_stream__()` → array stream; **multi-chunk streams are merged** into one
  `Column` for primitive/timestamp/bool/utf8/binary/list/large_list/fixed_size_list/struct
  and dictionary columns. Differing dictionaries across chunks fail loudly — unify/cast first.
- `pahoe.arrow.Column` exports `__arrow_c_schema__()` and `__arrow_c_array__()` for Arrow
  C++/nanoarrow/PyArrow or any other consumer; `Table.to_pyarrow()` / `to_polars()` / `to_pandas()`
  provide named multi-column conversion.
- Native C/C++ consumers without Python: [`examples/c/arrow_c_data.c`](../c/arrow_c_data.c)
  demonstrates zero-copy `ArrowSchema`/`ArrowArray` handoff into a C SDK Slang kernel (offset +
  validity bitmap + metadata preservation), with the output importing zero-copy through
  `pyarrow.Array._import_from_c` in `tests/test_c_sdk.py`.

```python
import pahoe
from pahoe import arrow as pa_gpu

# Works with PyArrow ChunkedArray, Polars Series, DuckDB Arrow arrays, or any
# custom __arrow_c_array__ / __arrow_c_stream__ producer:
col = pa_gpu.Column.from_arrow(arrow_producer, device=dev)
result = pa_gpu.add(col, col)          # GPU Slang kernel with Kleene null semantics
back = result.to_pyarrow()             # or Polars/DuckDB/Arrow C consumer
```

Additional engines in this ecosystem:

- **Hugging Face `datasets`** — backed by Arrow tables; export/filter Arrow batches and
  run GPU feature transforms with `Column.from_arrow` + `Table` (keep dataset caching and
  split management in `datasets`).
- **Daft / Ray Data** — distributed/columnar Arrow pipelines; on each worker, convert
  Arrow batches to `Column`/`Table` for GPU transforms and return Arrow/PyArrow tables.
- **chdb (ClickHouse) / Vortex** — Arrow-native columnar engines; use their Arrow export
  boundary (PyCapsule stream or PyArrow table) into `pahoe.arrow`.
- **ADBC drivers** (`adbc-driver-postgresql`, `adbc-driver-sqlite`, `adbc-driver-flightsql`)
  — stream SQL results as Arrow record batches; feed primitive columns into `Column.from_arrow`
  without row-by-row conversion.
- For engines that only expose multi-column tables, `pahoe.arrow.Table.from_pyarrow(table)`
  imports named columns directly; `Column.to_pyarrow()` / `Table.to_pyarrow()` is the
  zero-friction handoff back.

---

## Real-time visualization & video

### Interactive 2D/3D viewers

Viewers that already own an OpenGL/EGL/Vulkan context can display GPU outputs with zero
host readback by sharing buffers/images with `vkinterop`:

- **napari / vispy / moderngl / pygfx / rerun** — OpenGL/EGL viewers can reuse the
  [`vulkan_compute_to_egl_texture.py`](dlpack/vulkan_compute_to_egl_texture.py) and
  [`egl_dmabuf_sync_fd_example.py`](dlpack/egl_dmabuf_sync_fd_example.py) patterns: export a
  pahoe buffer as `OPAQUE_FD` (same GPU/driver/UUID) or `DMA_BUF` (cross-driver/GBM),
  import as a GL PBO/texture, synchronize with `SYNC_FD`/EGL native fence, and let the
  viewer present it. Direct Vulkan viewers (pygfx/rerun GPU paths) can attach
  [`vkinterop`](https://github.com/billyblackburn/vkinterop) to their existing `VkDevice`.
- **GTK4 / Qt `QRhi` / SDL3 / GLFW / Dear ImGui / Blender / Krita / Godot** — app owns the
  Vulkan/EGL/Wayland surface; use `vkinterop` to import/export buffers and 2D images and
  present via `DMA_BUF` (Wayland DRM modifier / GBM) or `OPAQUE_FD` (same GPU). The
  vkinterop repo includes GBM, Wayland, OpenGL/EGL, CUDA, HIP, and Level Zero demos;
  pahoehoe's [`egl_dmabuf_sync_fd_example.py`](dlpack/egl_dmabuf_sync_fd_example.py) shows the
  Python-side `ctypes` wiring.

### Video/camera pipelines: FFmpeg, GStreamer, PyAV, OpenCV, PipeWire, libplacebo

`vkinterop 0.3.0` (vendored into pahoehoe's `libpahoe.so` and available standalone) supports
multi-plane **NV12** `VkImage` sharing over `DMA_BUF` with DRM format modifiers
(`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`, up to `VKINTEROP_MAX_IMAGE_PLANES = 4`, one FD with
per-plane `offset`/`size`/`row_pitch`). This is the C-layer path for real-time video:

```text
FFmpeg (VA-API/Vulkan hwdec) or GStreamer (v4l2/vapostproc/PipeWire)
  → NV12 DMA-BUF + DRM modifier + SYNC_FD (import via vkinterop_import_image)
  → Vulkan compute (Slang filter/color/SR/ML over Y + UV planes)
  → export RGBA8 or NV12 DMA-BUF + SYNC_FD
  → Wayland compositor / OBS (obs-vkinterop) / FFmpeg encoder / mpv/libplacebo
```

```c
/* Sketch: import a two-plane NV12 DMA-BUF image produced by FFmpeg/GStreamer. */
#include <vkinterop.h>

vkinterop_image_info_t info = {
    .width        = width,
    .height       = height,
    .format       = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    .usage        = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
    .tiling       = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
    .drm_modifier = producer_modifier,          /* forward producer's modifier */
    .handle_type  = VKINTEROP_HANDLE_DMA_BUF,
    .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
};
/* Forward producer plane layouts for multi-plane modifiers (offset/size/row_pitch). */
info.plane_count = producer_plane_count;
memcpy(info.plane_layouts, producer_plane_layouts, sizeof(info.plane_layouts));

vkinterop_image_t nv12;
if (vkinterop_import_image(vk_device, &info, dmabuf_fd, &nv12) != VK_SUCCESS) {
    fprintf(stderr, "%s\n", vkinterop_last_error());
}
```

Important boundary: pahoehoe's **Python** `pahoe.dlpack` surface exports/imports SSBO
buffers and semaphores (`export_external_buffer`, `export_semaphore`, `SYNC_FD`), and
`capabilities(dev)` reports `image_drm_format_modifier`. **`pahoe.Image` (M0–M2)** now also
wraps the multi-plane `VkImage` path directly in Python and the C SDK
(`Device.create_image` / `import_image` / `Image.export_image` / GPU copies, `rgba8`…`nv12`,
DMA-BUF + DRM modifier plane layouts, `SYNC_FD`/timeline sync via `flush_sync`) and lets
Slang kernels read/write images directly (`Texture2D`/`RWTexture2D`/`SamplerState`,
`pahoe.Sampler`, `Image.plane()` NV12 Y/UV views, versioned manifest kernel dispatch), and
M2 adds GPU NV12↔RGBA conversion, common format converts, and nearest/linear resize/blit; the
underlying [`vkinterop.h`](https://github.com/billyblackburn/vkinterop/blob/main/include/vkinterop.h)
C layer remains available for FFmpeg/GStreamer/PipeWire/libplacebo handoffs and is used
end-to-end by [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop), and
[`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe) provides a standalone in-process
GStreamer 1.24+ DMA-BUF/Slang video filter plugin built on `<pahoe/pahoe.hpp>`. PyAV (`av`)
and OpenCV (`cv2`) can also hand decoded NumPy frames to `pahoe.asarray` when zero-copy
DMA-BUF plumbing is not needed; GStreamer apps can use `GstAppSink`/`videoconvert` or DMA-BUF
caps with the C/Python image surface. M3 adds verified FFmpeg/GStreamer NV12 GPU
conversion/resize demos, a Wayland/EGL presenter path, and DMA-BUF/PyAV/OpenCV/PipeWire/
ROS 2/`obs-vkinterop` recipes in [`m3_video_display.md`](media/m3_video_display.md) (see also
[`docs/design/pahoe-image.md`](../../docs/design/pahoe-image.md)).

---

## ML runtimes & C/C++ compute

### DLPack runtimes (JAX, ONNX Runtime, ExecuTorch, PyTorch, CuPy)

- **Standard DLPack boundary:** `pahoe.from_dlpack(x)` and `pahoe.Array.__dlpack__()` speak
  standard DLPack v1.0/legacy capsules. Default `__dlpack_device__()` is CPU-staged
  `(1, 0)`, so any consumer that can import/export DLPack accepts pahoe arrays (cast
  `bool_` explicitly because pahoe stores bool as 32-bit, whereas DLPack `kDLBool` is 8-bit).
- **Same-backend GPU zero-copy:** two pahoe `Device`s sharing a Vulkan `deviceUUID` exchange
  zero-copy `kDLVulkan = 7` capsules (`export_vulkan_dlpack` / `import_vulkan_dlpack`).
- **Cross-API zero-copy:** DLPack has no FD/semaphore field, so CUDA/ROCm/Level Zero/EGL
  handoffs use `vkinterop` external buffers/images + timeline or `SYNC_FD` semaphores.
  Runnable Python examples: [`cuda_opaque_fd_example.py`](dlpack/cuda_opaque_fd_example.py),
  [`zero_copy_pipeline_cuda_egl.py`](dlpack/zero_copy_pipeline_cuda_egl.py),
  [`dlpack_example.py`](dlpack/dlpack_example.py); full C matrix:
  [`vkinterop` README](https://github.com/billyblackburn/vkinterop#cross-api-demos--verified-hardware).

### Vulkan-native ML & LLM libraries

- **ggml / llama.cpp (Vulkan backend), ncnn** — keep their model/graph runtimes; share
  quantized/activation buffers via `vkinterop` external memory when both sides run on the
  same Vulkan device, or use CPU-staged DLPack/NumPy at the boundary. pahoehoe's repo-only `pahoe_workloads/gguf.py`
  and `mini_llama.py` are independent zero-dependency I/O + Slang kernel demos, not a
  `llama.cpp` wrapper.
- **TensorRT / CUDA / ROCm HIP / Intel Level Zero** — use `vkinterop` FD/semaphore helpers:
  `OPAQUE_FD` + timeline semaphore for same-GPU CUDA/HIP, `DMA_BUF` + `SYNC_FD` for
  Level Zero/PipeWire/DRM. `vkinterop/examples/` contains compile-verified C demos for
  CUDA, OpenGL/EGL, HIP, and Level Zero plus verified RADV/NVIDIA runtime demos.

### C / C++ SDK, Python extensions & columnar C++

- **Header-only C++20 RAII wrapper (`<pahoe/pahoe.hpp>`)** — installed alongside the C11 SDK
  (`<pahoe/pahoe.h>`) with CMake target `pahoe::pahoe_cpp` (`find_package(pahoe CONFIG REQUIRED)`).
  Provides move-only `Device`, `Buffer` (`std::span` / `std::vector`), `Image`, `Sampler`,
  `Semaphore`, `UniqueFd`, `Kernel`, `CompiledSlang`, scoped enums, and `pahoe::Error`
  exceptions; links cleanly with or without `pahoe::pahoe_slang`. Runnable:
  [`examples/cpp/smoke.cpp`](../cpp/smoke.cpp) and
  [`examples/cpp/nv12_dmabuf_pipeline.cpp`](../cpp/nv12_dmabuf_pipeline.cpp) (two-context
  multi-plane NV12 `DMA_BUF` + `SYNC_FD` media pipeline) ([guide](../cpp/README.md)).
- **Rust FFI crate (`pahoe-rs`)** — minimal zero-dependency crate over `libpahoe.so` (and
  optional `libpahoe_slang.so` under default feature `slang`) with `Arc`-backed RAII handles
  and `OwnedFd` external descriptors. Runnable: [`examples/rust/examples/smoke.rs`](../rust/examples/smoke.rs),
  [`runtime_only.rs`](../rust/examples/runtime_only.rs) ([guide](../rust/README.md)).
- **nanobind / pybind11** — exchange tensors with `pahoe` using DLPack capsules
  (`dlpack.h` / `DLManagedTensorVersioned`) or Arrow PyCapsules for columnar data. Keep
  bindings thin: `pahoe.from_dlpack(capsule)` imports GPU/CPU tensors; `arr.__dlpack__()`
  exports; `pahoe.asarray` copies host buffers. For zero-copy GPU sharing with Eigen/
  xtensor/OpenCV C++/OpenVDB, allocate external-memory buffers through `vkinterop` and
  wrap pointers in DLPack or a domain-specific handle.
- **Apache Arrow C++ / nanoarrow** — consume pahoe columns through the Arrow C Data
  Interface: `Column.__arrow_c_array__()` yields `(schema_capsule, array_capsule)`; import
  external Arrow C arrays/streams with `Column.from_arrow(obj)`. Multi-column tables:
  iterate `Table.columns` and export each column, or convert with `to_pyarrow()`. For pure
  C/C++ consumers without Python, [`examples/c/arrow_c_data.c`](../c/arrow_c_data.c) shows
  zero-copy `ArrowSchema`/`ArrowArray` handoff into the C SDK (nullable float32 column with
  non-zero offset, validity bitmap, metadata preservation, and Arrow release callbacks). See
  [`docs/standards/arrow-c-data.md`](../../docs/standards/arrow-c-data.md) for lifetime,
  Kleene null, and `requested_schema` rules.

---

## Domain plugin protocols

### NetworkX backend plugin (`backend="pahoe"`)
NetworkX 3.x discovers third-party backends through the standard `networkx.backends`
entry point. Pahoehoe registers `pahoe.networkx_backend` and converts `nx.Graph` /
`nx.DiGraph` into a compact CSR backend graph, then runs `pagerank` (GPU power iteration via
`pahoe.sparse.CSRMatrix`), `bfs_edges` / `bfs_layers`, unweighted and weighted shortest paths,
`has_path`, and connected / weakly / strongly connected components on Vulkan with cached Slang
kernels. `networkx` remains an optional dependency (importing NetworkX stays lazy: `pahoe`
is not imported until the backend is actually used).

```python
import networkx as nx
import pahoe

G = nx.karate_club_graph()
with pahoe.use_device(0) as dev:
    pr = nx.pagerank(G, backend="pahoe")
    layers = list(nx.bfs_layers(G, 0, backend="pahoe"))
    assert nx.is_connected(G, backend="pahoe")
    print(dev.stats().dispatches, "Vulkan graph dispatches")
```

Enable it globally with `nx.config.backend_priority.algos = ["pahoe"]`, or per call with
`backend="pahoe"`. Runnable:
[`networkx_backend_example.py`](plugins/networkx_backend_example.py).

## What stays upstream

`pahoehoe` keeps `numpy` as its only required dependency and does not ship framework
wrappers for every package above. The durable contract is:

- **Array API / NumPy protocol** — `pahoe.Array` and `pahoe.array_api` carry standard
  array libraries (scikit-learn, SciPy, einops with a backend shim, array-api-extra,
  xarray, Dask, pypde).
- **Arrow C Data/Stream** — `pahoe.arrow.Column` / `Table` carry columnar ecosystems.
- **DLPack + `vkinterop` FDs** — tensor runtimes and C/C++ graphics/video/compute
  ecosystems share GPU memory without host copies.
- **Slang kernels** — `pahoe.slang_kernel`, `pahoe.elementwise`, and the shader library
  handle custom GPU math; `pahoe.slangc`/in-process compiler and reflection keep the ABI
  inspectable.

If you add a new runnable integration under `examples/integrations/`, keep optional imports
lazy (check before opening a Vulkan device), include a `Stepping in for:` docstring note,
and add it to `RUNNABLE_INTEGRATIONS` in [`tests/test_vertical_smoke.py`](../../tests/test_vertical_smoke.py)
when it has an installable optional dependency.

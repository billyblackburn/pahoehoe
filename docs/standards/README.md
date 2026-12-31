# Standards, Architecture Status & Roadmap

`pahoehoe` has **one core runtime (two sibling primitives: `pahoe.Array` + `pahoe.Image`), four external conformance standards, and lazy plugins/integrations** — not separate repos. Both `pahoe.Array` (`VkBuffer` linear tensors) and [`pahoe.Image`](../design/pahoe-image.md) (`VkImage` 2D / NV12 / samplers) share one C11 Vulkan + Slang runtime with vendored `vkinterop` as internal interop plumbing and `numpy` as the only required dependency. **Each integration uses only the surface(s) it needs — none requires all four standards.**

![Three-layer pahoehoe architecture: optional integrations, four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 GPU codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL), above one core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop](../assets/architecture.svg)

## Core contract & per-surface docs

- [`pahoe-programming-model.md`](pahoe-programming-model.md) — Normative programming-model & runtime-contract spec (dispatch, residency, device ownership, custom-kernel ABI, conformance).
- [`array-api.md`](array-api.md) — Python Array API 2025.12 namespace, baseline, gap checklist.
- [`dlpack.md`](dlpack.md) — DLPack protocol (CPU-staged default + zero-copy `kDLVulkan` via vendored `vkinterop`).
- [`arrow-c-data.md`](arrow-c-data.md) — Arrow C Data Interface / `pahoe.arrow` notes.
- [`numpy-protocol.md`](numpy-protocol.md) — NEP-13 / NEP-18 NumPy compatibility layer.
- [`../slang-ecosystem.md`](../slang-ecosystem.md) — living project-by-project watchlist of community/official Slang projects (SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec, `slang.neural`/`neural.slang`, authoring tools, NVIDIA neural SDKs) and whether they should replace anything in our Slang bridge/runtime.

Conformance tests live under `tests/conformance/`; see [`tests/conformance/README.md`](../../tests/conformance/README.md).

## Conformance surfaces (4)

- **Array API 2025.12** — [`pahoe.array_api`](../../python/pahoe/array.py),
  [`docs/standards/array-api.md`](array-api.md), [`tests/conformance/array_api/`](../../tests/conformance/array_api/).
  **1496 passed / 0 failed / 5 skipped** (at `max-examples=2` and `10`; 2024.12 added mixed
  advanced indexing and IEEE `floor_divide`/`remainder` edge fixes; 2025.12 added
  `broadcast_shapes`, `eig`/`eigvals`, tuple returns, and the `max dimensions` capability).
  Remaining sub-32-bit slicing/sorting/scans, `int64`/`uint64` sorting/scans/matmul, `complex128`
  transcendentals/`pow`, general `eig`/`eigvals`, and >4D/advanced indexing use host-staged
  fallbacks (non-`int32` integer fill/copy/cast/unary/binary/reductions/`where`/`permute_dims`/
  `broadcast_to`, 32/64/128-bit 4D basic slice `__setitem__`, `complex64` `exp`/`exp2`/`log`/
  `log2`/`log10`/`log1p`/`expm1`/`sqrt`/`sin`/`cos`/`tan`/`sinh`/`cosh`/`tanh`/`asin`/`acos`/
  `atan`/`asinh`/`acosh`/`atanh`/`pow`/`square`/`reciprocal`, and `complex128` `neg`/`square`/
  `reciprocal` are GPU-native).
- **DLPack** — [`pahoe.dlpack`](../../python/pahoe/dlpack.py), [`docs/standards/dlpack.md`](dlpack.md),
  [`tests/conformance/dlpack/`](../../tests/conformance/dlpack/). CPU-staged default `(1, 0)` +
  zero-copy `kDLVulkan = 7` via vendored `vkinterop` (v1.0 & v0.8 capsules, `OPAQUE_FD`/`DMA_BUF`,
  external timeline/binary semaphores, 12-dtype manifest, `stream=` validation, and
  `DLPACK_FLAG_BITMASK_READ_ONLY` enforcement). Tested on RADV + VVL and Lavapipe + VVL.
- **Arrow C Data & Stream** — [`pahoe.arrow`](../../python/pahoe/arrow/),
  [`docs/standards/arrow-c-data.md`](arrow-c-data.md),
  [`tests/conformance/arrow/`](../../tests/conformance/arrow/). Dependency-free PyCapsule protocol
  for both `Column` (`__arrow_c_schema__`/`__arrow_c_array__`) and `Table`
  (`__arrow_c_stream__`, `Table.from_arrow` multi-batch merging), format-code manifest (`27`
  roundtrip + `2` view-import + `22` explicit `NotImplementedError` rejections), Kleene nulls, and
  capsule lifetime tests.
- **NumPy NEP-13/18** — `pahoe.Array` ufunc/function tables,
  [`docs/standards/numpy-protocol.md`](numpy-protocol.md),
  [`docs/standards/numpy-differences.md`](numpy-differences.md),
  [`tests/conformance/numpy_protocol/`](../../tests/conformance/numpy_protocol/). `105/105` numeric
  top-level ufuncs (`100` native Vulkan + `5` explicitly host-staged), `242` registered NEP-18
  handlers (`196/218` top-level `np`, `0` explicit `NotImplemented`, plus
  `np.lib.stride_tricks.sliding_window_view`), full `ndarray` method surface (in-place
  `sort()`/`partition()`, `.flat`, `.flags`/`setflags()`, `.item()`, `.tolist()`, `.fill()`,
  `.tobytes()`, `.choose()`, `astype(casting=...)`, `reshape(..., order="F")`, `copy(order=...)`,
  reduction `where=`/`initial=`/`dtype=`/`out=`/`ddof=`), Python protocols (`__contains__`,
  `__divmod__`, 0-d `__format__`, `== None`, `copy`/pickle), ufunc
  `at`/`reduceat`/`initial=`/`where=` without `out=`, hardened `float32`
  trig/exp/hyperbolic/log/atan/asin/acos accuracy (`<= 6 ULP`), true strided views,
  `DeviceStats.staged_ops`, opt-in
  `pahoe.cpu_fallback()`, strict NumPy dtype preservation/promotion, machine-checked `np.__all__`
  callable parity manifest (`test_numpy_manifest.py`), and NEP-18 `NotImplemented` deferral.

## Optional verticals & native extensions

- **SciPy 2.0** — `scipy_bridge.py` + direct Array API dispatch. Verified live against SciPy
  `2.0.0rc1` (Python 3.12, NumPy 2.5, `SCIPY_ARRAY_API` unset): direct Array API default dispatch
  across `scipy.special`, `scipy.fft`, `scipy.linalg`, `scipy.ndimage`, `scipy.signal`, and
  `scipy.stats` + `scipy_bridge.py` + `examples/scipy_quickstart.py` (RADV + VVL and Lavapipe +
  VVL).
- **Native scikit-learn Array API dispatch** — `examples/integrations/array_api/sklearn_array_api_example.py`.
  Custom estimators and feature pipelines now live in repo-only `python/pahoe_workloads/` (see below).
- **Dataframe / Arrow engines** — `arrow/interop.py`, `arrow/table.py`.
  Polars/DuckDB/pandas/PyArrow/DataFusion/Lance/Narwhals/Ibis examples; already in the wider
  bridge lane, not conformance-critical.
- **Scientific I/O & geo** — `examples/integrations/*`, `arrow/geo.py`.
  Xarray/Zarr/HDF5/Dask/Rasterio/Pillow/scikit-image/soundfile/laspy/trimesh/py-pde/PyVista/GeoStack.
  Mostly example/CI-tested bridge scripts, not new runtime promises.
- **Custom-kernel apps & repo-only reference workloads** — `apps/`, `python/pahoe_workloads/` (`mcmc`, `photonics`, `mini_llama`, `gguf`, `safetensors`, `sklearn`, `features`, `eda`).
  Built directly on the core Vulkan/Slang custom-kernel ABI (`slang_kernel` / `compile_kernel`, reflection, `bwd_diff()` — see
  [`pahoe-programming-model.md`](pahoe-programming-model.md)) rather than the four array conformance surfaces;
  intentionally reference demos, not competing domain runtimes, and excluded from the published `pahoehoe` wheel (`import pahoe_workloads` in a checkout; `gguf`/`safetensors` are I/O + kernels only).
- **Native `pahoe` extensions** — `linalg`, `sparse`, `spatial`, `random`, `fft`, `ndimage`.
  Core library features beyond the Array API baseline; `linalg`/`fft` also surfaced through the
  namespace.
- **Optional PyTorch / Slang autograd bridge** — `torch_bridge.py` / `torch.py` (lazy; PyTorch
  imported only when invoked) exposes `pahoe.torch_slang_op(forward_fn, backward_fn)` as a
  `torch.autograd.Function` for custom `[Differentiable]` + `bwd_diff()` Vulkan kernels.
  Milestone 1 stages tensors through CPU DLPack; the zero-copy CUDA/ROCm `vkinterop` transfer
  path is next. Runnable: [`examples/integrations/dlpack/torch_slang_autograd_example.py`](../../examples/integrations/dlpack/torch_slang_autograd_example.py).
- **Public C/C++ SDK & Rust FFI** — standalone CMake builds install `<pahoe/pahoe.h>`, the
  header-only C++20 RAII wrapper `<pahoe/pahoe.hpp>`, shared libraries, a CMake package
  (`pahoe::pahoe`, `pahoe::pahoe_cpp`, `pahoe::pahoe_slang`), and a pkg-config file; native
  examples include `examples/c/arrow_c_data.c` (pure-C zero-copy Arrow C Data Interface handoff
  verified with PyArrow import), [`examples/cpp/smoke.cpp`](../../examples/cpp/smoke.cpp),
  [`examples/cpp/nv12_dmabuf_pipeline.cpp`](../../examples/cpp/nv12_dmabuf_pipeline.cpp)
  (two-context multi-plane NV12 `DMA_BUF` + `SYNC_FD` pipeline), and
  the zero-dependency Rust FFI crate [`examples/rust/`](../../examples/rust/README.md); see
  [`csrc/README.md`](../../csrc/README.md), [`examples/c/README.md`](../../examples/c/README.md),
  [`examples/cpp/README.md`](../../examples/cpp/README.md), and
  [`examples/rust/README.md`](../../examples/rust/README.md).
- **Core 2D primitive — `pahoe.Image` (M0–M3 shipped, sibling to `pahoe.Array`; not an external conformance standard)** — `python/pahoe/image.py`, `python/pahoe/sampler.py`,
  `python/pahoe/image_convert.py`, `csrc/pahoe_runtime.{c,h}`: create/import/export
  DMA-BUF/OPAQUE_FD 2D images (`rgba8`, `rgba8_srgb`, `bgra8`, `r8`, `rg8`, `rgba16f`,
  `r32f`, `rgba32f`, multi-plane `nv12`), DRM format modifiers + producer plane layouts,
  capability probing, device-UUID checks, zero-host-transfer GPU copies to/from
  `pahoe.Buffer`/`pahoe.Array`, a versioned Slang image/sampler kernel ABI
  (`Texture2D`/`RWTexture2D`/`SamplerState`, `pahoe.Sampler`, `Image.plane()` NV12 views,
  `pahoe_kernel_create_ex`/`pahoe_dispatch_resources`) with keyword dispatch, and M2 GPU
  conversion/format/resize kernels (`Image.convert`/`Image.resize`,
  `to_array(dtype=...)`/`to_numpy(...)`, NV12↔RGBA BT.601/BT.709 full/limited, common format
  converts, nearest/linear blits) with zero host transfers; sync via existing
  `ExternalSemaphore`/`Device.flush_sync`. C SDK `PahoeImage`/sampler/kernel-manifest APIs and
  `pahoe_c_smoke` image + image-kernel roundtrips included; M3 verified FFmpeg/GStreamer
  NV12 pipelines, Wayland/EGL display path, and DMA-BUF/PyAV/OpenCV/PipeWire/ROS 2/
  `obs-vkinterop` recipes live in
  [`examples/integrations/media/m3_video_display.md`](../../examples/integrations/media/m3_video_display.md)
  (design: [`docs/design/pahoe-image.md`](../design/pahoe-image.md)).
- **NetworkX backend plugin (`pahoe.networkx_backend`)** — official ``networkx.backends`` entry point
  (`backend="pahoe"` or ``nx.config.backend_priority.algos = ["pahoe"]``): converts
  ``nx.Graph``/``nx.DiGraph`` into a compact CSR backend graph and runs PageRank
  (``pahoe.sparse.CSRMatrix`` + GPU power iteration), BFS distances/layers, unweighted and
  weighted shortest paths (GPU fixed-point relaxation), and connected/weak/strong components
  on Vulkan via cached Slang kernels; import stays lazy (importing NetworkX does not import
  ``pahoe``) and ``networkx`` stays an optional extra. Runnable:
  [`examples/integrations/plugins/networkx_backend_example.py`](../../examples/integrations/plugins/networkx_backend_example.py).
- **Zarr v3 GPU codec plugin (`pahoe.zarr_codecs`)** — official ``zarr.codecs`` entry points
  (``pahoe.bitround``, ``pahoe.fixed_scale_offset``, ``pahoe.delta``, ``pahoe.byte_shuffle``)
  implementing ``ArrayArrayCodec`` / ``BytesBytesCodec`` + ``SupportsSyncCodec`` on Vulkan via
  cached Slang kernels (pure integer packing for 8/16/32-bit widths, IEEE-754 ``uint2``
  bitrounding for ``float64``, GPU-native ``np.cumsum`` delta decode, aligned byte shuffle).
  Bidirectionally lazy (importing ``pahoe`` / ``pahoe.zarr_codecs`` never imports ``zarr``;
  importing ``zarr`` never imports ``pahoe`` until a ``pahoe.*`` codec resolves); ``zarr>=3.0``
  stays an optional extra. Runnable:
  [`examples/integrations/plugins/zarr_example.py`](../../examples/integrations/plugins/zarr_example.py).
- **Awkward Array 2.x ragged GPU bridge (`pahoe.awkward`)** — lazy bridge over Arrow C Data
  (``from_awkward``/``to_awkward``) plus segmented Vulkan Slang kernels for ``list``,
  ``large_list``, and ``fixed_size_list`` layouts (``list_counts``, ``list_sum``, ``list_mean``,
  ``list_min``, ``list_max``, Welford ``list_var``/``list_std``, ``list_argmin``/``list_argmax``,
  ``list_broadcast``, ``list_softmax``, ``list_cumsum``), ``map_leaves`` via ``ak.transform``,
  and ``make_behavior()``; stays 100% GPU-resident on ``pahoe.arrow.Column`` with zero host
  transfers and keeps ``awkward>=2.6`` optional. Runnable:
  [`examples/integrations/plugins/awkward_example.py`](../../examples/integrations/plugins/awkward_example.py).

## Roadmap TODOs

### P0 — Conformance Surfaces
- [x] **Array API 2025.12:** Pass full official suite (`1496 passed / 0 failed / 5 skipped` at `max-examples=2` and `10`; `tests/conformance/array_api/`).
- [x] **Array API 2025.12:** Audit host-staged fallbacks (non-`int32` integer widths, complex math, `eig`/`eigvals`, >4D / slice assignment, scalar control-flow readbacks) and ship native GPU `complex64` `exp`/`exp2`/`log`/`log2`/`log10`/`log1p`/`expm1`/`sqrt`/trig/hyperbolic/inverse-trig/`pow` + `complex128` `neg`/`square`/`reciprocal` kernels (`docs/standards/array-api.md`).
- [x] **DLPack:** Wire `vkinterop` external memory/semaphore into native `kDLVulkan` hooks (`pahoe.dlpack`, vendored `vkinterop` `v0.3.0` commit `06c0ad3` with `SYNC_FD` and multi-plane DRM/DMA-BUF plane-layout support).
- [x] **DLPack:** Flip `kDLVulkan` capability flags once native roundtrip passes conformance tests (`tests/conformance/dlpack/`, including the 12-dtype, `stream=`, and read-only flag manifest).
- [x] **Arrow C Data:** Populate dedicated Arrow conformance suite (`tests/conformance/arrow/test_arrow_cdata_protocol.py` — format-code manifest + `Table.__arrow_c_stream__`; integration suites kept in `test_arrow*.py` / `test_interop.py`); native zero-copy C SDK example [`examples/c/arrow_c_data.c`](../../examples/c/arrow_c_data.c) with optional PyArrow `_import_from_c` check in `tests/test_c_sdk.py`.
- [x] **NumPy NEP-13/18:** Populate focused ufunc/function conformance and manifest tests (`tests/conformance/numpy_protocol/test_numpy_protocols.py`, `test_numpy_manifest.py`).

### P1 — Verticals & Bridges
- [x] **SciPy 2.0:** Run SciPy 2.0rc1 Array API dispatch verification on Python 3.12+ / NumPy 2.0+ (`scipy_bridge.py`, `test_scipy2_array_api.py` — RADV + VVL and Lavapipe + VVL, 65 passed / 0 skipped).
- [x] **Dataframe / Arrow engines:** Maintain lazy-import smoke tests across Polars/DuckDB/pandas/PyArrow/DataFusion/Lance/Narwhals/Ibis (`tests/test_vertical_smoke.py`, `arrow/interop.py`, `arrow/table.py`).
- [x] **Scientific I/O & geo:** Keep scientific I/O & geo integration scripts syntax- and smoke-tested without adding core runtime promises (`tests/test_vertical_smoke.py`, `examples/integrations/*`, `arrow/geo.py`).

### P2 — Core & Reference Apps
- [x] **Native `pahoe` extensions:** Synced `pahoe.linalg` / `pahoe.fft` namespace exports with Array API 2025.12 (including `matrix_transpose`, `outer`, `trace`, `vecdot` in `pahoe.linalg.__all__`; verified in `tests/test_vertical_smoke.py`).
- [x] **Domain / reference apps:** Plain-Python surface apps (one per surface: Array API, NumPy, Arrow C Data, DLPack, `pahoe.Image`, NetworkX backend) and showcase apps (N-body, Gray-Scott, WRI power map, Bayesian HMC, Slang Studio) run headless with a stdlib HTML/MJPEG `--serve` viewer — no notebook runtime (`apps/README.md`, `tests/test_apps.py`, `tests/test_vertical_smoke.py`); reference workloads (`pahoe_workloads`: `gguf`/`safetensors`/`mcmc`/`photonics`/`mini_llama`/`sklearn`/`features`/`eda`) stay outside the core wheel and lean with NumPy only.

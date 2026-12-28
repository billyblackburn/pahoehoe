# Changelog

All notable changes to `pahoehoe` are documented here.

## [Unreleased]

### Added
- **`pahoe.Image` M1 — versioned Slang image/sampler kernel ABI (`python/pahoe/sampler.py`, `python/pahoe/runtime.py`, `python/pahoe/image.py`, `csrc/pahoe_runtime.{c,h}`, `csrc/pahoe_slang.cpp`, `python/pahoe/slang_rt.py`, `tests/test_image_kernels.py`, `examples/c/smoke.c`):** added `PahoeSampler`/`PahoeSamplerDesc` + `Device.create_sampler()`/`pahoe.Sampler`, lazy per-plane `VkImageView` views with `Image.plane()` / `ImagePlane` selectors for NV12 Y/UV plane sampling, and the versioned descriptor manifest (`PahoeKernelResourceDesc`/`PahoeKernelArg`, `pahoe_kernel_create_ex`/`pahoe_dispatch_resources`) supporting mixed storage-buffer, sampled-image, storage-image, sampler, and combined-image-sampler descriptors on set 0 while keeping legacy SSBO-only `pahoe_kernel_create`/`pahoe_dispatch` unchanged. Extended Slang reflection with `images`/`samplers`/`unsupported` resource metadata and `Kernel` keyword dispatch with usage/device/plane validation, auto-grid/push inference from writable buffers or storage images, and `describe()`/`summary()` image/sampler sections; Python rejects combined `Sampler2D`, non-2D/array/multisample/shadow textures, and non-M1 descriptor kinds loudly. NV12 images now set `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` + R8/R8G8 view format list (via new `vkinterop_image_info_t.view_formats`) so plane views are VVL-clean under linear/optimal/DRM-modifier tiling; enabled format-less/extended storage image features when advertised. Extended `examples/c/smoke.c` with a `Texture2D`+`SamplerState`→`RWTexture2D` image kernel roundtrip. Verified `tests/test_image_kernels.py` + `tests/test_image.py` on RADV+VVL and Lavapipe+VVL.
- **`pahoe.Image` M0 — external 2D images + GPU copies (`python/pahoe/image.py`, `python/pahoe/runtime.py`, `python/pahoe/__init__.py`, `csrc/pahoe_runtime.{c,h}`, `examples/c/smoke.c`, `tests/test_image.py`):** added `PahoeImage` C APIs and Python `pahoe.Image` / `ExternalImageHandle` / `ImageCapabilities` / `ImagePlaneLayout` wrapping vendored `vkinterop` external 2D images (`rgba8`, `rgba8_srgb`, `bgra8`, `r8`, `rg8`, `rgba16f`, `r32f`, `rgba32f`, multi-plane `nv12`) over DMA-BUF + DRM format modifier (conditionally enabling `VK_EXT_image_drm_format_modifier`) or `OPAQUE_FD`, with linear/optimal tiling, producer plane-layout import/export, capability probing, FD_CLOEXEC ownership, physical-device UUID validation, and loud errors. Added zero-host-transfer GPU copies (`to_array`/`from_array`/`to_arrays`/`from_arrays`/`to_buffer`/`from_buffer`/`to_buffers`/`from_buffers`) plus explicit `to_numpy`/`from_numpy`, per-plane layout tracking/barriers (imported memory preserved from `GENERAL`), and `SYNC_FD` handoff via existing `ExternalSemaphore`/`flush_sync`. Extended the C SDK smoke example with an image roundtrip; verified `tests/test_image.py` + `tests/test_c_sdk.py` on RADV + VVL and Lavapipe + VVL.
- **Kernel authoring & terminal readability ergonomics (`python/pahoe/kernels.py`, `python/pahoe/_pretty.py`, `python/pahoe/runtime.py`, `python/pahoe/array.py`, `python/pahoe/advise.py`, `python/pahoe/__main__.py`):** added zero-dependency `pahoe.slang_kernel()`, plain-math `pahoe.elementwise()`, `pahoe.build_slang_source()` pure-Slang builders (with `.slang_source` inspection on compiled kernels), thread-local `with pahoe.use_device(...)` scoping, concise `__str__()` formatting for `DeviceInfo` and `DeviceStats`, aligned Unicode box `.summary()` / `pahoe.show()` across `Kernel`, `Array`, `Buffer`, `Device`, `DeviceInfo`, `DeviceStats`, `ExternalSemaphore`, `Device.memory_summary()`, and `AdvisedReport.box()`, plus cleaner Unicode/ANSI `pahoe doctor` tables (honoring `NO_COLOR` and TTY detection while keeping `--json` schemas unchanged).
- **GPU-native remaining `complex64` unary ops and `pow` (`shaders/array/complex_ops.slang`, `python/pahoe/array.py`):** added C99 Annex G kernels for `log1p`, `expm1`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`, and `complex64` `pow` (with `exp(b*log(a))` branch-cut semantics, zero/unit-exponent handling, scalar/broadcast support, and large-magnitude guards), removing these ops from the host fallback path. Added zero-host-download residency, 49-point C99 special-value grids, large-magnitude, scalar/broadcast, and 0-D/empty coverage in `tests/conformance/array_api/test_complex_gpu_unary.py`.

### Fixed
- **Cross-module `PyCapsule_New` ctypes signature pollution (`python/pahoe/arrow/cdata.py`):** importing `pahoe.arrow.cdata` after `pahoe.dlpack` overwrote the shared `ctypes.pythonapi.PyCapsule_New` argtypes object, breaking zero-copy `kDLVulkan` capsule export with `ArgumentError`; both modules now share `c_void_p` destructor argtypes with an explicit pointer cast in Arrow, covered by an import-order regression test in `tests/conformance/dlpack/test_dlpack_protocol.py`.

### Changed
- **`vkinterop` image view format lists (local repo + `csrc/third_party/vkinterop/`):** added optional `view_format_count`/`view_formats[VKINTEROP_MAX_IMAGE_VIEW_FORMATS]` to `vkinterop_image_info_t`, forwarded as `VkImageFormatListCreateInfo` on image query/export/import (required for `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` with `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT`, e.g. NV12 plane views); validation rejects mutable DRM images without view formats and view formats without mutable format. Local `vkinterop` build + `ctest` 9/9 passed on RADV.
- **Re-vendored `vkinterop 0.3.0` (formerly `vkshare`; `d57d872`) (`csrc/third_party/vkinterop/`):** upstream renamed the library from `vkshare` to `vkinterop` (C API `vkinterop_*`, macros `VKINTEROP_*`, header `vkinterop.h`) to avoid colliding with the unrelated Firefox add-on. Pahoehoe's Python `kDLVulkan` API is unchanged, while the internal C capability field/dict key is now `has_vkinterop`. Includes the multi-plane DRM format modifier / DMA-BUF (`NV12`) plane-layout support, `vkinterop_query_drm_modifier_planes()`, and verified HIP/Level Zero scaffold updates.

## [0.4.0] - 2026-12-27

Conformance, interop, and performance release — **455 passed, 1 skipped** on AMD RADV + VVL and **454 passed, 2 skipped** on Mesa Lavapipe + VVL (**1496 passed / 0 failed / 5 skipped** on the official Array API 2025.12 suite), Linux `x86_64` + `aarch64` `manylinux_2_24` wheels bundling Slang `2026.24.2`, with `numpy` as the sole required dependency.

### Added
- **Native non-`int32` integer GPU kernels (`shaders/array/int_ops.slang`, `shaders/array/int64_ops.slang`, `shaders/array/cast_f64.slang`, `python/pahoe/array.py`):** word-packed GPU-native `int8`/`uint8`/`int16`/`uint16`/`uint32` and capability-gated `int64`/`uint64` kernels for fill/copy/`out=`, unary/predicates, 4D-broadcast binary ops, cross-width casts (including `float32`/`bool_` and `float64` when supported), `sum`/`prod`/`min`/`max`/`all`/`any` reductions, `where`, `permute_dims`, `broadcast_to`, and basic slicing; zero-host-download coverage in `tests/conformance/array_api/test_int_and_slice_set_gpu.py`.
- **Native 4D basic slice `__setitem__` (`shaders/array/slice_set.slang`):** GPU-native assignment across 32/64/128-bit dtypes (`float32`, `int32`, `uint32`, `bool_`, `float64`, `complex64`, `int64`, `uint64`, `complex128`) with self-aliasing safety.
- **Python `SYNC_FD` external semaphores & granular `vkinterop` capabilities (`pahoe/runtime.py`, `pahoe/dlpack.py`, `csrc/pahoe_runtime.c`):** export/import/reuse of binary `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` semaphores with `FD_CLOEXEC`, `-1` already-signaled and `-2` rejection paths, `opaque_fd`/`sync_fd` semaphore handle validation, and per-feature capability reporting; tightened DLPack conformance tests.
- **Cross-process zero-copy IPC example (`examples/cross_process_ipc.py`):** spawns a child process and passes a shareable buffer FD + `SYNC_FD` (or `OPAQUE_FD` timeline fallback) over `AF_UNIX` `SOCK_SEQPACKET` + `SCM_RIGHTS`, verifying zero host uploads/downloads and exact output.
- **Non-blocking `Device.flush_sync(wait=False)` (`csrc/pahoe_runtime.c`, `python/pahoe/runtime.py`):** adds a 4-slot in-flight submission ring so Vulkan compute can overlap across devices/processes/CUDA/EGL without blocking on `vkWaitForFences`; later transfers/sync/export/close wait automatically.
- **Zero-copy integration examples (`examples/integrations/`):** `cuda_opaque_fd_example.py` (`pahoe.Array` ↔ CUDA `CUdeviceptr` + timeline semaphores, verified live on NVIDIA RTX 3070), `egl_dmabuf_sync_fd_example.py` (RADV ↔ `radeonsi` EGL/OpenGL via `OPAQUE_FD` + `SYNC_FD`/`DMA_BUF`, verified on Steam Deck), `vulkan_compute_to_egl_texture.py`, and the 4-stage `zero_copy_pipeline_cuda_egl.py` (`pahoe.fft` → CUDA/PyTorch → EGL).

### Changed
- **Shader performance optimizations (`shaders/array/linalg.slang`, `shaders/array/ml.slang`, `shaders/nn/gguf_quant.slang`, `shaders/nn/hmc.slang`, `python/pahoe/nn.py`, `python/pahoe/gguf.py`):** optimized GGUF quantized matmul, ML norms/attention, GEMM, and HMC kernels.
- **Documentation:** updated `docs/standards/dlpack.md`, `docs/standards/array-api.md`, `docs/standards/README.md`, and integration READMEs with the new fallback audit, DLPack/SYNC_FD contracts, and zero-copy demo verification details.

### Fixed
- **Float32 `floor_divide`/`remainder`/`fmod` on drivers with approximate division (`shaders/array/binary.slang`):** replaced branchy FMA correction with select-based quotient/residual correction after `f_div_ieee`, fixing `3.0 % 0.3`/divmod and `fmod(9, 3)` edge cases on AMD RADV while preserving signed-zero and infinity semantics.
- **CUDA 64-bit `CUdeviceptr` ABI in the Python demo:** bound `cuMemcpyDtoHAsync_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemFree_v2`, and `cuStreamDestroy_v2`, fixing `CUDA_ERROR_INVALID_CONTEXT` on modern NVIDIA drivers.
- **Integration example edge cases:** fixed `write_feat` sizing and NVIDIA GL teardown order in the zero-copy pipeline demo; recorded RTX 3060 verification.

## [0.3.0] - 2026-12-26

11/11 roadmap release — **365 passed, 1 skipped** on AMD RADV + VVL and **364 passed, 2 skipped** on Mesa Lavapipe + VVL (**1496 passed / 0 failed / 5 skipped** on the official Array API 2025.12 suite; `891 passed / 5 skipped / 0 failed` on elementwise + special cases at `max-examples=10`), Linux `x86_64` + `aarch64` `manylinux_2_24` wheels bundling Slang `2026.24.2`, with `numpy` as the sole required dependency.

### Added
- **Native GPU complex unary & transcendental Slang kernels (`shaders/array/complex_ops.slang`, `shaders/array/complex128_ops.slang`):** added GPU-native `complex64` `square`, `reciprocal`, `exp`, `exp2`, `log`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, and `tanh` (joining `neg`/`abs`) with C99 Annex G special-value handling, IEEE signed-zero `c_atan2`, and `>1e30` power-of-2 scaling (avoiding RADV `a * rcp(b)` FTZ underflow at `1e38`), plus `complex128` `neg`, `square`, and `reciprocal`. Verified zero host downloads and full 49-point C99 special-value grids in `tests/conformance/array_api/test_complex_gpu_unary.py`.
- **11/11 roadmap completion & vertical smoke suite (`tests/test_vertical_smoke.py`):** added subprocess lazy-import verification, Arrow/Polars/DuckDB/GeoArrow smoke checks, syntax + live checks across `examples/integrations/*.py`, Array API 2025.12 `linalg`/`fft` parity checks, and `marimo check apps/[!_]*.py` validation.
- **Array API 2025.12 `pahoe.linalg` exports:** exported `matrix_transpose`, `outer`, `trace`, and `vecdot` alongside the full 25-function `pahoe.linalg.__all__` surface.
- **Audited host-staged fallback inventory (`docs/standards/array-api.md`):** documented all remaining host-staged paths across `array.py`, `linalg.py`, and `fft.py`.

### Changed
- **Vendored `vkinterop 0.1.0` synced to `5a44f2e` (`v0.1.0`):** picks up optional `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` (`VKINTEROP_HANDLE_SYNC_FD`) binary one-shot external semaphore support (`vkinterop_create_semaphore`, `vkinterop_export_sync_fd`, `vkinterop_import_sync_fd`).
- **Focused repo cleanup:** pruned orphaned assets, unused `slangpy` extra, `krita_plugin` remnants, and old tour artifacts; clarified that `apps/` use the core custom-kernel Slang ABI rather than the four array conformance surfaces.

## [0.2.0] - 2026-12-25

Four-surface conformance release — **317 passed, 1 skipped** on AMD RADV + VVL and **316 passed, 2 skipped** on Mesa Lavapipe + VVL (**1496 passed / 0 failed / 5 skipped** on the official Array API 2025.12 suite), Linux `x86_64` + `aarch64` `manylinux_2_24` wheels bundling Slang `2026.24.2`, with `numpy` as the sole required dependency.

### Added
- **Array API 2025.12 full conformance (`pahoe.array_api`):** extended from 2023.12 through all 2024.12 and 2025.12 deltas (`1496 passed / 0 failed / 5 skipped` at `max-examples=2` and `10`), adding all eight standard integer dtypes, complex64/128 predicates/shapes/transcendentals, `>4D` shape fallbacks and mixed advanced indexing, `broadcast_shapes`, `linalg.eig`/`eigvals`, tuple returns, weekly Lavapipe + VVL CI workflow (`.github/workflows/array-api.yml`), and live SciPy `2.0.0rc1` default dispatch verification.
- **Zero-copy Vulkan DLPack (`kDLVulkan = 7`) & vendored `vkinterop`:** integrated `vkinterop 0.1.0` (`ea65d43`) directly into `libpahoe.so` (zero extra Python or shared-library dependencies) with `OPAQUE_FD` / `DMA_BUF` buffer export/import, external binary & timeline semaphores, `Device.flush_sync()`, `pahoe.dlpack.empty_shareable`, pure-C11 `PyCapsule` v1.0 & legacy v0.8 lifetime handling, and dynamic `capabilities(dev)` probing. Cross-API zero-copy demos live upstream in `billyblackburn/vkinterop`.
- **GPU image & signal filters (`pahoe.ndimage`):** added GPU convolution/filtering primitives alongside expanded `pahoe.nn` layers and GPU gather, scatter, compaction, and fancy/boolean indexing.
- **GPU `pahoe.arrow.Table` & Arrow C Data conformance suite:** added groupby, joins, dedup, and window operations over GPU Arrow columns, plus dedicated conformance tests under `tests/conformance/arrow/`.
- **Normative programming-model spec & docs sync CI:** added `docs/standards/pahoe-programming-model.md` (RFC 2119 runtime contract covering dispatch, residency, device ownership, and custom-kernel ABI) and `scripts/check_docs_sync.py` wired into CI across 4 SVGs and 22 markdown files.

### Changed
- **Hardened NumPy protocol conformance (`__array__`, NEP-13, NEP-18):** NumPy 2.0 `__array__(copy=False)` raises `ValueError` loudly; NEP-13 gains `reduce`, `outer`, GPU `out=` (self-alias safe, broadcasting, `casting=` enforcement), `where=` paired with `out=`, multi-output `divmod`/`modf`, `deg2rad`/`radians`/`rad2deg`/`degrees`, `fabs`, `logaddexp2`, `heaviside`, `float_power`, `matvec`, `vecmat`, and GPU real/imag complex `matmul`; NEP-18 gains GPU `out=`, full `np.linalg.*` (`eig`, `eigvals`, `cross`, `diagonal`, `matmul`, `matrix_power`, `tensordot`, `matrix_transpose`, `outer`, `trace`, `vecdot`), `np.tensordot`, `np.cross`, 1-arg `np.where`, `np.concatenate(axis=None)`, `np.reshape(..., copy=...)`, `*_like(..., shape=...)`, NumPy-faithful `np.can_cast` (distinct from Array API `pahoe.can_cast`), and clean deferral to foreign `__array_ufunc__` objects and `np.ndarray` subclasses (e.g. `MaskedArray`) across ufuncs and Python operators.
- **Four-surface focus & cleanup:** removed out-of-scope `torch_bridge` / `pahoe.torch` wrappers in favor of standard DLPack (and upstream `vkinterop` cross-API demos), centered README/SVGs/social preview on the four conformance surfaces, and renamed `examples/plugins/` → `examples/integrations/`.

### Fixed
- **RADV FP32 `floor_divide` & `remainder` precision (`shaders/array/binary.slang`):** added `f_div_ieee` and FMA residual correction in `f_floor_div` and `f_remainder` so approximate reciprocal division (`9.0f / 3.0f == 2.9999998f`) no longer produces off-by-one quotients or `r == b`.
- **Float64 division signed-zero & IEEE edge fixes (`shaders/array/binary_f64.slang`):** corrected `floor_divide`/`remainder` signed-zero and infinity edge cases for Array API 2024.12/2025.12 parity.

## [0.1.5] - 2026-12-24

Major GPU primitive & estimator release — **211/211 tests passing** under Vulkan Validation Layers on AMD RADV and CPU Mesa Lavapipe, Linux `x86_64` + `aarch64` `manylinux_2_24` wheels bundling Slang `2026.24.2`, zero required dependencies beyond `numpy`.

### Added
- **Vulkan memory accounting (`Device.memory_info()`, `memory_summary()`, `reset_peak_memory()`):** C runtime tracks live allocated vs pooled/pending-free/staging bytes, reserved and peak high-water bytes, allocation/free counts, and primary heap size/free budget via optional `VK_EXT_memory_budget`; `DeviceStats` transfer totals are folded in. `trim_pool()` releases pooled buffers and updates the accounting.
- **Lightweight profiling (`pahoe.advised()` / `AdvisedReport` / `advise_history()` / `clear_advise_history()`):** vkops-style context manager times a block, diffs dispatches, uploads/downloads, explicit syncs, and allocations, emits residency/transfer/batching hints, and records dict reports; auto-final sync is excluded from explicit sync counts. Pure Python, NumPy-only.
- **VRAM-budgeted chunked example (`examples/chunked_budget.py`, CI-tested):** chooses chunk length from `Device.memory_info()` headroom and streams a large host array through bounded GPU chunks with one on-GPU accumulator and a single final scalar download, profiled with `advised()`.
- **Device activity stats & trace (`pahoe.DeviceStats`, `Device.stats()`, `Device.reset_stats()`, `PAHOE_TRACE=1`):** count compute dispatches, uploads/downloads and bytes, and explicit syncs per `Device`; opt-in stderr tracing labels every event. Residency tests verify a float64 NumPy pipeline runs with zero host transfers between the initial upload and final download.
- **Float64 GPU coverage (`shaders/array/*_f64.slang`):** capability-gated unary arithmetic (`neg`/`abs`/`sqrt`/`floor`/`ceil`/`trunc`/`rint`/`sign`/`square`/`reciprocal`/`relu`/`clip`), predicates, casts between float32/int32/bool/float64, 4D-broadcast binary arithmetic/comparisons/logical ops, `where`/`select`/`nan_to_num`/`isclose`, reductions (`sum`, `prod`, `mean`, `min`, `max`, `all`, `any`, `argmax`, `argmin`, NaN-aware family, `var`/`std`), and shape/creation ops (`permute_dims`, `broadcast_to`, `concat`, `roll`, `tile`, `repeat`, `tril`/`triu`, `diagonal`/`diag`, `eye`, `arange`, `full`/`zeros`/`ones`).
- **Float64 elementary math (`unary_f64.slang`, `binary_f64.slang`):** pure IEEE-754 double polynomials for `exp`/`exp2`/`expm1`, `log`/`log2`/`log10`/`log1p`, `cbrt`, `sin`/`cos`/`tan`, hyperbolics, inverse trig/hyperbolics, `sigmoid`/`silu`/`gelu`, `atan2`, `pow`, and `logaddexp` — avoiding 64-bit SPIR-V transcendentals that crash Mesa RADV ACO, with bit-level subnormal normalization for FTZ backends. Also registers `arcsinh`/`arccosh`/`arctanh` aliases and ufunc dispatch.
- **Zero-transfer `complex128` GPU ops (`fft_f64_real.slang`, `cast_f64.slang`, `typed_select_f64.slang`):** eliminated remaining host roundtrips for `imag`, `angle` (both `complex128` and `float64`), `complex64 <-> complex128` casts, `permute_dims`/`transpose`, `broadcast_to`, and `isclose`/`allclose` (matching NumPy complex inf/NaN semantics and mixed `complex64` + `float64` promotion).
- **Float64 ordering/set ops (`rank_ops_f64.slang`):** `searchsorted` (with `sorter=`), `digitize`, `isin`/`in1d` (including mixed-dtype promotion), and `rankdata` (all methods, axes, and NaN policies, returning float64) now run on GPU. `isin` sorts test elements directly instead of building a dynamic unique table, and `rankdata` applies NaN propagation/omit masks on GPU without host readback.
- **Float64 `linspace`, calculus, and `histogram` (`rank_ops_f64.slang`, `python/pahoe/array.py`):** wired zero-transfer `float64` `linspace` (exact final endpoint), `diff` (preserving 1-element GPU `prepend`/`append` precision on GPU), `gradient` (uniform & nonuniform coords, `edge_order` 1/2), `trapezoid`, `cumulative_trapezoid` (restoring non-last axis order), and `histogram` (unweighted via 32-bit `InterlockedAdd` and weighted via atomic-free GPU sort + `gather_f64` + `cumsum` + `searchsorted`).
- **GPU pairwise distances, kNN & KMeans (`pahoe.spatial`, `shaders/spatial/distance*.slang`):** added register-tiled `cdist` (`64×64` `float32`, `32×32` `float64`) for `euclidean`, `sqeuclidean`, `cityblock`/`manhattan`, `chebyshev`, `minkowski`, `cosine` (zero-row `NaN` parity), and `haversine` (`float32`), GPU `pdist`/`squareform`, fused zero-`M×K` `nearest_centroid_f32` (`vq` and `pairwise_distances_argmin_min`), bounded-VRAM double-chunked exact `knn`, scikit-learn-compatible `NearestNeighbors`, and GPU Lloyd `KMeans` (`k-means++`, empty-cluster recovery, `n_init`). Re-exported `cdist`/`pdist`/`squareform`/`vq` from `pahoe.scipy`. Zero new dependencies.
- **GPU dense linear algebra (`pahoe.linalg`, `shaders/linalg/dense*.slang`, `shaders/array/linalg_f64.slang`):** added capability-gated `float64` batched `matmul` (`32×32` tile, mixed `float32`/`float64` promotion), batched blocked `solve_triangular`, `cholesky`/`cho_factor`/`cho_solve`, partial-pivoting `lu_factor`/`lu_solve`, `solve`, `inv`, `slogdet`/`det`, Householder `qr`, cyclic parallel Jacobi `eigh`/`eigvalsh`, one-sided Jacobi `svd`/`svdvals` (with orthonormal nullspace completion), `pinv`, `lstsq`, `matrix_rank`, `cond`, `norm`/`vector_norm`/`matrix_norm`, `multi_dot`, and NEP-18 `np.linalg.*` dispatch. Re-exported `cho_factor`/`cho_solve`/`lu_factor`/`lu_solve`/`solve_triangular` from `pahoe.scipy`. Zero new dependencies.
- **GPU CSR sparse engine & native iterative solvers (`pahoe.sparse`, `shaders/sparse/csr*.slang`):** added `CSRMatrix` (`from_coo`, `from_dense`, `from_scipy`, `to_scipy`, `toarray`, `diagonal`, GPU `transpose`, scalar + 16-lane vector-group `SpMV`, `SpMM`, `as_linear_operator`) and GPU-resident Krylov solvers `cg`, `bicgstab`, `gmres` (with `M="jacobi"` / callable preconditioners), and full-reorthogonalized Lanczos `eigsh` (`float32` + capability-gated `float64`). Re-exported from `pahoe.scipy`. Zero new dependencies.
- **GPU RNG & resampling (`pahoe.random`, `pahoe.default_rng`, `shaders/random/philox*.slang`):** added counter-based Philox4x32-10 RNG (pure 32-bit `mulhilo32` for `float32`/`int32`/`bool` + capability-gated 53-bit `float64` using Marsaglia polar and pure IEEE-754 double `log`), supporting `random`/`uniform`, `standard_normal`/`normal`, `integers`, `bernoulli`, `exponential`, `gamma`, `beta`, `chisquare`, `standard_t`, `poisson` (Knuth + Hörmann PTRS), `binomial` (inversion + Hörmann BTRS), `permutation`, `choice` (unweighted & weighted GPU CDF), inverted `dropout`, `spawn()`, and batched GPU `bootstrap` / `permutation_test`. Zero new dependencies.
- **GPU scikit-learn estimators (`pahoe.sklearn`):** added zero-dependency, `get_params`/`set_params`-compatible estimators with `float32`/capability-gated `float64` support and GPU residency for `pahoe.Array` inputs (`*_gpu_` attributes alongside NumPy sklearn attributes) — `StandardScaler` (dense 2D), `PCA` (`auto`/`full`/`covariance_eigh`/`randomized`, `whiten`, `get_covariance`), `TruncatedSVD`, `LinearRegression`, `Ridge` (`cholesky` primal/dual Woodbury, `svd`, matrix-free GPU `cg`), `LogisticRegression` (binary & multinomial GPU-resident L-BFGS), `GaussianMixture` (`full`/`tied`/`diag`/`spherical`), and chunked `DBSCAN` (incl. `metric="precomputed"`). Re-exports `KMeans`, `NearestNeighbors`, `pairwise_distances`, and `pairwise_distances_argmin_min` from `pahoe.spatial`.
- **Showcase visuals & live N-body bloom (`apps/nbody.py`, `scripts/make_promo.py`, `docs/assets/`):** added 30s GPU promo video, looping GIF, poster, `1280×640` GitHub social preview card, and live quarter-res GPU bloom controls with tighter collision-core framing.
- **Transfer-free scalar constants:** scalar `asarray` values are materialized with GPU fill kernels instead of 1-element host uploads, and `where`/`select` promote Python/NumPy scalar operands directly to the target dtype (preserving float64 precision).
- **Portable float64 `rint`:** round-half-to-even implemented explicitly in `unary_f64.slang` so RADV and Lavapipe agree with NumPy.

### Fixed
- **Float64 NaN-aware reductions:** `nansum`/`nanprod`/`nanmean`/`nanmax`/`nanmin`/`nanvar`/`nanstd` now use NaN-aware GPU paths for float64 instead of forwarding to plain reductions.
- **Unsupported 64-bit shape paths fail loudly:** complex64/complex128 `tile`/`repeat`/`tril`/`triu`/`diagonal`/`diag`/`eye` no longer reinterpret 8/16-byte values through 32-bit slots.

## [0.1.4] - 2026-12-21

### Fixed
- **Release wheel baseline restored (`manylinux_2_24_x86_64` / `manylinux_2_24_aarch64`, upstream Slang glibc-2.28):** release builds now clear the CMake build cache before building the wheel and normalize conda compiler RPATHs to `$ORIGIN` before `auditwheel`, so both wheels bundle the upstream glibc-2.28 Slang instead of conda-forge Slang and its extra `cmark-gfm`/`lz4`/`miniz` dependencies. The release guard again rejects x86_64 wheels above the `manylinux_2_24` baseline.

## [0.1.3] - 2026-12-21

Cross-platform release — **142/142 tests passing** under Vulkan Validation Layers, Linux x86_64 + aarch64 wheels bundling Slang `2026.24.2`, zero required dependencies beyond `numpy`.

### Added
- **Zero-dependency GGUF v2/v3 I/O & fused Slang quantized matmul (`pahoe.gguf`, `shaders/nn/gguf_quant.slang`):** pure-NumPy GGUF reader/writer for F32/F16/BF16/Q4_0/Q8_0 tensors, packed `GGUFWeight`, fused dequant+matmul kernels, GQA row expansion, and `MiniLlama.from_gguf` / `save_gguf` integration.
- **Optimized tiled GGUF Q4_0/Q8_0 matmul:** 32×64 shared-memory output tiles with 2×4 register micro-tiles and coalesced quant-block loads; Steam Deck RADV Q4_0 improves `44.4 ms → 3.12 ms` (14.2×, 172 GF/s) and Q8_0 `76.86 ms → 3.15 ms` (24.4×, 170 GF/s).
- **Linux aarch64 support (DGX Spark / GB10):** `pixi.lock` covers `linux-64` + `linux-aarch64`; CI and release workflows build/test both architectures; `manylinux_2_24_x86_64` and `manylinux_2_39_aarch64` wheels; fixed GB10 integer-`%` shader divergence and architecture-dependent sort-partition test assumptions.
- **30 runnable plugin examples & guides (`examples/plugins/`):** added Xarray, Zarr, HDF5 (h5py), Dask, Narwhals, Ibis, DataFusion, Lance, Rasterio/COG, Pillow, scikit-image, soundfile, laspy, trimesh, py-pde diffusion parity, PyVista headless offscreen rendering, and native sklearn NumPy-handoff / `FeaturePipeline` examples alongside existing NumPy/SciPy/Polars/DuckDB/Arrow/Torch/ArviZ/notebook bridges.
- **Array API 2023.12 conformance improvements:** module-like hashable namespace with `__name__`, `__array_namespace_info__`, `asarray(copy=...)`, and safe Ellipsis slicing.
- **Benchmark results:** refreshed Steam Deck JSON and added NVIDIA GB10 unified-memory benchmark report (`benchmarks/results/nvidia_gb10.json`) for core ops + GGUF Q4_0/Q8_0.

### Fixed
- **Small-subgroup portability (`shaders/array/reduce.slang`, `shaders/array/ml.slang`):** sized shared reduction slots per workgroup thread so reductions, softmax, normalizations, and histogram bounds stay correct for any Vulkan subgroup size, including Lavapipe's wave8 (x86_64) and wave4 (aarch64) configurations.
- **Arrow C Data shutdown crash (`pahoe.arrow`):** pinned C Data release callbacks with closure-captured state so DuckDB/Ibis/SQL engines retaining Arrow arrays at interpreter shutdown no longer abort during GC; `Column.to_pyarrow()` now returns PyArrow-owned buffers built directly via `from_buffers`.
- **Arrow/NumPy/python compatibility:** GEMM/shape/kernel fixes verified across RADV, Blackwell, GB10, and Mesa Lavapipe under Vulkan Validation Layers.

## [0.1.2] - 2026-12-20

Bridge-first release — **92/92 tests passing** under Vulkan Validation Layers, portable `manylinux_2_24_x86_64` wheel bundling Slang `2026.24.2`, zero new required dependencies (`numpy` only).

### Added
- **SciPy GPU bridges (`python/pahoe/scipy_bridge.py`, `examples/scipy_lbfgs_photonics.py`):** zero-dep bridges letting SciPy drive Vulkan/Slang inner kernels directly — `scipy_objective`/`minimize_slang` (`scipy.optimize.minimize`, verified `4,081×` Maxwell FDTD gain in 8 `L-BFGS-B` iters / `0.35 s`), `scipy_residuals`/`least_squares_slang` (`scipy.optimize.least_squares` with `fwd_diff` Jacobians), `linear_operator` (`scipy.sparse.linalg`: `cg`/`gmres`/`eigsh`), and `ode_rhs`/`solve_ivp_slang` (`scipy.integrate.solve_ivp`).
- **PyTorch `nn.Module` & functional drop-in wrappers (`python/pahoe/torch_bridge.py`):** added `torch_softmax`, `torch_log_softmax`, `torch_rmsnorm`, `torch_layernorm`, `torch_fused_attention`, and lazy `torch_*_module` (`torch.nn.Module`) factories over DLPack alongside `torch_slang_op`.
- **Custom Slang `logp` GPU HMC (`pahoe.mcmc.sample_slang_hmc`):** run parallel-chain Vulkan HMC over any user-supplied `[Differentiable] float logp(float q[DIM], no_diff uint n_data)` (1–32 dims) with direct `InferenceResult.to_posterior_dict()` / `.to_arviz()` handoff.
- **EDA DataFrame bridges (`python/pahoe/eda/models.py`, `python/pahoe/eda/io.py`):** added `DatasetProfile.to_polars()` / `.to_pandas()`, typed `DriftReport.to_arrow()` / `.to_polars()` / `.to_pandas()`, and `pandas.DataFrame` + generic `__arrow_c_stream__` ingestion.
- **README hero cards (`docs/assets/bayesian_hmc.png`, `docs/assets/mini_llama.png`):** added real Vulkan-rendered hero visuals for Bayesian HMC and 4-step Mini-Llama training, removed the verbose benchmarks table, and placed concise captions directly under each hero image.

## [0.1.1] - 2026-12-19

### Changed
- **Portable `manylinux_2_24_x86_64` PyPI wheel (`.github/workflows/release.yml`, `csrc/CMakeLists.txt`):** release wheels now bundle upstream Slang `2026.24.2` (`glibc-2.28` build, max `GLIBC_2.17` / `GLIBCXX_3.4.22`, zero extra shared-library deps), dropping the wheel floor from `manylinux_2_39_x86_64` to **`manylinux_2_24_x86_64`** so `pip install pahoehoe` works out of the box on Ubuntu 20.04 / 22.04 / 24.04, Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS. Added `SLANG_ROOT` search hints to `csrc/CMakeLists.txt`.

### Added
- **Shared live MJPEG stream helper & 60 FPS simulation marimo apps (`apps/_stream.py`, `apps/gray_scott.py`, `apps/maxwell_photonics.py`, `apps/power_plants_map.py`):** factored the Vulkan RGBA→JPEG→MJPEG HTTP loop, HUD overlay, frame pacing, and FPS EMA out of `apps/nbody.py` (reused by `apps/slang_studio.py`). Added 60 FPS Gray-Scott reaction-diffusion, live Maxwell FDTD inverse-photonics (`bwd_diff` adjoint + Adam split view), and the 34,936-plant WRI Global Power Plant GPU map with timeline, filters, legends, and anomaly rings.

### Fixed
- **PyPI project page images (`README.md`):** switched README image paths to full `raw.githubusercontent.com` URLs so all hero visuals and the architecture diagram render cleanly on `pypi.org/project/pahoehoe/`.
- **PyPI auto-publish guard (`.github/workflows/release.yml`):** hardened the `ENABLE_PYPI` check (`contains(vars.ENABLE_PYPI, 'true')`) against accidental leading/trailing whitespace.

## [0.1.0] - 2026-12-19

First stable `0.1.0` release of **pahoehoe** — published to **PyPI** (`pip install pahoehoe`) with 1 required dependency (`numpy`), **79/79 tests passing** under Vulkan Validation Layers across AMD RDNA2, NVIDIA Blackwell (RTX 5090), and CPU Mesa Lavapipe.

### Added
- **Zero-dependency Agent CLI (`python/pahoe/__main__.py`):** `pahoe profile <file> --json`, `pahoe compare <base> <cur> --fail-on-drift --json` (exit code 2 on drift), and `pahoe run <shader.slang> [--describe] [--input/--param/--output] --json`.
- **`BF16` / `F16` `.safetensors` & HuggingFace `LlamaForCausalLM` loader (`pahoe.safetensors`, `pahoe.mini_llama`):** zero-dependency IEEE `BF16`/`F16` decoding, pickle-free `MiniLlama.save_safetensors()` / `load_safetensors()`, and `MiniLlama.from_hf_llama_safetensors()` supporting GQA head expansion and tied embeddings.
- **Concurrency, pool-churn & boundary hardening (`tests/test_hardening.py`):** 4-thread shared-device stress test, mixed-size buffer pool churn + `trim_pool()`, prime/non-aligned shapes (`1..1003`), odd `matmul`/`fused_attention` dimensions, and `.safetensors` error validation.

### Fixed
- **Multithreaded `Device` kernel cache race (`python/pahoe/runtime.py`):** guarded `Device.cached_kernel`, `load_slang`, and `load_slang_source` with `self._lock` to prevent concurrent pipeline creation/eviction races.

## [0.1.0a2] - 2026-12-18

Major expansion into a **1-dependency (`numpy`) pluggable Vulkan + Slang GPU compute layer**, verified **64/64 passing** under Vulkan Validation Layers on **AMD Steam Deck (RDNA2)**, **NVIDIA GeForce RTX 5090 (Blackwell)**, and **CPU Mesa Lavapipe**.

### Added
- **Arrow columnar GPU core (`pahoe.arrow`):** zero-dependency Arrow C Data Interface & C Stream bridge (`__arrow_c_array__`/`__arrow_c_stream__`), native 64-bit Vulkan `float64`/`int64`, Kleene 3-valued logic, Polars-exact `floor_div`, offset/string hashing (`utf8_view`/`large_utf8`), and GeoArrow/GeoParquet 1.1.0/Lonboard adapters (`points_from_lon_lat`, `to_geoparquet`, `to_lonboard_layer`).
- **Pluggable ecosystem adapters (zero new required dependencies):**
  - **DuckDB SQL** inline Arrow UDFs (`pahoe.arrow.register_duckdb_udf`) and **Polars `LazyFrame`** inline GPU expressions (`pahoe.arrow.polars_expr`, `polars_batch_fn`).
  - **DLPack** (`Array.__dlpack__`, `pahoe.from_dlpack`) + Array API 2023.12 helpers (`isdtype`, `astype`, `result_type`, `finfo`, `iinfo`) + **`scikit-learn` estimator protocol** on `FeaturePipeline`.
  - **PyTorch `autograd.Function` bridge (`pahoe.torch_slang_op`)** for drop-in `[Differentiable]` Slang `bwd_diff()` ops over DLPack.
  - **Zero-dependency `.safetensors` I/O** (`pahoe.save_safetensors`, `load_safetensors`, `read_safetensors_metadata`).
  - **ArviZ** integration (`InferenceResult.to_posterior_dict()`, `to_arviz()`).
- **GPU EDA & Leakage-Safe Feature Pipelines (`pahoe.eda`, `pahoe.features`):** GPU Welford stats, shared-memory histograms, PSI/drift `compare()`, GeoArrow bbox/CRS checks, JSON receipts, and real-world 34,936-plant WRI Global Power Plant demo + GPU map.
- **Pure-Slang `MiniLlama` & Parallel-Chain Bayesian HMC (`pahoe.mini_llama`, `pahoe.mcmc`):** 269K-param Llama training at `34,202 tok/s` and parallel-chain GPU HMC via Slang `bwd_diff()` at **`6.41M draws/s`** on RTX 5090 (`934k draws/s` on Steam Deck).
- **Reactive 60 FPS marimo apps (`apps/`):** `slang_studio.py`, `nbody.py` (GPU sub-pixel anti-aliased Gaussian starfield + ACES tonemapper), `power_plants_eda.py`, `mini_llama.py`, and `bayesian_hmc.py`.
- **Upstream Slang 2026.14 reproducers (`repros/`):** minimal standalone repros for parenthesized `E40009`/`E40010` warning suppression and `GLSL.std.450` `double` transcendentals (`#14061`).

### Fixed & Optimized
- **155× discrete-GPU ReBAR readback fix (`csrc/pahoe_runtime.c`):** automatically select `discrete_staging` (`DEVICE_LOCAL` + `HOST_CACHED` DMA) on discrete GPUs instead of uncached PCIe write-combined BAR readbacks (`32.68 ms` → `0.20 ms` on RTX 5090).
- **Tiled FlashAttention & register-cached Softmax/RMSNorm (`shaders/array/ml.slang`):** `2×` faster `fused_attention` on Steam Deck (`0.120 ms` on RTX 5090), `1.7×` faster `softmax`, wave-portable across warp32 (Blackwell), wave64 (RDNA2), and wave8 (Lavapipe).
- **SPIR-V `floor_div` portability (`shaders/arrow/numeric.slang`):** use `r = x - q * y` instead of `%` to avoid NVIDIA/RADV `OpSMod`/`OpSRem` divergence.
- **Packaging note:** repaired wheels bundling conda-forge `libslang-compiler.so` (`GLIBCXX_3.4.31`) target `manylinux_2_39_x86_64` (Ubuntu 24.04+, SteamOS/Arch, Fedora 40+); older glibc 2.35 systems (Ubuntu 22.04) can install via `pixi` or source build.

### Removed
- Removed JupyterLab / `ipywidgets` and legacy `.ipynb` notebooks in favor of plain-Python `examples/` and reactive `apps/*.py` (marimo).

## [0.1.0a1] - 2026-12-17

First alpha release of **pahoehoe** — smooth, low-viscosity Slang-first Vulkan compute from Python.

### Added
- **Slim C11 Vulkan 1.2+ compute runtime (`libpahoe.so`):** strict binding ABI (set 0, SSBO bindings `0..7`, push constants ≤ 128 B), deferred command-buffer batching, power-of-two `VkBuffer` pooling, automatic `DEVICE_LOCAL` + staging transfers on discrete GPUs (`PAHOE_FORCE_STAGING=1`), `PAHOE_VALIDATION=1` Vulkan Validation Layers hook, and `Device.info()` + `pahoe doctor` / `pahoe cache-clear` CLI diagnostics.
- **In-process Slang compiler & reflection (`libpahoe_slang.so`):** `pahoe.compile_kernel()` with automatic entry-point detection, 1D/2D/3D auto-grid inference, auto-filled `n`/`width`/`height` push constants, `%%slang` Jupyter cell magic, and `pahoe.live_editor()` interactive widget with 4 presets and `// @slider(...)` auto-controls.
- **Content-addressed SHA-256 `.spv` disk cache (`pahoe.cache`):** hashes `.slang` sources, imported modules, entry point, flags, and `slangc` version for `<0.2 ms` cache hits.
- **Typed `pahoe.Array` (Python Array API 2023.12) & `pahoe.nn`:** `float32`, `int32`, and `bool` dtypes, GPU casts/arithmetic/comparisons (`bool` masks), `where`/slicing/`concat`/`stack`/transpose, typed reductions (`sum`, `prod`, `all`, `any`, `mean`, `argmax` → `int32`), 128-thread `8×4` `float4`-LDS register-blocked Slang GEMM (`632 GFLOP/s` on Steam Deck), and wave-portable subgroup `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, and online-softmax `fused_attention`.
- **Living companion notebooks (`00_quickstart.ipynb` – `05_gpu_simulations.ipynb`):** offline cache & generics, live Slang editor, `[Differentiable]` 2D neural field training, `pahoe.Array` + SwiGLU Transformer block, 2D Maxwell FDTD inverse silicon-photonics beam splitter (`12.5×` optical power gain via `bwd_diff()`), and Gray-Scott (`2.05 GPix/s`) + tiled N-Body (`23.15 GInt/s`) simulations.
- **Packaging, benchmarks & CI:** standalone `pixi.toml`, `scikit-build-core` wheel/sdist build bundling `libpahoe*.so` and `_shaders/`, benchmark JSON schema v2 (`min`/`median`/`p95`/`max` + driver metadata), and GitHub Actions CI (`ruff`, Lavapipe + Vulkan Validation Layers, out-of-tree wheel smoke test, and tag-triggered releases).

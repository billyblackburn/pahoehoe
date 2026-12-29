# AGENTS.md — Operating Guide for `pahoehoe`

This file is the canonical map of the `pahoehoe` repository for coding agents and human contributors.
**Design philosophy:** 1 required dependency (`numpy`), **bridge-first** GPU acceleration — stay in the Python packages you already use (`scipy`, `polars`, `duckdb`, `pandas`, `pyarrow`, `scikit-learn`, `arviz`, `lonboard`) and offload only the hot inner kernels that benefit from Vulkan/Slang instead of migrating your whole stack to the GPU.

## Verified Commands

```bash
pixi install                 # Install standalone toolchain (Slang 2026.24.2, Vulkan headers, Lavapipe, VVL, ruff, auditwheel)
pixi run build               # Compile csrc/ -> build/libpahoe.so + build/libpahoe_slang.so
pixi run install-editable    # Editable pip install (scikit-build-core, py3 wheel tag)
pixi run lint                # ruff check python/ tests/ benchmarks/ examples/ apps/
pixi run test-vvl            # Full pytest suite on local GPU + PAHOE_VALIDATION=1
pixi run app-array-api       # Plain-Python surface app live viewer (also app-numpy/arrow/dlpack/image/networkx + app-nbody/...)
pixi run test-lavapipe       # Full pytest suite on Mesa Lavapipe + PAHOE_VALIDATION=1 + PAHOE_REQUIRE_VULKAN=1
pixi run pahoe doctor --json # Full end-to-end compile -> dispatch -> download health check
pixi run pahoe profile data.parquet --json  # One-shot GPU EDA JSON report
pixi run pahoe compare base.parquet cur.parquet --fail-on-drift --json  # Drift gate (exit 2 on drift)
pixi run pahoe run shader.slang --describe --json  # Compile + reflect (or dispatch with --input/--param/--output)
pixi run wheel-repaired      # Build self-contained manylinux wheel via auditwheel (--exclude libvulkan.so.1)
pixi run bench               # Run benchmarks and write benchmarks/results/<gpu>.json
```

## Repo Map

- `pixi.lock` covers **linux-64 and linux-aarch64** (DGX Spark / Grace Blackwell included); CMake and pixi tasks resolve Vulkan/Slang paths per architecture.
- `csrc/` — Slim C11 Vulkan 1.2+ compute runtime (`pahoe_runtime.{h,c}`, `pahoe_bindings.h`) with native `shaderFloat64`/`shaderInt64` + C++17 in-process Slang compiler & reflection bridge (`pahoe_slang.{h,cpp}`).
- `shaders/` — Pure Slang compute modules (zero GLSL, zero Python shader ASTs):
  - `core/` — Reusable interfaces (`activations.slang`).
  - `array/` — Typed `pahoe.Array` & `pahoe.nn` kernels (`unary`, `binary`, `reduce`, `linalg`, `linalg_f64`, `select`, `ml`, `typed_*`, capability-gated `*_f64`).
  - `linalg/`, `sparse/`, `spatial/`, `random/` — Dense batched LA (`dense*.slang`), CSR SpMV/SpMM/transpose (`csr*.slang`), tiled `cdist`/kNN/KMeans (`distance*.slang`), and Philox4x32-10 RNG (`philox*.slang`), each with capability-gated `*_f64` variants.
  - `arrow/` — Arrow columnar validity/Kleene, 64-bit numeric, offset/hash, Welford/histogram EDA, and feature transform kernels (`validity`, `numeric`, `offsets`, `profile`, `features`).
  - `nn/` — Reference kernels (`mini_llama.slang`, `gguf_quant.slang`) and parallel-chain `[Differentiable]` Bayesian HMC (`hmc.slang`).
  - `autodiff/` — `[Differentiable]` / `bwd_diff` neural field + GPU Adam kernels.
  - `domains/` — Reference simulation/domain kernels (`maxwell_fdtd_*`, `gray_scott`, `nbody`).
- `python/pahoe/` — Thin Python package (only `numpy` required; everything else is lazy/optional):
  - Core: `runtime.py`, `array.py` (Array API 2025.12 + DLPack), `advise.py` (`advised()` profiling + hints), `nn.py`, `cache.py`, `slang_rt.py`, `testing.py`, `bench.py`, `__main__.py`.
  - Pluggable bridges: `scipy_bridge.py` (`scipy_objective`/`minimize_slang`, `scipy_residuals`/`least_squares_slang`, `linear_operator`, `ode_rhs`/`solve_ivp_slang`), `dlpack.py` (CPU-staged default + zero-copy `kDLVulkan` / `vkinterop` external memory & semaphores), `safetensors.py` (zero-dep, F32/F16/BF16 decode), `gguf.py` (zero-dep GGUF v2/v3 reader/writer, Slang dequant for Q4_0/Q8_0/F16/BF16, packed `GGUFWeight` fused-matmul path), `arrow/interop.py` (`register_duckdb_udf`, `polars_expr`, `polars_batch_fn`), `arrow/geo.py` (`points_from_lon_lat`, `to_geoparquet`, `to_lonboard_layer`).
  - Higher-level modules: `linalg.py`, `sparse.py` (`CSRMatrix`, `cg`/`bicgstab`/`gmres`/`eigsh`), `spatial.py` (`cdist`/`pdist`/`squareform`/`vq`/`knn`/`NearestNeighbors`/`KMeans`), `random.py` (`default_rng`, `bootstrap`, `permutation_test`), `sklearn.py` (`StandardScaler`, `PCA`, `TruncatedSVD`, `LinearRegression`, `Ridge`, `LogisticRegression`, `GaussianMixture`, `DBSCAN` + `spatial` re-exports), `arrow/`, `features/` (sklearn-compatible `FeaturePipeline`), `mcmc.py` (`sample_hmc`, `sample_slang_hmc` for custom `[Differentiable]` Slang `logp` + `to_arviz()`), `editor.py` (lazy). Reference-only workloads (not production domain replacements): `photonics.py` (`photonic_fdtd`; use FDTDX/Tidy3D/Meep for photonics), `mini_llama.py` (`save_safetensors`/`load_safetensors`, `from_hf_llama_safetensors`, `from_gguf`/`save_gguf`; use PyTorch/Transformers/llama.cpp/ExecuTorch for Llama runtimes), `eda/` (optional GPU helpers + CLI profile/compare; use Polars/DuckDB over Parquet for EDA).
- `apps/` — Plain-Python reference apps (no notebook runtime): one app per conformance surface (`array_api_app.py`, `numpy_app.py`, `arrow_app.py`, `dlpack_app.py`, `image_app.py`, `networkx_app.py`) plus GPU-kernel/autodiff showcases in `apps/showcase/` (`nbody.py`, `gray_scott.py`, `power_plants_map.py`, `slang_studio.py`, `bayesian_hmc.py`). Run headless (`python apps/<app>.py --frames N --out frame.png`) or live with the stdlib localhost HTML + MJPEG viewer (`--serve`); shared helpers live in `apps/_stream.py` (Pillow optional for JPEG/MJPEG; PNG/PPM use stdlib only).
- `docs/` — Standards & roadmap (`docs/standards/`), image design (`docs/design/pahoe-image.md`), showcase (`docs/showcase.md`), and the living Slang ecosystem watchlist (`docs/slang-ecosystem.md`, project-by-project chart of SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec, `slang.neural`/`neural.slang`, authoring tools, NVIDIA neural SDKs with keep/optional/future verdicts and review log).
- `examples/` — CI-tested plain Python scripts: existing-library drop-ins (`python_tooling.py`, `quickstart.py`, `scipy_quickstart.py`) and per-package integration scripts in `examples/integrations/` (guide `examples/integrations/README.md`); see `examples/README.md`. Domain runtimes (photonics FDTD, LLM training/inference, EDA, custom shader tooling) are out of scope and left to upstream projects.
- `tests/` — Fast pytest suite (full pytest VVL suite) with `@pytest.mark.vulkan` gating (`PAHOE_REQUIRE_VULKAN=1` fails loudly if no Vulkan ICD exists).
- `repros/` — Minimal standalone `.slang` reproducers for upstream `shader-slang/slang` issues.

## Hard Invariants (Do Not Break)

1. **Strict Binding ABI:** Every kernel uses **descriptor set 0**, **contiguous SSBO bindings `0..N-1`** (`1 <= N <= 8`), and **push constants ≤ 128 bytes**. `load_slang_source` enforces this loudly.
2. **Slang SPIR-V Flags:** Always emit SPIR-V directly with entry-point names preserved (`-emit-spirv-directly -fvk-use-entrypoint-name -O0`), because `spirv-opt` is not bundled and custom entry names require `VulkanUseEntryPointName`.
3. **Wave-Size Portability:** Subgroup reductions (`WaveActiveSum`, `WaveActiveMax`, `WaveActiveMin`) **must** loop `for (uint k = lane; k < num_waves; k += wave_size)` (and guard `WaveGetLaneCount()` when using 32/64-lane fast paths) so they pass on NVIDIA warp32 (Blackwell), AMD wave64/wave32 (RDNA2), and Mesa Lavapipe (wave8).
4. **Fail Loudly:** Unknown kwargs, missing push-constant fields, closed buffers, cross-device buffers, missing geometry/input columns, and missing entry points must raise clear errors (never silently zero or drop).
5. **Minimal Dependency Footprint:** Never add required dependencies beyond `numpy`. Never eagerly import `PIL`, `marimo`, `torch`, `arviz`, `lonboard`, `polars`, `duckdb`, or `pyarrow` at top-level `import pahoe`.
6. **Namespace Clarity in Examples, Apps & Docs:** Never use bare `from pahoe.<submodule> import Symbol` in `examples/`, `apps/`, or documentation snippets. Always qualify calls through module imports/aliases so GPU (`pahoe`) vs upstream CPU calls are unmistakable at every call site (canonical aliases: `from pahoe import arrow as pa_gpu` vs `pa`, `from pahoe import awkward as pak` vs `ak`, `from pahoe import zarr_codecs as pahoe_codecs` vs `zarr_codecs`, `from pahoe import array_api as xp`, `from pahoe import dlpack`, `from pahoe import features`, `from pahoe import editor as pahoe_editor`, `nx.*(..., backend="pahoe")`). Enforced automatically by `scripts/check_docs_sync.py`.

## Recipe: Add a New Slang Kernel + Test

1. Write `shaders/<group>/<name>.slang` using `[[vk::binding(0..N-1, 0)]]` and `[[vk::push_constant]]`.
2. Call it via `pahoe.compile_kernel(src)` (auto-grid + reflection) or `dev.load_slang("<group>/<name>.slang", entry=..., num_buffers=..., push_bytes=...)`.
3. Inspect its reflected signature with `print(kern.describe())`.
4. Verify parity in `tests/` using `pahoe.testing.assert_allclose(out, ref)` and run `pixi run lint && pixi run test-lavapipe`.

## Environment Variables

- `PAHOE_VALIDATION=1` — Enable `VK_LAYER_KHRONOS_validation`.
- `PAHOE_FORCE_STAGING=1` — Force discrete-GPU `DEVICE_LOCAL` + staging transfer path even on unified-memory APUs.
- `PAHOE_REQUIRE_VULKAN=1` — Fail pytest loudly instead of skipping if no Vulkan device is found.
- `PAHOE_TRACE=1` — Print stderr trace lines for dispatches and host<->device transfers (or use `Device.stats()` / `Device.reset_stats()`).
- `PAHOE_CACHE_DIR=/path` — Override SHA-256 `.spv` disk cache location.
- `PAHOE_SLANGC=/path/to/slangc` — Override `slangc` binary (falls back to bundled in-process `libslang-compiler.so` if absent).

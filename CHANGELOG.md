# Changelog

All notable changes to `pahoehoe` are documented here.

## [Unreleased]

### Added
- **Shared live MJPEG stream helper & simulation marimo apps (`apps/_stream.py`, `apps/gray_scott.py`, `apps/maxwell_photonics.py`):** factored the Vulkan RGBA→JPEG→MJPEG HTTP loop, HUD overlay, frame pacing, and FPS EMA out of `apps/nbody.py` (and reused it in `apps/slang_studio.py`). New 60 FPS Gray-Scott reaction-diffusion app with pure-Slang 9-point periodic ping-pong + GPU colormap pass, live `(f, k, Du, Dv)` sliders, presets (Mitosis, Coral, Maze/Fingerprints, Solitons, Chaos), colormaps, and random-drop / ring / center-block / reset seeds. New live Maxwell FDTD inverse-photonics app with continuous forward wave mode (`Ez`/`|Ez|²` overlaid on the silicon mask, live λ/Δn/steps/phase) and interactive `bwd_diff` inverse design (one unrolled adjoint + Adam step per rendered frame, split wave/ε-or-gradient view, Optimize/Pause/Reset, learning rate, target split ratio, binarization/filter strength, GPU bilinear render pass).
- **Live WRI Power Plant GPU map (`apps/power_plants_map.py`):** 60 FPS pure-Slang additive-glow point splat map of all 34,936 WRI Global Power Plant Database records on the shared MJPEG stream helper. Sliders control commissioning-year timeline (playable 1896→2020), timeline speed, minimum MW, fuel multiselect, capacity size-scaling (`0` = uniform markers), point scale, glow halo, exposure, fuel/capacity/year/capacity-factor color modes, and continental zoom presets; includes unknown-year handling and rings around the 16 CF > 100% WRI audit anomalies.
- **HuggingFace Llama checkpoints & half-precision `.safetensors` (`pahoe.safetensors`, `pahoe.mini_llama`):** zero-dependency **BF16** (bfloat16) and **F16** decoding into Vulkan `float32` tensors (`load_safetensors(..., cast_half_to_f32=True)` default for GPU arrays; F16 stays float16 only with `as_numpy=True, cast_half_to_f32=False`). `MiniLlama.save_safetensors()` / `MiniLlama.load_safetensors()` store weights, config, tokenizer, step count, and loss history in one pickle-free `.safetensors` file. `MiniLlama.from_hf_llama_safetensors()` loads standard HuggingFace `config.json` + single or sharded `LlamaForCausalLM` `*.safetensors` weights (F32/F16/BF16) directly onto Vulkan, transposing `[out, in]` weights, expanding GQA `num_key_value_heads`, and handling tied `embed_tokens`/`lm_head` — zero PyTorch or `transformers`.
- **Zero-dependency Agent CLI (`pahoe`):** `pahoe profile <file> --json` (GPU EDA), `pahoe compare <a> <b> --fail-on-drift --json` (schema/PSI drift gate, exit 2 on drift), and `pahoe run <shader.slang>` (compile/reflect with `--describe`, or dispatch with `--input/--param/--output`).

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

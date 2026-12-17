# Changelog

All notable changes to `pahoehoe` are documented here.

## [Unreleased]

### Removed
- Tracked companion notebooks (`notebooks/00_quickstart.ipynb` through `05_gpu_simulations.ipynb`) were removed from the repository in favor of the CI-tested plain-Python scripts under `examples/`. Notebook support remains available through `%%slang`, `pahoe.live_editor()`, and the optional `notebooks` extra.

## [0.1.0a1] - 2026-12-17

First alpha release of **pahoehoe** — smooth, low-viscosity Slang-first Vulkan compute from Python.

### Added
- **Slim C11 Vulkan 1.2+ compute runtime (`libpahoe.so`):** strict binding ABI (set 0, SSBO bindings `0..7`, push constants ≤ 128 B), deferred command-buffer batching, power-of-two `VkBuffer` pooling, automatic `DEVICE_LOCAL` + staging transfers on discrete GPUs (`PAHOE_FORCE_STAGING=1`), `PAHOE_VALIDATION=1` Vulkan Validation Layers hook, and `Device.info()` + `pahoe doctor` / `pahoe cache-clear` CLI diagnostics.
- **In-process Slang compiler & reflection (`libpahoe_slang.so`):** `pahoe.compile_kernel()` with automatic entry-point detection, 1D/2D/3D auto-grid inference, auto-filled `n`/`width`/`height` push constants, `%%slang` Jupyter cell magic, and `pahoe.live_editor()` interactive widget with 4 presets and `// @slider(...)` auto-controls.
- **Content-addressed SHA-256 `.spv` disk cache (`pahoe.cache`):** hashes `.slang` sources, imported modules, entry point, flags, and `slangc` version for `<0.2 ms` cache hits.
- **Typed `pahoe.Array` (Python Array API 2023.12) & `pahoe.nn`:** `float32`, `int32`, and `bool` dtypes, GPU casts/arithmetic/comparisons (`bool` masks), `where`/slicing/`concat`/`stack`/transpose, typed reductions (`sum`, `prod`, `all`, `any`, `mean`, `argmax` → `int32`), 128-thread `8×4` `float4`-LDS register-blocked Slang GEMM (`632 GFLOP/s` on Steam Deck), and wave-portable subgroup `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, and online-softmax `fused_attention`.
- **Living companion notebooks (`00_quickstart.ipynb` – `05_gpu_simulations.ipynb`):** offline cache & generics, live Slang editor, `[Differentiable]` 2D neural field training, `pahoe.Array` + SwiGLU Transformer block, 2D Maxwell FDTD inverse silicon-photonics beam splitter (`12.5×` optical power gain via `bwd_diff()`), and Gray-Scott (`2.05 GPix/s`) + tiled N-Body (`23.15 GInt/s`) simulations.
- **Packaging, benchmarks & CI:** standalone `pixi.toml`, `scikit-build-core` wheel/sdist build bundling `libpahoe*.so` and `_shaders/`, benchmark JSON schema v2 (`min`/`median`/`p95`/`max` + driver metadata), and GitHub Actions CI (`ruff`, Lavapipe + Vulkan Validation Layers, out-of-tree wheel smoke test, and tag-triggered releases).

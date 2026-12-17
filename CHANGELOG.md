# Changelog

All notable changes to `pahoehoe` are documented here.

## [0.1.0a1] - Unreleased

### Added
- Slim C11 Vulkan 1.2+ compute runtime (`libpahoe.so`) with strict binding ABI (set 0, SSBO bindings `0..7`, push constants ≤ 128 B), deferred command-buffer batching, power-of-two `VkBuffer` pooling, discrete-GPU `DEVICE_LOCAL` + staging transfers (`PAHOE_FORCE_STAGING=1`), and `PAHOE_VALIDATION=1` Vulkan Validation Layers hook.
- Optional in-process Slang compiler & reflection bridge (`libpahoe_slang.so`) with reflected keyword dispatch, `%%slang` Jupyter cell magic, and `pahoe.live_editor()` interactive widget with 4 presets and `// @slider(...)` auto-controls.
- Content-addressed SHA-256 `.spv` disk cache (`pahoe.cache`).
- Thin `pahoe.Array` (Python Array API 2023.12 `__array_namespace__`) and modular `pahoe.nn` (`softmax`, `log_softmax`, `rmsnorm`, `layernorm`, online-softmax `fused_attention`) backed by 6 generic, wave-portable Slang modules (`shaders/array/`, including selection/slicing/`concat`/`stack`), with `where`/slicing and `Device.info()` + `pahoe doctor`/`cache-clear` CLI diagnostics.
- 128-thread 8x4 float4-LDS register-blocked Slang GEMM, tiled N-body and Gray-Scott domain shaders, and differentiable 2D quantum TDSE shaders (`shaders/domains/`).
- Living companion notebooks (`00_quickstart.ipynb` through `05_gpu_simulations.ipynb`, including differentiable neural-field training, complex quantum TDSE inverse control, and GPU simulations), repeatable per-GPU JSON benchmarks, standalone `pixi.toml`, `scikit-build-core` packaging, and GitHub Actions Lavapipe + Validation Layers CI with out-of-tree wheel tests and tag-triggered release artifacts.

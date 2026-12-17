# Changelog

All notable changes to `pahoehoe` are documented here.

## [0.1.0a1] - Unreleased

### Added
- Slim C11 Vulkan 1.2+ compute runtime (`libpahoe.so`) with strict binding ABI (set 0, SSBO bindings `0..7`, push constants ≤ 128 B), deferred command-buffer batching, power-of-two `VkBuffer` pooling, discrete-GPU `DEVICE_LOCAL` + staging transfers (`PAHOE_FORCE_STAGING=1`), and `PAHOE_VALIDATION=1` Vulkan Validation Layers hook.
- Optional in-process Slang compiler & reflection bridge (`libpahoe_slang.so`) with reflected keyword dispatch, `%%slang` Jupyter cell magic, and `pahoe.live_editor()` interactive widget with 4 presets and `// @slider(...)` auto-controls.
- Content-addressed SHA-256 `.spv` disk cache (`pahoe.cache`).
- Thin `pahoe.Array` (Python Array API 2023.12 `__array_namespace__`) and `pahoe.nn` (`softmax`, `log_softmax`, `rmsnorm`, `layernorm`, online-softmax `fused_attention`) backed by 5 generic, wave-portable Slang modules (`shaders/array/`).
- Living companion notebooks (`00_quickstart.ipynb` through `03_array_and_ml_primitives.ipynb`), repeatable per-GPU JSON benchmarks, standalone `pixi.toml`, `scikit-build-core` packaging, and GitHub Actions Lavapipe + Validation Layers CI.

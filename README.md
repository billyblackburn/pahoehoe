# pahoehoe (`import pahoe`)

**Slang-first Vulkan compute runtime, content-addressed SPIR-V cache, and living notebooks.**

Named after *pāhoehoe* — smooth, low-viscosity lava — `pahoehoe` replaces GLSL
string templates and Python shader ASTs with:

- **Pure Slang shaders (`shaders/`):** type-checked generics, `interface`s,
  modules, and first-class `[Differentiable]` reverse-mode automatic
  differentiation (`bwd_diff`) compiled directly to SPIR-V (`-emit-spirv-directly`).
- **Slim C11 Vulkan runtime (`csrc/`):** ~930 lines of C11 (`libpahoe.so`) with
  one strict binding contract (set 0, SSBO bindings `0..7` + push constants up
  to 128 bytes), deferred command-buffer batching, a power-of-two `VkBuffer`
  pool, automatic `DEVICE_LOCAL` + staging transfers on discrete GPUs (zero-copy
  unified memory on APUs/ReBAR), and `PAHOE_VALIDATION=1` Vulkan Validation
  Layers support — zero per-kernel glue code, zero CUDA, zero PyTorch required.
- **In-process runtime compilation + reflection (`csrc/pahoe_slang.cpp`, `%%slang`, `pahoe.live_editor`):**
  links `libslang-compiler.so` directly (inspired by `nvpro-samples/vk_slang_editor`)
  for ~65 ms hot-reloads in Jupyter, reflected keyword dispatch (zero `struct.pack`),
  and auto-generated sliders for reflected push-constant uniforms.
- **Content-addressed `.spv` disk cache (`python/pahoe/cache.py`):** SHA-256
  hashes source + imported `.slang` modules + entry point + flags + `slangc`
  version so unchanged shaders load in `<0.2 ms` without re-invoking `slangc`.
- **Typed GPU arrays (`pahoe.Array`):** `float32`, `int32`, and `bool` slots
  with GPU casts, typed arithmetic and comparisons (returning `bool` masks),
  `where`/slicing/`concat`/`stack`/transpose, and reductions (`sum`, `prod`,
  `all`, `any`, `mean`, `argmax` returning `int32`) under the Python Array API
  2023.12 namespace.
- **Single-copy deterministic notebooks (`notebooks/`):** fast defaults tuned
  for integrated GPUs (like the Steam Deck) with an optional `FULL_BENCH`
  toggle; per-GPU measurements live in `benchmarks/results/*.json`.
- **Upstream Slang reproducers (`repros/`):** isolated minimal `.slang`
  snippets + exact flags ready for `shader-slang/slang` issues or PRs.

## Repository layout

```text
pahoehoe/
├── csrc/           # Slim C11 Vulkan runtime (libpahoe.so) + C++17 Slang bridge (libpahoe_slang.so)
├── shaders/        # Slang modules: core/, ops/, autodiff/, array/, domains/ (Gray-Scott, N-body, quantum TDSE)
├── python/pahoe/   # Thin Python package (runtime, CLI, array + Array API 2023.12, nn, cache, slang_rt, editor)
├── notebooks/      # Curated, single-copy living notebooks (00_quickstart.ipynb .. 05_gpu_simulations.ipynb)
├── benchmarks/     # Repeatable benchmark runner + results/<gpu>.json
├── tests/          # Pytest numerical parity, autodiff, staging, and live-editor suite
└── repros/         # Minimal upstream Slang compiler reproducers
```

## Quickstart

```bash
# 1. Install standalone toolchain (Slang 2026.14, Vulkan headers, CMake, pytest, JupyterLab)
pixi install

# 2. Build libpahoe.so + libpahoe_slang.so and install editable
pixi run build
pixi run install-editable

# 3. Run the full numerical parity, autodiff, live-editor, and ML suite
pixi run test          # real Vulkan GPU
pixi run test-vvl      # real Vulkan GPU + Validation Layers
pixi run test-lavapipe # headless CPU Vulkan + Validation Layers (same as GitHub Actions CI)

# 4. Inspect device/compiler/cache, then run benchmarks
pixi run pahoe doctor
pixi run bench         # writes benchmarks/results/<gpu>.json
```

`PAHOE_VALIDATION=1` enables Vulkan Validation Layers for a run;
`PAHOE_FORCE_STAGING=1` forces the discrete-GPU `DEVICE_LOCAL` + staging
transfer path even on unified-memory devices. `pahoe cache-clear` empties the
SHA-256 SPIR-V cache.

```python
import struct
import numpy as np
import pahoe

n = 4096
a = np.random.default_rng(0).normal(size=n).astype(np.float32)
b = np.random.default_rng(1).normal(size=n).astype(np.float32)

with pahoe.Device(0) as dev:
    kern = dev.load_slang("ops/axpby_act.slang", entry="axpby_silu", num_buffers=3, push_bytes=12)
    ba, bb, bout = dev.from_numpy(a), dev.from_numpy(b), dev.buffer((n,), np.float32)
    kern.dispatch([ba, bb, bout], ((n + 255) // 256, 1, 1), push=struct.pack("<Iff", n, 1.25, -0.75))
    y = bout.to_numpy()
```

## Notebooks

| Notebook | What it covers |
| --- | --- |
| [notebooks/00_quickstart.ipynb](notebooks/00_quickstart.ipynb) | Offline SHA-256 cached Slang→SPIR-V compilation, generic `interface` activations, tiled matmul, and Steam Deck vs. NumPy benchmarks. |
| [notebooks/01_live_slang_editor.ipynb](notebooks/01_live_slang_editor.ipynb) | In-process `libslang-compiler.so` compilation, `%%slang` cell magic, Slang reflection inspector, `// @slider(...)` auto-controls, and 4 interactive GPU presets. |
| [notebooks/02_autodiff_kernels.ipynb](notebooks/02_autodiff_kernels.ipynb) | End-to-end `[Differentiable]` 2D neural field (499-parameter Fourier + SiLU MLP) trained 100% on Vulkan via Slang `bwd_diff()` + GPU Adam (`9.42e-05` finite-difference parity, `350×` MSE drop / `35.2 dB` PSNR in 300 steps). |
| [notebooks/03_array_and_ml_primitives.ipynb](notebooks/03_array_and_ml_primitives.ipynb) | Thin `pahoe.Array` + Python Array API 2023.12 (`__array_namespace__`) with `float32`/`int32`/`bool` dtypes and plain-Slang array shaders, subgroup `Softmax`/`RMSNorm`/`LayerNorm`, FlashAttention-style causal `fused_attention`, and a 12-line SwiGLU Transformer block. |
| [notebooks/04_differentiable_physics.ipynb](notebooks/04_differentiable_physics.ipynb) | Differentiable quantum mechanics: inverse potential control of the complex 2D Time-Dependent Schrödinger Equation ($i\partial_t\psi = (-\frac{1}{2}\nabla^2 + V)\psi$) via Slang `bwd_diff()` across 48 symplectic steps (`8.32e-07` finite-diff parity; sculpts a quantum beam-splitter potential in `0.76 s`). |
| [notebooks/05_gpu_simulations.ipynb](notebooks/05_gpu_simulations.ipynb) | Real-time GPU simulations in pure Slang: Gray-Scott reaction-diffusion (`interface IReactionLaw`, `31,000 steps/s` / `2.05 GPix/s` at 256×256) and shared-memory tiled N-Body galaxy merger (`4,096` stars, `23.15 GInteractions/s`). |

# pahoehoe (`import pahoe`)

**Slang-first Vulkan compute runtime, content-addressed SPIR-V cache, and living notebooks.**

Named after *pāhoehoe* — smooth, low-viscosity lava — `pahoehoe` replaces GLSL
string templates and Python shader ASTs with:

- **Pure Slang shaders (`shaders/`):** type-checked generics, `interface`s,
  modules, and first-class `[Differentiable]` reverse-mode automatic
  differentiation (`bwd_diff`) compiled directly to SPIR-V (`-emit-spirv-directly`).
- **Slim C11 Vulkan runtime (`csrc/`):** ~350 lines of C (`libpahoe.so`) with
  one strict binding contract (set 0, SSBO bindings `0..7` + push constants up
  to 128 bytes) — zero per-kernel glue code, zero CUDA, zero PyTorch required.
- **In-process runtime compilation + reflection (`csrc/pahoe_slang.cpp`, `%%slang`, `pahoe.live_editor`):**
  links `libslang-compiler.so` directly (inspired by `nvpro-samples/vk_slang_editor`)
  for ~65 ms hot-reloads in Jupyter, reflected keyword dispatch (zero `struct.pack`),
  and auto-generated sliders for reflected push-constant uniforms.
- **Content-addressed `.spv` disk cache (`python/pahoe/cache.py`):** SHA-256
  hashes source + imported `.slang` modules + entry point + flags + `slangc`
  version so unchanged shaders load in `<0.2 ms` without re-invoking `slangc`.
- **Single-copy deterministic notebooks (`notebooks/`):** fast defaults tuned
  for integrated GPUs (like the Steam Deck) with an optional `FULL_BENCH`
  toggle; per-GPU measurements live in `benchmarks/results/*.json`.
- **Upstream Slang reproducers (`repros/`):** isolated minimal `.slang`
  snippets + exact flags ready for `shader-slang/slang` issues or PRs.

## Repository layout

```text
pahoehoe/
├── csrc/           # Slim C11 Vulkan compute runtime (libpahoe.so) + binding ABI
├── shaders/        # Slang modules: core/ (interfaces), ops/, autodiff/, domains/
├── python/pahoe/   # Thin Python package (ctypes runtime, SHA-256 SPV cache, bench)
├── notebooks/      # Curated, single-copy living notebooks (00_quickstart.ipynb, ...)
├── benchmarks/     # Repeatable benchmark runner + results/<gpu>.json
├── tests/          # Fast pytest numerical parity suite (Slang Vulkan vs NumPy)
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
pixi run test-lavapipe # headless CPU Vulkan (same as GitHub Actions CI)

# 4. Run benchmarks and write benchmarks/results/<gpu>.json
pixi run bench
```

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
| [notebooks/03_array_and_ml_primitives.ipynb](notebooks/03_array_and_ml_primitives.ipynb) | Thin `pahoe.Array` + Python Array API 2023.12 (`__array_namespace__`) backed by 5 generic Slang modules, subgroup `Softmax`/`RMSNorm`/`LayerNorm`, FlashAttention-style causal `fused_attention`, and a 12-line SwiGLU Transformer block. |

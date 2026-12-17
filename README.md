# pahoehoe (`import pahoe`)

**Write typed, differentiable GPU kernels in pure Slang and run them on any Vulkan GPU from Python — zero CUDA, zero PyTorch, zero `struct.pack`.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json` so every edit closes the loop in seconds. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

![2D Maxwell FDTD inverse silicon-photonics two-port beam splitter designed with Slang bwd_diff on Vulkan](docs/assets/maxwell_photonics.png)

| Gray-Scott Reaction-Diffusion (`2.05 GPix/s` on Steam Deck) | Tiled N-Body Galaxy Merger (`23.15 GInt/s` on Steam Deck) |
| :---: | :---: |
| ![Gray-Scott Turing patterns](docs/assets/gray_scott.png) | ![Tiled N-Body galaxy merger](docs/assets/nbody_galaxy.png) |

## Where `pahoehoe` sits

`pahoehoe` is a **portable Vulkan + Slang GPU kernel layer** — not a new DataFrame or ML framework. It plugs underneath your existing tools via zero-copy **Arrow** and **Array API** contracts:

```mermaid
flowchart TD
    FE["Polars · DuckDB · PyArrow · GeoArrow · NumPy"]
    ABI["Arrow C Data Interface & Python Array API 2023.12"]
    subgraph PAHOE["pahoehoe"]
        direction TB
        EDA["pahoe.eda & pahoe.features — Profiles, Drift & Leakage-Safe Pipelines"]
        COL["pahoe.arrow — GPU Columns, Validity Bitmaps, Kleene & Offsets"]
        ARR["pahoe.Array & nn — Tensors, GEMM, Attention & Live Slang"]
    end
    SLANG["Slang Compiler + Reflection + SHA-256 SPIR-V Cache"]
    VK["Slim C11 Vulkan Runtime (libpahoe.so) — Zero CUDA"]
    HW["AMD / Steam Deck · NVIDIA · Intel · CPU Lavapipe"]

    FE --> ABI
    ABI --> PAHOE
    PAHOE --> SLANG
    SLANG --> VK
    VK --> HW
```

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
- **Leakage-safe GPU feature pipelines (`pahoe.features`):** Arrow-native
  `FeaturePipeline` with strict `fit(train)` / `transform(test)` separation,
  JSON-serialized learned state & provenance `FitReceipt`, GPU numeric
  transforms (`NumericImputer`, `StandardScaler`, `MinMaxScaler`, `Clipper`,
  `Log1p`, `MissingIndicator`), and category encoders (`TopKOneHot`, GPU FNV-1a
  `HashEncoder`) across Polars, PyArrow, and DuckDB.
- **Structured GPU EDA (`pahoe.eda`):** profiles Polars DataFrames/LazyFrames,
  DuckDB Relations, and PyArrow Tables directly via Arrow into JSON, Arrow, and
  Markdown artifacts — single-pass GPU Welford stats & histograms, GPU string
  hashing, spatial bounding boxes + CRS checks, deterministic seeded samples,
  SHA-256 receipts, and schema/PSI drift reports (`pahoe.eda.compare`).
- **Arrow-native GPU columnar core (`pahoe.arrow`):** zero-dependency Arrow C
  Data Interface & C Stream import/export (`__arrow_c_array__` /
  `__arrow_c_stream__`) for Polars, DuckDB, PyArrow, and GeoArrow (preserving
  extension/CRS metadata verbatim), with native 64-bit Vulkan `float64`/`int64`,
  LSB validity bitmaps, Kleene 3-valued logic, Polars-exact `floor_div`, and
  offset-layout GPU kernels (`byte_lengths`, `list_lengths`, 64-bit FNV-1a
  `utf8_hash`).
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
├── shaders/        # Slang modules: core/, ops/, autodiff/, array/, arrow/, domains/ (Gray-Scott, N-body, Maxwell FDTD)
├── python/pahoe/   # Thin Python package (runtime, CLI, arrow/, eda/, features/, array + Array API 2023.12, nn, cache, slang_rt, editor)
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
import numpy as np
import pahoe

# 1. Write a real Slang compute kernel in Python — auto-reflected, auto-grid, cached!
saxpy = pahoe.compile_kernel("""
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> y;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float a; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")] [numthreads(256, 1, 1)]
void saxpy(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = pc.a * x[tid.x] + y[tid.x];
}
""")

x = pahoe.asarray(np.random.default_rng(0).normal(size=4096).astype(np.float32))
y = pahoe.asarray(np.random.default_rng(1).normal(size=4096).astype(np.float32))
out = pahoe.zeros(x.shape)

saxpy(x=x, y=y, out=out, a=2.5)        # grid & `n` inferred automatically from `out.shape`
probs = pahoe.nn.softmax(out.reshape(64, 64))
```

## Notebooks

| Notebook | What it covers |
| --- | --- |
| [notebooks/00_quickstart.ipynb](notebooks/00_quickstart.ipynb) | Offline SHA-256 cached Slang→SPIR-V compilation, generic `interface` activations, tiled matmul, and Steam Deck vs. NumPy benchmarks. |
| [notebooks/01_live_slang_editor.ipynb](notebooks/01_live_slang_editor.ipynb) | In-process `libslang-compiler.so` compilation, `%%slang` cell magic, Slang reflection inspector, `// @slider(...)` auto-controls, and 4 interactive GPU presets. |
| [notebooks/02_autodiff_kernels.ipynb](notebooks/02_autodiff_kernels.ipynb) | End-to-end `[Differentiable]` 2D neural field (499-parameter Fourier + SiLU MLP) trained 100% on Vulkan via Slang `bwd_diff()` + GPU Adam (`9.42e-05` finite-difference parity, `350×` MSE drop / `35.2 dB` PSNR in 300 steps). |
| [notebooks/03_array_and_ml_primitives.ipynb](notebooks/03_array_and_ml_primitives.ipynb) | Thin `pahoe.Array` + Python Array API 2023.12 (`__array_namespace__`) with `float32`/`int32`/`bool` dtypes and plain-Slang array shaders, subgroup `Softmax`/`RMSNorm`/`LayerNorm`, FlashAttention-style causal `fused_attention`, and a 12-line SwiGLU Transformer block. |
| [notebooks/04_differentiable_physics.ipynb](notebooks/04_differentiable_physics.ipynb) | Differentiable photonics: inverse silicon-photonics design of a two-port optical beam splitter via 2D TMz Maxwell FDTD (Yee grid) and Slang `bwd_diff()` across 160 time steps (`2.74e-05` finite-diff parity; `12.5×` transmitted optical power gain in `1.75 s`). |
| [notebooks/05_gpu_simulations.ipynb](notebooks/05_gpu_simulations.ipynb) | Real-time GPU simulations in pure Slang: Gray-Scott reaction-diffusion (`interface IReactionLaw`, `31,000 steps/s` / `2.05 GPix/s` at 256×256) and shared-memory tiled N-Body galaxy merger (`4,096` stars, `23.15 GInteractions/s`). |

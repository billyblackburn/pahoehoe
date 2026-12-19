# pahoehoe (`import pahoe`)

**Write typed, differentiable GPU kernels in pure Slang and run them on any Vulkan GPU from Python — zero CUDA, zero PyTorch, zero `struct.pack`.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json` so every edit closes the loop in seconds. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

| 2D Maxwell FDTD Inverse Silicon-Photonics Beam Splitter (`12.5×` optical power gain via Slang `bwd_diff`) |
| :---: |
| ![2D Maxwell FDTD inverse silicon-photonics two-port beam splitter designed with Slang bwd_diff on Vulkan](docs/assets/maxwell_photonics.png) |

| Gray-Scott Reaction-Diffusion (`2.05 GPix/s` on Steam Deck) |
| :---: |
| ![Gray-Scott Turing patterns](docs/assets/gray_scott.png) |

| Tiled N-Body Galaxy Merger (`326.2 GInt/s` on RTX 5090 · `8,192` stars · GPU AA Starfield) |
| :---: |
| ![Tiled N-Body galaxy merger](docs/assets/nbody_galaxy.png) |

| WRI Global Power Plants (`34,936` real plants · GeoArrow + Vulkan Slang Capacity-Factor Audit) |
| :---: |
| ![WRI Global Power Plants (34,936 real plants) — GeoArrow + Vulkan Slang GPU Map](docs/assets/wri_power_plants_map.png) |

## Where `pahoehoe` sits

`pahoehoe` is a **portable Vulkan + Slang GPU kernel layer** — not a new DataFrame or ML framework. It plugs underneath your existing tools via zero-copy **Arrow** and **Array API** contracts:

<p align="center">
  <img src="docs/assets/architecture.svg" alt="pahoehoe architecture" width="540" />
</p>

Named after *pāhoehoe* — smooth, low-viscosity lava — `pahoehoe` replaces GLSL
string templates and Python shader ASTs with:

- **Pure Slang shaders (`shaders/`):** type-checked generics, `interface`s,
  modules, and first-class `[Differentiable]` reverse-mode automatic
  differentiation (`bwd_diff`) compiled directly to SPIR-V (`-emit-spirv-directly`).
- **Slim C11 Vulkan runtime (`csrc/`):** ~930 lines of C11 (`libpahoe.so`) with
  one strict binding contract (set 0, SSBO bindings `0..7` + push constants up
  to 128 bytes), deferred command-buffer batching, a power-of-two `VkBuffer`
  pool, automatic `DEVICE_LOCAL` + `HOST_CACHED` DMA staging on discrete GPUs
  (zero-copy unified memory on APUs/iGPUs), and `PAHOE_VALIDATION=1` Vulkan Validation
  Layers support — zero per-kernel glue code, zero CUDA, zero PyTorch required.
- **In-process runtime compilation + reflection (`csrc/pahoe_slang.cpp`, `apps/slang_studio.py`):**
  links `libslang-compiler.so` directly (inspired by `nvpro-samples/vk_slang_editor`)
  for instant hot-reloads in marimo, reflected keyword dispatch (zero `struct.pack`),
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
- **CI-tested examples & per-GPU benchmarks:** plain Python demos in `examples/`
  cover the quickstart, differentiable photonics, and real-world Arrow/EDA
  workflows without committed notebook files; repeatable per-GPU measurements
  live in `benchmarks/results/<gpu>.json`.
- **Upstream Slang reproducers (`repros/`):** isolated minimal `.slang`
  snippets + exact flags ready for `shader-slang/slang` issues or PRs.

## Repository layout

```text
pahoehoe/
├── csrc/           # Slim C11 Vulkan runtime (libpahoe.so) + C++17 Slang bridge (libpahoe_slang.so)
├── shaders/        # Slang modules: core/, ops/, autodiff/, array/, arrow/, domains/ (Gray-Scott, N-body, Maxwell FDTD)
├── python/pahoe/   # Thin Python package (runtime, CLI, arrow/, eda/, features/, array + Array API 2023.12, nn, cache, slang_rt, editor)
├── examples/       # CI-tested plain Python scripts (quickstart, Maxwell photonics, WRI power-plant EDA)
├── benchmarks/     # Repeatable benchmark runner + results/<gpu>.json
├── tests/          # Pytest numerical parity, autodiff, staging, and live-editor suite
└── repros/         # Minimal upstream Slang compiler reproducers
```

## Verified Multi-GPU Benchmarks (Pure Slang on Vulkan — Zero CUDA)

Repeatable JSON reports recorded by `pixi run python benchmarks/run.py` on **AMD Steam Deck (`RADV VANGOGH`, RDNA2)** and **NVIDIA GeForce RTX 5090 (Blackwell, Vulkan `1.4.312`, driver `580.105.08`, `discrete_staging`)**:

| Benchmark | Steam Deck (RDNA2) | **RTX 5090 (Blackwell)** | **5090 vs Deck** |
| --- | ---: | ---: | ---: |
| `matmul_2048` (FP32 GEMM) | `24.79 ms` (`693 GFLOPS`) | **`0.530 ms`** (**`32.40 TFLOPS`**) | **`46.8×`** |
| `matmul_4096` (FP32 GEMM) | — | **`2.750 ms`** (**`49.97 TFLOPS`**) | — |
| `fused_attention_4h_256x64` (causal) | `1.041 ms` | **`0.120 ms`** | **`8.7×`** |
| `silu_mse_bwd_1M` (`[Differentiable] bwd_diff`) | `0.680 ms` (`49.3 GB/s`) | **`0.049 ms`** (**`685.7 GB/s`**) | **`13.9×`** |
| `softmax_1024x512` (subgroup) | `0.190 ms` | **`0.059 ms`** | **`3.2×`** |
| `rmsnorm_1024x512` (subgroup) | `0.266 ms` | **`0.055 ms`** | **`4.8×`** |
| `hmc_40k` (256-chain Bayesian HMC `bwd_diff`) | `43.86 ms` (`934k draws/s`) | **`6.39 ms`** (**`6.41M draws/s`**) | **`6.9×`** |
| `nbody_8192` (tiled $O(N^2)$ gravity) | — | **`0.206 ms/step`** (**`326.2 G-int/s`**) | — |

Full JSON reports: [`amd_custom_gpu_0405_radv_vangogh.json`](benchmarks/results/amd_custom_gpu_0405_radv_vangogh.json) · [`nvidia_geforce_rtx_5090.json`](benchmarks/results/nvidia_geforce_rtx_5090.json).

## Quickstart

```bash
# 1. Install standalone toolchain (Slang 2026.14, Vulkan headers, CMake, pytest, marimo)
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

## Examples & reactive marimo apps

Runnable plain-Python examples live in [`examples/`](examples/) and are executed in CI:

| Script | What it covers |
| --- | --- |
| [`examples/quickstart.py`](examples/quickstart.py) | SHA-256 cached Slang→SPIR-V compilation, generic activation interfaces, tiled GEMM, and `[Differentiable]` `bwd_diff` parity. |
| [`examples/maxwell_photonics.py`](examples/maxwell_photonics.py) | Inverse design of a 2D Maxwell FDTD silicon-photonics beam splitter using Slang `bwd_diff`. |
| [`examples/eda_power_plants.py`](examples/eda_power_plants.py) | Real-world WRI Global Power Plant dataset on Vulkan: Arrow/GeoArrow GPU EDA, era-drift comparison, and a custom Slang capacity-factor audit kernel. |
| [`examples/mini_llama.py`](examples/mini_llama.py) | Zero-PyTorch 231K-param Mini-Llama (RMSNorm, RoPE, causal attention, `[Differentiable]` SwiGLU, GPU AdamW) trained and sampled on Vulkan. |

Interactive reactive apps live in [`apps/`](apps/) powered by [**marimo**](https://marimo.io):

> **Note:** Every file in `apps/` is **just plain, git-diffable, `ruff`-linted Python (`.py`)** — no Jupyter `.ipynb` JSON blobs, no hidden cell state, and no frontend build step. You can read them directly on GitHub, run them headless as ordinary scripts (`python apps/mini_llama.py`), edit them interactively (`marimo edit apps/mini_llama.py`), or serve them as a clean desktop/mobile web app (`marimo run apps/mini_llama.py`).

| App | Launch command | What it covers |
| --- | --- | --- |
| [`apps/power_plants_eda.py`](apps/power_plants_eda.py) | `pixi run app-eda` | Interactive GPU EDA, era-drift sliders, custom Slang capacity-factor audit, leakage-safe `pahoe.features` pipeline + JSON `FitReceipt`, and DuckDB fuel mix. |
| [`apps/slang_studio.py`](apps/slang_studio.py) | `pixi run app-slang` | **60 FPS** live Slang compute shader studio with in-process hot-reload, reflected `// @slider(...)` controls, and 4 GPU presets (including `[Differentiable]` `bwd_diff`). |
| [`apps/nbody.py`](apps/nbody.py) | `marimo run apps/nbody.py` | **60 FPS** live GPU tiled $O(N^2)$ N-Body galaxy simulator with GPU sub-pixel anti-aliased Gaussian starfield & ACES tonemapper directly in VRAM. |
| [`apps/mini_llama.py`](apps/mini_llama.py) | `pixi run app-llama` | Zero-PyTorch Mini-Llama (RMSNorm, RoPE, causal attention, `[Differentiable]` SwiGLU, GPU AdamW) trained live on Vulkan with checkpoint save/load and live sampling. |
| [`apps/bayesian_hmc.py`](apps/bayesian_hmc.py) | `pixi run app-hmc` | Interactive PyMC-style parallel-chain Hamiltonian Monte Carlo on Vulkan (`[Differentiable]` Slang `bwd_diff()`, `to_arviz()`) with live posterior uncertainty fans, R-hat, and 2D Banana geometry. |

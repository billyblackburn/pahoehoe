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
| [`apps/slang_studio.py`](apps/slang_studio.py) | `pixi run app-slang` | Live Slang compute shader editor with in-process compilation, reflected `// @slider(...)` controls, and 4 GPU presets (including `[Differentiable]` `bwd_diff`). |
| [`apps/mini_llama.py`](apps/mini_llama.py) | `pixi run app-llama` | Zero-PyTorch Mini-Llama (RMSNorm, RoPE, causal attention, `[Differentiable]` SwiGLU, GPU AdamW) trained live on Vulkan with checkpoint save/load and live sampling. |

### What the WRI power-plant demo shows

Both [`examples/eda_power_plants.py`](examples/eda_power_plants.py) and the reactive [`apps/power_plants_eda.py`](apps/power_plants_eda.py) app download the public WRI Global Power Plant CSV once to `~/.cache/pahoehoe/datasets/global_power_plant_database.csv` (not committed) and print **plain-language interpretations** alongside each GPU result:

- **Missingness and real negatives:** `commissioning_year` is **50.1% null** and `generation_gwh_2017` is **72.8% null**, while `estimated_generation_gwh_2017` is only **5.1% null** and covers the audit. The negative 2017 generation minimum (**-934.9 GWh**) is real net-consumer/pumped-storage data, not a parse error.
- **Plant count ≠ installed capacity:** Solar leads by plant count (**10,665**), but DuckDB SQL over the same Arrow table shows **Coal (1,965.5 GW)** and **Gas (1,493.1 GW)** dominate capacity; **Nuclear** has the largest average plant (**2,091.9 MW** across 195 plants).
- **Era drift (`<2000` vs `>=2010`, `pahoe.eda.compare`):** `capacity_mw` (PSI **0.422**), `longitude` (PSI **0.433**), and `latitude` (PSI **0.201**) shifted materially — smaller distributed renewables replacing large centralized legacy plants, plus changing build geography.
- **Custom Slang capacity-factor audit:** `estimated_generation_gwh_2017 / (capacity_mw * 8.76)` cannot exceed 1.0 (1 MW at 24/7 yields at most 8.76 GWh/year). GPU audit flags **16 plants**, all at **CF ≈ 2.251** (2.25126…), in the US `Other` fuel category — evidence of an upstream **WRI 2017 generation-estimator ratio bug**, not random noise.
- **Real-world Arrow edge case found:** Polars 2.x streams string columns as Arrow `utf8_view` / `binary_view`; `pahoe.arrow` now decodes `"vu"`/`"vz"` and hashes `large_utf8` with a 64-bit GPU FNV-1a kernel, covered by regression tests.

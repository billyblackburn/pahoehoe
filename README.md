# pahoehoe (`import pahoe`)

**Write typed, differentiable GPU kernels in pure Slang and run them on any Vulkan GPU from Python — zero CUDA, zero PyTorch, zero `struct.pack`.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json` so every edit closes the loop in seconds. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

| 2D Maxwell FDTD Inverse Silicon-Photonics Beam Splitter (`12.5×` optical power gain via Slang `bwd_diff`) |
| :---: |
| ![2D Maxwell FDTD inverse silicon-photonics two-port beam splitter designed with Slang bwd_diff on Vulkan](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/maxwell_photonics.png) |
| `pixi run app-maxwell` ([`apps/maxwell_photonics.py`](apps/maxwell_photonics.py)) — 2D FDTD wave sim + live `bwd_diff` adjoint topology optimization for a silicon beam splitter. |

| Gray-Scott Reaction-Diffusion (`2.05 GPix/s` on Steam Deck) |
| :---: |
| ![Gray-Scott Turing patterns](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/gray_scott.png) |
| `pixi run app-gray-scott` ([`apps/gray_scott.py`](apps/gray_scott.py)) — 60 FPS reaction-diffusion stencil ping-pong with live `(f, k)` phase sweeps & colormaps. |

| Tiled N-Body Galaxy Merger (`326.2 GInt/s` on RTX 5090 · `8,192` stars · GPU AA Starfield) |
| :---: |
| ![Tiled N-Body galaxy merger](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/nbody_galaxy.png) |
| `pixi run app-nbody` ([`apps/nbody.py`](apps/nbody.py)) — 60 FPS tiled $O(N^2)$ gravity + GPU AA starfield & ACES tonemapping. |

| WRI Global Power Plants (`34,936` real plants · GeoArrow + Vulkan Slang Capacity-Factor Audit) |
| :---: |
| ![WRI Global Power Plants (34,936 real plants) — GeoArrow + Vulkan Slang GPU Map](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/wri_power_plants_map.png) |
| `pixi run app-power-map` ([`apps/power_plants_map.py`](apps/power_plants_map.py)) — 60 FPS GPU glow map of 34,936 WRI plants with timeline, fuel/MW filters, zoom, and anomaly rings. |

| Parallel-Chain Bayesian HMC (`6.41M draws/s` on RTX 5090 · Slang `bwd_diff` + ArviZ) |
| :---: |
| ![Parallel-Chain Bayesian HMC on Vulkan — Linear Regression Uncertainty Fan and 2D Banana Posterior](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/bayesian_hmc.png) |
| `pixi run app-hmc` ([`apps/bayesian_hmc.py`](apps/bayesian_hmc.py)) — parallel-chain GPU Hamiltonian Monte Carlo via Slang `bwd_diff` with ArviZ export. |

| Zero-PyTorch Mini-Llama (`34,202 tok/s` on RTX 5090 · Pure Slang Transformer + HuggingFace `.safetensors`) |
| :---: |
| ![Zero-PyTorch Mini-Llama on Vulkan — Loss Curve and 4-Step Live Generation Progression](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/mini_llama.png) |
| `pixi run app-llama` ([`apps/mini_llama.py`](apps/mini_llama.py)) — pure-Slang transformer with HuggingFace `.safetensors` (F32/F16/BF16) loading & checkpointing. |

## Where `pahoehoe` sits

`pahoehoe` is a **bridge-first Vulkan + Slang GPU kernel layer** — keep using the Python tools you already know and offload only the hot inner kernels that actually benefit from the GPU (no full-stack GPU migration):

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg" alt="pahoehoe architecture" width="540" />
</p>

Named after *pāhoehoe* — smooth, low-viscosity lava — it requires **only `numpy`** and plugs into your existing stack without replacing it:

- **Pure Slang + C11 Vulkan (`shaders/`, `csrc/`):** generics, `[Differentiable]` `bwd_diff()`, in-process `libslang-compiler.so` reflection, SHA-256 `.spv` cache, and automatic `HOST_CACHED` DMA staging on discrete GPUs (zero-copy on APUs).
- **Columnar & Geo (`pahoe.arrow`, `pahoe.eda`, `pahoe.features`):** zero-copy Arrow C Data Interface, native 64-bit `float64`/`int64`, Kleene nulls, inline **DuckDB SQL UDFs**, **Polars `LazyFrame`** expressions, **GeoArrow / GeoParquet / Lonboard**, GPU Welford EDA + drift (`to_arrow()` / `to_polars()` / `to_pandas()`, pandas & `__arrow_c_stream__` ingestion), and sklearn-compatible leakage-safe `FeaturePipeline`.
- **Tensors, Autodiff & MCMC (`pahoe.Array`, `nn`, `mini_llama`, `mcmc`):** Python Array API 2023.12, **DLPack** (`from_dlpack`), **`.safetensors`** I/O with zero-dependency **BF16/F16→float32** decoding, **`MiniLlama.save_safetensors()`/`load_safetensors()`** pickle-free checkpoints, and **`MiniLlama.from_hf_llama_safetensors()`** loading HuggingFace `LlamaForCausalLM` `config.json` + single/sharded F32/F16/BF16 weights (GQA expansion, transposes, tied embeddings) directly onto Vulkan — no PyTorch or `transformers`. Plus **`pahoe.torch_bridge`** (`torch_slang_op` + drop-in PyTorch `RMSNorm` / `LayerNorm` / `FusedAttention` modules & functional wrappers), **`pahoe.scipy_objective` / `minimize_slang`** (`scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)`), **`pahoe.scipy_residuals` / `least_squares_slang`** (`scipy.optimize.least_squares`), **`pahoe.linear_operator`** (`scipy.sparse.linalg`: `cg`, `gmres`, `eigsh`), **`pahoe.ode_rhs` / `solve_ivp_slang`** (`scipy.integrate.solve_ivp`), tiled FlashAttention, pure-Slang `MiniLlama`, and parallel-chain GPU HMC with custom Slang `logp` (`pahoe.mcmc.sample_slang_hmc`) + **ArviZ** (`to_arviz()`).

## Quickstart

```bash
pip install pahoehoe           # Portable Linux x86_64 wheel (manylinux_2_24+, only requires numpy + libvulkan1)
pahoe doctor --json            # End-to-end compile -> dispatch -> download check
```

The prebuilt `manylinux_2_24_x86_64` wheel bundles Slang `2026.24.2` and works out of the box on Ubuntu 20.04 / 22.04 / 24.04, Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS.

From source (with `pixi` toolchain):

```bash
pixi install && pixi run build && pixi run install-editable
pixi run test-vvl              # Full 94-test suite on GPU + Validation Layers (or: pixi run test-lavapipe)
pixi run bench                 # Writes benchmarks/results/<gpu>.json
```

```python
import numpy as np, pahoe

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

x = pahoe.asarray(np.ones(4096, np.float32))
y = pahoe.asarray(np.full(4096, 2.0, np.float32))
out = pahoe.zeros(x.shape)
saxpy(x=x, y=y, out=out, a=2.5)          # auto-reflected, auto-grid, cached
```

## More Reactive marimo Apps & Examples

Every app in [`apps/`](apps/) is plain, git-diffable Python — run headless (`python apps/nbody.py`), edit (`marimo edit`), or serve as a web app (`marimo run`):

- **Power Plants EDA** (`pixi run app-eda`, [`apps/power_plants_eda.py`](apps/power_plants_eda.py)) — GPU Welford profiling, era drift (PSI), DuckDB SQL, and custom Slang capacity-factor audit.
- **Live Slang Studio** (`pixi run app-slang`, [`apps/slang_studio.py`](apps/slang_studio.py)) — 60 FPS interactive shader editor with auto-reflected UI sliders and live SPIR-V hot-reload.

CI-tested headless scripts live in [`examples/`](examples/) (`quickstart.py`, `maxwell_photonics.py`, `scipy_lbfgs_photonics.py`, `eda_power_plants.py`, `mini_llama.py`).

<details>
<summary>Repository layout & environment variables</summary>

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so) + C++17 Slang bridge (libpahoe_slang.so)
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, nn/, domains/
├── python/pahoe/ # Runtime, Array API + DLPack, nn, arrow/, eda/, features/, mcmc, mini_llama, safetensors, scipy_bridge, torch_bridge
├── apps/         # 8 reactive marimo apps (runnable as scripts or web apps)
├── examples/     # CI-tested plain Python scripts
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # 94 pytest VVL tests (RADV, Blackwell, Lavapipe)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

Env vars: `PAHOE_VALIDATION=1` (VVL), `PAHOE_FORCE_STAGING=1` (force DMA staging on APUs), `PAHOE_REQUIRE_VULKAN=1` (fail instead of skip), `pahoe cache-clear` (clear SHA-256 SPIR-V cache).

</details>

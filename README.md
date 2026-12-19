# pahoehoe (`import pahoe`)

**Write typed, differentiable GPU kernels in pure Slang and run them on any Vulkan GPU from Python — zero CUDA, zero PyTorch, zero `struct.pack`.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json` so every edit closes the loop in seconds. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

| 2D Maxwell FDTD Inverse Silicon-Photonics Beam Splitter (`12.5×` optical power gain via Slang `bwd_diff`) |
| :---: |
| ![2D Maxwell FDTD inverse silicon-photonics two-port beam splitter designed with Slang bwd_diff on Vulkan](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/maxwell_photonics.png) |

| Gray-Scott Reaction-Diffusion (`2.05 GPix/s` on Steam Deck) |
| :---: |
| ![Gray-Scott Turing patterns](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/gray_scott.png) |

| Tiled N-Body Galaxy Merger (`326.2 GInt/s` on RTX 5090 · `8,192` stars · GPU AA Starfield) |
| :---: |
| ![Tiled N-Body galaxy merger](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/nbody_galaxy.png) |

| WRI Global Power Plants (`34,936` real plants · GeoArrow + Vulkan Slang Capacity-Factor Audit) |
| :---: |
| ![WRI Global Power Plants (34,936 real plants) — GeoArrow + Vulkan Slang GPU Map](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/wri_power_plants_map.png) |

## Where `pahoehoe` sits

`pahoehoe` is a **portable Vulkan + Slang GPU kernel layer** — not a new DataFrame or ML framework. It plugs underneath your existing tools via zero-copy **Arrow** and **Array API** contracts:

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg" alt="pahoehoe architecture" width="540" />
</p>

Named after *pāhoehoe* — smooth, low-viscosity lava — it requires **only `numpy`** and plugs into your existing stack without replacing it:

- **Pure Slang + C11 Vulkan (`shaders/`, `csrc/`):** generics, `[Differentiable]` `bwd_diff()`, in-process `libslang-compiler.so` reflection, SHA-256 `.spv` cache, and automatic `HOST_CACHED` DMA staging on discrete GPUs (zero-copy on APUs).
- **Columnar & Geo (`pahoe.arrow`, `pahoe.eda`, `pahoe.features`):** zero-copy Arrow C Data Interface, native 64-bit `float64`/`int64`, Kleene nulls, inline **DuckDB SQL UDFs**, **Polars `LazyFrame`** expressions, **GeoArrow / GeoParquet / Lonboard**, GPU Welford EDA + drift, and sklearn-compatible leakage-safe `FeaturePipeline`.
- **Tensors, Autodiff & MCMC (`pahoe.Array`, `nn`, `mini_llama`, `mcmc`):** Python Array API 2023.12, **DLPack** (`from_dlpack`), **`.safetensors`** I/O with zero-dependency **BF16/F16→float32** decoding, **`MiniLlama.save_safetensors()`/`load_safetensors()`** pickle-free checkpoints, and **`MiniLlama.from_hf_llama_safetensors()`** loading HuggingFace `LlamaForCausalLM` `config.json` + single/sharded F32/F16/BF16 weights (GQA expansion, transposes, tied embeddings) directly onto Vulkan — no PyTorch or `transformers`. Plus **`pahoe.torch_slang_op`** (`torch.autograd.Function`), tiled FlashAttention, pure-Slang `MiniLlama`, and parallel-chain GPU HMC with **ArviZ** (`to_arviz()`).

## Multi-GPU Benchmarks (Pure Slang on Vulkan — Zero CUDA)

| Benchmark | Steam Deck (RDNA2) | **RTX 5090 (Blackwell)** | **5090 vs Deck** |
| --- | ---: | ---: | ---: |
| `matmul_2048` / `4096` | `24.79 ms` (`693 GFLOPS`) | **`0.53 ms`** (`32.4 TFLOPS`) / **`2.75 ms`** (**`50.0 TFLOPS`**) | **`46.8×`** |
| `fused_attention` (causal) | `1.041 ms` | **`0.120 ms`** | **`8.7×`** |
| `silu_mse_bwd_1M` (`bwd_diff`) | `0.680 ms` (`49.3 GB/s`) | **`0.049 ms`** (**`685.7 GB/s`**) | **`13.9×`** |
| `softmax` / `rmsnorm` (1024×512) | `0.190` / `0.266 ms` | **`0.059`** / **`0.055 ms`** | **`3.2–4.8×`** |
| `hmc_40k` (Bayesian HMC `bwd_diff`) | `43.86 ms` (`934k draws/s`) | **`6.39 ms`** (**`6.41M draws/s`**) | **`6.9×`** |
| `nbody_8192` ($O(N^2)$ gravity) | — | **`0.206 ms/step`** (**`326.2 G-int/s`**) | — |

JSON reports: [`amd_custom_gpu_0405_radv_vangogh.json`](benchmarks/results/amd_custom_gpu_0405_radv_vangogh.json) · [`nvidia_geforce_rtx_5090.json`](benchmarks/results/nvidia_geforce_rtx_5090.json).

## Quickstart

```bash
pip install pahoehoe           # Portable Linux x86_64 wheel (manylinux_2_24+, only requires numpy + libvulkan1)
pahoe doctor --json            # End-to-end compile -> dispatch -> download check
```

The prebuilt `manylinux_2_24_x86_64` wheel bundles Slang `2026.24.2` and works out of the box on Ubuntu 20.04 / 22.04 / 24.04, Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS.

From source (with `pixi` toolchain):

```bash
pixi install && pixi run build && pixi run install-editable
pixi run test-vvl              # Full 79-test suite on GPU + Validation Layers (or: pixi run test-lavapipe)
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

## Reactive marimo Apps & Examples

Every app in [`apps/`](apps/) is plain, git-diffable Python — run headless (`python apps/nbody.py`), edit (`marimo edit`), or serve as a web app (`marimo run`).

**Why the live simulation apps?** They are end-to-end visual proofs of different GPU paths, not just eye candy:

- **N-Body** exercises tiled $O(N^2)$ compute + atomics/splatting/ACES tonemapping at 60 FPS across AMD/NVIDIA/Lavapipe wave sizes.
- **Power Plant Map** exercises real-world geolocated data + additive GPU point splatting at 60 FPS: a live timeline, fuel/capacity filters, uniform-vs-capacity marker scaling, recolor modes, and zoom presets all update the same resident point buffer without reloading data.
- **Gray-Scott** exercises a lightweight stencil ping-pong pipeline and shows live parameter sweeps crossing real phase boundaries (`f`, `k`) without restarting the field.
- **Maxwell inverse photonics** exercises live differentiable physics: forward FDTD → reverse-mode adjoint gradient `∂L/∂ε` via Slang `bwd_diff` → optimizer updates. This is the adjoint topology-optimization loop used to design compact silicon-photonic beam splitters, mode converters, and wavelength multiplexers, not just a rendered wave animation. The app's normalized 2D 40×40 TMz grid is a teaching/benchmark model, not a 3D foundry signoff solver.

- **60 FPS N-Body Galaxy** — `pixi run app-nbody` ([`apps/nbody.py`](apps/nbody.py))
- **60 FPS Gray-Scott Reaction-Diffusion** — `pixi run app-gray-scott` ([`apps/gray_scott.py`](apps/gray_scott.py)); live `(f, k, Du, Dv)` sliders, presets (Mitosis, Coral, Maze/Fingerprints, Solitons, Chaos), GPU colormaps, and seed buttons — `f`/`k` pick the reaction regime, `Du`/`Dv` set feature scale, substeps control speed, colormap is display-only, and seed buttons place new `V` nuclei
- **Live Maxwell FDTD Inverse Silicon Photonics** — `pixi run app-maxwell` ([`apps/maxwell_photonics.py`](apps/maxwell_photonics.py)); forward 60 FPS `Ez`/`|Ez|²` wave mode overlaid on the silicon mask (`λ`, `Δn`, steps/frame, phase) + live `bwd_diff` inverse-design mode with split wave/ε-or-gradient view, Optimize/Pause/Reset, learning rate, target split ratio, and binarization/filter strength
- **60 FPS Live Slang Studio** — `pixi run app-slang` ([`apps/slang_studio.py`](apps/slang_studio.py))
- **WRI Power Plants GPU EDA** — `pixi run app-eda` ([`apps/power_plants_eda.py`](apps/power_plants_eda.py))
- **60 FPS Live WRI Power Plant GPU Map** — `pixi run app-power-map` ([`apps/power_plants_map.py`](apps/power_plants_map.py)); all 34,936 plants rendered as additive GPU glow splats with a playable 1896–2020 timeline, min-capacity/fuel filters, uniform-vs-capacity marker sizing, color-by fuel/capacity/year/capacity-factor modes, region zoom, and CF > 100% anomaly rings
- **Zero-PyTorch Mini-Llama** — `pixi run app-llama` ([`apps/mini_llama.py`](apps/mini_llama.py)); load real HuggingFace Llama checkpoints with `MiniLlama.from_hf_llama_safetensors("path/to/hf_dir")` (F32/F16/BF16 `.safetensors`, zero PyTorch/transformers) and save pickle-free full checkpoints with `model.save_safetensors("ckpt.safetensors")` / `MiniLlama.load_safetensors("ckpt.safetensors")`
- **Parallel-Chain Bayesian HMC** — `pixi run app-hmc` ([`apps/bayesian_hmc.py`](apps/bayesian_hmc.py))

CI-tested headless scripts live in [`examples/`](examples/) (`quickstart.py`, `maxwell_photonics.py`, `eda_power_plants.py`, `mini_llama.py`).

<details>
<summary>Repository layout & environment variables</summary>

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so) + C++17 Slang bridge (libpahoe_slang.so)
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, nn/, domains/
├── python/pahoe/ # Runtime, Array API + DLPack, nn, arrow/, eda/, features/, mcmc, mini_llama, safetensors, torch_bridge
├── apps/         # 8 reactive marimo apps (runnable as scripts or web apps)
├── examples/     # CI-tested plain Python scripts
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # 79 pytest VVL tests (RADV, Blackwell, Lavapipe)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

Env vars: `PAHOE_VALIDATION=1` (VVL), `PAHOE_FORCE_STAGING=1` (force DMA staging on APUs), `PAHOE_REQUIRE_VULKAN=1` (fail instead of skip), `pahoe cache-clear` (clear SHA-256 SPIR-V cache).

</details>

# pahoehoe (`import pahoe`)

**The 1-dep (`numpy`) Vulkan + Slang GPU bridge for Python — stay in NumPy, SciPy, PyTorch, Polars, DuckDB, pandas, sklearn & ArviZ, and offload only the hot kernels that benefit from the GPU. Zero CUDA, zero LLVM, zero rewrite.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json`. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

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
| `pixi run app-llama` ([`apps/mini_llama.py`](apps/mini_llama.py)) — pure-Slang transformer with HuggingFace `.safetensors` & GGUF (Q4_0/Q8_0/F16 packed inference) loading and checkpointing. |

## Where `pahoehoe` sits — the 1-dep bridge

`pahoehoe` isn't a framework replacement — you don't need to keep your whole app on the GPU. Keep calling the Python libraries you already know and plug in a pure-Slang Vulkan kernel only where GPU speed or `bwd_diff()` autodiff pays off:

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg" alt="pahoehoe architecture" width="540" />
</p>

| Package you already use | Bridge in `pahoehoe` |
| --- | --- |
| **NumPy** | `__array_ufunc__` / `__array_function__` (`np.exp`, `np.fft.*`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, …), Array API 2023.12, DLPack |
| **SciPy** | `pahoe.scipy_objective` → `scipy.optimize.minimize` (`L-BFGS-B`), `pahoe.scipy_residuals` → `least_squares`, `pahoe.linear_operator` → `scipy.sparse.linalg` (`cg`, `gmres`, `eigsh`), `pahoe.ode_rhs` → `solve_ivp`, `pahoe.fft.scipy_backend()` → `scipy.fft` (plus `pahoe.minimize_slang` / `least_squares_slang` / `solve_ivp_slang` shortcuts) |
| **PyTorch** | `torch_slang_op` (`autograd.Function` via `bwd_diff`), drop-in `RMSNorm`/`LayerNorm`/`FusedAttention` modules & functional layers |
| **Polars / DuckDB / pandas / PyArrow** | Arrow C Data, Kleene nulls, `register_duckdb_udf`, `polars_expr`, `pandas_apply`, `eda` `.to_arrow()`/`.to_polars()`/`.to_pandas()` + `__arrow_c_stream__` |
| **scikit-learn** | Leakage-safe `FeaturePipeline` + standalone `fit`/`transform`/`get_params`/`set_params` (`pyarrow`/`polars`/`pandas`/`numpy`) |
| **ArviZ / PyMC** | Parallel-chain GPU HMC (`sample_hmc` & custom Slang `logp` via `sample_slang_hmc`) → `.to_arviz()` |
| **GeoArrow / GeoParquet / Lonboard** | `points_from_lon_lat`, `to_geoparquet`, `to_geopandas`, `to_lonboard_layer` |
| **HuggingFace** | Zero-dep `.safetensors` (F32/F16/BF16) + `MiniLlama.from_hf_llama_safetensors()` (GQA, tied embeddings); zero-dep GGUF v2/v3 parser/writer + `MiniLlama.from_gguf()` with packed Q4_0/Q8_0/F16 fused Slang dequant+matmul |

## Quickstart

```bash
pip install pahoehoe           # Portable Linux x86_64 wheel (manylinux_2_24+, only requires numpy + libvulkan1)
pahoe doctor --json            # End-to-end compile -> dispatch -> download check
```

The prebuilt `manylinux_2_24_x86_64` wheel bundles Slang `2026.24.2` and works out of the box on Ubuntu 20.04 / 22.04 / 24.04, Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS.

From source (with `pixi` toolchain):

```bash
pixi install && pixi run build && pixi run install-editable
pixi run test-vvl              # Full 96-test suite on GPU + Validation Layers (or: pixi run test-lavapipe)
pixi run bench                 # Writes benchmarks/results/<gpu>.json
```

```python
import numpy as np, pahoe

# The only pahoe-specific line: move data to Vulkan once.
x_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float32)
x = pahoe.asarray(x_np)

# Standard NumPy calls now dispatch to Slang kernels on the GPU.
e   = np.exp(x)                       # NEP-13 ufunc
s   = np.cumsum(x, axis=1)            # NEP-18 array function
idx = np.argsort(x, axis=1)
q   = np.quantile(x, 0.5, axis=1)
X   = np.fft.rfft2(x)                 # complex64 GPU FFT

np.testing.assert_allclose(s.to_numpy(), np.cumsum(x_np, axis=1), atol=2e-3)
```

```python
# Optional SciPy: SciPy owns the solver; Slang owns the hot evaluation.
import pahoe
from scipy.optimize import minimize

obj = pahoe.scipy_objective(loss_and_grad_gpu, shape=x0.shape)
res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, bounds=bounds)
```

See [`examples/quickstart.py`](examples/quickstart.py) for the runnable NumPy drop-in,
[`examples/scipy_quickstart.py`](examples/scipy_quickstart.py) for a minimal standard
`scipy.optimize.minimize` example, and
[`examples/scipy_lbfgs_photonics.py`](examples/scipy_lbfgs_photonics.py) for standard SciPy
`minimize` driving a Slang `[Differentiable]` FDTD adjoint.

## Plugin examples — stay in your existing Python tooling

Per-package runnable examples live in [`examples/plugins/`](examples/plugins/): NumPy, SciPy,
Xarray, Polars, DuckDB, PyArrow/GeoArrow, Rasterio/COG, pandas, PyTorch, scikit-learn
handoff/preprocessing, ArviZ, Jupyter/IPython, marimo, HuggingFace `.safetensors`, and GGUF/MiniLlama. See
[`examples/plugins/README.md`](examples/plugins/README.md) for the full guide and
[`examples/python_tooling.py`](examples/python_tooling.py) for the combined CI-tested demo.

## More Reactive marimo Apps & Examples

Every app in [`apps/`](apps/) is plain, git-diffable Python — run headless (`python apps/nbody.py`), edit (`marimo edit`), or serve as a web app (`marimo run`):

- **Power Plants EDA** (`pixi run app-eda`, [`apps/power_plants_eda.py`](apps/power_plants_eda.py)) — Polars/Parquet profiling, era drift (PSI), native capacity-factor audit, DuckDB SQL, and `pahoe.features` GPU preprocessing.
- **Live Slang Studio** (`pixi run app-slang`, [`apps/slang_studio.py`](apps/slang_studio.py)) — 60 FPS interactive shader editor with auto-reflected UI sliders and live SPIR-V hot-reload.

CI-tested headless scripts live in [`examples/`](examples/):

- **Existing-library drop-ins:** `quickstart.py` (plain NumPy ufuncs / `np.fft` / sort / scan / quantile), `scipy_quickstart.py` (standard `scipy.optimize.minimize` + Slang `bwd_diff`), `scipy_lbfgs_photonics.py` (SciPy L-BFGS-B + `pahoe.photonic_fdtd` + `pahoe.scipy_objective`), `eda_power_plants.py` (Polars/Parquet EDA, drift, capacity factor + DuckDB SQL).
- **Custom kernels (no pluggable Python/Vulkan library yet):** `maxwell_photonics.py` (Slang FDTD inverse design via `pahoe.photonic_fdtd`), `mini_llama.py` (pure-Slang Llama training). Pluggable alternatives exist for CUDA/ROCm/CPU (FDTDX/BeamZ/SlangPy for photonics kernels, PyTorch/HuggingFace/ExecuTorch or Hierarchos-Native for transformers), but none provide a zero-CUDA Vulkan backend — see [`examples/README.md`](examples/README.md).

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
├── tests/        # 96 pytest VVL tests (RADV, Blackwell, Lavapipe)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

Env vars: `PAHOE_VALIDATION=1` (VVL), `PAHOE_FORCE_STAGING=1` (force DMA staging on APUs), `PAHOE_REQUIRE_VULKAN=1` (fail instead of skip), `pahoe cache-clear` (clear SHA-256 SPIR-V cache).

</details>

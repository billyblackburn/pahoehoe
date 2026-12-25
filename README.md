# pahoehoe (`import pahoe`)

**The 1-dep (`numpy`) Vulkan + Slang GPU bridge for Python — stay in NumPy, SciPy, PyTorch, Polars, DuckDB, pandas, sklearn & ArviZ, and offload only the hot kernels that benefit from the GPU. Zero CUDA, zero LLVM, zero rewrite.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, zero-CUDA Lavapipe CI, and `pahoe doctor --json`. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

<p align="center">
  <a href="docs/assets/promo.mp4"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/promo_loop.gif?v=5" alt="Watch the 30-second pahoehoe GPU demo" width="640" /></a>
</p>
<p align="center">
  <a href="docs/assets/promo.mp4"><b>▶ Watch the 30-second demo</b></a> · <a href="docs/showcase.md">Showcase &amp; two tiny code examples</a>
</p>

| Gray-Scott Reaction-Diffusion (`2.05 GPix/s` on Steam Deck) |
| :---: |
| ![Gray-Scott Turing patterns](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/gray_scott.png) |
| `pixi run app-gray-scott` ([`apps/gray_scott.py`](apps/gray_scott.py)) — 60 FPS reaction-diffusion stencil ping-pong with live `(f, k)` phase sweeps & colormaps. |

| Tiled N-Body Galaxy Merger (`326.2 GInt/s` on RTX 5090 · `8,192` stars · GPU AA Starfield) |
| :---: |
| ![Tiled N-Body galaxy merger](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/nbody_galaxy.png) |
| `pixi run app-nbody` ([`apps/nbody.py`](apps/nbody.py)) — 60 FPS tiled $O(N^2)$ gravity + GPU AA starfield, live quarter-res bloom & ACES tonemapping. |

| WRI Global Power Plants (`34,936` real plants · GeoArrow + Vulkan Slang Capacity-Factor Audit) |
| :---: |
| ![WRI Global Power Plants (34,936 real plants) — GeoArrow + Vulkan Slang GPU Map](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/wri_power_plants_map.png) |
| `pixi run app-power-map` ([`apps/power_plants_map.py`](apps/power_plants_map.py)) — 60 FPS GPU glow map of 34,936 WRI plants with timeline, fuel/MW filters, zoom, and anomaly rings. |

| Parallel-Chain Bayesian HMC (`6.41M draws/s` on RTX 5090 · Slang `bwd_diff` + ArviZ) |
| :---: |
| ![Parallel-Chain Bayesian HMC on Vulkan — Linear Regression Uncertainty Fan and 2D Banana Posterior](https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/bayesian_hmc.png) |
| `pixi run app-hmc` ([`apps/bayesian_hmc.py`](apps/bayesian_hmc.py)) — parallel-chain GPU Hamiltonian Monte Carlo via Slang `bwd_diff` with ArviZ export. |

## Where `pahoehoe` sits — the 1-dep bridge

One horizontal Vulkan/Slang core, four conformance surfaces, and optional lazy verticals — not separate repos. `pahoehoe` isn't a framework replacement: stay in the Python libraries you already know and offload only the hot kernels where GPU speed or `bwd_diff()` autodiff pays off:

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg?v=3" alt="pahoehoe architecture" width="720" />
</p>

| Package you already use | Bridge in `pahoehoe` |
| --- | --- |
| **NumPy** | `__array_ufunc__` / `__array_function__` (`np.exp`, `np.fft.*`, `np.linalg.*`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted` including `sorter=`, `np.select`, `np.isin`, …), Array API 2023.12, `float64` math & calculus, DLPack |
| **SciPy** | SciPy 2.0 Array API (enabled by default): pass `pahoe.Array` directly to Array API-enabled `scipy.special`, `scipy.fft`, `scipy.linalg`, `scipy.ndimage`, `scipy.stats`, and `scipy.signal` functions and keep results on the GPU; plus `pahoe.scipy_objective` → `scipy.optimize.minimize` (`L-BFGS-B`), `pahoe.scipy_residuals` → `least_squares`, `pahoe.linear_operator` → `scipy.sparse.linalg` (`cg`, `gmres`, `eigsh`), `pahoe.ode_rhs` → `solve_ivp`, `pahoe.fft.scipy_backend()` → `scipy.fft` |
| **PyTorch** | `torch_slang_op` (`autograd.Function` via `bwd_diff`), drop-in `RMSNorm`/`LayerNorm`/`FusedAttention` modules & functional layers |
| **Polars / DuckDB / pandas / PyArrow** | Arrow C Data, Kleene nulls, `register_duckdb_udf`, `polars_expr`, `pandas_apply`, GeoArrow/GeoParquet; EDA stays in Polars/DuckDB over Parquet |
| **scikit-learn** | `pahoe.sklearn` GPU estimators (`StandardScaler`, `PCA`, `TruncatedSVD`, `LinearRegression`, `Ridge`, `LogisticRegression`, `GaussianMixture`, `DBSCAN`, `KMeans`, `NearestNeighbors`) + leakage-safe `FeaturePipeline` (`pyarrow`/`polars`/`pandas`/`numpy`) |
| **ArviZ / PyMC** | Parallel-chain GPU HMC (`sample_hmc` & custom Slang `logp` via `sample_slang_hmc`) → `.to_arviz()` |
| **GeoArrow / GeoParquet / Lonboard** | `points_from_lon_lat`, `to_geoparquet`, `to_geopandas`, `to_lonboard_layer` |
| **Checkpoint formats** | Zero-dep `.safetensors` (F32/F16/BF16) and GGUF v2/v3 reader/writer + Slang quantized dequant/matmul kernels; full model runtimes stay upstream (PyTorch/Transformers, llama.cpp, ExecuTorch) |

Architecture status, vertical matrix & roadmap TODOs: [`docs/standards/README.md`](docs/standards/README.md) · Per-surface docs: [`array-api.md`](docs/standards/array-api.md), [`dlpack.md`](docs/standards/dlpack.md), [`arrow-c-data.md`](docs/standards/arrow-c-data.md), [`numpy-protocol.md`](docs/standards/numpy-protocol.md).

## Quickstart

```bash
pip install pahoehoe           # Linux x86_64 + aarch64 wheels (requires numpy + Vulkan loader)
pahoe doctor --json            # End-to-end compile -> dispatch -> download check
```

Release builds publish `manylinux` wheels for **Linux x86_64 and aarch64** (including NVIDIA DGX Spark / GB10 on ARM64 with the NVIDIA Vulkan driver), both bundling only upstream Slang `2026.24.2` (`glibc-2.28` build) with zero extra Python or shared-library dependencies. Both architectures target the `manylinux_2_24` baseline (`manylinux_2_24_x86_64` / `manylinux_2_24_aarch64`), and the aarch64 wheel is validated on NVIDIA GB10 hardware. The runtime uses Vulkan 1.2+ and gates optional `shaderFloat64` / `shaderInt64` paths on device capabilities. `pixi.toml` and `pixi.lock` cover both `linux-64` and `linux-aarch64`.

From source (with `pixi` toolchain, on either x86_64 or aarch64):

```bash
pixi install && pixi run build && pixi run install-editable
pixi run pahoe doctor --list   # Confirm NVIDIA GB10 / Vulkan ICD on DGX Spark
pixi run test-vvl              # Full pytest suite on GPU + Validation Layers (or: pixi run test-lavapipe)
pixi run bench                 # Writes benchmarks/results/<gpu>.json
```

The prebuilt wheels work out of the box on SteamOS/Arch/Fedora and Ubuntu 20.04 / 22.04 / 24.04 / DGX OS on both x86_64 and aarch64; the `manylinux_2_24` baseline covers Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS.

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

See [`examples/quickstart.py`](examples/quickstart.py) for the runnable NumPy drop-in and
[`examples/scipy_quickstart.py`](examples/scipy_quickstart.py) for a minimal standard
`scipy.optimize.minimize` example.

## Plugin examples — stay in your existing Python tooling

Per-package runnable examples live in [`examples/plugins/`](examples/plugins/): NumPy, SciPy,
Xarray, Zarr, HDF5 (h5py), Dask, Polars, DuckDB, Narwhals, Ibis, DataFusion, Lance,
PyArrow/GeoArrow, Rasterio/COG, Pandas, scikit-learn, PyTorch, ArviZ, Jupyter/IPython, marimo,
HuggingFace `.safetensors`, Pillow, Krita plugin, scikit-image, soundfile, laspy, trimesh,
py-pde, and PyVista. See
[`examples/plugins/README.md`](examples/plugins/README.md) for the full guide and
[`examples/python_tooling.py`](examples/python_tooling.py) for the combined CI-tested demo.

## More Reactive marimo Apps & Examples

Every app in [`apps/`](apps/) is plain, git-diffable Python — run headless (`python apps/nbody.py`), edit (`marimo edit`), or serve as a web app (`marimo run`):

- **Live Slang Studio** (`pixi run app-slang`, [`apps/slang_studio.py`](apps/slang_studio.py)) — 60 FPS interactive shader editor with auto-reflected UI sliders and live SPIR-V hot-reload.

CI-tested headless scripts live in [`examples/`](examples/):

- **Existing-library drop-ins:** `quickstart.py` (plain NumPy ufuncs / `np.fft` / sort / scan / quantile), `scipy_quickstart.py` (standard `scipy.optimize.minimize` + Slang `bwd_diff`).

**Out of scope — leave domain runtimes and solvers upstream:** photonics FDTD/inverse design belongs to FDTDX/Tidy3D/Meep; Llama training/inference belongs to PyTorch/Transformers, llama.cpp, or ExecuTorch; EDA belongs to Polars/DuckDB over Parquet; custom shader tooling belongs to Slang/SlangPy. `pahoehoe` stays lean and bridge-first; remaining kernel workloads (`pahoe.mini_llama`, `pahoe.photonic_fdtd`, `pahoe.eda`) are internal reference tests/optional CLI helpers, not competing replacement APIs.

<details>
<summary>Repository layout & environment variables</summary>

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so) + C++17 Slang bridge (libpahoe_slang.so)
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, linalg/, sparse/, spatial/, random/, nn/, domains/
├── python/pahoe/ # Runtime, Array API + DLPack, linalg, sparse, spatial, random, sklearn, nn, arrow/, features/, safetensors, gguf, scipy_bridge, torch_bridge
├── apps/         # 5 reactive marimo apps (runnable as scripts or web apps)
├── examples/     # CI-tested plain Python scripts
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # 211 pytest VVL tests (RADV, Blackwell, Lavapipe)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

Env vars: `PAHOE_VALIDATION=1` (VVL), `PAHOE_FORCE_STAGING=1` (force DMA staging on APUs), `PAHOE_REQUIRE_VULKAN=1` (fail instead of skip), `PAHOE_TRACE=1` (stderr trace of dispatches and host transfers), `pahoe cache-clear` (clear SHA-256 SPIR-V cache). Use `device.stats()` / `device.reset_stats()` for dispatch and transfer counters, `device.memory_info()` / `device.memory_summary()` for live/pooled/peak VRAM accounting, and `with pahoe.advised("label") as report:` for lightweight profiling and hints. See [`examples/chunked_budget.py`](examples/chunked_budget.py) for VRAM-budgeted streaming.

</details>

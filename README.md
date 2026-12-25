# pahoehoe (`import pahoe`)

**The 1-dep (`numpy`) Vulkan + Slang GPU runtime for Python — one horizontal core, four conformance surfaces. Portable across AMD, NVIDIA, Intel & CPU Lavapipe.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, CPU Lavapipe CI, and `pahoe doctor --json`. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/hero.svg?v=3" alt="One pahoe.Array Vulkan buffer exposed through four standards-based conformance surfaces" width="480" />
</p>

## Four conformance surfaces, one core

One `pahoe.Array`, one buffer model, and one C11 Vulkan + Slang runtime — exposed through four standard interoperability surfaces so optional downstream libraries plug in lazily without separate repos.

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg?v=5" alt="pahoehoe architecture" width="480" />
</p>

| Surface | Entry point | Status | Spec |
| --- | --- | --- | --- |
| **Array API 2023.12** | `pahoe.array_api` | `1278 pass / 0 fail / 58 skip` | [`array-api.md`](docs/standards/array-api.md) |
| **DLPack** | `pahoe.dlpack` | `kDLVulkan` + `vkshare` (CPU default) | [`dlpack.md`](docs/standards/dlpack.md) |
| **Arrow C Data** | `pahoe.arrow` | Tested (`tests/conformance/arrow/`) | [`arrow-c-data.md`](docs/standards/arrow-c-data.md) |
| **NumPy NEP-13/18** | `__array_ufunc__` / `__array_function__` | Tested (`tests/conformance/numpy_protocol/`) | [`numpy-protocol.md`](docs/standards/numpy-protocol.md) |

<p align="center">
  <a href="docs/standards/README.md"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/roadmap.svg?v=4" alt="pahoehoe roadmap and conformance status" width="480" /></a>
</p>

Full vertical matrix & live checklist: [`docs/standards/README.md`](docs/standards/README.md) · Run repo checks: `pytest tests/conformance/`.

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

## Examples & reference demos

Runnable integration scripts grouped by conformance surface live in [`examples/plugins/README.md`](examples/plugins/README.md), with the combined CI-tested demo in [`examples/python_tooling.py`](examples/python_tooling.py). Visual and interactive reference apps (Gray-Scott, N-body, WRI power map, Bayesian HMC, Live Slang Studio) remain in [`apps/`](apps/) and [`docs/showcase.md`](docs/showcase.md) — intentionally off the hero page while the README stays focused on the four standards surfaces.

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

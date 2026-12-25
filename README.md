# pahoehoe (`import pahoe`)

**The 1-dep (`numpy`) Vulkan + Slang GPU runtime for Python — one horizontal core, four conformance surfaces. Portable across AMD, NVIDIA, Intel & CPU Lavapipe.**

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, CPU Lavapipe CI, and `pahoe doctor --json`. (See [AGENTS.md](AGENTS.md) & [llms.txt](llms.txt).)*

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/hero.svg?v=4" alt="One pahoe.Array Vulkan buffer exposed through four standards-based conformance surfaces" width="480" />
</p>

## Four conformance surfaces, one core

One `pahoe.Array`, one buffer model, and one C11 Vulkan + Slang runtime — exposed through four standard interoperability surfaces so optional downstream libraries plug in lazily without separate repos. **Each adapter uses only the surface(s) it needs — none requires all four.**

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg?v=5" alt="Three-layer pahoehoe architecture: optional lazy vertical adapters over four conformance surfaces (Array API, DLPack, Arrow C Data, NumPy NEP-13/18) and one Vulkan/Slang core runtime" width="480" />
</p>

| Surface | Entry point & status |
| --- | --- |
| [**Array API 2023.12**](docs/standards/array-api.md) | `pahoe.array_api` — `1278 pass / 0 fail / 58 skip` · SciPy 2.0rc1 verified |
| [**DLPack**](docs/standards/dlpack.md) | `pahoe.dlpack` — CPU default `(1, 0)` + zero-copy `kDLVulkan` (`vkshare`) |
| [**Arrow C Data**](docs/standards/arrow-c-data.md) | `pahoe.arrow` — Arrow capsules, Kleene nulls (`tests/conformance/arrow/`) |
| [**NumPy NEP-13/18**](docs/standards/numpy-protocol.md) | `__array_ufunc__` / `__array_function__` — GPU hot paths (`tests/conformance/numpy_protocol/`) |

Full surface matrix & live checklist: [`docs/standards/README.md`](docs/standards/README.md) · Run conformance tests: `pytest tests/conformance/`.

<details>
<summary>Roadmap &amp; conformance snapshot (6 / 12 done — expand visual)</summary>
<p align="center">
  <a href="docs/standards/README.md"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/roadmap.svg?v=5" alt="pahoehoe roadmap checklist: 6 of 12 done" width="480" /></a>
</p>
<p align="center"><a href="docs/standards/README.md">Open full P0–P2 checklist in docs/standards/README.md</a></p>
</details>

## Quickstart

**Requirements:** `Python >=3.10` · `Linux x86_64 or aarch64` · `Vulkan 1.2+ loader (libvulkan.so.1) & driver` · `numpy>=1.24` (the only Python dependency).

```bash
pip install pahoehoe           # Linux x86_64 + aarch64 wheels
pahoe doctor --json            # End-to-end compile -> dispatch -> download check
```

Published `v0.1.5` wheels are `pahoehoe-0.1.5-py3-none-manylinux_2_24_x86_64.whl` and `pahoehoe-0.1.5-py3-none-manylinux_2_24_aarch64.whl` (validated on AMD RADV, NVIDIA x86_64/GB10, Intel, and CPU Lavapipe). Both bundle upstream Slang `2026.24.2` (from the `glibc-2.28` release tarball, whose referenced glibc symbols stay within the `2.24` floor; `libpahoe.so` maxes out at `GLIBC_2.14`). There are no extra Python dependencies; only the system Vulkan loader (`libvulkan.so.1`) is required at runtime. Optional `shaderFloat64` / `shaderInt64` paths are gated on device capabilities. `pixi.toml` and `pixi.lock` cover both `linux-64` and `linux-aarch64`.

From source (with `pixi` toolchain, on either x86_64 or aarch64):

```bash
pixi install && pixi run build && pixi run install-editable
pixi run pahoe doctor --list   # Inspect available Vulkan ICDs / GPUs
pixi run test-vvl              # Full pytest suite on GPU + Validation Layers (or: pixi run test-lavapipe)
pixi run bench                 # Writes benchmarks/results/<gpu>.json
```

The `manylinux_2_24` wheels work out of the box on Ubuntu 20.04 / 22.04 / 24.04, DGX OS, Debian 10+, Rocky/RHEL 8+, Fedora, Arch, and SteamOS.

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
# Optional SciPy (pip install scipy): SciPy owns the solver; pahoehoe evaluates on Vulkan.
import numpy as np, pahoe
from scipy.optimize import minimize

target = pahoe.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float32)

def quadratic(x_gpu):
    d = x_gpu - target
    return (d * d).sum(), 2.0 * d

x0 = np.zeros(4, dtype=np.float64)
obj = pahoe.scipy_objective(quadratic, shape=x0.shape)
res = minimize(obj, x0, method="L-BFGS-B", jac=True)
np.testing.assert_allclose(res.x, target.to_numpy(), atol=1e-4)
```

See [`examples/quickstart.py`](examples/quickstart.py) for the runnable NumPy drop-in and [`examples/scipy_quickstart.py`](examples/scipy_quickstart.py) for a custom Slang `bwd_diff()` Rosenbrock example.

## Examples & reference demos

Runnable integration scripts grouped by conformance surface live in [`examples/plugins/README.md`](examples/plugins/README.md), with the combined CI-tested demo in [`examples/python_tooling.py`](examples/python_tooling.py). Interactive marimo reference apps (Gray-Scott, N-body, WRI power map, Bayesian HMC, Live Slang Studio) live in [`apps/`](apps/) and [`docs/showcase.md`](docs/showcase.md).

*Scope: `pahoehoe` stays a lean GPU kernel and interop bridge — full solvers, model training/inference runtimes, and dataframe engines stay upstream.*

<details>
<summary>Repository layout &amp; environment variables</summary>

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so + vendored vkshare) + C++17 Slang bridge
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, linalg/, sparse/, spatial/, random/, nn/, domains/
├── python/pahoe/ # Runtime, Array API + DLPack, linalg, sparse, spatial, random, sklearn, nn, arrow/, features/, safetensors, gguf, scipy_bridge, torch_bridge
├── apps/         # 5 reactive marimo apps (runnable as scripts or web apps)
├── examples/     # CI-tested plain Python scripts
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # Full pytest VVL suite (RADV, Blackwell, Lavapipe)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

**Environment variables & diagnostics:**
- `PAHOE_VALIDATION=1` — enable Vulkan Validation Layers (VVL).
- `PAHOE_FORCE_STAGING=1` — force DMA staging buffers on APUs / unified-memory devices.
- `PAHOE_REQUIRE_VULKAN=1` — fail tests instead of skipping when Vulkan is unavailable.
- `PAHOE_TRACE=1` — emit stderr traces of dispatches and host transfers.
- `pahoe cache-clear` — clear the SHA-256 SPIR-V shader cache.
- Diagnostics: `device.stats()` / `device.reset_stats()`, `device.memory_info()` / `device.memory_summary()`, and `with pahoe.advised("label") as report:`. See [`examples/chunked_budget.py`](examples/chunked_budget.py) for VRAM-budgeted streaming.

</details>

---

Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) · License: [MIT](LICENSE)

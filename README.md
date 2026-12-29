# pahoehoe (`import pahoe`)

[![CI](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml)
[![Array API](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml)
[![Release](https://img.shields.io/github/v/release/billyblackburn/pahoehoe)](https://github.com/billyblackburn/pahoehoe/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Python + Slang GPU runtime (`numpy` + system `libvulkan`) with provable ecosystem conformance: Apache Arrow, DLPack, Array API, and NumPy.**

Portable across Vulkan 1.2+ GPUs on Linux `x86_64` and `aarch64`; verified on AMD RADV (RDNA 2 &amp; RDNA 4), NVIDIA, Intel Arc, and CPU Lavapipe (see [Verified hardware](benchmarks/README.md#verified-hardware)).

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/hero.svg?v=16" alt="pahoehoe core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop, supporting four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL)" width="480" />
</p>

## See it in action

Upload once with `pahoe.asarray()`. Standard `np.*` calls run on Vulkan and stay on the GPU until `.to_numpy()`.

```python
import numpy as np
import pahoe

x_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float32)
x = pahoe.asarray(x_np)               # upload to Vulkan once

e   = np.exp(x)                       # NEP-13 ufunc on GPU
s   = np.cumsum(x, axis=1)            # NEP-18 array function on GPU
idx = np.argsort(x, axis=1)
q   = np.quantile(x, 0.5, axis=1)
X   = np.fft.rfft2(x)                 # complex64 GPU FFT

np.testing.assert_allclose(s.to_numpy(), np.cumsum(x_np, axis=1), atol=2e-3)
```

Each call compiles to a pure Slang compute shader — e.g. `np.exp(x)` (`pahoe.show(k_exp)`):

```slang
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void exp_f32(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = exp(x[tid.x]);
}
```

```text
╭─ Kernel · exp_f32 ───────────────────────────────╮
├─ Execution ──────────────────────────────────────┤
│ threadgroup : (64, 1, 1)                         │
│ device      : AMD Custom GPU 0405 (RADV VANGOGH) │
│ spirv       : 1184 B in 240.7 ms                 │
├─ Buffers ────────────────────────────────────────┤
│ [0] ro      : x                                  │
│ [1] rw      : out                                │
├─ Push constants ─────────────────────────────────┤
│ n           : uint32 (auto)                      │
│ total       : 4 B                                │
╰──────────────────────────────────────────────────╯
```

## Install

Requires **Python ≥ 3.10**, **Linux `x86_64` or `aarch64`**, a **Vulkan 1.2+ driver** (`libvulkan.so.1`), and **`numpy>=1.24`**.

```bash
pip install pahoehoe           # prebuilt Linux x86_64 + aarch64 wheels (bundles Slang)
pahoe doctor --json            # end-to-end compile -> dispatch -> download health check
```

<details>
<summary>Wheel compatibility &amp; building from source (<code>pixi</code>)</summary>

Published `v0.5.0` wheels (`pahoehoe-0.5.0-py3-none-manylinux_2_24_x86_64.whl` and `pahoehoe-0.5.0-py3-none-manylinux_2_24_aarch64.whl`) target the `manylinux_2_24` floor (Ubuntu 20.04+/Debian 10+ baseline, SteamOS, Fedora, Arch, DGX OS). See [Verified hardware](benchmarks/README.md#verified-hardware) for exact GPUs and evidence.

- Bundles upstream Slang `2026.24.2` (referenced glibc symbols stay within the `manylinux_2_24` floor; `libpahoe.so` maxes out at `GLIBC_2.14`).
- No extra Python dependencies; only the system Vulkan loader (`libvulkan.so.1`) is required at runtime.
- Optional `shaderFloat64` / `shaderInt64` paths gate cleanly on device capabilities.

Build and test from source on `linux-64` or `linux-aarch64`:

```bash
pixi install && pixi run build && pixi run install-editable
pixi run pahoe doctor --list   # inspect available Vulkan ICDs / GPUs
pixi run test-vvl              # full pytest suite on GPU + Validation Layers (or: pixi run test-lavapipe)
pixi run bench                 # writes benchmarks/results/<gpu>.json
```

</details>

## Why `pahoehoe`?

- **Familiar syntax.** Standard `np.*` and Array API calls dispatch to Slang kernels via NumPy protocols.
- **GPU-resident by default.** Intermediates stay on device until `.to_numpy()` or `.to_device()`.
- **Explicit ownership.** One `pahoe.Device` per array; mismatched devices fail loudly.
- **Honest fallbacks.** Unported ops stage via NumPy, return on the same device, and log in `device.stats()`.
- **Self-describing kernels.** Strict Vulkan ABI, runtime reflection (`pahoe.show()`), and SHA-256 SPIR-V cache.

> *Built for humans and coding agents — [AGENTS.md](AGENTS.md) · [llms.txt](llms.txt) · [Programming Model & Runtime Contract](docs/standards/pahoe-programming-model.md).*

## Core primitives, four open standards

One C11 Vulkan + Slang runtime — with vendored `vkinterop` as internal plumbing — exposes two sibling core primitives: `pahoe.Array` (`VkBuffer` tensors) and [`pahoe.Image`](docs/design/pahoe-image.md) (`VkImage` 2D / NV12 images & samplers).

| Standard | Entry point & status |
| --- | --- |
| [**Array API 2025.12**](docs/standards/array-api.md) | `pahoe.array_api` — `1496 pass / 0 fail / 5 skip` · SciPy 2.0rc1 verified |
| [**DLPack**](docs/standards/dlpack.md) | `pahoe.dlpack` — CPU default `(1, 0)` + zero-copy `kDLVulkan` (`vkinterop` v0.3.0) |
| [**Arrow C Data**](docs/standards/arrow-c-data.md) | `pahoe.arrow` — Arrow capsules, Kleene nulls (`tests/conformance/arrow/`) |
| [**NumPy NEP-13/18**](docs/standards/numpy-protocol.md) | `__array_ufunc__` / `__array_function__` — GPU hot paths (`tests/conformance/numpy_protocol/`) |

- **Core 2D primitive:** [`pahoe.Image`](docs/design/pahoe-image.md) — `DMA_BUF`/`OPAQUE_FD` 2D & NV12 images, Slang image/sampler kernels, GPU color/resize conversions, and [FFmpeg · GStreamer · Wayland · EGL](examples/integrations/m3_video_display.md).
- **Optional lazy plugins:** [NetworkX](examples/integrations/networkx_backend_example.py) (`backend="pahoe"`), [Zarr v3 codecs](examples/integrations/zarr_example.py), and [Awkward Array 2.x](examples/integrations/awkward_example.py).

Full matrix & 3-layer diagram: [`docs/standards/README.md`](docs/standards/README.md) · Run conformance tests: `pytest tests/conformance/`.

<details>
<summary>Roadmap &amp; conformance snapshot (11 / 11 done — expand visual)</summary>
<p align="center">
  <a href="docs/standards/README.md"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/roadmap.svg?v=15" alt="pahoehoe roadmap checklist: 11 of 11 done, pahoe.Image core primitive M0-M3 plus lazy plugins (NetworkX, Zarr v3 GPU codecs, Awkward 2.x) shipped" width="480" /></a>
</p>
<p align="center"><a href="docs/standards/README.md">Open full P0–P2 checklist in docs/standards/README.md</a></p>
</details>

## Write a custom Slang kernel

`pahoe.slang_kernel(...)` compiles pure Slang to a reflected, disk-cached `pahoe.Kernel` (in-process Slang with `slangc` fallback):

```python
kern = pahoe.slang_kernel(
    r"""
    [[vk::binding(0, 0)]] StructuredBuffer<float> x;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
    struct Params { uint n; float scale; };
    [[vk::push_constant]] ConstantBuffer<Params> pc;

    [shader("compute")] [numthreads(64, 1, 1)]
    void scale_kernel(uint3 tid : SV_DispatchThreadID) {
        if (tid.x >= pc.n) return;
        out_buf[tid.x] = x[tid.x] * pc.scale;
    }
    """,
    entry="scale_kernel",
)
kern(x=x, out_buf=out, scale=1.75)   # grid and n inferred from out's shape
pahoe.show(kern)
```

`pahoe.elementwise(...)` is a shorthand over the same API — see [`shaders/README.md`](shaders/README.md) for `module=`, `buffers=`, and raw `push=<bytes>`:

```python
import pahoe

with pahoe.use_device(0):
    kern = pahoe.elementwise(
        "a * x + sin(y)",
        inputs=("x", "y"),
        params={"a": "float"},
        entry="saxpy_sin",
    )
    pahoe.show(kern)
    kern(x=x, y=y, out=out, a=1.75)
```

<details>
<summary>Generated pure Slang (<code>print(kern.slang_source)</code>)</summary>

```slang
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> y;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out;

struct Params {
    uint n;
    float a;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;

float _expr(float x, float y, float a) {
    return (a * x + sin(y));
}

[shader("compute")] [numthreads(64, 1, 1)]
void saxpy_sin(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    out[i] = _expr(x[i], y[i], pc.a);
}
```

</details>

```text
╭─ Kernel · saxpy_sin ─────────────────────────────╮
├─ Execution ──────────────────────────────────────┤
│ threadgroup : (64, 1, 1)                         │
│ device      : AMD Custom GPU 0405 (RADV VANGOGH) │
│ spirv       : 1572 B in 15.0 ms                  │
├─ Buffers ────────────────────────────────────────┤
│ [0] ro      : x                                  │
│ [1] ro      : y                                  │
│ [2] rw      : out                                │
├─ Push constants ─────────────────────────────────┤
│ n           : uint32 (auto)                      │
│ a           : float32                            │
│ total       : 8 B                                │
╰──────────────────────────────────────────────────╯
```

## Drop into SciPy

SciPy keeps ownership of the optimizer; `pahoehoe` evaluates objectives and gradients on Vulkan.

```python
import numpy as np
import pahoe
from scipy.optimize import minimize

target = pahoe.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float32)

def quadratic(x_gpu):
    d = x_gpu - target
    return (d * d).sum(), 2.0 * d

x0 = np.zeros(4, dtype=np.float64)
res = minimize(pahoe.scipy_objective(quadratic, shape=x0.shape), x0, method="L-BFGS-B", jac=True)
np.testing.assert_allclose(res.x, target.to_numpy(), atol=1e-4)
```

Or fuse that exact quadratic objective and its reverse-mode gradient in one pure Slang kernel with `[Differentiable]` and `bwd_diff()` (`pahoe.show(k_quad)`):

```slang
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> target;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> loss;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> grad;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[Differentiable]
float quad_term(float xi, no_diff float ti) {
    float d = xi - ti;
    return d * d;
}

[shader("compute")] [numthreads(64, 1, 1)]
void quadratic_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    loss[i] = quad_term(x[i], target[i]);
    var dx = diffPair(x[i]);
    bwd_diff(quad_term)(dx, target[i], 1.0f);
    grad[i] = dx.d;
}
```

```text
╭─ Kernel · quadratic_bwd ─────────────────────────╮
├─ Execution ──────────────────────────────────────┤
│ threadgroup : (64, 1, 1)                         │
│ device      : AMD Custom GPU 0405 (RADV VANGOGH) │
│ spirv       : 2716 B in 18.1 ms                  │
├─ Buffers ────────────────────────────────────────┤
│ [0] ro      : x                                  │
│ [1] ro      : target                             │
│ [2] rw      : loss                               │
│ [3] rw      : grad                               │
├─ Push constants ─────────────────────────────────┤
│ n           : uint32 (auto)                      │
│ total       : 4 B                                │
╰──────────────────────────────────────────────────╯
```

See [`examples/quickstart.py`](examples/quickstart.py) for the runnable NumPy drop-in and [`examples/scipy_quickstart.py`](examples/scipy_quickstart.py) for reverse-mode Slang `bwd_diff()` optimization.

## Explore more

- **Integrations & zero-copy interop (51 tools):** [`examples/integrations/README.md`](examples/integrations/README.md) · [All-in-One 5-Stage Interop Showcase](examples/integrations/all_in_one_interop_showcase.py) · [Broader ecosystem guide](examples/integrations/ecosystem_guide.md)
- **2D images, video & display (`pahoe.Image`):** [`docs/design/pahoe-image.md`](docs/design/pahoe-image.md) · [FFmpeg / GStreamer / Wayland / EGL guide](examples/integrations/m3_video_display.md)
- **Native SDKs (C11, C++20, Rust) & PyTorch autograd:** [`csrc/README.md`](csrc/README.md) · [`examples/c/`](examples/c/README.md) · [`examples/cpp/`](examples/cpp/README.md) · [`examples/rust/`](examples/rust/README.md) · [`torch_slang_autograd_example.py`](examples/integrations/torch_slang_autograd_example.py)
- **Plain-Python interactive apps:** [`apps/README.md`](apps/README.md) · [`docs/showcase.md`](docs/showcase.md) (headless `--out` or live `--serve`, no notebook runtime)
- **Benchmarks, verified hardware & Slang watchlist:** [`benchmarks/README.md`](benchmarks/README.md) · [`docs/slang-ecosystem.md`](docs/slang-ecosystem.md)

*Scope: `pahoehoe` stays a lean GPU kernel and interop bridge — full solvers, training/inference frameworks, and dataframe engines stay upstream.*

<details>
<summary>Repository layout &amp; environment variables</summary>

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so + vendored vkinterop) + C++17 Slang bridge
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, linalg/, sparse/, spatial/, random/, nn/, domains/
├── python/pahoe/ # Runtime, Array API + DLPack, linalg, sparse, spatial, random, sklearn, nn, arrow/, features/, safetensors, gguf, scipy_bridge
├── apps/         # 6 plain-Python conformance-surface apps + showcase/ (N-body, Gray-Scott, power map, HMC, Slang Studio)
├── examples/     # CI-tested plain Python scripts and integration guides
├── docs/         # Standards, design notes, showcase, Slang ecosystem watchlist, assets
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # Full pytest VVL suite (RADV + Lavapipe CI; NVIDIA history in benchmarks/CHANGELOG)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

Subfolder guides: [`shaders/README.md`](shaders/README.md) · [`csrc/README.md`](csrc/README.md) ·
[`tests/README.md`](tests/README.md) · [`benchmarks/README.md`](benchmarks/README.md) ·
[`apps/README.md`](apps/README.md) · [`scripts/README.md`](scripts/README.md) ·
[`examples/c/README.md`](examples/c/README.md) · [`examples/cpp/README.md`](examples/cpp/README.md) ·
[`examples/rust/README.md`](examples/rust/README.md)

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

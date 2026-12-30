# pahoehoe (`import pahoe`)

[![CI](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml)
[![Array API](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml)
[![Release](https://img.shields.io/github/v/release/billyblackburn/pahoehoe)](https://github.com/billyblackburn/pahoehoe/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Python + Slang GPU runtime (`numpy` + system `libvulkan`) with provable ecosystem conformance: Apache Arrow, DLPack, Array API, and NumPy.**

Portable across Vulkan 1.2+ GPUs on Linux `x86_64` and `aarch64`; verified on AMD RADV (RDNA 2 &amp; RDNA 4), NVIDIA, Intel Arc, and CPU Lavapipe (see [Verified hardware](benchmarks/README.md#verified-hardware)).

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/hero.svg?v=17" alt="pahoehoe core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop, supporting four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL)" width="480" />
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

Requires **Python ≥ 3.10**, **Linux `x86_64` or `aarch64`** *(Linux-only; Windows/macOS out of scope)*, a **Vulkan 1.2+ driver** (`libvulkan.so.1`), and **`numpy>=1.24`**.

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

## Why this shape?

**pahoehoe is the GPU compute and external-memory bridge for the Linux Python stack.** Python is the control plane, Slang/Vulkan is the compute plane, NumPy is the contract — not a framework. It doesn’t replace your libraries; it lets them use the GPU driver your Linux system already ships.

- **Linux + Vulkan, RADV primary.** Linux already has Python and `libvulkan`; on AMD systems Mesa/RADV ships with the OS (Steam Deck/SteamOS, Linux desktops), so there is no CUDA toolkit or vendor SDK to install. RADV is the reference target; the same wheel runs on Intel ANV, NVIDIA drivers, and CPU Lavapipe. Windows and macOS are out of scope.
- **Python as thin orchestrator, `numpy` as the only contract.** Hot loops compile to Slang/SPIR-V; Python handles arrays, orchestration, glue, and existing libraries. `numpy` is the universal array/semantics contract on this stack; everything else is opt-in/lazy or reached through a standard protocol — no CUDA/ROCm/LLVM stack in the core wheel.
- **Standards are the ports.** Array API 2025.12 + NumPy NEP-13/18 let existing array code and libraries target `pahoe.Array`; DLPack moves tensors to/from framework and GPU memory; Arrow C Data meets columnar engines at zero-copy boundaries; `pahoe.Image` DMA-BUF/DRM sync meets FFmpeg, GStreamer, OBS, Wayland, and EGL. Without conformance it would be another GPU array silo; conformance tests make the claim falsifiable.
- **Familiar syntax, explicit ownership, honest fallbacks.** Standard `np.*` / Array API calls dispatch to Slang kernels; one `pahoe.Device` per array; unported ops stage via NumPy, stay on the same device, and show up in `device.stats()`; `pahoe.show(kern)` reflects the actual ABI and SHA-256 SPIR-V cache.

### How it differs

| Project | Primary shape | Where pahoehoe differs |
| --- | --- | --- |
| **CuPy** | NumPy-compatible array library on CUDA/ROCm | Vendor-GPU/toolkit-first; pahoehoe is a Vulkan/Linux bridge with Array API / NEP-13/18 plus Arrow and media DMA-BUF handoff |
| **JAX / PyTorch** | Full array/ML frameworks and compilers | You opt into their runtime and large dependency stack; pahoehoe stays thin and lets upstream libraries own the framework while offloading kernels and handoffs |
| **Numba / Triton** | JIT/DSL kernel compilers | Triton is CUDA/ROCm-focused; Numba spans CPU/CUDA with its own JIT; pahoehoe ships a prebuilt Slang/Vulkan runtime with standard array, data, and media interfaces |
| **wgpu-py / raw Vulkan bindings** | Low-level GPU API access | They expose the API; pahoehoe supplies NumPy/Array API semantics, DLPack/Arrow bridges, and `pahoe.Image` external-memory plumbing |
| **Taichi** | Embedded DSL with its own compiler/runtime | DSL-centric; pahoehoe is standards-first and drop-in for existing Python libraries |

> *Built for humans and coding agents — [AGENTS.md](AGENTS.md) · [llms.txt](llms.txt) · [Programming Model & Runtime Contract](docs/standards/pahoe-programming-model.md).*

## Performance snapshot (GPU vs CPU NumPy)

Median GPU-resident timings (speedup vs CPU NumPy) from checked-in [`benchmarks/results/`](benchmarks/results/):

| Workload | Steam Deck (RDNA 2) | AMD R9700 (RDNA 4) | Intel Arc Pro B70 | NVIDIA RTX 5090 |
| --- | ---: | ---: | ---: | ---: |
| `axpby_silu_1M` (`1M` f32) | 0.32 ms (**25×**) | 0.12 ms (**13×**) | 0.11 ms (**42×**) | 0.04 ms (**65×**) |
| `matmul_2048` (`2048²` f32) | 24.5 ms (**2.8×**) | 2.46 ms (**18×**) | 2.24 ms (**13×**) | 0.53 ms (**33×**) |
| `fused_attention_4h_256x64` | 1.08 ms (**8.6×**) | 0.26 ms (**16×**) | 1.06 ms (**3.3×**) | 0.12 ms (**12×**) |

*Breakeven caveat:* each flushed dispatch+sync adds ~0.05–0.3 ms overhead — tiny arrays (< ~10k elements) or single-op upload→compute→download roundtrips are faster in CPU NumPy. Full reports & methodology: [`benchmarks/README.md`](benchmarks/README.md).

## Core primitives, four open standards

One C11 Vulkan + Slang runtime — with vendored `vkinterop` as internal plumbing — exposes two sibling core primitives: `pahoe.Array` (`VkBuffer` tensors) and [`pahoe.Image`](docs/design/pahoe-image.md) (`VkImage` 2D / NV12 images & samplers).

| Standard | Entry point & status |
| --- | --- |
| [**Array API 2025.12**](docs/standards/array-api.md) | `pahoe.array_api` — `1496 pass / 0 fail / 5 skip` · SciPy 2.0rc1 verified |
| [**DLPack**](docs/standards/dlpack.md) | `pahoe.dlpack` — CPU default `(1, 0)` + zero-copy `kDLVulkan` (`vkinterop` v0.3.0) |
| [**Arrow C Data**](docs/standards/arrow-c-data.md) | `pahoe.arrow` — Arrow capsules, Kleene nulls (`tests/conformance/arrow/`) |
| [**NumPy NEP-13/18**](docs/standards/numpy-protocol.md) | `__array_ufunc__` / `__array_function__` — GPU hot paths (`tests/conformance/numpy_protocol/`) |

- **Core 2D primitive:** [`pahoe.Image`](docs/design/pahoe-image.md) — `DMA_BUF`/`OPAQUE_FD` 2D & NV12 images, Slang image/sampler kernels, GPU color/resize conversions, and [FFmpeg · GStreamer · Wayland · EGL](examples/integrations/media/m3_video_display.md).
- **Optional lazy plugins:** [NetworkX](examples/integrations/plugins/networkx_backend_example.py) (`backend="pahoe"`), [Zarr v3 codecs](examples/integrations/plugins/zarr_example.py), and [Awkward Array 2.x](examples/integrations/plugins/awkward_example.py).

Full matrix & 3-layer diagram: [`docs/standards/README.md`](docs/standards/README.md) · Stability & module scope: [`docs/README.md#api-stability--module-scope`](docs/README.md#api-stability--module-scope) · Tests: `pytest tests/conformance/`.

<details>
<summary>Roadmap &amp; conformance snapshot (11 / 11 done — expand visual)</summary>
<p align="center">
  <a href="docs/standards/README.md"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/roadmap.svg?v=15" alt="pahoehoe roadmap checklist: 11 of 11 done, pahoe.Image core primitive M0-M3 plus lazy plugins (NetworkX, Zarr v3 GPU codecs, Awkward 2.x) shipped" width="480" /></a>
</p>
<p align="center"><a href="docs/standards/README.md">Open full P0–P2 checklist in docs/standards/README.md</a></p>
</details>

## Write a custom Slang kernel

`pahoe.slang_kernel(...)` compiles pure Slang to a reflected, disk-cached `pahoe.Kernel` (in-process Slang with `slangc` fallback). Keep the shader in its own `.slang` file so editors and GitHub highlight it as Slang, and pass its source to `slang_kernel`:

```slang
// shaders/examples/scale.slang
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void scale_kernel(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.n) return;
    out_buf[tid.x] = x[tid.x] * pc.scale;
}
```

```python
from pathlib import Path
import pahoe

source = Path("shaders/examples/scale.slang").read_text()
kern = pahoe.slang_kernel(source, entry="scale_kernel")
kern(x=x, out_buf=out, scale=1.75)   # grid and n inferred from out's shape
pahoe.show(kern)
```

*(Inline raw-string shaders still work; a separate `.slang` file avoids Python string-blob highlighting and keeps shader tooling/LSP happy.)*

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

**Flagship paths**
- **NumPy & Array API:** [`examples/quickstart.py`](examples/quickstart.py) · [`numpy_gpu_demo.py`](examples/integrations/numpy/numpy_gpu_demo.py) (NumPy API → `pahoe.Array` → Slang → OBS)
- **SciPy & scikit-learn:** [`examples/scipy_quickstart.py`](examples/scipy_quickstart.py) · [`sklearn_array_api_example.py`](examples/integrations/array_api/sklearn_array_api_example.py) (native `array_api_dispatch=True`)
- **Arrow & data engines:** [`pyarrow_example.py`](examples/integrations/arrow/pyarrow_example.py) · [`polars_example.py`](examples/integrations/arrow/polars_example.py) · [`duckdb_example.py`](examples/integrations/arrow/duckdb_example.py)
- **PyTorch & Slang autograd:** [`torch_slang_autograd_example.py`](examples/integrations/dlpack/torch_slang_autograd_example.py)
- **2D images, media & zero-copy interop:** [`docs/design/pahoe-image.md`](docs/design/pahoe-image.md) · [`m3_video_display.md`](examples/integrations/media/m3_video_display.md) · [`all_in_one_interop_showcase.py`](examples/integrations/dlpack/all_in_one_interop_showcase.py) · sister repos [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop) / [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe)

**Reference**
- **Full integration catalogue (by surface):** [`examples/integrations/README.md`](examples/integrations/README.md) · [`ecosystem_guide.md`](examples/integrations/ecosystem_guide.md)
- **Docs, repo layout & env vars:** [`docs/README.md`](docs/README.md) · [`docs/standards/README.md`](docs/standards/README.md) · [`benchmarks/README.md`](benchmarks/README.md)
- **Native SDKs & apps:** [`csrc/README.md`](csrc/README.md) (C11 / C++20 / [Rust](examples/rust/README.md)) · [`apps/README.md`](apps/README.md)

*Scope: `pahoehoe` stays a lean GPU kernel and interop bridge — full solvers, training/inference frameworks, and dataframe engines stay upstream.*

---

[Docs & Repo Layout](docs/README.md) · [Contributing](CONTRIBUTING.md) · [License: MIT](LICENSE)

# pahoehoe (`import pahoe`)

[![CI](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml)
[![Array API](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml)
[![Release](https://img.shields.io/github/v/release/billyblackburn/pahoehoe)](https://github.com/billyblackburn/pahoehoe/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Python + Slang GPU runtime (`numpy` + system `libvulkan`) with provable ecosystem conformance: Apache Arrow, DLPack, Array API, and NumPy.**

Portable across Vulkan 1.2+ GPUs on Linux `x86_64` and `aarch64`; verified on AMD RADV (RDNA 2 &amp; RDNA 4), NVIDIA, Intel Arc, and CPU Lavapipe (see [Verified hardware](#verified-hardware)).

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/hero.svg?v=15" alt="pahoehoe core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop, supporting four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL)" width="480" />
</p>

## See it in action

Upload once with `pahoe.asarray()`. Every standard `np.*` call in between runs on Vulkan and keeps its result on the GPU until you explicitly call `.to_numpy()`.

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

Under the hood, each NumPy call runs a pure Slang kernel — for example, `np.exp(x)` compiles to a Vulkan compute shader like this (`pahoe.show(k_exp)`):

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

### Verified hardware

This table only lists hardware with runs recorded in this repo or CI (updated 2026-12-29). Priority follows the market we actually need to serve: **NVIDIA** (largest discrete-GPU/AI install base), **AMD RADV** (Steam Deck RDNA 2 + discrete RDNA 4), **Intel Arc / Battlemage (ANV)**, and **CPU Mesa Lavapipe** (universal CI). AMD RDNA 3 and other Vulkan 1.2+ GPUs are valid targets of the portable Vulkan path but are **not yet hardware-verified here**.

| Hardware | Status | Evidence in repo |
| --- | --- | --- |
| **AMD RADV — Steam Deck** (AMD Custom GPU 0405 / VANGOGH, RDNA2, Mesa 26.2.8) | **Verified** (primary dev device) | Full non-conformance + conformance suites under VVL, M0–M3 image/DLPack/EGL/video demos, [`benchmarks/results/amd_custom_gpu_0405_radv_vangogh.json`](benchmarks/results/amd_custom_gpu_0405_radv_vangogh.json) |
| **CPU — Mesa Lavapipe** (`x86_64` CI + local) | **Verified** | `test-lavapipe` + VVL in `.github/workflows/ci.yml` and `array-api.yml`; official Array API 2025.12 `1496 passed / 0 failed / 5 skipped`; clean-venv wheel smoke in `release.yml` |
| **NVIDIA — GeForce RTX 5090 (Blackwell)** and **GB10** (`aarch64`, unified memory) | **Verified on earlier milestones** | [`benchmarks/results/nvidia_geforce_rtx_5090.json`](benchmarks/results/nvidia_geforce_rtx_5090.json), [`benchmarks/results/nvidia_gb10.json`](benchmarks/results/nvidia_gb10.json), and earlier VVL validation notes in [`CHANGELOG.md`](CHANGELOG.md); CUDA interop example verified on RTX 3070. Not rerun on the latest M2/M3 image/app changes as of 2026-12-28. |
| **Intel Arc Pro B70** (Intel Graphics BMG-G31 / Battlemage, Mesa 25.2.8 ANV, Vulkan 1.4.318, subgroup 32, discrete staging) | **Verified** | Official Array API 2025.12 suite `1496 passed / 0 failed / 5 skipped`, full conformance (`222 passed, 1 skipped`) and non-conformance (`305 passed, 22 skipped`) suites with VVL 1.4.363 and **0 VUID errors**; C SDK build/install/CMake + pkg-config consumer test; [`benchmarks/results/intel_r_graphics_bmg_g31.json`](benchmarks/results/intel_r_graphics_bmg_g31.json); `pahoe.Image` DRM-modifier/DMA-BUF NV12 + RGBA8, `kDLVulkan`/DLPack, image/sampler kernels and GPU conversion suites (32 image tests passed); in-process Slang `pahoe doctor` OK; Vulkan ↔ EGL/OpenGL (`OPAQUE_FD`/`SYNC_FD`) and DMA_BUF bidirectional demos verified on Intel ANV ↔ Intel GL |
| **AMD RADV — Radeon AI PRO R9700** (RDNA 4 / `gfx1201`, 32 GB, Mesa 25.2.8, Vulkan 1.4.318, subgroup 64, discrete staging) | **Verified** | Full non-conformance (`330 passed, 18 skipped, 0 failed`) and conformance (`222 passed, 1 skipped, 0 failed`) suites under VVL 1.4.363 with **0 VUID errors**; `pahoe.Image` / `egl_dmabuf_sync_fd` / `vulkan_compute_to_egl_texture` / `cross_process_ipc` demos; `vkinterop` 9/9 + ROCm 7.2.4 HIP zero-copy `OPAQUE_FD` buffer interop (host-fence sync); [`benchmarks/results/amd_radeon_ai_pro_r9700_radv_gfx1201.json`](benchmarks/results/amd_radeon_ai_pro_r9700_radv_gfx1201.json) |
| **AMD RDNA 3**, other Vulkan 1.2+ GPUs | **Not yet hardware-verified** | No test/benchmark runs recorded in this repo yet |

**Cross-API interop evidence is vendor-scoped too:** Vulkan ↔ CUDA was verified on NVIDIA (RTX 3070, per `CHANGELOG.md`); Vulkan ↔ ROCm/HIP (`OPAQUE_FD` zero-copy buffer via `vkinterop` with PCI BDF match and host-fence sync on Linux ROCm 7.2.4) was verified on AMD Radeon AI PRO R9700 (`gfx1201`); Vulkan ↔ EGL/OpenGL via DMA-BUF/`OPAQUE_FD`/`SYNC_FD` was verified on AMD RADV ↔ `radeonsi` (Steam Deck RDNA 2 and R9700 RDNA 4) and on Intel Arc (ANV ↔ Intel GL, including DMA_BUF export and bidirectional buffer sharing); `kDLVulkan`/DLPack and FFmpeg/GStreamer NV12 demos were verified on RADV (with non-DRM/raw paths on Lavapipe; FFmpeg/GStreamer CLI demos skipped on the Intel host because those tools were not installed).

<details>
<summary>Wheel compatibility &amp; building from source (<code>pixi</code>)</summary>

Published `v0.5.0` wheels (`pahoehoe-0.5.0-py3-none-manylinux_2_24_x86_64.whl` and `pahoehoe-0.5.0-py3-none-manylinux_2_24_aarch64.whl`) target the `manylinux_2_24` floor (Ubuntu 20.04+/Debian 10+ baseline, SteamOS, Fedora, Arch, DGX OS). See [Verified hardware](#verified-hardware) above for the exact GPUs and evidence recorded in this repo.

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

- **Familiar syntax, real GPU dispatch.** Ordinary `np.*` and Array API calls route to Slang compute kernels through NumPy's official protocols.
- **GPU residency by default.** Intermediate results stay on the GPU as `pahoe.Array` until you call `.to_numpy()` or `.to_device()`.
- **Explicit device ownership.** Every array belongs to one `pahoe.Device`; mismatched devices fail loudly instead of silently copying.
- **Honest fallbacks.** Operations without a native shader stage cleanly through host NumPy, return a GPU array on the same device, and show up in `device.stats()`.
- **Self-describing Slang kernels.** Custom kernels use a strict, predictable Vulkan ABI with runtime reflection (`kernel.describe()` / `pahoe.show()`), SHA-256 SPIR-V caching, and actionable error messages.

> *Built for humans and coding agents alike — self-describing kernels (`kernel.describe()`), loud errors that tell you how to fix them, CPU Lavapipe CI, and `pahoe doctor --json`. See [AGENTS.md](AGENTS.md), [llms.txt](llms.txt), and the normative [Programming Model & Runtime Contract](docs/standards/pahoe-programming-model.md).*

## Core primitives, four open standards

One C11 Vulkan + Slang runtime — with vendored `vkinterop` kept as internal interop plumbing beneath the core and `pahoe.dlpack` — exposes **two sibling core primitives**: `pahoe.Array` (`VkBuffer` linear tensors) and [`pahoe.Image`](docs/design/pahoe-image.md) (`VkImage` 2D / NV12 images & samplers, `DMA_BUF`/`OPAQUE_FD`). Above that core sit **four open-standard conformance interfaces**, optional lazy plugins, and 2D/media consumers so downstream libraries plug in lazily without extra dependencies. **Each integration uses only the surface(s) it needs.**

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/architecture.svg?v=15" alt="Three-layer pahoehoe architecture: optional integrations above four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 GPU codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL), feeding into one core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop" width="480" />
</p>

| Standard | Entry point & status |
| --- | --- |
| [**Array API 2025.12**](docs/standards/array-api.md) | `pahoe.array_api` — `1496 pass / 0 fail / 5 skip` · SciPy 2.0rc1 verified |
| [**DLPack**](docs/standards/dlpack.md) | `pahoe.dlpack` — CPU default `(1, 0)` + zero-copy `kDLVulkan` (`vkinterop` v0.3.0) |
| [**Arrow C Data**](docs/standards/arrow-c-data.md) | `pahoe.arrow` — Arrow capsules, Kleene nulls (`tests/conformance/arrow/`) |
| [**NumPy NEP-13/18**](docs/standards/numpy-protocol.md) | `__array_ufunc__` / `__array_function__` — GPU hot paths (`tests/conformance/numpy_protocol/`) |

**Core 2D primitive (`pahoe.Image`, sibling to `pahoe.Array`):** [`pahoe.Image`](docs/design/pahoe-image.md) is an internal runtime primitive backed by `VkImage`, samplers, and internal `vkinterop` `DMA_BUF`/`OPAQUE_FD` plumbing — not an external conformance standard — supporting 2D/NV12 images, image/sampler kernels, GPU conversions, and 2D/media consumers (**FFmpeg · GStreamer · Wayland · EGL**, M0–M3).

**Optional lazy plugins:** **NetworkX backend plugin** — `backend="pahoe"` GPU PageRank, BFS, shortest paths, and connected components ([`networkx_backend_example.py`](examples/integrations/networkx_backend_example.py)); **Zarr v3 GPU codecs** — official `zarr.codecs` entry points (`pahoe.bitround`, `pahoe.fixed_scale_offset`, `pahoe.delta`, `pahoe.byte_shuffle`) with bidirectional lazy loading ([`zarr_example.py`](examples/integrations/zarr_example.py)); **Awkward Array 2.x ragged GPU bridge** — `pahoe.awkward` segmented reductions, Welford var/std, `list_broadcast`, `list_softmax`, `list_cumsum`, `map_leaves`, and custom behaviors over Arrow C Data ([`awkward_example.py`](examples/integrations/awkward_example.py)).

Full surface matrix: [`docs/standards/README.md`](docs/standards/README.md) · Run conformance tests: `pytest tests/conformance/`.

<details>
<summary>Roadmap &amp; conformance snapshot (11 / 11 done — expand visual)</summary>
<p align="center">
  <a href="docs/standards/README.md"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/roadmap.svg?v=14" alt="pahoehoe roadmap checklist: 11 of 11 done, pahoe.Image core primitive M0-M3 plus lazy plugins (NetworkX, Zarr v3 GPU codecs, Awkward 2.x) shipped" width="480" /></a>
</p>
<p align="center"><a href="docs/standards/README.md">Open full P0–P2 checklist in docs/standards/README.md</a></p>
</details>

## Write a custom Slang kernel

Every inline kernel goes through one API — `pahoe.slang_kernel(...)` compiles pure Slang and returns a reflected `pahoe.Kernel` with `.slang_source`, `.describe()`, `.summary()`, keyword dispatch, and content-addressed SPIR-V disk caching (in-process Slang with `slangc` fallback). Write arbitrary Slang directly — omit `buffers=` and the positional/`source=` string is full Slang source:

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

The same function covers the other authoring styles:

- **Built-in or file module:** `pahoe.slang_kernel(module="ops/axpby_act.slang", entry="axpby_silu")` compiles through the same reflected/cached path; inspect built-ins with `pahoe.shader_source(path)` and list them with `pahoe.shader_names()`.
- **Body template:** pass `buffers={...}` to generate contiguous set-0 bindings, a `pc` push-constant struct, and an optional `pc.n` guard — `pahoe.slang_kernel("out[i] = pc.a * x[i];", buffers={"x": "float", "out": "rw float"}, params={"a": "float"})`. Typed buffers, `ByteAddressBuffer`s (`"byte"` / `"rw byte"`), custom `entry_args=`, and `helpers=` are supported; use `source=` for arbitrary declarations and signatures.
- **Expression shorthand:** `pahoe.elementwise(...)` is a thin wrapper over `slang_kernel` — same `Kernel`, same ABI, same cache:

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

Generated pure Slang (`print(kern.slang_source)`):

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

For push-constant layouts with arrays or nested structs that reflection cannot pack as scalar/vector fields, pass raw `push=<bytes>` with explicit `grid=`/`threads=`. Inspect any `Array`, `Buffer`, `Kernel`, `Device`, or `AdvisedReport` with `pahoe.show(obj)`.

**PyTorch training & non-Python consumers:** optional `pahoe.torch_slang_op(forward_fn, backward_fn)` wraps Slang `[Differentiable]`/`bwd_diff()` kernels as a `torch.autograd.Function` (see [`examples/integrations/torch_slang_autograd_example.py`](examples/integrations/torch_slang_autograd_example.py); CPU-staged DLPack milestone, zero-copy CUDA/ROCm path next). Standalone CMake builds install a public C11 SDK (`<pahoe/pahoe.h>`) plus a header-only C++20 RAII wrapper (`<pahoe/pahoe.hpp>`, `pahoe::pahoe_cpp`, CMake package, pkg-config, shared libraries) and a zero-dependency Rust FFI crate (`examples/rust/`). Native examples include a dependency-free pure-C zero-copy Arrow C Data Interface handoff ([`examples/c/arrow_c_data.c`](examples/c/arrow_c_data.c)) and a native C++20 multi-plane NV12 `DMA_BUF` + `SYNC_FD` media pipeline ([`examples/cpp/nv12_dmabuf_pipeline.cpp`](examples/cpp/nv12_dmabuf_pipeline.cpp)) — see [`csrc/README.md`](csrc/README.md), [`examples/c/README.md`](examples/c/README.md), [`examples/cpp/README.md`](examples/cpp/README.md), and [`examples/rust/README.md`](examples/rust/README.md).

**2D external images, Slang image/sampler kernels & GPU conversions (`pahoe.Image`, M0–M2):** `Device.create_image` / `import_image` / `Image.export_image` wrap `vkinterop` DMA-BUF + DRM format modifier / `OPAQUE_FD` 2D images — `rgba8`, `rgba8_srgb`, `bgra8`, `r8`, `rg8`, `rgba16f`, `r32f`, `rgba32f`, and multi-plane `nv12` — with plane layouts, capability probing, UUID checks, and zero-host-transfer GPU copies (`to_array`/`from_array`/`to_buffers`/`from_buffers`). M1 adds a versioned Slang image/sampler kernel ABI (`Texture2D`, `RWTexture2D`, `SamplerState`, `pahoe.Sampler`, `Image.plane()` NV12 Y/UV views, `pahoe_kernel_create_ex`/`pahoe_dispatch_resources`) with automatic keyword dispatch and VVL-clean NV12 mutable-format plane views. M2 adds GPU conversion/format/resize kernels: `Image.convert()` / `Image.resize()` and `to_array(dtype=...)`/`to_numpy(...)` for NV12 ↔ RGBA8/RGBA32F (BT.601/BT.709, full/limited), `rgba8`/`rgba8_srgb`/`bgra8`/`r8`/`rg8`/`rgba16f`/`r32f`/`rgba32f` converts, and nearest/linear blits with zero host transfers. Sync uses existing `ExternalSemaphore`/`flush_sync`; M3 adds verified FFmpeg NV12 (FFV1 lossless + `h264_vulkan`) and GStreamer (`vulkanh264enc`/`vulkanh264dec` + raw NV12) demos, a Wayland/EGL presenter path, and DMA-BUF/PyAV/OpenCV/PipeWire/ROS 2/`obs-vkinterop` recipes in [`examples/integrations/m3_video_display.md`](examples/integrations/m3_video_display.md) (design: [`docs/design/pahoe-image.md`](docs/design/pahoe-image.md)).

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

## Examples, zero-copy pipelines & interactive apps

- **Zero-copy interop & ecosystem guides:** [`examples/integrations/README.md`](examples/integrations/README.md) and the [broader ecosystem guide](examples/integrations/ecosystem_guide.md) — includes the 5-stage [All-in-One Interop Showcase](examples/integrations/all_in_one_interop_showcase.py) (`Array` → `SCM_RIGHTS` IPC → `kDLVulkan` → multi-plane `NV12` `DMA_BUF` → EGL/OpenGL), Vulkan compute → OpenGL/EGL textures, Vulkan compute → CUDA/PyTorch (`__cuda_array_interface__`) → EGL, cross-process `SCM_RIGHTS` GPU workers, Arrow/Polars/DuckDB, SciPy, PyTorch/Slang autograd (`bwd_diff()`), native scikit-learn `array_api_dispatch`, einops, array-api-extra, Pint unit-aware arrays, vectorized emcee/Optuna GPU objectives, and recipes for wider Python/C/C++ ecosystems (astropy, PyWavelets, Hugging Face datasets/Daft/Ray/chdb/ADBC, napari/pygfx, FFmpeg/GStreamer NV12 DMA-BUF, JAX/ONNX/ExecuTorch, ggml/llama.cpp, TensorRT/CUDA/HIP/Level Zero, game engines, nanobind/pybind11, Arrow C++/nanoarrow).
- **Plain-Python apps (no notebook runtime):** [`apps/`](apps/) & [`docs/showcase.md`](docs/showcase.md) — one app per conformance surface (`array_api_app.py`, `numpy_app.py`, `arrow_app.py`, `dlpack_app.py`, `image_app.py`, `networkx_app.py`) plus GPU-kernel/autodiff showcases in [`apps/showcase/`](apps/showcase/) (N-body, Gray-Scott, WRI power map, Bayesian HMC, Live Slang Studio). Run headless (`--frames`, `--out`) or live via `--serve` (stdlib HTML + MJPEG viewer; Pillow optional).
- **Slang ecosystem watchlist:** [`docs/slang-ecosystem.md`](docs/slang-ecosystem.md) — project-by-project chart of SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec, `slang.neural`/`neural.slang`, Slang authoring tools, and NVIDIA neural SDKs: overlap with our bridge/runtime/kernels, verdict (keep/optional/future), and signals to revisit. Reviewed 2026-12-28.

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

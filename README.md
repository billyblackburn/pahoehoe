# pahoehoe (`import pahoe`)

[![CI](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/ci.yml)
[![Array API](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml/badge.svg)](https://github.com/billyblackburn/pahoehoe/actions/workflows/array-api.yml)
[![Release](https://img.shields.io/github/v/release/billyblackburn/pahoehoe)](https://github.com/billyblackburn/pahoehoe/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Try in browser](https://img.shields.io/badge/try%20in%20browser-WebGPU%20playground-ff7a45)](https://billyblackburn.github.io/pumice/)

**GPU NumPy and custom Slang kernels on Linux using stock Mesa.**

Runs wherever Linux Vulkan does, filling a real gap on AMD RDNA GPUs and APUs. Only requires `numpy` — Slang is bundled, and compatibility is tested against Array API, NumPy, Arrow, and DLPack ([Verified hardware](benchmarks/README.md#verified-hardware)).

<p align="center">
  <img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/social-preview.png?v=4" alt="pahoehoe core runtime with sibling primitives pahoe.Array (VkBuffer) and pahoe.Image (VkImage) backed by Vulkan, Slang, and internal vkinterop, supporting four open standards (Array API, NumPy, Apache Arrow, DLPack), lazy plugins (NetworkX, Zarr v3 codecs, Awkward), and 2D/Media consumers (FFmpeg, GStreamer, Wayland, EGL)" width="840" />
</p>

> **Try it in your browser — no install:** **[pumice WebGPU playground](https://billyblackburn.github.io/pumice/)** ·
> **[Gray-Scott](https://billyblackburn.github.io/pumice/demo/gray_scott.html)** ·
> **[Mandelbrot / Julia](https://billyblackburn.github.io/pumice/demo/fractal.html)** ·
> **[N-body galaxies](https://billyblackburn.github.io/pumice/demo/nbody.html)**.
> [pumice](https://github.com/billyblackburn/pumice) is a clean-slate WebGPU port of pahoehoe's design running in Pyodide/WebAssembly: 32-bit `f32`/`i32`/`u32`/`bool` arrays, NEP-13/18 calls, a JSPI sync bridge for unmodified SciPy, 2-pass reductions and a tiled matmul, on your own GPU in a browser tab (the canvas demos fall back to labelled CPU/WASM rendering if no WebGPU adapter is exposed).
> For `float64`/`complex128`, runtime Slang compilation, autodiff, DLPack/Arrow/DuckDB, and full native performance, install `pahoe` below.

## See it in action

Upload once with `pahoe.asarray()`. Standard `np.*` calls run on Vulkan and stay on the GPU until `.to_numpy()`.

> ### ⚠️ Python literals default to 32-bit — pass `dtype=` for NumPy's `float64`
>
> `np.array([1.2345678901234567])` is `float64`; `pahoe.asarray([1.2345678901234567])` is `float32` and silently stores `1.2345679`. Lists, tuples, Python scalars, and dtype-less constructors (`pahoe.zeros`/`ones`/`empty`/`full`/`arange`/`linspace`/`eye`) follow Array API 2025.12 `default_dtypes()` (`float32`/`complex64`/`int32`/`bool`); Python `float`/`complex` scalars with integer/bool arrays also stay 32-bit.
>
> **Preserve precision:** pass `dtype=pahoe.float64`/`pahoe.int64`, or upload a NumPy array/scalar (`pahoe.asarray(np.array([...]))` keeps exact dtype; `float64`/`complex128` need `shaderFloat64` or `with pahoe.cpu_fallback():`). Full rules: [`numpy-differences.md`](docs/standards/numpy-differences.md).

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

> **Dtypes, views & precision:**
> - **Dtypes:** `pahoe.asarray(np_ndarray)` keeps the exact dtype (`float64`/`complex128` raise without `shaderFloat64` unless inside `with pahoe.cpu_fallback():`). Python lists and scalars default to `float32`, `complex64`, `int32`, `bool` (see the warning above); pass `dtype=pahoe.float64` to opt in.
> - **Views:** Basic slicing, transposes, flips, `broadcast_to`/`diagonal` (read-only), and compatible `reshape` return O(1) strided views with overlap-safe writes.
> - **Precision:** Documented tolerances, not bitwise identity — hardened `float32` kernels (`exp` 1 ULP, `tanh` 2–3 ULP, wide-range `sin`/`cos` `~1.2e-7` up to `1e9`). Details: [`numpy-differences.md`](docs/standards/numpy-differences.md) · [`numpy-protocol.md`](docs/standards/numpy-protocol.md).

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
pip install pahoehoe           # prebuilt Linux x86_64 + aarch64 wheels (bundles Slang + precompiled built-in SPIR-V)
pahoe doctor --json            # end-to-end compile -> dispatch -> download health check
```

<details>
<summary>Wheel compatibility &amp; building from source (<code>pixi</code>)</summary>

Published `v0.6.2` wheels (`pahoehoe-0.6.2-py3-none-manylinux_2_24_x86_64.whl` and `pahoehoe-0.6.2-py3-none-manylinux_2_24_aarch64.whl`) target the `manylinux_2_24` floor (Ubuntu 20.04+/Debian 10+ baseline, Fedora, Arch, DGX OS). See [Verified hardware](benchmarks/README.md#verified-hardware) for exact GPUs and evidence.

- Bundles upstream Slang `2026.24.2` (referenced glibc symbols stay within the `manylinux_2_24` floor; `libpahoe.so` maxes out at `GLIBC_2.14`).
- Published wheels and sdists include a wheel-scoped precompiled built-in SPIR-V bundle (`pahoe/_spv/`), validated against shader source hashes with runtime fallback to Slang compilation; set `PAHOE_NO_PRECOMPILED=1` to disable it. Source checkouts without a generated bundle compile from Slang.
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

**Not a new framework** — it runs NumPy and custom Slang kernels on the GPU driver Linux already ships.

- **Stock Linux drivers.** Runs on any Linux Vulkan 1.2+ driver — including rolling distros like Arch, Fedora, and SteamOS — with Slang bundled. No vendor compute SDK or older LTS kernel needed.
- **Built for consumer AMD (RDNA 1–4 & APUs).** Official ROCm omits RDNA 1 and consumer RDNA 2 APUs/midrange cards (like Steam Deck); even on supported RDNA 3/4 cards, AMD’s [Data Science stack](https://rocm.docs.amd.com/projects/datascience/en/latest/about/compatibility-matrix.html) is still Instinct-only ([see FAQ](#consumer-amd-faq)). `pahoehoe` skips ROCm/HIP/KFD — it compiles NumPy ops and custom Slang kernels to SPIR-V and runs them over Vulkan on stock Mesa RADV across RDNA 1–4 *(not a drop-in for `hipDF`/`hipVS`)*.
- **Only requires `numpy`.** Everything else is optional, lazy, or connected through open standards (Array API, NEP-13/18, DLPack, Arrow, DMA-BUF).
- **No silent CPU fallbacks.** Unimplemented `np.*` calls return `NotImplemented` by default. Host-staged ops show up in `device.stats().staged_ops`, and `with pahoe.cpu_fallback():` is opt-in.

### How it differs

| Project | What it is | Where pahoehoe differs |
| --- | --- | --- |
| **CuPy** | GPU NumPy for CUDA/ROCm | Runs on Linux Vulkan; adds Arrow and DMA-BUF handoff |
| **JAX / PyTorch** | Full ML/array frameworks | Stays small so your existing libraries keep control |
| **Numba / Triton** | JIT kernel compilers | Bundles Slang/Vulkan with array, data, and media interop |
| **wgpu-py / raw Vulkan** | Low-level GPU bindings | Adds NumPy/Array API arrays, DLPack/Arrow, and `pahoe.Image` |
| **Taichi** | Its own language and runtime | Built around standard Python array APIs |

> *Built for humans and coding agents — [AGENTS.md](AGENTS.md) · [llms.txt](llms.txt) · [Programming Model & Runtime Contract](docs/standards/pahoe-programming-model.md).*

<a id="consumer-amd-faq"></a>
<details>
<summary><strong>FAQ: Using AMD Data Science (hipDF / hipRAFT / hipVS) on a consumer Radeon or Ryzen AI APU?</strong></summary>

**Short answer: AMD’s Data Science packages are configured and supported for Instinct datacenter GPUs, not consumer Radeons or Ryzen AI APUs.**

- AMD Data Science 26.10 (`hipDF 4.0`, `hipMM 5.0`, `hipRAFT 2.0`, `hipVS 2.0`, `dask-hip 2.0`) lists **MI355X (`gfx950`)**, **MI300X/MI325X (`gfx942`)**, and **MI210/MI250 (`gfx90a`)** on Ubuntu 22.04/24.04 with ROCm 10.0 as its supported platform — see the [compatibility matrix](https://rocm.docs.amd.com/projects/datascience/en/docs-26.10/about/compatibility-matrix.html) and [hipDF 4.0 system requirements](https://rocm.docs.amd.com/projects/hipDF/en/docs-26.10/install/hipDF-support.html). Consumer Radeons and Ryzen AI APUs are not in that supported install matrix.
- **Nuance:** hipDF 26.03 added **experimental source-build support** for RDNA targets `gfx1100`, `gfx1101` (RDNA3) and `gfx1200`, `gfx1201` (RDNA4); it is experimental, hipDF-only, and not packaged/supported consumer hardware. The other Data Science components (`hipMM`, `hipRAFT`, `hipVS`, `dask-hip`) are officially Instinct-targeted; community source-build experiments exist (e.g. hipVS on RX 7900 XTX), but they are not supported consumer packages.
- **Core ROCm vs. Data Science:** Core ROCm omits RDNA 1 and many consumer RDNA 2 APUs/midrange parts (like Steam Deck), and even where core ROCm supports select recent Radeon RX (e.g. RX 7900/9000 series) and Ryzen AI Max/300 APUs on Ubuntu LTS / RHEL, that does **not** include packaged Data Science stack support.
- **How `pahoehoe` works there (and what it isn’t):** `pahoehoe` skips ROCm/HIP/KFD completely — it compiles NumPy/Array-API ops and custom Slang kernels to standard SPIR-V and dispatches them over Vulkan 1.2+ on stock Mesa RADV across RDNA 1–4 and APUs (plus Intel Arc ANV, NVIDIA, and CPU Lavapipe), with `numpy` as the only required Python dependency. It is **not** a drop-in replacement for hipDF’s DataFrame API, hipMM, hipRAFT, hipVS, or dask-hip; if you need GPU DataFrames or vector search specifically, hipDF/hipVS on Instinct or CPU pandas/Polars/DuckDB remain the relevant tools.

</details>

## Performance snapshot (GPU vs CPU NumPy)

Median GPU-resident timings (speedup vs CPU NumPy) from checked-in [`benchmarks/results/`](benchmarks/results/):

| Workload | AMD RDNA 2 (VANGOGH) | AMD R9700 (RDNA 4) | Intel Arc Pro B70 | NVIDIA RTX 5090 |
| --- | ---: | ---: | ---: | ---: |
| `axpby_silu_1M` (`1M` f32) | 0.32 ms (**25×**) | 0.12 ms (**13×**) | 0.11 ms (**42×**) | 0.04 ms (**65×**) |
| `matmul_2048` (`2048²` f32) | 24.5 ms (**2.8×**) | 2.46 ms (**18×**) | 2.24 ms (**13×**) | 0.53 ms (**33×**) |
| `fused_attention_4h_256x64` | 1.08 ms (**8.6×**) | 0.26 ms (**16×**) | 1.06 ms (**3.3×**) | 0.12 ms (**12×**) |

*Same-host baseline:* each speedup compares the GPU against CPU NumPy on that same host (different host CPUs/BLAS explain why similar GPU times show different × ratios — compare `ms` across GPUs).

*Breakeven & transfer caveat:* On VANGOGH RADV (`unified_zero_copy`), a single flushed `add`+sync takes `0.15 ms`, 10 batched `1K` ops take `0.76 ms` (`1.54 ms` synced per op), `H2D` `4 MB` takes `0.84 ms` (`5.0 GB/s`), and `D2H` `4 MB` takes `0.75 ms` (`5.6 GB/s` via `HOST_CACHED` readback staging). A `4 MB` `upload+exp+download` roundtrip takes `2.14 ms` vs CPU `2.69 ms` (`16 MB`: `7.20 ms` vs `10.63 ms`); tiny arrays (< ~10k elements) remain faster in CPU NumPy. Full reports & methodology: [`benchmarks/README.md`](benchmarks/README.md).

*Scope & fusion:* `pahoehoe` is not trying to beat cuBLAS/rocBLAS on datacenter GPUs. Consecutive `np.*` calls batch into one Vulkan command buffer between syncs, but do not auto-fuse — use explicit [`@pahoe.fuse`](docs/standards/numpy-differences.md#8-dispatch-batching-vs-kernel-fusion-performance-gotcha) for single-kernel NumPy elementwise chains and terminal reductions (see the [Steam Deck fusion table](benchmarks/README.md#fusion-benchmark-steam-deck-radv)), or write a kernel with `pahoe.elementwise()` / `.slang`.

## Core primitives, four open standards

One runtime exposes two core types — `pahoe.Array` (tensors) and [`pahoe.Image`](docs/design/pahoe-image.md) (2D / NV12 images & samplers) — backed by Vulkan, Slang, and vendored `vkinterop`.

| Standard | Entry point & status |
| --- | --- |
| [**Array API 2025.12**](docs/standards/array-api.md) | `pahoe.array_api` — `1496 pass / 0 fail / 5 skip` · SciPy 2.0 & scikit-learn verified |
| [**DLPack**](docs/standards/dlpack.md) | `pahoe.dlpack` — CPU `(1, 0)` + zero-copy `kDLVulkan` across Vulkan contexts (`v1.0`/`v0.8`, 12-dtype manifest, read-only & `stream=` enforced) |
| [**Arrow C Data & Stream**](docs/standards/arrow-c-data.md) | `pahoe.arrow` — zero-PyArrow `Column` & `Table` (`__arrow_c_stream__`), format-code manifest, Kleene nulls |
| [**NumPy NEP-13/18**](docs/standards/numpy-protocol.md) | `__array_ufunc__` / `__array_function__` — `105/105` numeric ufuncs · `242` handlers (`196/218` `np` + `sliding_window_view`) · `ndarray` methods & `flags` · reduction/ufunc `where=`/`initial=` · `copy`/pickle · `<= 6 ULP` f32 transcendentals · `cpu_fallback()` · [Differences](docs/standards/numpy-differences.md) |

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

<details>
<summary>Shorthand: <code>pahoe.elementwise(...)</code> + generated Slang</summary>

See [`shaders/README.md`](shaders/README.md) for `module=`, `buffers=`, and raw `push=<bytes>`:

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

Or fuse that exact quadratic objective and its reverse-mode gradient in one pure Slang kernel with `[Differentiable]` and `bwd_diff()`:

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

[Docs & Repo Layout](docs/README.md) · [Contributing](CONTRIBUTING.md) · [License: MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

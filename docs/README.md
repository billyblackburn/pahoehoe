# pahoehoe documentation hub

[Back to README](../README.md) · [Standards & Roadmap](standards/README.md) · [Benchmarks & Hardware](../benchmarks/README.md) · [Integrations](../examples/integrations/README.md)

## Documentation index

- **Standards & programming model:** [`standards/README.md`](standards/README.md) (4 conformance surfaces, 3-layer architecture diagram, roadmap) · [`standards/pahoe-programming-model.md`](standards/pahoe-programming-model.md) (normative dispatch, ownership, ABI, and conformance contract) · [`standards/numpy-differences.md`](standards/numpy-differences.md) (intentional differences from `np.ndarray`)
- **2D images, video & display (`pahoe.Image`, M0–M3):** [`design/pahoe-image.md`](design/pahoe-image.md) · [`../examples/integrations/media/m3_video_display.md`](../examples/integrations/media/m3_video_display.md) (FFmpeg, GStreamer, Wayland, EGL)
- **Integrations & zero-copy interop:** [`../examples/integrations/README.md`](../examples/integrations/README.md) (by surface) · [`../examples/integrations/dlpack/all_in_one_interop_showcase.py`](../examples/integrations/dlpack/all_in_one_interop_showcase.py) · [`../examples/integrations/ecosystem_guide.md`](../examples/integrations/ecosystem_guide.md) (plug-in patterns)
- **Plain-Python interactive apps:** [`showcase.md`](showcase.md) · [`../apps/README.md`](../apps/README.md) (6 surface apps + `showcase/`, headless `--out` or live `--serve`, no notebook runtime)
- **Slang ecosystem watchlist:** [`slang-ecosystem.md`](slang-ecosystem.md) (SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec, `slang.neural`, NVIDIA neural SDKs)
- **Benchmarks & verified hardware:** [`../benchmarks/README.md`](../benchmarks/README.md) (hardware matrix, cross-API interop evidence, JSON results)
- **Sister repos:** [`vkinterop`](https://github.com/billyblackburn/vkinterop) (pure-C Vulkan external memory/semaphore layer) · [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop) (OBS Studio plugin) · [`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe) (GStreamer 1.24+ Vulkan + Slang DMA-BUF filter plugin)

## API stability & module scope

`pahoehoe` is pre-1.0 (`v0.6.1`). During `0.x`, core runtime APIs aim for stability; minor releases may adjust adapter/extension internals with migration notes in `CHANGELOG.md`. The modules below have different stability expectations:

| Tier | Modules / APIs | Role |
| --- | --- | --- |
| **Core runtime** *(primary API)* | `Device`, `Buffer`, `Array`, `Image`, `Sampler`, `slang_kernel` / `elementwise`, `show`, `advised`, C11/C++20 SDK (`<pahoe/pahoe.h>`, `<pahoe/pahoe.hpp>`) | Stable focus — Vulkan compute, 2D/NV12 images, Slang compile/reflect/cache, and native interop |
| **Open-standard surfaces & lazy plugins** | `array_api`, NumPy NEP-13/18, `dlpack`, `arrow`, `scipy_bridge`, `torch_bridge`, `networkx_backend`, `zarr_codecs`, `awkward` | Protocol adapters; optional upstream deps are imported lazily on use only |
| **Native GPU math extensions** | `linalg`, `fft`, `sparse`, `spatial`, `random`, `ndimage`, `nn` | Reusable Vulkan kernels supporting the core & adapters |
| **Repo-only reference workloads** *(not shipped in wheel)* | `python/pahoe_workloads/`: `sklearn` *(prefer native `scikit-learn` with `array_api_dispatch=True`)*, `features`, `mini_llama`, `photonics`, `mcmc`, `eda`, `gguf`, `safetensors` | Quarantined reference demos outside the core `pahoe` package; import via `pahoe_workloads.*`; not production framework replacements |

**Platform scope:** Linux `x86_64` and `aarch64` only (Vulkan 1.2+ and Linux `DMA_BUF` / `OPAQUE_FD` / `SYNC_FD` external handles). Windows and macOS/MoltenVK are currently out of scope.

## Repository layout

```text
pahoehoe/
├── csrc/         # Slim C11 Vulkan runtime (libpahoe.so + vendored vkinterop) + C++17 Slang bridge
├── shaders/      # Pure Slang: core/, ops/, autodiff/, array/, arrow/, linalg/, sparse/, spatial/, random/, nn/, domains/
├── python/pahoe/ # Core: runtime, Array API + DLPack, linalg, sparse, spatial, random, nn, arrow/, scipy_bridge
├── python/pahoe_workloads/ # Repo-only reference workloads (sklearn, features, eda, mcmc, mini_llama, gguf, safetensors, photonics); not shipped
├── apps/         # 6 plain-Python conformance-surface apps + showcase/ (N-body, Gray-Scott, power map, HMC, Slang Studio)
├── examples/     # CI-tested plain Python scripts and integration guides
├── docs/         # Standards, design notes, showcase, Slang ecosystem watchlist, assets
├── benchmarks/   # Repeatable benchmark runner + results/<gpu>.json
├── tests/        # Full pytest VVL suite (RADV + Lavapipe CI; NVIDIA history in benchmarks/CHANGELOG)
└── repros/       # Minimal upstream shader-slang/slang reproducers
```

**Subfolder guides:** [`shaders/README.md`](../shaders/README.md) · [`python/pahoe_workloads/README.md`](../python/pahoe_workloads/README.md) · [`csrc/README.md`](../csrc/README.md) · [`tests/README.md`](../tests/README.md) · [`benchmarks/README.md`](../benchmarks/README.md) · [`apps/README.md`](../apps/README.md) · [`scripts/README.md`](../scripts/README.md) · [`examples/README.md`](../examples/README.md) · [`examples/c/README.md`](../examples/c/README.md) · [`examples/cpp/README.md`](../examples/cpp/README.md) · [`examples/rust/README.md`](../examples/rust/README.md) · [`repros/README.md`](../repros/README.md)

## Environment variables & diagnostics

- `PAHOE_VALIDATION=1` — enable Vulkan Validation Layers (VVL).
- `PAHOE_FORCE_STAGING=1` — force DMA staging buffers on APUs / unified-memory devices.
- `PAHOE_REQUIRE_VULKAN=1` — fail tests instead of skipping when Vulkan is unavailable.
- `PAHOE_TRACE=1` — emit stderr traces of dispatches and host transfers.
- `pahoe cache-clear` — clear the SHA-256 SPIR-V shader cache.
- **Diagnostics:** `device.stats()` / `device.reset_stats()`, `device.memory_info()` / `device.memory_summary()`, and `with pahoe.advised("label") as report:`. See [`examples/chunked_budget.py`](../examples/chunked_budget.py) for VRAM-budgeted streaming.

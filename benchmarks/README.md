# pahoehoe benchmarks

[Back to README](../README.md) · [Tests](../tests/README.md) · [Examples](../examples/README.md)

[`run.py`](run.py) is a repeatable Slang + Vulkan benchmark runner. It writes one compact JSON
report per GPU to `benchmarks/results/<gpu_slug>.json` so multi-GPU comparisons stay reproducible
and never require per-device scripts.

## Run

```bash
pixi run bench
# or:
PYTHONPATH=python pixi run python benchmarks/run.py

# @pahoe.fuse CPU-vs-eager-vs-fused comparison (1k..1M):
PYTHONPATH=python pixi run python benchmarks/bench_fusion.py
```

The runner needs a built `libpahoe.so`/`libpahoe_slang.so` (or `pixi run install-editable`), a
working Vulkan device, and NumPy. Optional GGUF benchmark entries use pahoehoe's built-in GGUF
reader/writer (no extra runtime dependency).

## What is measured

Each entry records warmup/repeat counts plus min/median/p95/max timings from
`pahoe.time_stats_ms` (reported `gpu_ms` is the median; `sync_all_devices()` flushes after every
timed call so GPU work is included):

- `axpby_silu_1M` — generic Slang `ops/axpby_act.slang#axpby_silu` vs NumPy (1,048,576 float32)
- `matmul_512`, `matmul_1024`, `matmul_2048` — tiled float32 GEMM vs NumPy (GFLOP/s)
- `silu_mse_bwd_1M` — `[Differentiable]` `autodiff/mlp_diff.slang#silu_mse_bwd`
- `softmax_1024x512`, `rmsnorm_1024x512` — subgroup Softmax/RMSNorm vs NumPy
- `fused_attention_4h_256x64` — causal online-softmax fused attention vs NumPy
- `gguf_q4_0_matmul_64x2048x2048`, `gguf_q8_0_matmul_64x2048x2048` — fused GGUF dequant+matmul
  (packed weights, no materialized float matrix; reports GFLOP/s and weight GB/s)
- `hmc_40k` — parallel-chain Bayesian HMC (256 chains × 160 draws) on Slang `bwd_diff()`

## Report format

Reports use `schema_version: 2` and include:

- provenance: UTC timestamp, `git_commit`/`git_dirty`, `pahoe_version`, `slangc_version`,
  Python/NumPy/platform versions;
- device metadata: adapter name, Vulkan API version, driver name/info/version, vendor/device IDs,
  subgroup size, memory mode, validation-layer flag;
- timing method notes and per-benchmark `gpu_ms`, optional `cpu_ms`/`speedup`, bandwidth or
  GFLOP/s counters, and full `timing` blocks (`warmup`, `repeats`, `ms` stats).

Checked-in reference results live in [`results/`](results/):
`amd_custom_gpu_0405_radv_vangogh.json`, `amd_radeon_ai_pro_r9700_radv_gfx1201.json`, `nvidia_gb10.json`,
`nvidia_geforce_rtx_5090.json`, and `intel_r_graphics_bmg_g31.json`. Each report's `cpu_ms` and
`speedup` are measured against CPU NumPy on that same host (different host CPUs/BLAS explain
differing `×` ratios across reports — compare `gpu_ms` or GFLOP/s across GPUs). Timings are
hardware/driver/build dependent — re-run on the same machine and note `git_dirty` when comparing
commits. The file name comes from `pahoe.gpu_slug(results["device"])`, so running on a new GPU
adds a new report rather than overwriting another adapter's results.

## Transfer & dispatch overhead (Steam Deck RADV)

Median timings on Steam Deck (`AMD Custom GPU 0405 (RADV VANGOGH)`, Mesa 26.2.0-devel), after enabling `HOST_CACHED` staging for D2H readbacks (`> 16 KB` from uncached write-combined memory):

| Measurement | Default (`unified_zero_copy`) | `PAHOE_FORCE_STAGING=1` (`discrete_staging`) |
| --- | ---: | ---: |
| `single_dispatch_sync` (`16` f32 `add` + `sync()`) | `0.154 ms` | — |
| `chain10` (`1K` f32): batched vs per-op `sync()` | `0.762 ms` vs `1.537 ms` | — |
| `H2D` `4 KB` / `1 MB` / `4 MB` / `16 MB` | `0.045` / `0.166` (`6.3 GB/s`) / `0.835` (`5.0 GB/s`) / `3.096 ms` (`5.4 GB/s`) | `0.148` / `0.612` (`1.7 GB/s`) / `1.321` (`3.2 GB/s`) / `4.990 ms` (`3.4 GB/s`) |
| `D2H` `4 KB` / `1 MB` / `4 MB` / `16 MB` | `0.047` / `0.189` (`5.6 GB/s`) / `0.753` (`5.6 GB/s`) / `2.348 ms` (`7.2 GB/s`) | `0.086` / `0.255` (`4.1 GB/s`) / `0.644` (`6.5 GB/s`) / `2.423 ms` (`6.9 GB/s`) |
| `upload + exp + download` (`4 MB`) vs CPU NumPy | `2.142 ms` vs `2.690 ms` | `2.244 ms` vs `2.589 ms` |
| `upload + exp + download` (`16 MB`) vs CPU NumPy | `7.200 ms` vs `10.634 ms` | `7.959 ms` vs `10.266 ms` |

*How D2H staging works:* in `csrc/pahoe_runtime.c`, `ensure_staging()` prefers `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` and `pahoe_buf_download()` stages downloads `> 16 KB` from non-`HOST_CACHED` memory through that cached buffer with a `TRANSFER_WRITE → HOST_READ` barrier. On Steam Deck RADV this sped up `4 MB` D2H from `26.1 ms` (`0.16 GB/s`) to **`0.75 ms` (`5.6 GB/s`, 35× faster)** and `PAHOE_FORCE_STAGING=1` from `38.0 ms` (`0.11 GB/s`) to **`0.64 ms` (`6.5 GB/s`, 59× faster)**.

## Fusion benchmark (Steam Deck RADV)

Measured 2026-12-31 on Steam Deck (`AMD Custom GPU 0405 (RADV VANGOGH)`, Mesa 26.2.8, Vulkan 1.4.354, Python 3.12.16, NumPy 2.5.5) with `PYTHONPATH=python python benchmarks/bench_fusion.py` (`repeats=7`, `warmup=2`, `batch=20`). `eager/fused batch` queues 20 calls into one command buffer and syncs once; `sync` variants sync after every call. `dispatches` counts shader launches per call (fused MSE uses 2 for `n > 256` because large full reductions run a 2-stage map-reduce).

| n | workload | CPU NumPy µs | eager sync µs | eager batch µs | fused sync µs | fused batch µs | fused batch vs CPU | dispatches eager/fused | parity max abs err |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | elementwise | 7.90 | 389.65 | 247.43 | 168.39 | 44.35 | 0.18× | 4/1 | 4.768e-07 |
| 1,000 | mse | 10.09 | 332.44 | 204.84 | 269.01 | 90.37 | 0.11× | 3/2 | 1.192e-07 |
| 1,000 | elu | 13.21 | 445.43 | 311.26 | 201.74 | 41.26 | 0.32× | 5/1 | 2.421e-08 |
| 10,000 | elementwise | 43.98 | 341.92 | 258.17 | 202.86 | 46.20 | 0.95× | 4/1 | 9.537e-07 |
| 10,000 | mse | 14.96 | 330.67 | 209.67 | 252.79 | 90.56 | 0.17× | 3/2 | 1.192e-07 |
| 10,000 | elu | 75.89 | 450.12 | 308.01 | 200.15 | 41.66 | 1.82× | 5/1 | 2.980e-08 |
| 100,000 | elementwise | 324.73 | 421.19 | 304.81 | 212.65 | 64.58 | 5.03× | 4/1 | 9.537e-07 |
| 100,000 | mse | 70.34 | 429.46 | 296.26 | 354.80 | 176.58 | 0.40× | 3/2 | 2.384e-07 |
| 100,000 | elu | 821.43 | 516.04 | 399.89 | 202.93 | 53.46 | 15.37× | 5/1 | 2.980e-08 |
| 1,000,000 | elementwise | 4448.00 | 982.59 | 883.58 | 427.63 | 273.09 | 16.29× | 4/1 | 9.537e-07 |
| 1,000,000 | mse | 1413.10 | 1254.85 | 1142.30 | 561.90 | 386.83 | 3.65× | 3/2 | 0.000e+00 |
| 1,000,000 | elu | 9592.33 | 1173.22 | 999.71 | 335.78 | 152.71 | 62.81× | 5/1 | 2.980e-08 |

*`1k` synced caveat:* At 1,000 elements CPU NumPy wins (7.9–13.2 µs vs fused batch 41–90 µs), and synced fused calls pay a 168–269 µs launch/sync floor. Fusion starts paying off around 10k elements for elementwise/ELU and by 1M `fused batch` is 16×/3.7×/63× faster than CPU for elementwise/MSE/ELU respectively. Eager batching is faster than eager per-call syncs but still launches 3–5 shaders and writes intermediates; `@pahoe.fuse` reduces this to 1 dispatch for elementwise/ELU (2 for the two-stage MSE reduction) with no intermediate elementwise VRAM allocation. Timings are hardware/driver-dependent; re-run on your own GPU.

## Verified hardware

This table only lists hardware with runs recorded in this repo or CI (updated 2026-12-29). Priority follows the market we actually need to serve: **NVIDIA** (largest discrete-GPU/AI install base), **AMD RADV** (Steam Deck RDNA 2 + discrete RDNA 4), **Intel Arc / Battlemage (ANV)**, and **CPU Mesa Lavapipe** (universal CI). AMD RDNA 3 and other Vulkan 1.2+ GPUs are valid targets of the portable Vulkan path but are **not yet hardware-verified here**.

| Hardware | Status | Evidence in repo |
| --- | --- | --- |
| **AMD RADV — Steam Deck** (AMD Custom GPU 0405 / VANGOGH, RDNA2, Mesa 26.2.8) | **Verified** (primary dev device) | Full non-conformance + conformance suites under VVL, M0–M3 image/DLPack/EGL/video demos, [`results/amd_custom_gpu_0405_radv_vangogh.json`](results/amd_custom_gpu_0405_radv_vangogh.json) |
| **CPU — Mesa Lavapipe** (`x86_64` CI + local) | **Verified** | `test-lavapipe` + VVL in [`../.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`../.github/workflows/array-api.yml`](../.github/workflows/array-api.yml); official Array API 2025.12 `1496 passed / 0 failed / 5 skipped`; clean-venv wheel smoke in [`../.github/workflows/release.yml`](../.github/workflows/release.yml) |
| **NVIDIA — GeForce RTX 5090 (Blackwell)** and **GB10** (`aarch64`, unified memory) | **Verified on earlier milestones** | [`results/nvidia_geforce_rtx_5090.json`](results/nvidia_geforce_rtx_5090.json), [`results/nvidia_gb10.json`](results/nvidia_gb10.json), and earlier VVL validation notes in [`../CHANGELOG.md`](../CHANGELOG.md); CUDA interop example verified on RTX 3070. Not rerun on the latest M2/M3 image/app changes as of 2026-12-28. |
| **Intel Arc Pro B70** (Intel Graphics BMG-G31 / Battlemage, Mesa 25.2.8 ANV, Vulkan 1.4.318, subgroup 32, discrete staging) | **Verified** | Official Array API 2025.12 suite `1496 passed / 0 failed / 5 skipped`, full conformance (`222 passed, 1 skipped`) and non-conformance (`305 passed, 22 skipped`) suites with VVL 1.4.363 and **0 VUID errors**; C SDK build/install/CMake + pkg-config consumer test; [`results/intel_r_graphics_bmg_g31.json`](results/intel_r_graphics_bmg_g31.json); `pahoe.Image` DRM-modifier/DMA-BUF NV12 + RGBA8, `kDLVulkan`/DLPack, image/sampler kernels and GPU conversion suites (32 image tests passed); in-process Slang `pahoe doctor` OK; Vulkan ↔ EGL/OpenGL (`OPAQUE_FD`/`SYNC_FD`) and DMA_BUF bidirectional demos verified on Intel ANV ↔ Intel GL |
| **AMD RADV — Radeon AI PRO R9700** (RDNA 4 / `gfx1201`, 32 GB, Mesa 25.2.8, Vulkan 1.4.318, subgroup 64, discrete staging) | **Verified** | Full non-conformance (`330 passed, 18 skipped, 0 failed`) and conformance (`222 passed, 1 skipped, 0 failed`) suites under VVL 1.4.363 with **0 VUID errors**; `pahoe.Image` / `egl_dmabuf_sync_fd` / `vulkan_compute_to_egl_texture` / `cross_process_ipc` demos; `vkinterop` 9/9 + ROCm 7.2.4 HIP zero-copy `OPAQUE_FD` buffer interop (host-fence sync); [`results/amd_radeon_ai_pro_r9700_radv_gfx1201.json`](results/amd_radeon_ai_pro_r9700_radv_gfx1201.json) |
| **AMD RDNA 3**, other Vulkan 1.2+ GPUs | **Not yet hardware-verified** | No test/benchmark runs recorded in this repo yet |

**Cross-API interop evidence is vendor-scoped too:** Vulkan ↔ CUDA was verified on NVIDIA (RTX 3070, per `CHANGELOG.md`); Vulkan ↔ ROCm/HIP (`OPAQUE_FD` zero-copy buffer via `vkinterop` with PCI BDF match and host-fence sync on Linux ROCm 7.2.4) was verified on AMD Radeon AI PRO R9700 (`gfx1201`); Vulkan ↔ EGL/OpenGL via DMA-BUF/`OPAQUE_FD`/`SYNC_FD` was verified on AMD RADV ↔ `radeonsi` (Steam Deck RDNA 2 and R9700 RDNA 4) and on Intel Arc (ANV ↔ Intel GL, including DMA_BUF export and bidirectional buffer sharing); `kDLVulkan`/DLPack and FFmpeg/GStreamer NV12 demos were verified on RADV (with non-DRM/raw paths on Lavapipe; FFmpeg/GStreamer CLI demos skipped on the Intel host because those tools were not installed).

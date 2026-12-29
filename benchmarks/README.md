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
`nvidia_geforce_rtx_5090.json`, and `intel_r_graphics_bmg_g31.json`. Timings are hardware/driver/build dependent — re-run on the same
machine and note `git_dirty` when comparing commits. The file name comes from
`pahoe.gpu_slug(results["device"])`, so running on a new GPU adds a new report rather than
overwriting another adapter's results.

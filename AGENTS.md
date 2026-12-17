# AGENTS.md — Operating Guide for `pahoehoe`

This file is the canonical map of the `pahoehoe` repository for coding agents and human contributors.

## Verified Commands

```bash
pixi install                # Install standalone toolchain (Slang 2026.14, Vulkan headers, Lavapipe, VVL, ruff, auditwheel)
pixi run build              # Compile csrc/ -> build/libpahoe.so + build/libpahoe_slang.so
pixi run install-editable   # Editable pip install (scikit-build-core, py3 wheel tag)
pixi run lint               # ruff check python/ tests/ benchmarks/ examples/
pixi run test-vvl           # Full pytest suite on local GPU + PAHOE_VALIDATION=1
pixi run test-lavapipe      # Full pytest suite on Mesa Lavapipe + PAHOE_VALIDATION=1 + PAHOE_REQUIRE_VULKAN=1
pixi run pahoe doctor --json # Full end-to-end compile -> dispatch -> download health check
pixi run wheel-repaired     # Build self-contained manylinux wheel via auditwheel (--exclude libvulkan.so.1)
pixi run bench              # Run benchmarks and write benchmarks/results/<gpu>.json
```

## Repo Map

- `csrc/` — Slim C11 Vulkan 1.2+ compute runtime (`pahoe_runtime.{h,c}`, `pahoe_bindings.h`) + C++17 in-process Slang compiler & reflection bridge (`pahoe_slang.{h,cpp}`).
- `shaders/` — Pure Slang compute modules (zero GLSL, zero Python shader ASTs):
  - `core/` — Reusable interfaces (`activations.slang`).
  - `array/` — Typed `pahoe.Array` & `pahoe.nn` kernels (`unary`, `binary`, `reduce`, `linalg`, `select`, `ml`, `typed_*`).
  - `autodiff/` — `[Differentiable]` / `bwd_diff` neural field + GPU Adam kernels.
  - `domains/` — Physics & simulation kernels (`maxwell_fdtd_*`, `gray_scott`, `nbody`).
- `python/pahoe/` — Thin Python package: `runtime.py`, `array.py`, `nn.py`, `cache.py`, `slang_rt.py`, `testing.py`, `bench.py`, `editor.py` (lazy), `magic.py`, `__main__.py`.
- `examples/` — CI-tested plain Python scripts (`quickstart.py`, `maxwell_photonics.py`).
- `notebooks/` — Curated, executed companion notebooks (`00_quickstart.ipynb` – `05_gpu_simulations.ipynb`).
- `tests/` — Fast pytest suite (~6 s) with `@pytest.mark.vulkan` gating (`PAHOE_REQUIRE_VULKAN=1` fails loudly if no Vulkan ICD exists).
- `repros/` — Minimal standalone `.slang` reproducers for upstream `shader-slang/slang` issues.

## Hard Invariants (Do Not Break)

1. **Strict Binding ABI:** Every kernel uses **descriptor set 0**, **contiguous SSBO bindings `0..N-1`** (`1 <= N <= 8`), and **push constants ≤ 128 bytes**. `load_slang_source` enforces this loudly.
2. **Slang SPIR-V Flags:** Always emit SPIR-V directly with entry-point names preserved (`-emit-spirv-directly -fvk-use-entrypoint-name -O0`), because `spirv-opt` is not bundled and custom entry names require `VulkanUseEntryPointName`.
3. **Wave-Size Portability:** Subgroup reductions (`WaveActiveSum`, `WaveActiveMax`, `WaveActiveMin`) **must** loop `for (uint k = lane; k < num_waves; k += wave_size)` and separate `smem_out` with a trailing barrier so they pass on both wave64/wave32 GPUs and Mesa Lavapipe (wave8).
4. **Fail Loudly:** Unknown kwargs, missing push-constant fields, closed buffers, cross-device buffers, and missing entry points must raise clear errors (never silently zero or drop).
5. **Headless Cleanliness:** Never eagerly import `PIL`, `ipywidgets`, or `IPython` at top-level `import pahoe`.

## Recipe: Add a New Slang Kernel + Test

1. Write `shaders/<group>/<name>.slang` using `[[vk::binding(0..N-1, 0)]]` and `[[vk::push_constant]]`.
2. Call it via `pahoe.compile_kernel(src)` (auto-grid + reflection) or `dev.load_slang("<group>/<name>.slang", entry=..., num_buffers=..., push_bytes=...)`.
3. Inspect its reflected signature with `print(kern.describe())`.
4. Verify parity in `tests/` using `pahoe.testing.assert_allclose(out, ref)` and run `pixi run lint && pixi run test-lavapipe`.

## Environment Variables

- `PAHOE_VALIDATION=1` — Enable `VK_LAYER_KHRONOS_validation`.
- `PAHOE_FORCE_STAGING=1` — Force discrete-GPU `DEVICE_LOCAL` + staging transfer path even on unified-memory APUs.
- `PAHOE_REQUIRE_VULKAN=1` — Fail pytest loudly instead of skipping if no Vulkan device is found.
- `PAHOE_CACHE_DIR=/path` — Override SHA-256 `.spv` disk cache location.
- `PAHOE_SLANGC=/path/to/slangc` — Override `slangc` binary (falls back to bundled in-process `libslang-compiler.so` if absent).

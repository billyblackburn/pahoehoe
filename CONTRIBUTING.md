# Contributing to pahoehoe

Thanks for your interest in contributing to `pahoehoe`!

## Development setup

```bash
pixi install
pixi run build
pixi run install-editable
pixi run lint
pixi run test          # real Vulkan GPU
pixi run test-vvl      # real Vulkan GPU + Vulkan Validation Layers
pixi run test-lavapipe # headless CPU Vulkan + Vulkan Validation Layers
pixi run pahoe doctor  # device, Slang compiler, and SPIR-V cache diagnostics
```

## Design principles

1. **Slang-first:** All GPU kernels live in `shaders/` as clean, type-checked `.slang` modules (generics, `interface`s, `[Differentiable]`). No GLSL string templates or Python shader ASTs.
2. **Strict, slim C11 runtime:** Keep `csrc/pahoe_runtime.c` small and focused on the strict ABI (set 0, bindings `0..7`, push constants ≤ 128 B).
3. **Wave-size portability:** Subgroup shaders (`WaveActiveSum`, `WaveActiveMax`, etc.) must pass on both wave64/wave32 GPUs and Mesa Lavapipe (wave8) with `PAHOE_VALIDATION=1`.
4. **Tested scripts, reproducible measurements:** Keep examples as plain Python scripts under `examples/` that run headless in CI; store per-GPU measurements in `benchmarks/results/<gpu>.json`. Jupyter integration lives in the optional `editor`/`magic` helpers rather than tracked `.ipynb` files.
5. **Upstream Slang reproducers:** If you hit a Slang compiler quirk, save a minimal `.slang` snippet + flags in `repros/`.
6. **Namespace-qualified examples and docs:** Avoid bare `from pahoe.<submodule> import Symbol` in `examples/`, `apps/`, and markdown snippets. Always import modules/aliases (e.g. `pahoe_codecs.*` vs `zarr_codecs.*`, `pa_gpu.*` vs `pa.*`, `pak.*` vs `ak.*`) so GPU vs upstream CPU calls stay obvious at every call site (enforced by `scripts/check_docs_sync.py`).

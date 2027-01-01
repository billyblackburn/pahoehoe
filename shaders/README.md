# pahoehoe Slang shaders

[Back to README](../README.md) · [Programming model & ABI](../docs/standards/pahoe-programming-model.md) ·
[Tests](../tests/README.md) · [Native runtime](../csrc/README.md)

Pure Slang compute kernels compiled to SPIR-V and dispatched through one Vulkan runtime.
There are currently **82 `.slang` files / 17,473 lines / 491 `[shader("compute")]` entry points**
across the directories below. Installed wheels ship these under `pahoe/_shaders/`; source
checkouts load them from `shaders/` directly.

## Directory map

| Directory | Files | Lines | What lives here |
| --- | ---: | ---: | --- |
| [`array/`](array/) | 45 | 9,092 | Array API kernels: unary/binary/typed ops, integer word-packing (`int_ops`, `int64_ops`), complex64/128 arithmetic, reductions, scans, sorts, indexing, slicing, shape ops, casts, ML helpers |
| [`arrow/`](arrow/) | 7 | 1,687 | Arrow validity bitmaps/Kleene logic, numeric profiling, features/transforms, offsets, tables (`table`, `table_f64`) |
| [`autodiff/`](autodiff/) | 5 | 261 | Differentiable MLP/SiLU-MSE kernel and neural-field forward/backward/Adam/render kernels using `bwd_diff()` |
| [`core/`](core/) | 1 | 35 | Reusable `activations.slang` module: `IActivation`, `Relu`, `Silu`, `Gelu` (imported by ops/autodiff) |
| [`domains/`](domains/) | 6 | 406 | Reference apps/workloads: Gray-Scott reaction-diffusion, N-body simulation, Maxwell FDTD forward/backward/loss/core |
| [`fft/`](fft/) | 3 | 1,347 | Float32/float64 complex FFT and float64 real FFT helpers |
| [`linalg/`](linalg/) | 2 | 1,381 | Dense tiled linear algebra (float32 and float64) used by `pahoe.linalg` |
| [`ndimage/`](ndimage/) | 1 | 295 | Filters: convolution, median/bilateral/rank morphology, coordinate mapping |
| [`nn/`](nn/) | 4 | 1,404 | Torch-op-style kernels, fused attention/softmax/rmsnorm, GGUF quantized matmul, HMC, minimal Llama |
| [`ops/`](ops/) | 2 | 91 | Small showcase kernels: generic `axpby_act` activations and tiled `matmul` |
| [`random/`](random/) | 2 | 536 | Philox RNG kernels (float32 and float64) |
| [`sparse/`](sparse/) | 2 | 299 | CSR conversion, diagonal extraction, transpose count/scatter, SpMM (float32 and float64) |
| [`spatial/`](spatial/) | 2 | 639 | Spatial distance/kernel operations (float32 and float64) |

## Strict Vulkan ABI

Every kernel follows the same contract so one C dispatcher can launch all of them:

- Descriptor **set 0** only, with contiguous **`STORAGE_BUFFER` bindings `0..N-1`** (`1 <= N <= 8`).
  Use `[[vk::binding(i, 0)]]` with `StructuredBuffer<T>` / `RWStructuredBuffer<T>` or
  `ByteAddressBuffer` / `RWByteAddressBuffer`.
- Push constants live in one `[[vk::push_constant]] ConstantBuffer<Params> pc;` block of at most
  **128 bytes**. Scalar/vector fields are reflected and packable by keyword; array/nested layouts
  can be passed as raw `push=<bytes>` with an explicit `grid=`/`threads=`.
- Compute entry points are marked `[shader("compute")]` with explicit `[numthreads(tx, ty, tz)]`.
- Subgroup reductions use a wave-size-portable loop
  (`for (uint k = lane; k < num_waves; k += wave_size)`), not hard-coded 32/64-lane assumptions, so
  kernels work across NVIDIA warp32, AMD wave32/64, and Lavapipe wave8/16.
- Complex64 does not rely on `shaderFloat64`; float64/complex128/i64 paths are capability-gated by
  the runtime via `Device.info()` and raise loudly when unsupported.

The full contract is in [`docs/standards/pahoe-programming-model.md`](../docs/standards/pahoe-programming-model.md).

## Loading, inspecting, and authoring

Built-in sources are readable from Python — no hidden generated strings:

```python
import pahoe

print(pahoe.shader_names()[:5])
src = pahoe.shader_source("ops/axpby_act.slang")

kern = pahoe.slang_kernel(
    module="ops/axpby_act.slang",
    entry="axpby_silu",
)
pahoe.show(kern)          # reflected buffers, push fields, threadgroup, SPIR-V size
kern(a_buf=a, b_buf=b, out_buf=out, alpha=1.25, beta=-0.75)
```

- **Arbitrary inline Slang:** `pahoe.slang_kernel(raw_source)` or
  `pahoe.slang_kernel(source=raw_source, entry="...")` — same cached/reflected path.
- **Body template:** `pahoe.slang_kernel(body, buffers={...}, params={...})` generates contiguous
  bindings, a `pc` struct, and an optional `pc.n` guard; `"byte"` / `"rw byte"` emit byte-address
  buffers.
- **Expression shorthand:** `pahoe.elementwise("a * x + sin(y)", inputs=("x", "y"), params={"a": "float"})`.
- **Inspecting runtime objects:** `pahoe.show(obj)` prints structured summaries for any `Array`,
  `Buffer`, `Kernel`, `Device`, or `AdvisedReport`.
- **Caching:** in-process Slang compilation with `slangc` reflection fallback; compiled `.spv` +
  reflection `.json` entries live in `~/.cache/pahoehoe/spv` (override with `PAHOE_CACHE_DIR`).
  Imported `.slang` module bytes are part of the cache key.
- **Precompiled bundles (optional):** built-in kernels can also be loaded from a precompiled
  SPIR-V + reflection bundle (`PAHOE_PRECOMPILED_DIR` or a packaged `pahoe/_spv/manifest.json`),
  keyed by source SHA-256/entry/optimization/specialization with runtime fallback to compilation.
  Release wheels/sdists include a generated wheel-scoped `pahoe/_spv` bundle (built from the 75
  shipped shader files during `pixi run test-lavapipe-bundle`); source checkouts regenerate it
  with [`scripts/precompile_builtin_spv.py`](../scripts/README.md#precompile_builtin_spvpy) or fall
  back to Slang compilation. Inline/user kernels and `@pahoe.fuse` are never precompiled.

### Multi-entry modules and legacy ABI

Some built-in files declare separate binding sets for different entries at overlapping binding
numbers (for example `arrow/validity.slang` and `arrow/profile.slang`). Inline/module loading
filters module-level reflection down to the SPIR-V variables used by the selected entry; entries
whose used bindings are non-contiguous (such as `arrow/validity.slang::is_not_null_bits`, which
uses bindings 0 and 2) continue to work through the explicit
`Device.load_slang(path, entry=..., num_buffers=..., push_bytes=...)` /
`Device.cached_kernel(...)` path with a dummy middle buffer. Prefer `slang_kernel(module=...)` for
new kernels with contiguous used bindings.

## Adding or changing a shader

1. Keep bindings contiguous on set 0 and push constants inside one `pc` block (`<= 128` bytes).
2. Mark the entry `[shader("compute")]` + `[numthreads(...)]`; keep entry names descriptive and
   unique within the file.
3. Add or update numerical parity tests under [`tests/`](../tests/README.md); CPU Lavapipe runs
   should pass as well as RADV/NVIDIA.
4. Check the reflected layout with `pahoe.show(kern)` and run `pixi run lint` plus the relevant
   pytest slice. Rename or move files carefully: Python loaders reference shader paths as strings,
   and `scripts/check_docs_sync.py` checks documentation links and counts.

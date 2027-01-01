# pahoehoe Programming Model & Runtime Contract

This document is the normative runtime contract for `pahoehoe` (`import pahoe`). It defines the
rules that span all four conformance surfaces and the custom-kernel bridge so contributors,
downstream libraries, and coding agents have one authoritative reference.

Normative keywords (**MUST**, **MUST NOT**, **SHOULD**, **MAY**) follow RFC 2119 and map to
runtime checks and tests in this repository.

## 1. Scope and non-goals

`pahoehoe` is **not** a new programming language or DSL — it defines no grammar, parser, AST, or
standalone language compiler. Its stack is:

- **Host language:** Python (`>=3.10`).
- **Conformance surfaces:** [Array API 2025.12](array-api.md),
  [NumPy NEP-13 / NEP-18 + `__array__`](numpy-protocol.md),
  [DLPack v1.0 / v0.8](dlpack.md), and [Arrow C Data](arrow-c-data.md).
- **Shader language:** upstream [Slang](https://shader-slang.org/).
- **Uniquely `pahoehoe`:** dispatch semantics, residency and fallback rules, explicit `Device` /
  `Buffer` ownership, and the custom-kernel Vulkan ABI.

**Non-goals & dependency boundary:**

- `numpy` **MUST** remain the only required Python dependency.
- `import pahoe` **MUST NOT** eagerly import optional libraries (`scipy`, `polars`, `duckdb`,
  `pandas`, `pyarrow`, `PIL`, `marimo`, `arviz`, `lonboard`, `scikit-learn`, or `torch`).
- Full domain runtimes and frameworks (SciPy solvers, dataframe engines, PyTorch / ExecuTorch,
  photonics FDTD, and LLM runtimes) remain upstream.

## 2. Data and device ownership model

- **Not an `ndarray` subclass:** `isinstance(x, np.ndarray)` **MUST** be `False` for every
  `pahoe.Array`.
- **Contiguous zero-offset buffer invariant:** Every `pahoe.Array` wraps one contiguous,
  zero-offset Vulkan `STORAGE_BUFFER` (`pahoe.Buffer`).
  - `reshape()` returns a zero-copy view over the same `Buffer`.
  - `copy()` and `np.reshape(..., copy=True)` allocate a distinct `Buffer`.
  - `bool_` is stored as 32-bit `int32` inside Vulkan SSBOs.
- **Explicit `Device` ownership:** Every `Buffer`, `Kernel`, and `ExternalSemaphore` belongs to
  exactly one `Device`.
  - Using a closed `Device`, `Buffer`, `Kernel`, or `ExternalSemaphore` **MUST** raise
    `RuntimeError`.
  - Passing mismatched `Device` handles to `Kernel.dispatch`, `Device.flush_sync`, GPU `out=`, or
    `asarray(..., copy=False)` **MUST** raise `ValueError`. The runtime **MUST NOT** silently
    migrate buffers across devices.
  - Explicit cross-device movement uses `x.to_device(dev)` or `pahoe.from_dlpack(x, device=dev)`
    (zero-copy over `kDLVulkan = 7` when both `Device` handles share the same 16-byte Vulkan
    `deviceUUID`).

## 3. Dispatch model

### Array API 2025.12 (`pahoe.array_api`)

- `x.__array_namespace__(api_version)` returns `pahoe.array_api` (version strings
  `"2022.12"`–`"2025.12"` accepted; unsupported versions raise `ValueError`).
- `pahoe.array_api` **MUST** expose 2025.12 promotion rules, `can_cast` semantics, tuple returns
  (`meshgrid`, `broadcast_arrays`, `devices()`), and `__array_namespace_info__()` introspection.

### NumPy protocol (`__array__`, NEP-13, NEP-18)

- **`__array__` (NumPy 2.0):** `Array.__array__(dtype=None, copy=None)` **MUST** raise
  `ValueError` when `copy=False` because device memory cannot be aliased as a host `ndarray`.
- **NEP-13 (`__array_ufunc__`):**
  - Supports `__call__`, `reduce` (default `axis=0`), `accumulate`, `outer`, GPU `out=` (mutating
    `dst.buffer` in place so views and shareable buffers observe updates, with broadcasting and
    `casting=` enforcement), `where=` paired with `out=`, and multi-output ufuncs (`divmod`,
    `modf`).
  - Mixing a `pahoe.Array` with Python scalars or plain `np.ndarray` operands executes on the
    `Array`'s `Device` and returns a `pahoe.Array` on that same `Device`.
- **NEP-18 (`__array_function__`):**
  - Dispatches registered NumPy, `np.fft.*`, and `np.linalg.*` functions (including GPU `out=`
    where supported).
  - `np.can_cast` **MUST** follow NumPy `casting=` rules (for example,
    `np.can_cast(int32_arr, np.float32, casting="safe")` is `False`), whereas `pahoe.can_cast` /
    `pahoe.array_api.can_cast` follow Array API 2025.12 rules.
- **Deferral & loud failure:**
  - Third-party `__array_ufunc__` objects (including `__array_ufunc__ = None`) and `np.ndarray`
    subclasses (for example `np.ma.MaskedArray`) **MUST** receive `NotImplemented` from
    `__array_ufunc__`, `__array_function__`, and Python arithmetic / bitwise / comparison / `@`
    operators (including `__rmatmul__`).
  - Unsupported ufunc methods (`at`, `reduceat`), `where=` without `out=`, `initial=` on
    reductions, and unimplemented NumPy array functions **MUST** return `NotImplemented`.

## 4. Residency, transfers, and fallbacks

- **Explicit host boundaries:** Data enters the GPU via `pahoe.asarray` or creation ops and leaves
  explicitly via `.to_numpy()` or `np.asarray(x)` (`copy=None` / `True`).
- **Zero-transfer hot paths:** Composed GPU pipelines over native dtypes (`float32`, `int32`,
  `bool_`, `float64`, `complex64`, `complex128` within `<= 4D`) **MUST** execute with zero host
  transfers (`Device.stats().uploads == 0` and `downloads == 0`).
- **Lazy command batching:** Dispatches batch up to `256` per command buffer with
  compute-to-compute memory barriers and flush automatically on download, `Device.sync()`,
  `Device.flush_sync()`, or batch limit.
- **Observability:** Transfers and dispatches **MUST** be reflected in `Device.stats()` /
  `Device.reset_stats()` and printed to `stderr` when `PAHOE_TRACE=1`.
- **Host-staged fallbacks:** The following paths stage through host NumPy today to preserve exact
  correctness:
  - Non-`int32` integer widths (`int8`, `int16`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`)
    for ops whose shaders assume 32-bit `int32` slots.
  - `complex128` transcendentals and `pow` (and `complex64` `pow` above 4D).
  - General `linalg.eig` / `linalg.eigvals`.
  - `> 4D` shape ops and sub-32-bit packed slice assignment.
  - Default CPU-staged DLPack (`__dlpack_device__() == (1, 0)`).
  - Fallbacks **MUST** remain observable through `Device.stats()` / `PAHOE_TRACE=1`.
- **External memory & sync (`kDLVulkan = 7` / vendored `vkinterop`):**
  - Opt-in via `empty_shareable`, `export_vulkan_dlpack`, `export_external_buffer`,
    `import_external_buffer`, `export_semaphore`, `import_semaphore`, and `Device.flush_sync`.
  - `export_vulkan_dlpack(arr, copy=False)` **MUST** alias the backing memory FD or raise
    `BufferError`.
  - `bool_` (32-bit SSBO vs. 8-bit `kDLBool`) and non-contiguous or non-zero-`byte_offset` Vulkan
    imports **MUST** raise loudly (`NotImplementedError` / `BufferError`).
  - `pahoe.dlpack.capabilities(dev)` **MUST** report only dynamically probed device support
    (`OPAQUE_FD`, `DMA_BUF`, external/timeline semaphores).
  - DLPack GPU zero-copy is same-backend only (`kDLVulkan` ↔ `kDLVulkan`). Cross-API zero-copy
    demos live in [`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop).

## 5. Custom-kernel ABI (Vulkan 1.2+ & Slang)

- **One inline authoring API:** `pahoe.slang_kernel(source=...)` (or the first positional
  argument when `buffers=` is omitted) compiles arbitrary Slang via `compile_kernel`;
  `slang_kernel(module=...)` loads built-in or user `.slang` files (`pahoe.shader_source` /
  `pahoe.shader_names` expose sources); `slang_kernel(body, buffers={...}, params={...})`
  generates ABI boilerplate; and `elementwise(...)` is a thin expression shorthand over
  `slang_kernel`. All return the same reflected `Kernel` with `.slang_source`, `.describe()`,
  `.summary()`, keyword dispatch, and raw `push=<bytes>` support for push layouts that
  reflection cannot pack as scalar/vector fields. `Device.cached_kernel(path, num_buffers,
  push_bytes)` remains an internal-compatible file loader.
- **Strict binding ABI:** Every kernel **MUST** use descriptor set `0`, contiguous
  `STORAGE_BUFFER` bindings `0..N-1` (`1 <= N <= 8`), and push constants `<= 128` bytes.
  Violations **MUST** fail loudly at pipeline creation / load time.
- **SPIR-V compilation flags:** Upstream Slang compiles directly to SPIR-V with
  `-emit-spirv-directly -fvk-use-entrypoint-name -O0` (in-process `libslang-compiler.so` with
  `PAHOE_SLANGC` / `slangc` fallback). The `slangc` fallback applies to both file and inline
  sources, parses `-reflection-json` into the same reflection metadata, and **MUST** raise loudly
  for in-process-only features (link-time `specialize=` and optimization above `default`).
- **Reflection & loud errors:** In-process reflection backs `Kernel.describe()` (with parsed
  `slangc -reflection-json` as fallback, without custom user attributes). Unknown kwargs,
  missing push-constant fields, and missing entry points **MUST** raise explicit errors.
- **SPIR-V disk cache:** Compiled `.spv` modules and reflection `.json` sidecars are cached
  under a SHA-256 key derived from the compiler version, entry point, target/profile,
  optimization level, defines, extra flags, source bytes, specialization arguments, and all
  included `.slang` module bytes (`PAHOE_CACHE_DIR` override). Both file and inline kernels use
  the same cache directory and clearing removes both sidecars.
- **Optional precompiled built-in SPIR-V:** Built-in `.slang` kernels can be loaded from a
  precompiled bundle (`pahoe/_spv/manifest.json` in a wheel, or `PAHOE_PRECOMPILED_DIR`). Records are
  keyed by the built-in shader's source SHA-256 plus entry point, optimization level, and link-time
  specialization, and carry SPIR-V bytes plus the same reflection metadata (or explicit ABI metadata
  for multi-entry modules whose reflected bindings do not match the requested ABI). Hits go through
  the same strict ABI validation and Vulkan pipeline creation as runtime compilation; stale,
  missing, or corrupt records fall back to the normal Slang compiler/cache path. Inline user
  kernels, `@pahoe.fuse`, and generated kernels are never precompiled. `PAHOE_NO_PRECOMPILED=1`
  disables lookup. [`scripts/precompile_builtin_spv.py`](../../scripts/precompile_builtin_spv.py)
  records bundles from a discovery workload (built-in sources only). Release wheels and sdists
  include a generated wheel-scoped bundle under `pahoe/_spv/` (built during the full Lavapipe CI
  test run by `pixi run test-lavapipe-bundle`, gitignored in source checkouts, and included via
  `sdist.include`); source checkouts without a generated bundle fall back to Slang compilation.
- **Capability gating:** Optional Vulkan features (`shaderFloat64`, `shaderInt64`, external
  memory/semaphore extensions) **MUST** be gated on runtime `Device.info()` / `capabilities(dev)`
  probes and raise loudly when unavailable.
- **Wave-size portability:** Subgroup reductions (`WaveActiveSum`, `WaveActiveMax`,
  `WaveActiveMin`) **MUST** loop `for (uint k = lane; k < num_waves; k += wave_size)` (guarding
  32/64-lane fast paths with `WaveGetLaneCount()`) so kernels stay correct across NVIDIA warp32,
  AMD wave32/wave64, and Mesa Lavapipe wave8.

### Runtime environment variables

- `PAHOE_VALIDATION=1` — Enable `VK_LAYER_KHRONOS_validation`.
- `PAHOE_FORCE_STAGING=1` — Force discrete-GPU `DEVICE_LOCAL` + staging transfers even on APUs.
- `PAHOE_REQUIRE_VULKAN=1` — Fail pytest loudly instead of skipping if no Vulkan ICD exists.
- `PAHOE_TRACE=1` — Print dispatch and host ↔ device transfer traces to `stderr`.
- `PAHOE_CACHE_DIR=/path` — Override the SHA-256 `.spv` disk cache directory.
- `PAHOE_PRECOMPILED_DIR=/path` — Override optional precompiled built-in SPIR-V bundle directory (default: packaged `pahoe/_spv/` if present).
- `PAHOE_NO_PRECOMPILED=1` — Disable precompiled built-in SPIR-V lookup and force Slang compilation/disk cache.
- `PAHOE_SLANGC=/path` — Override `slangc` executable path (used when falling back from in-process compilation).

## 6. Conformance and versioning

Each surface has an authoritative spec doc and dedicated test suite under `tests/conformance/`:

- **Array API 2025.12** — [`array-api.md`](array-api.md) (`scripts/run_array_api_tests.sh`,
  `pytest -v tests/conformance/array_api/`).
- **DLPack** — [`dlpack.md`](dlpack.md) (`pytest -v tests/conformance/dlpack/`).
- **Arrow C Data** — [`arrow-c-data.md`](arrow-c-data.md) (`pytest -v tests/conformance/arrow/`).
- **NumPy NEP-13 / NEP-18** — [`numpy-protocol.md`](numpy-protocol.md)
  (`pytest -v tests/conformance/numpy_protocol/`).

Full runtime verification **MUST** pass with zero Vulkan Validation Layer errors on both hardware
and CPU Lavapipe:

```bash
pytest -v tests/conformance/
pixi run test-vvl
pixi run test-lavapipe
```

**Versioning & extension stability:**

- `pahoe.array_api.__array_api_version__` and the official `array-api-tests` target version
  **MUST** move together.
- Native extensions (`linalg`, `sparse`, `spatial`, `random`, `fft`, `ndimage`) and optional
  vertical adapters **MUST** remain lazily loaded, **MUST NOT** add required dependencies beyond
  `numpy`, and **MUST NOT** regress any of the four conformance surfaces.

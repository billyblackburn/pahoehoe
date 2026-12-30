# Array API 2025.12 conformance

**Status: green baseline.** `pahoe.array_api` passes the official
[`data-apis/array-api-tests`](https://github.com/data-apis/array-api-tests) suite for the
Python Array API 2025.12 standard:

- **Full suite:** `1496 passed, 0 failed, 5 skipped` at `max-examples=2` and `max-examples=10`; also `1496 passed, 5 skipped` at `--max-examples=25` and `--max-examples=50` on Steam Deck RADV and `--max-examples=2` with VVL on Mesa Lavapipe after the 2026-12-30 deep-fuzz hardening pass (see "Deep-fuzz hardening" below).
- **Target version:** `2025.12` (matches `pahoe.array_api.__array_api_version__`).
- **Namespace:** `xp = x.__array_namespace__("2025.12")` (module-like, hashable, stable `__name__`).
  Older API version strings (`2022.12`–`2024.12`) are still accepted for callers, while the
  namespace exposes 2025.12 return-type semantics (for example, tuples from `meshgrid`,
  `broadcast_arrays`, and `devices()`).
- **Backend:** the same `pahoe.Array`, Vulkan/Slang runtime, and C11 buffer model used by the
  NumPy NEP-13/NEP-18 bridge.

The 2023.12 baseline was extended through the exact 2024.12 and 2025.12 deltas in this same
namespace and runtime rather than a fork. Mixing new-spec behavior with old-spec test expectations
makes triage noisy, so the advertised version and the suite version move together.

## Reproduce

```bash
# Repo-level focused tests (namespace, integer dtypes, SciPy 2.0 integration)
pytest -v tests/conformance/array_api/

# Official full suite runner (clones array-api-tests, installs Hypothesis deps in a temp target)
scripts/run_array_api_tests.sh

# Focused official modules
scripts/run_array_api_tests.sh array_api_tests/test_has_names.py array_api_tests/test_signatures.py
```

The runner needs no runtime dependency changes to `pahoehoe`; `hypothesis`, `ndindex`, and
`pytest-json-report` are installed into a temporary target. Related docs:
[`dlpack.md`](dlpack.md), [`arrow-c-data.md`](arrow-c-data.md),
[`numpy-protocol.md`](numpy-protocol.md).

### CI

The opt-in [`.github/workflows/array-api.yml`](../../.github/workflows/array-api.yml) workflow
runs the official 2025.12 suite on Mesa Lavapipe + VVL for both `x86_64` and `aarch64`. It runs
weekly (Monday) and can be dispatched manually from **Actions → Array API Conformance → Run
workflow**, with an optional `max_examples` input (default `2`).

## Coverage summary

- **Namespace and introspection:** full 2025.12 function set, `__array_namespace_info__()`
  capabilities (`boolean indexing`, `data-dependent shapes`, `max dimensions: None`),
  defaults/dtypes/devices, `linalg` and `fft` extension namespaces (including `eig`/`eigvals`),
  `broadcast_shapes`, tuple returns for `meshgrid`/`broadcast_arrays`/`devices()`,
  `finfo`/`iinfo`, `isdtype`, `can_cast`, `result_type` (weak Python/NumPy scalar promotion).
- **Dtypes:** `bool`, all eight standard integer dtypes (`int8`, `int16`, `int32`, `int64`,
  `uint8`, `uint16`, `uint32`, `uint64`), `float32`, `float64`, `complex64`, `complex128`.
  Namespace `dtypes()` reports all eight integers; `int32` remains the default integer/indexing
  dtype. NumPy integer arrays and scalars preserve their native integer dtype through
  `asarray`/`_cast`.
- **Operators and elementwise functions:** Array API 2025.12 promotion rules (including
  signed/unsigned widening and mixed-sign rules), Python-scalar weak promotion with
  float/complex scalar kind upgrades, comparisons, bitwise/shift ops, unary/binary functions,
  complex arithmetic/conjugation/predicates, and IEEE `floor_divide`/`remainder` signed-zero
  and infinity edge fixes for float32/float64 plus float64 `sqrt`/division edge fixes.
- **Reductions, scans, and ordering:** reductions, cumulative ops (including `include_initial`
  and accumulation dtypes), sorting/argsort (stable descending tie order preserved via an
  order-reversing key), searching, unique/set functions, quantiles, `where`/`select`, and
  indexing/scatter helpers.
- **Shape/manipulation/linalg:** slicing, fancy/boolean getitem and basic setitem (including
  host-staged mixed advanced indexing with tuples of `Array`/NumPy/list indices), >4D
  broadcast/shape ops, `broadcast_shapes`, tuple-returning `meshgrid`/`broadcast_arrays`,
  `tile`/`repeat`/`roll`/`concat`, `matmul`, `vecdot` (including complex-first-argument
  conjugation), `trace`, `outer`, `eig`/`eigvals` (complex64 for float32/complex64 inputs and
  complex128 for float64/complex128 inputs), and linalg helpers, plus array-valued `rtol`
  broadcasts in `pinv`/`matrix_rank`.
- **DLPack/FFT:** 2025.12 DLPack protocol tests and `xp.fft` extension tests pass; DLPack keeps
  CPU-staged default behavior and advertises Vulkan GPU sharing only when native support is
  present.
- **SciPy 2.0 default dispatch (`scipy==2.0.0rc1`, NumPy `2.5.5`, Python `3.12.16`, `SCIPY_ARRAY_API` unset):**
  `test_scipy2_array_api.py` passed (`3 passed`) on both Steam Deck RADV + VVL and Mesa Lavapipe +
  VVL across `scipy.special`, `scipy.fft`, `scipy.linalg`, `scipy.ndimage`, `scipy.signal`, and
  `scipy.stats`; full `tests/conformance/` passed (`65 passed, 0 skipped`), `tests/test_scipy_bridge.py`
  passed (`9 passed`), `examples/scipy_quickstart.py` converged (`fun=1.883e-13`), and the README
  `quadratic` snippet converged (`fun=1.194e-12`).

## Known host-staged fallbacks (audited)

Audited across `python/pahoe/array.py`, `python/pahoe/linalg.py`, and `python/pahoe/fft.py`. All
fallbacks keep conformance green and return a `pahoe.Array` on the input device; none silently
moves data across devices.

- **Non-`int32` integer widths:**
  - **GPU-native (zero host downloads):** `int8`, `uint8`, `int16`, `uint16`, `uint32` (always,
    via word-packed `shaders/array/int_ops.slang`, zero 8/16-bit storage extensions) and
    `int64`, `uint64` (capability-gated on `shaderInt64`, via `shaders/array/int64_ops.slang`)
    for fill/copy/`out=`, unary/predicates, 4D-broadcast binary ops, cross-width casts
    (including `float32`/`bool_`, and `float64` when supported), `sum`/`prod`/`min`/`max`/
    `all`/`any` reductions, `where`, `permute_dims`, `broadcast_to`, plus basic slicing for
    `uint32`/`int64`/`uint64`.
  - **Host-staged:** sub-32-bit slicing/shape ops beyond `permute_dims`/`broadcast_to`,
    non-`int32` sorting/scans/searching/set ops, fancy/boolean indexing, integer `matmul`, and
    `bincount`/`histogram`/`rankdata` (plus `int64`/`uint64` when `shaderInt64` is absent).
- **Complex transcendentals and `pow`:**
  - **GPU-native (zero host downloads):** `complex64` (`neg`, `abs`, `square`, `reciprocal`,
    `exp`, `exp2`, `log`, `log2`, `log10`, `log1p`, `expm1`, `sqrt`, `sin`, `cos`, `tan`, `sinh`,
    `cosh`, `tanh`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`, `pow`, `conj`, `real`,
    `imag`, `angle`, `+`, `-`, `*`, `/`, `==`, `!=`, `matmul` with C99 Annex G special-value
    handling) and `complex128` (`neg`, `abs`, `square`, `reciprocal`, `conj`, `real`, `imag`,
    `+`, `-`, `*`, `/`, `matmul`).
  - **Host-staged:** `complex64`/`complex128` `prod` (elementwise complex reductions with
    `axis=()` remain a casted copy), complex `round` (component-wise half-even), complex
    `cumulative_sum`/`cumulative_prod`, and complex `unique*` (distinct-NaN host fallback);
    `complex128` transcendentals and `pow` (since SPIR-V `GLSL.std.450` lacks `float64`
    transcendentals) stay on NumPy's IEEE/C99 complex paths; `complex64` `pow` with `>4D`
    broadcast shapes stages through the same host fallback.
  - **Huge-argument complex64 trig:** `exp`/`exp2`/`sinh`/`cosh`/`tanh`/`sin`/`cos`/`tan`
    use a float32-only Payne–Hanek `c_sincos` range reduction for `|imag| > 1e4` (256-bit
    `2/π` table, 32-bit integer math; no `shaderFloat64`/`shaderInt64` requirement).
- **`>4D` broadcast/shape ops and advanced indexing:**
  - **GPU-native (zero host downloads):** 4D basic slice `__setitem__` across 32/64/128-bit
    dtypes (`float32`, `int32`, `uint32`, `bool_`, `float64`, `complex64`, `int64`, `uint64`,
    `complex128`) via `shaders/array/slice_set.slang` with self-aliasing safety.
  - **Host-staged:** `>4D` ops, mixed advanced indexing, and sub-32-bit packed slice
    `__setitem__`/`__getitem__` stage through host NumPy (`array.py`).
- **General eigensolver & degenerate linalg paths:** `linalg.eig` / `linalg.eigvals` (batched
  non-symmetric), complex `pinv`, and rank-deficient orthonormal completion
  (`_complete_orthonormal_cols`) stage through host NumPy (`linalg.py`).
- **Complex interop/linalg fallbacks:** `where` on complex dtypes, complex128 indexing/compaction
  (`take`, `take_along_axis`, `compress`, `put`, boolean `__setitem__`; complex64 indexing remains
  GPU-native via `index_f64`), complex `linalg` routines (`cholesky`, `det`, `slogdet`, `inv`,
  `solve`, `qr`, `svd`/`svdvals`, `matrix_rank`, `vector_norm`, `matrix_norm`, `diagonal`, and
  `matrix_power` via `inv`/matmul), and complex reduction `prod` stage through host NumPy with
  dtype/shape semantics preserved. Scalar boolean `__getitem__`, empty-axis accumulation dtypes,
  `take_along_axis` default-axis semantics, and exact uint64 `asarray` conversions are covered by
  focused conformance tests.
- **Scalar control-flow readbacks:** data-dependent output lengths/bounds (`nonzero`, `flatnonzero`,
  `argwhere`, `unique*`, `bincount`, `histogram`, `searchsorted` sorter validation) and solver
  singularity checks (`cholesky`, `solve`, `lstsq` rank) read back a scalar flag/count only.
- **Explicit host boundaries:** `Array.to_numpy()`, `__array__()`, scalar conversions
  (`__bool__`/`__int__`/`__float__`/`__complex__`/`__index__`), cross-device `to_device()`, and
  `_ScipyFftBackend.__ua_function__()` return host data when requested by the protocol.

## Deep-fuzz hardening (2026-12-30)

Deeper official-suite runs at `--max-examples=25` surfaced and fixed:
- complex64 huge-imaginary `exp`/`cosh`/`sinh`/`tanh` accuracy via float32-only Payne–Hanek
  range reduction in `shaders/array/complex_ops.slang` (plus double-angle `tanh` to avoid
  `2*y` overflow);
- float32 scalar/broadcast `divide`, `floor_divide`, `remainder`, and `fmod` accuracy via
  `f_div_ieee`/`f_floor_div` helpers in `shaders/array/binary.slang` and `typed_binary.slang`;
- complex `round`, `cumulative_sum`/`cumulative_prod`, and `unique*` host fallbacks;
- >4D `where` broadcasts and 5D batched `linalg.solve`;
- `expand_dims` out-of-range `IndexError` and empty host-int boolean-mask `__setitem__` no-op.

Regression coverage lives in
[`tests/conformance/array_api/test_hardening_regressions.py`](../../tests/conformance/array_api/test_hardening_regressions.py)
(9 tests). Verification after fixes: RADV official suite **1496 passed, 5 skipped** at
`--max-examples=25` and `--max-examples=50`; Lavapipe + VVL official suite **1496 passed, 5 skipped** at
`--max-examples=2`; targeted 9-module RADV run **961 passed, 5 skipped** at `--max-examples=25`.

## Remaining work

- Consider native GPU kernels for non-`int32` integer widths, `complex128` transcendentals and
  `pow`, `eig`/`eigvals`, `>4D` host fallback paths, and sub-32-bit packed slice assignment
  (optional performance work after conformance).
- Keep 2025.12 green at deeper example counts and in the opt-in Lavapipe + VVL CI workflow;
  future Array API revisions can follow the same delta approach.

<details>
<summary>Baseline history &amp; completed fix checklist (archived)</summary>

### Baseline progress (`max-examples=2` unless noted)

| Run | Modules | Result |
| --- | --- | --- |
| Initial (before namespace patch) | `test_has_names.py` | **165 passed, 41 failed** |
| Initial (before namespace patch) | `test_array_object.py`, `test_signatures.py`, `test_data_type_functions.py` | **173 passed, 18 failed, 48 skipped** |
| After namespace + method patch | `test_has_names.py`, `test_array_object.py`, `test_signatures.py`, `test_data_type_functions.py` | **425 passed, 9 failed, 11 skipped** |
| After patch | `test_has_names.py` | **206 passed, 0 failed** |
| Batch 2 (initial) | `test_creation_functions.py`, `test_manipulation_functions.py`, `test_inspection_functions.py`, `test_utility_functions.py`, `test_constants.py` | **29 passed, 10 failed, 3 skipped** |
| Batch 2 (after complex64/128 fixes) | same modules | **37 passed, 2 failed, 3 skipped** |
| Batch 2 (after repeat/nonzero fixes) | same modules | **38 passed, 1 failed, 3 skipped** |
| Batch 2 (after >4D shape fallback) | same modules | **39 passed, 0 failed, 3 skipped** |
| Batch 3 | `test_dlpack.py`, `test_sorting_functions.py`, `test_searching_functions.py`, `test_set_functions.py`, `test_statistical_functions.py`, `test_utility_functions.py` | **25 passed, 0 failed, 7 skipped** |
| Batch 4 (after >4D fallback + complex pow) | `test_linalg.py`, `test_fft.py`, `test_operators_and_elementwise_functions.py` (max-examples=1) | **204 passed, 0 failed, 38 skipped** |
| Batch 5 | `test_array_object.py`, `test_data_type_functions.py`, `test_signatures.py` (max-examples=2) | **224 passed, 4 failed, 11 skipped** |
| Special cases | `test_special_cases.py` (max-examples=1) | **472 passed, 0 failed** |
| After native integer dtypes (host-staged) | all `array_api_tests/` modules (max-examples=2 and 10) | **1278 passed, 0 failed, 58 skipped** |
| After Array API 2024.12 delta | all `array_api_tests/` modules (max-examples=2) | **1483 passed, 0 failed, 14 skipped** |
| After Array API 2025.12 delta | all `array_api_tests/` modules (max-examples=2 and 10) | **1496 passed, 0 failed, 5 skipped** |

### Completed conformance fixes

- Exposed `xp.linalg` (`cholesky`, `cross`, `det`, `diagonal`, `eigh`, `eigvalsh`, `inv`,
  `matmul`, `matrix_norm`, `matrix_power`, `matrix_rank`, `matrix_transpose`, `outer`, `pinv`,
  `qr`, `slogdet`, `solve`, `svd`, `svdvals`, `tensordot`, `trace`, `vecdot`, `vector_norm`) and
  `xp.fft` extensions; added `tensordot` and `Array.to_device` / `__complex__` / `__index__`.
- Added namespace info (`default_device`, `devices()`, boolean indexing capability; 2025.12
  now returns a tuple) and signature fixes (`reshape(copy=)`, `astype(device=)`, `from_dlpack(copy=)`,
  `linspace(endpoint=)`); `finfo()` returns Python float scalar fields.
- `arange()` defaults to `int32` for all-integer arguments; `broadcast_arrays` returned a list
  in 2023.12 (tuple in 2025.12); `nonzero` rejects 0-D input; basic slice/tuple/Ellipsis
  `__setitem__` is supported.
- Complex64/128: component predicates, `abs`, `eye`, `tril`/`triu`, `tile`, `repeat`, slicing,
  `roll`/FFT shifts, `concat` (including `axis=None`), equality/arithmetic, transcendentals,
  special-value masks, complex `pow`, `sum`, `pinv`, and `fftfreq`/`rfftfreq` dtype kwargs.
- Linalg fixes: namespace recursion, `cross` broadcasting, `vecdot` conjugation and invalid-shape
  checks, `tensordot` empty/int32 handling, stable descending `argsort` tie order, `pinv` /
  `matrix_rank` array `rtol` broadcasts.
- Array API 2024.12/2025.12 deltas: float32/float64 `floor_divide`/`remainder` signed-zero and
  infinity edge fixes, host-staged mixed advanced indexing, `broadcast_shapes`, `eig`/`eigvals`,
  `meshgrid`/`broadcast_arrays`/`devices()` tuple returns, `max dimensions` capability, and weak
  Python-scalar `result_type` promotion.
- Integer dtype surface: all eight standard integer dtypes exposed and stored natively,
  promotion/scalar rules, `iinfo`, scalar conversions, and host-staged fallbacks for
  non-`int32` widths across elementwise ops, reductions/scans, cumulative ops, sorting/searching/
  set ops, indexing/scatter, shape/manipulation, extension helpers
  (`diff`/`gradient`/`trapezoid`/`quantile`/`bincount`/`histogram`/`rankdata`), and integer
  `matmul`/`outer`/`vecdot`/`trace`/`vector_norm`.
- Fixed IEEE float64 `sqrt` negative/`-0` and division signed-zero shader edge cases; fixed
  `complex128` scalar equality precision and `float64 -> complex64` casting.

</details>

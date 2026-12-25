# Array API conformance — baseline & gap checklist

**Target standard version:** `2023.12` (matches `pahoe.array_api.__array_api_version__`).
Keep 2023.12 as the green baseline before considering `2024.12` / `2025.12`; mixing
new-spec features with existing gaps makes triage noisy.

**Module under test:** `pahoe.array_api` (`xp = x.__array_namespace__("2023.12")`),
backed by the same Vulkan/Slang runtime and `pahoe.Array` used by the NumPy
NEP-13/NEP-18 bridge.

**Conformance tests in this repo:** `tests/conformance/array_api/` (namespace + SciPy 2.0
Array API integration). Related standards docs: [`dlpack.md`](dlpack.md),
[`arrow-c-data.md`](arrow-c-data.md), [`numpy-protocol.md`](numpy-protocol.md).

## Reproduce

```bash
scripts/run_array_api_tests.sh
# or a focused module:
scripts/run_array_api_tests.sh array_api_tests/test_has_names.py array_api_tests/test_signatures.py
```

The script clones `data-apis/array-api-tests` (with its `array-api` spec submodule) and
installs `hypothesis`, `ndindex`, and `pytest-json-report` into a temp target — no
runtime dependency changes to `pahoehoe`.

## Baseline progress (max-examples=2)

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
| **Full suite** | all `array_api_tests/` modules (max-examples=2) | **1169 passed, 4 failed, 58 skipped** |

Remaining failures / gaps:
- The only full-suite failures are 4 `array-api-tests` signature-setup `KeyError: 'self'`
  cascades for `__index__`/`__int__`/`__lshift__`/`__rshift__` because no fallback integer
  dtype (`xp.int64`) exists — tracked under the integer-dtype decision. All other
  2023.12 tests in the current suite pass (including `test_dlpack.py`, `test_fft.py`,
  `test_linalg.py`, `test_operators_and_elementwise_functions.py`, `test_special_cases.py`).
- Complex64/128 transcendentals and `pow` currently use host-staged NumPy fallbacks for
  conformance; native GPU shaders are a later performance optimization.
- >4D shape ops and basic slice assignment also have host-staged fallbacks for conformance.

## Gap buckets

### A. Missing API / signatures — fixed in this pass
- [x] Expose `xp.linalg` extension namespace (`cholesky`, `cross`, `det`, `diagonal`,
      `eigh`, `eigvalsh`, `inv`, `matmul`, `matrix_norm`, `matrix_power`,
      `matrix_rank`, `matrix_transpose`, `outer`, `pinv`, `qr`, `slogdet`, `solve`,
      `svd`, `svdvals`, `tensordot`, `trace`, `vecdot`, `vector_norm`).
- [x] Expose `xp.fft` extension namespace (`fft`, `ifft`, `fftn`, `ifftn`, `rfft`,
      `irfft`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq`,
      `fftshift`, `ifftshift`).
- [x] Add `tensordot` to the main namespace; implement GPU `cross`, `tensordot`,
      `matrix_power`.
- [x] Add `Array.to_device`, `Array.__complex__`, `Array.__index__`.
- [x] Add `__array_namespace_info__().default_device()`; report
      `boolean indexing: True` (it is implemented); keep `data-dependent shapes: True`.
- [x] Signature fixes: `reshape(..., *, copy=None)`, `astype(..., device=None)`,
      `from_dlpack(..., copy=None)`, `linspace(..., /, num, *, endpoint=True)`.
- [x] `finfo()` returns Python `float` scalar fields (`eps`, `max`, `min`,
      `smallest_normal`) and integer `bits`; still delegates extra fields to NumPy.
- [x] `__array_namespace_info__().devices()` returns a `list` for 2023.12.
- [x] `arange()` defaults to `int32` when all arguments are integers (otherwise
      `float32`), matching the standard's default dtype rule.
- [x] Complex64/128: `isnan`/`isinf`/`isfinite` (component predicates), `abs` (complex128),
      `eye` (real identity cast), `tril`/`triu` masks, `tile`, `repeat` (scalar and
      vector repeats), slicing/getitem, `roll`/`fftshift`/`ifftshift`,
      `concat` (including `axis=None` flatten), `equal`/`not_equal`, and
      complex128 `add`/`subtract`/`multiply`/`divide` arithmetic.
- [x] Linalg namespace recursion fix (`diagonal`/`matmul`/`matrix_transpose`/`outer`/
      `trace`/`vecdot`), `cross` broadcasting, `vecdot` complex-first-arg conjugation,
      `tensordot` empty/int32 handling.
- [x] `repeat` supports vector `repeats`; `nonzero` raises on 0-D input.
- [x] >4D shape fallback (host-staged) for elementwise binary broadcast, `broadcast_to`,
      `permute_dims`, and basic slicing (clears 5D `floor_divide`/`meshgrid`/`tensordot`).
- [x] Complex64/128 `pow`/`__rpow__` via NumPy IEEE complex power path.
- [x] `asarray` preserves 0-D shape for complex/Python scalars and 0-D ndarrays.
- [x] Basic indexing assignment (`x[()] = ...`, slices, tuples, Ellipsis) via host-staged
      `__setitem__`; `broadcast_arrays` returns a `list` for 2023.12.
- [x] Complex64/128 transcendental unary functions (`exp`, `expm1`, `log`, `log1p`,
      `log2`, `log10`, trig/hyperbolic/inverse, `sqrt`, `square`, `reciprocal`, `sign`)
      and complex special-value masks; `fftfreq`/`rfftfreq` dtype kwarg; complex `pinv`;
      complex128 `sum`.
- [x] IEEE float64 `sqrt` negative/-0 and division signed-zero fixes in shaders.
- [x] Full `array-api-tests` run recorded (1169 passed, 4 signature-cascade failures,
      58 skipped).
- [x] Scalar `result_type()` accepts Python/NumPy scalars (needed by SciPy 2.0's
      Array API promotion helpers).

### B. Missing dtype / hardware capability — tracked separately
These are the remaining failures in the smoke modules; keep them out of the
"missing API" bucket:
- [ ] Missing standard integer dtypes: `int8`, `int16`, `int64`, `uint8`, `uint16`,
      `uint32`, `uint64`. `pahoe.Array` currently supports `bool`, `int32`,
      `float32`, `float64`, `complex64`, `complex128`; narrow ints upcast to `int32`.
      Decide whether to implement natively (shader + buffer dtype support) or leave
      honestly absent via `__array_namespace_info__().dtypes()`.
- [ ] `complex128` indexing/slicing/`__getitem__`/`__setitem__` paths (tests fail
      during hypothesis data generation with `NotImplementedError: slicing is not
      implemented for dtype complex128`).
- [ ] `astype` to unsupported integer dtypes (cascade from missing dtypes).
- [ ] `test_signatures` `KeyError: 'self'` for `__index__`/`__int__`/`__lshift__`/
      `__rshift__` is an `array-api-tests` setup cascade when no fallback integer
      dtype (`xp.int64`) exists — re-check after dtype decision.

### C. Next steps
- [ ] Run the full suite (`scripts/run_array_api_tests.sh` with no module args,
      `--max-examples=2`) and record per-module pass/fail/skip counts.
- [ ] Group failures into **API/signature** vs **dtype/capability** (update this doc).
- [ ] Decide integer-dtype strategy; implement or document capability limits (clears the
      4 signature-setup `KeyError` cascades).
- [ ] Add an opt-in CI job / scheduled report for the full `array-api-tests` suite.
- [ ] Consider native kernels for complex transcendentals, >4D host fallback paths, and
      basic slice assignment (performance work after conformance).
- [ ] Once 2023.12 is green, evaluate moving to `2024.12` / `2025.12`.
- [ ] Add an opt-in CI job / scheduled report for `array-api-tests` against `2023.12`.
- [ ] Once 2023.12 is green, evaluate moving to `2024.12` / `2025.12`.
- [ ] Keep branding/packaging lightweight: same repo/runtime; optional extra or thin
      wrapper package later if a standalone Array API distribution is desired.
- [ ] Share the green report as a concrete artifact (GPU MODE / Slang Discord) —
      spec compliance + numbers, no hand-waving.

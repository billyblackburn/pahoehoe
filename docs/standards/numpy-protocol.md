# NumPy protocol compatibility surface (NEP-13 / NEP-18)

**Status:** implemented and conformance-tested on `pahoe.Array` as a compatibility layer over the same Vulkan + Slang kernel runtime (`__array__`, `__array_ufunc__`, `__array_function__`), kept separate from the strict Array API 2025.12 namespace.

> **Looking for what behaves differently?** See [`numpy-differences.md`](numpy-differences.md) for the concise, user-facing guide to intentional differences between `pahoe.Array` and `np.ndarray`.
>
> **Precision warning — Python literals default to 32-bit:** `np.array([1.2345678901234567])` is `float64`, while `pahoe.asarray([1.2345678901234567])` is `float32` and rounds to `1.2345679` per Array API 2025.12 `default_dtypes()` (`float32`/`complex64`/`int32`/`bool`). Pass `dtype=pahoe.float64`/`int64` explicitly, or upload a NumPy array/scalar to preserve its exact dtype. The same default applies to Python `float`/`complex` scalars mixed with integer or bool arrays and to dtype-less constructors. See [`numpy-differences.md`](numpy-differences.md) for the full rule and examples.

## Entry points & contract

- **Non-`ndarray` subclass & NumPy 2.0 `__array__`:** `isinstance(x, np.ndarray)` is `False`. Explicit host conversion uses `.to_numpy()` or `np.asarray(x)`. `__array__(dtype=..., copy=...)` honors NumPy 2.0 semantics (`copy=False` raises `ValueError` loudly because device buffers cannot be aliased as host NumPy memory).
- **Strict dtype policy:**
  - `pahoe.asarray(np_ndarray)` / `np.generic` preserves the exact NumPy dtype (`int8..64`, `uint8..64`, `float32/64`, `complex64/128`, `bool_`; `float16` unsupported, and `float64`/`complex128` raise `RuntimeError` outside `pahoe.cpu_fallback()` if the device lacks `shaderFloat64`). Python lists/tuples/scalars follow Array API 2025.12 `default_dtypes()` (`float32`, `complex64`, `int32`, `bool_`).
  - Float-promoting NumPy NEP-13/18 ops (`cov`, `corrcoef`, `average`, `sinc`, `mean`/`nanmean`/`var`/`std`/`nanvar`/`nanstd` on integers, `spacing`, `frexp`, `ldexp`, `fabs`, `deg2rad`, `rad2deg`, `modf`, `logaddexp2`, `heaviside`, and NEP-13 unary float-only ufuncs such as `sin`, `cos`, `exp`, `log`, `sqrt`, `acosh` on `int32/uint32/int64/uint64`) match NumPy `float64`/`complex128` promotion on `shaderFloat64`-capable GPUs (8/16-bit ints and `bool_` promote to `float32` because `float16` is not a storage dtype; GPUs without `shaderFloat64` stay on 32-bit float). NEP-18 `np.sum`/`np.prod`/`np.nansum`/`np.nanprod` use NumPy's `int64`/`uint64` accumulators (host-staged where required), while Array API `pahoe.sum`/`pahoe.prod` keep the 32-bit Array API accumulator split.
  - Intentional Array API vs NumPy splits: Python literals default to `float32`/`complex64`/`int32`/`bool_`, `(int32/int64, float32)` binary ops and `result_type` stay `float32` (Array API rule; NEP-18 `np.mean` on integers still promotes to `float64` on `shaderFloat64`-capable GPUs), and `floor_divide(±inf, finite)` returns `±inf` (Array API 2025.12) rather than `NaN`. `Array.T` follows NumPy and reverses all axes for every ndim (`.mT` swaps the last two axes).
  - 0-d outputs (e.g. `np.frexp(0-d)`, `np.bitwise_count(0-d)`, `np.cov(1-d)`) return 0-d `pahoe.Array` rather than host NumPy scalars to remain GPU-resident.
- **NEP-13 (`__array_ufunc__`):**
  - Covers **105 / 105 numeric top-level NumPy 2.5.5 ufuncs** (**100 / 105 execute natively on Vulkan**, including GPU-resident `spacing`; **5 niche ufuncs — `bitwise_count`, `frexp`, `ldexp`, `gcd`, and `lcm` — are host-staged via NumPy** for exact multi-width integer/subnormal parity and increment `device.stats().staged_ops`). Selected dtype edge cases on otherwise-native ufuncs also stage through NumPy and count in `staged_ops`: complex ordering/max/min/argmin/argmax/logical ops, integer/bool `np.reciprocal`, bool-array arithmetic with non-bool scalars, and `bitwise_and`/`bitwise_or`/`bitwise_xor` `reduce`. The sole excluded ufunc is datetime-only `np.isnat`.
  - Dispatches unary/binary ufuncs (including scalar-on-left expressions, `deg2rad`/`radians`, `rad2deg`/`degrees`, `fabs`, `logaddexp2`, `heaviside`, `divmod`, `modf`, `float_power`, `spacing`, `bitwise_count`, `frexp`, `ldexp`, `gcd`, `lcm`, `matvec`, and `vecmat` with complex conjugation). Integer-power `np.power` raises `ValueError` for negative integer exponents (scalar exponents without sync; NEP-13 array exponents validated against NumPy's rule).
  - Supports `reduce` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`, `np.logical_and`, `np.logical_or`, default `axis=0`, plus `initial=` and `where=`; `np.bitwise_and`/`or`/`xor` reduce staged), `accumulate` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`), `outer` across binary ufuncs, `at` (unbuffered in-place, host-staged, counts in `staged_ops`), and `reduceat` (slice reductions incl. `indices[i] >= indices[i+1]`, OOB `IndexError`, `out=`, `dtype=`; host-staged, counts in `staged_ops`).
  - Supports GPU `out=` (including self-aliasing, broadcasting, `casting=` validation, `where=` paired with `out=`, `where=` without `out=` with deterministic zero-fill at `False` positions, and multi-output `out=(q, r)` / `(q, None)`).
  - Defers cleanly (`NotImplemented`) to third-party `__array_ufunc__` objects (in `inputs`, `out=`, or `where=`) and `np.ndarray` subclasses (e.g. `np.ma.MaskedArray`), both in `__array_ufunc__` and Python arithmetic/bitwise/comparison/`@` operators — even inside `pahoe.cpu_fallback()`.
- **NEP-18 (`__array_function__`):**
  - Registers **242 unique handlers** covering **196 / 218** top-level `np` NEP-18 array functions (`22` out of scope, **0** explicit `NotImplemented`), **31 / 31** `np.linalg` functions (`tensorinv`/`tensorsolve` now stage through NumPy), **16 / 16** array-consuming `np.fft` functions (`fftfreq`/`rfftfreq` are host creation helpers), plus `np.lib.stride_tricks.sliding_window_view` (O(1) zero-copy strided view; read-only by default, `writeable=True` opt-in).
  - Newly added zero-download shape/index handlers include `np.einsum_path`, `np.min_scalar_type`, `np.diag_indices_from`, `np.tril_indices_from`, `np.triu_indices_from`, GPU-native `np.ix_`, `np.reshape(..., order="F"/"A")` (GPU zero-transfer Fortran reshape), and staged `np.apply_along_axis`/`np.apply_over_axes`; `np.broadcast_arrays` and `np.meshgrid` now return `tuple` to match NumPy 2.5.5 (including `sparse=True`). Additional numeric handlers (`block`, `choose`, `convolve`, `correlate`, `delete`, `insert`, `interp`, `unwrap`, `lexsort`, `sort_complex`, `place`, `putmask`, `resize`, `trim_zeros`, `vander`, `unravel_index`, `ravel_multi_index`, `histogram_bin_edges`, `histogram2d`, `histogramdd`, `packbits`, `unpackbits`, `i0`, `piecewise`, `linspace`, `logspace`, `geomspace`) stage through NumPy for exact parity and increment `DeviceStats.staged_ops`; `np.histogram` stages edge estimation for string bin selectors while counting/edges stay typed per NumPy.
  - Semantic parity hardening covers `np.split` negative/float split points, `np.roll` tuple/list shifts with scalar or `None` axis, `np.ravel(order="F")`, `np.diff` axis/`n=0`/prepend-append dtype rules, `np.cumulative_sum`/`cumulative_prod` explicit-axis requirement on >1-D input, `np.stack(..., axis=None)` error parity, `np.sort(descending=True)` NaN placement, stable signed-zero `argsort`, full 13-method Hyndman–Fan `quantile`/`percentile`/`nan*` GPU support, quantile/median NEP-18 dtype promotion, histogram NaN autodetect-range validation + bin-edge dtype preservation, complex `var`/`std`/`nan*` reductions, 0-D reduction axis rules, `np.vdot` complex conjugation, empty-inner `matmul`, `np.linalg.pinv(..., hermitian=True)`, complex `eigh`/`eigvalsh`, `qr(mode="raw")`, norm dimension/empty checks, `LinAlgError` square-input validation, and `rfft` complex-input rejection.
  - Supports GPU `out=` across reductions, `clip`, `round`, `concatenate`, `stack`, `trace`, `dot`, `outer`, scans, quantiles, `take`, `compress`, `ptp`, `fix`, `isposinf`/`isneginf`, `nanargmax`/`nanargmin`, `nancumsum`/`nancumprod`, `choose`, and `einsum`.
  - NumPy reductions (`sum`, `prod`, `max`, `min`, `all`, `any`, `mean`, `var`, `std`, and `nan*` variants combining `w & ~isnan(x)`) accept `where=`, `initial=` (where supported by NumPy), `dtype=`, and `mean=` on `var`/`std`.
  - Defers cleanly to `np.ndarray` subclasses and foreign `__array_function__` types (`t is np.ndarray`, not `issubclass(t, np.ndarray)`).
- **`ndarray` method surface & Python protocols:**
  - `pahoe.Array` now exposes `transpose`, `swapaxes`, `squeeze`, `ptp` (axis/keepdims/out), `ravel("C"/"F")`, `flatten("C"/"F")`, `copy(order=...)`, `reshape(*shape, order="C", copy=None)`, `astype(dtype, order="K", casting="unsafe", subok=True, copy=True)`, `tobytes(order="C")`, `choose(choices, out=None, mode="raise")`, `diagonal`, `trace`, `clip` (`min`/`max` + legacy `a_min`/`a_max`), `round`, `take`, `put`, `repeat`, `compress`, `nonzero`, `dot`, `conjugate`, `partition` (in-place, returns `None`), `argpartition`, `sort` (in-place, returns `None`, enforces `.writeable` and rejects `order=`), `argsort`, `searchsorted`, `item`, `tolist`, `fill` (in-place, GPU zero-transfer), `.flags` / `setflags(write=...)`, and `.flat` (read/write view on contiguous arrays; staged writeback on transposed views).
  - Reduction and scan methods (`sum`, `prod`, `mean`, `max`, `min`, `all`, `any`, `var`, `std`, `argmax`, `argmin`, `cumsum`, `cumprod`) accept `out=`; `sum`/`prod`/`max`/`min` accept keyword `initial=` and `where=`, `all`/`any`/`mean` accept keyword `where=`, and `var`/`std` accept `where=`, `mean=`, `dtype=`, plus mutually exclusive `correction=` and `ddof=`.
  - Python protocols: `__contains__`, `== None` / `!= None` / incomparable objects (returning `False`/`True` while preserving foreign deferral first), `__divmod__` / `__rdivmod__`, 0-d `__format__`, GPU-resident `copy.copy` / `copy.deepcopy`, and `pickle` (`__reduce_ex__` / `_unpickle_array`).
- **Observability & opt-in CPU fallback (`staged_ops`, `pahoe.cpu_fallback()`):**
  - `DeviceStats.staged_ops` (and `AdvisedReport.staged_ops`) count host-staged op fallbacks separately from user `asarray()` / `.to_numpy()` transfers; `DeviceStats.__str__` appends `| staged_ops=...` when non-zero, and `PAHOE_TRACE=1` emits `[pahoe-trace] staged op=...`.
  - Default behavior stays **fail-loud** (`NotImplemented` → `TypeError` for unimplemented ops; `RuntimeError` mentioning `shaderFloat64` when `float64`/`complex128` is used on a device without `shaderFloat64`). Wrap blocks in **`with pahoe.cpu_fallback():`** (thread-local, nestable with `cpu_fallback(False)`) to opt into host NumPy staging for unimplemented ops and missing `shaderFloat64` while keeping foreign deferral intact.
- **Residency & manifest:** composed NEP-13 + NEP-18 GPU hot-path pipelines run with zero host transfers between initial upload and final download (verified via `Device.stats()` and `PAHOE_TRACE=1`). `tests/conformance/numpy_protocol/test_numpy_manifest.py` machine-checks every ufunc and callable in `np.__all__`, `np.linalg.__all__`, and `np.fft.__all__` into disjoint `supported`, `out_of_scope`, `host_only`, and `explicit_not_implemented` buckets, executes an exhaustive callable parity check across all `105 + 196 + 31 + 16 = 348` supported entries, and checks the 13-dtype promotion/casting matrix.

## Array model: copies, views & aliasing

`pahoe.Array` implements **true NumPy-style strided views** over its backing Vulkan buffer via signed element strides (`_elem_strides`), byte `.strides`, `.itemsize`, `.nbytes`, `.base`, `.is_c_contiguous`, `.writeable`, and `.contiguous()`.

| Expression | NumPy | `pahoehoe` (`pahoe.Array`) |
| --- | --- | --- |
| `a[1:]` / `a[:, 1:]` / `a[::-1]` / `a[:, ::2]` / `a[0]` / `a[..., None]` | view sharing memory | **O(1) strided view** sharing `_storage_buffer` (`.base is a`) |
| `a.T` / `a.mT` / `transpose` / `swapaxes` / `moveaxis` / `flip*` / `rot90` / `squeeze` / `expand_dims` | view sharing memory | **O(1) strided view** sharing `_storage_buffer` (`.base is a`) |
| `broadcast_to` / `diagonal` / `sliding_window_view` | read-only view | **O(1) read-only view** (`writeable=False`; writes raise `ValueError`; `sliding_window_view(..., writeable=True)` opts into writes) |
| `np.reshape(a, ...)` / `reshape(..., copy=False)` / `ravel()` | view when compatible | **O(1) view** when chunk-compatible; `copy=False` raises `ValueError` otherwise; default copies into owning array (`.base is None`) |
| `b = a.T; b[0, 0] = 77` / `s = a[0]; s[0] = 99` / `s += 10` | mutates `a` | **mutates `a`** in-place via backing buffer |
| `a[1:] = a[:-1]` / `a[:] = a[::-1]` / `a.T[...] = a` / `np.copyto(a[1:], a[:-1])` | overlap-safe | **overlap-safe** (copies RHS when `src._storage_buffer is dst._storage_buffer`) |
| `arr.buffer` on a non-exact-flat view | n/a | raises `ValueError` (call `.contiguous()` or use view-aware `_storage_buffer`) |
| `np.shares_memory` / `np.may_share_memory` | exact / span check | exact span + element intersection check (never touches host buffer memory) |

Flat kernels materialize non-exact-flat inputs via `.contiguous()` (`shaders/array/strided_copy.slang` on GPU up to 4D collapsed 32/64/128-bit; `int_transpose_nd` for offset-0 non-negative-stride sub-32-bit ints; bounded host fallback for >4D, negative-stride sub-32-bit, or missing `shaderInt64`). In custom Slang kernels, read-only view arguments auto-materialize while writable view arguments raise `ValueError`. Pinned by `test_array_model_copy_view_aliasing_contract` in [`tests/conformance/numpy_protocol/test_numpy_protocols.py`](../../tests/conformance/numpy_protocol/test_numpy_protocols.py).

## Numerical contract & tolerances

**"NumPy contract" means API/dtype semantics plus documented tolerances — not bitwise identity across Vulkan drivers.** SPIR-V / GLSL extended math builtins (`exp`, `exp2`, `log`, `tanh`, `sin`, `cos`) are implemented per-driver and only guarantee loose Vulkan spec bounds; outside `[-π, π]` range reduction varies sharply by driver, and parallel GPU reductions differ in summation order from NumPy's pairwise CPU summation.

Measured with [`scripts/check_numerical_accuracy.py`](../../scripts/check_numerical_accuracy.py) (`n=65,536` samples per unary op, `float64`-evaluated reference rounded to `float32`):

### AMD Custom GPU 0405 (RADV VANGOGH) — Mesa 26.2.0-devel (Vulkan 1.4.350)

*Post-hardening (`shaders/array/unary.slang` + `binary.slang`, commits `d98657c`, `4a660ce`):*

| Op | Domain | Max ULP | Median ULP | Max rel err | Max abs err (vs f64) |
| --- | --- | ---: | ---: | ---: | ---: |
| `exp` | `[-20, 20]` | **1** *(was 15)* | 0.0 | 1.12e-07 | 4.30e+01 |
| `exp2` | `[-100, 100]` | 1 | 0.0 | 7.96e-08 | 5.11e+22 |
| `expm1` | `[-10, 10]` | 2 | 0.0 | 1.18e-07 | 1.70e-03 |
| `log` | `[1e-30, 1e30]` | 2 | 0.0 | 1.97e-07 | 3.84e-06 |
| `log2` | `[1e-30, 1e30]` | 3 | 0.0 | 2.26e-07 | 1.03e-05 |
| `log10` | `[1e-30, 1e30]` | 3 | 0.0 | 2.27e-07 | 3.25e-06 |
| `log1p` | `[-0.999, 1e4]` | 6 | 0.0 | 6.47e-07 | 1.47e-06 |
| `sqrt` | `[0, 1e10]` | 1 | 0.0 | 9.04e-08 | 6.92e-03 |
| `cbrt` | `[-1e10, 1e10]` | 1 | 0.0 | 7.67e-08 | 1.60e-04 |
| `sinh` | `[-15, 15]` | 2 | 0.0 | 1.37e-07 | 1.48e-01 |
| `cosh` | `[-15, 15]` | 1 | 0.0 | 1.38e-07 | 1.48e-01 |
| `tanh` | `[-20, 20]` | **3** *(was 1,184)* | 0.0 | 1.74e-07 | 1.74e-07 |
| `sin` | `[-pi, pi]` | n/a (near zeros) | — | — | **7.92e-08** *(was 2.66e-07)* |
| `cos` | `[-pi, pi]` | n/a (near zeros) | — | — | **7.01e-08** *(was 2.39e-07)* |
| `sin` | `[0, 1e5]` | n/a (near zeros) | — | — | **1.20e-07** *(was 7.00e-03)* |
| `cos` | `[0, 1e5]` | n/a (near zeros) | — | — | **1.29e-07** *(was 6.97e-03)* |
| `sin` | `[0, 1e9]` | n/a (near zeros) | — | — | **1.24e-07** |
| `cos` | `[0, 1e9]` | n/a (near zeros) | — | — | **1.25e-07** |
| `tan` | `[-1.5, 1.5]` | 3 | 0.0 | 1.96e-07 | 1.81e-06 |
| `asin` | `[-1, 1]` | n/a (near zeros) | — | — | 1.44e-07 *(was 3.29e-06)* |
| `acos` | `[-1, 1]` | n/a (near zeros) | — | — | 3.06e-07 *(was 3.45e-06)* |
| `atan` | `[-1e4, 1e4]` | **1** *(was 86 builtin)* | 0.0 | 8.44e-08 | 1.04e-07 |
| `asinh` | `[-1e4, 1e4]` | 5 | 0.0 | 5.33e-07 | 1.13e-06 |
| `acosh` | `[1, 1e4]` | 2 | 0.0 | 1.51e-07 | 1.18e-06 |
| `atanh` | `[-0.999, 0.999]` | **4** *(was 16,649)* | 0.0 | 4.34e-07 | 4.20e-07 |

- **`sum (2M f32)` (`N(0, 1)`):** GPU abs err vs `f64` = `3.14e-05`, NumPy abs err vs `f64` = `2.13e-04` (`0.1×` NumPy err; Neumaier-compensated per-thread summation).

### CPU — Mesa Lavapipe (Mesa 26.3.1, LLVM 23.1.6, Vulkan 1.4.363)

| Op | Domain | Max ULP | Max abs err (vs f64) |
| --- | --- | ---: | ---: |
| `exp` | `[-20, 20]` | **1** *(was 17)* | — |
| `exp2` | `[-100, 100]` | 3 | — |
| `expm1` | `[-10, 10]` | 2 | — |
| `log` | `[1e-30, 1e30]` | **2** *(was 251)* | — |
| `log2` | `[1e-30, 1e30]` | **3** *(was 181)* | — |
| `log10` | `[1e-30, 1e30]` | **3** *(was 218)* | — |
| `log1p` | `[-0.999, 1e4]` | 6 | — |
| `sqrt` | `[0, 1e10]` | 0 | — |
| `cbrt` | `[-1e10, 1e10]` | 1 | — |
| `sinh` | `[-15, 15]` | 2 | — |
| `cosh` | `[-15, 15]` | 1 | — |
| `tanh` | `[-20, 20]` | **2** *(was 268)* | — |
| `sin` | `[-pi, pi]` | n/a (near zeros) | 7.92e-08 |
| `cos` | `[-pi, pi]` | n/a (near zeros) | 8.03e-08 |
| `sin` | `[0, 1e5]` | n/a (near zeros) | 1.20e-07 |
| `cos` | `[0, 1e5]` | n/a (near zeros) | 1.29e-07 |
| `sin` | `[0, 1e9]` | n/a (near zeros) | 1.30e-07 |
| `cos` | `[0, 1e9]` | n/a (near zeros) | 1.28e-07 |
| `tan` | `[-1.5, 1.5]` | 3 | — |
| `asin` | `[-1, 1]` | n/a (near zeros) | **1.63e-07** *(was 3.29e-06)* |
| `acos` | `[-1, 1]` | n/a (near zeros) | **2.80e-07** *(was 3.45e-06)* |
| `atan` | `[-1e4, 1e4]` | **1** *(was 86 builtin)* | — |
| `asinh` | `[-1e4, 1e4]` | 5 | — |
| `acosh` | `[1, 1e4]` | 2 | — |
| `atanh` | `[-0.999, 0.999]` | 3 | — |

- **`sum (2M f32)` (`N(0, 1)`):** GPU abs err vs `f64` = `9.07e-05`, NumPy abs err vs `f64` = `2.13e-04` (`0.4×` NumPy err; Neumaier-compensated per-thread summation).

*Driver coverage note:* Intel ANV and NVIDIA rows are not yet recorded from `check_numerical_accuracy.py` (run it via `VK_DRIVER_FILES=...` on those hosts to append verified measurements).

- **Already hardened in custom Slang:** real `float32` `sin`/`cos`/`tan` (exact 4-part Cody–Waite for `|x| <= 64` marked `precise` so drivers cannot reassociate the split, 256-bit Payne–Hanek for `|x| > 64`, swept near `k*pi/2` through `1e6`), custom `log`/`log2`/`log10`/`log1p` (integer subnormal normalization + atanh polynomial), `atan`/`atan2`/`asin`/`acos` (range-reduced degree-19 polynomial), FTZ-safe pure-integer IEEE subnormal `exp`/`expm1`/`sqrt`, `tanh`/`sinh`/`cosh`/`asinh`/`atanh`, `complex64` trig/inverse-trig/logs, IEEE `divide` and signed-zero/`inf` `atan2`, `sign(±0.0) == +0.0`, and IEEE `floor_divide`/`remainder`, and Neumaier-compensated float32 `sum`/`mean` accumulation (2M-element sum error now 0.1–0.4× NumPy on RADV/Lavapipe). Verified by [`tests/conformance/numpy_protocol/test_numerical_parity.py`](../../tests/conformance/numpy_protocol/test_numerical_parity.py).
- **Known gaps:** `log1p` reaches 6 ULP on the wide `[-0.999, 1e4]` range and `asinh` remains at 5 ULP; `prod` still uses plain parallel tree multiplication (no compensated accumulation).

## Known limitations / host-staged fallbacks

- **Integer widths beyond `int32` & integer ufuncs:** `int8`, `int16`, `int64`, `uint8`, `uint16`, `uint32`, and `uint64` are stored natively in Vulkan buffers, but ops whose shaders assume 32-bit `int32` slots (plus `bitwise_count`, `frexp`, `ldexp`, `gcd`, and `lcm`) currently stage through host NumPy.
  - *Why:* Avoiding separate shader variants for 7 extra integer widths keeps SPIR-V compile time and runtime complexity small while preserving exact results.
- **Complex & >4D paths:** `complex128` transcendentals/`pow`, general `eig`/`eigvals`, >4D shape ops, and sub-32-bit packed slice assignment use host-staged fallbacks for correctness.
  - *Why:* Guarantees exact IEEE/LAPACK parity without inflating kernel maintenance for low-frequency edge paths.
- **Unimplemented calls / strict guardrails:** every top-level and `np.linalg` NEP-18 array callable now dispatches (the last four — `np.apply_along_axis`, `np.apply_over_axes`, `np.linalg.tensorinv`, `np.linalg.tensorsolve` — stage through NumPy and count in `staged_ops`). Only datetime-only `np.isnat`, out-of-scope helpers (`np.save*`, `np.poly*`, text/datetime/printing utilities), and explicitly unsupported subset forms return `NotImplemented` clearly by default: `np.pad` supports GPU-native `constant`, `edge`, `reflect`, `symmetric`, `wrap` (even reflection) and rejects `linear_ramp`/`maximum`/`minimum`/`mean`/`median`/`empty`/odd reflection/callable/extra kwargs with `TypeError`; `np.unique(equal_nan=False)` raises `NotImplementedError`; `np.einsum(..., dtype=...)` is strict `TypeError`; `pahoe.quantile(..., weights=...)` raises `NotImplementedError`. Wrap code in `with pahoe.cpu_fallback():` to opt into host NumPy staging for out-of-scope calls and missing `shaderFloat64` (counted in `DeviceStats.staged_ops`).
  - *Why:* Returning `NotImplemented` by default avoids silently paying CPU round-trips or masking missing GPU kernels.

## Reproduce / verify

```bash
# Focused NumPy protocol & residency conformance suite
pytest -v tests/conformance/numpy_protocol/

# Broader NumPy op parity suites
pytest -v tests/test_array.py tests/test_ops.py tests/test_sort_scan.py tests/test_fft.py

# Float32 ULP / wide-range trig / reduction drift table for the current Vulkan driver
# (--worst appends the worst-case input x for max-abs and max-ULP; --json includes them)
python scripts/check_numerical_accuracy.py --worst
```

`tests/conformance/numpy_protocol/test_numpy_protocols.py` verifies the non-subclass guarantee, NumPy 2.0 `__array__(copy=False)`, NEP-13 GPU dispatch (`__call__`, `reduce`, `accumulate`, `outer`, `out=`, `where=`, multi-output), foreign/`ndarray`-subclass deferral across ufuncs and operators, NEP-18 dispatch (including full `np.linalg.*` and `out=`), and zero-transfer residency via `Device.stats()`.

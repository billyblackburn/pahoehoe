# NumPy protocol compatibility surface (NEP-13 / NEP-18)

**Status:** implemented and conformance-tested on `pahoe.Array` as a compatibility layer over the same Vulkan + Slang kernel runtime (`__array__`, `__array_ufunc__`, `__array_function__`), kept separate from the strict Array API 2025.12 namespace.

## Entry points & contract

- **Non-`ndarray` subclass & NumPy 2.0 `__array__`:** `isinstance(x, np.ndarray)` is `False`. Explicit host conversion uses `.to_numpy()` or `np.asarray(x)`. `__array__(dtype=..., copy=...)` honors NumPy 2.0 semantics (`copy=False` raises `ValueError` loudly because device buffers cannot be aliased as host NumPy memory).
- **Strict dtype policy:**
  - `pahoe.asarray(np_ndarray)` / `np.generic` preserves the exact NumPy dtype (`int8..64`, `uint8..64`, `float32/64`, `complex64/128`, `bool_`; `float16` unsupported, and `float64`/`complex128` raise `RuntimeError` if the device lacks `shaderFloat64`). Python lists/tuples/scalars follow Array API 2025.12 `default_dtypes()` (`float32`, `complex64`, `int32`, `bool_`).
  - Float-promoting NumPy NEP-13/18 ops (`cov`, `corrcoef`, `average`, `sinc`, `mean`/`nanmean`/`var`/`std`/`nanvar`/`nanstd` on integers, `spacing`, `frexp`, `ldexp`, `fabs`, `deg2rad`, `rad2deg`, `modf`, `logaddexp2`, `heaviside`) match NumPy `float64`/`complex128` promotion on `shaderFloat64`-capable GPUs (8/16-bit ints and `bool_` promote to `float32` because `float16` is not a storage dtype; GPUs without `shaderFloat64` stay on 32-bit float).
  - 0-d outputs (e.g. `np.frexp(0-d)`, `np.bitwise_count(0-d)`, `np.cov(1-d)`) return 0-d `pahoe.Array` rather than host NumPy scalars to remain GPU-resident.
- **NEP-13 (`__array_ufunc__`):**
  - Covers **105 / 105 numeric top-level NumPy 2.5.5 ufuncs** (**100 / 105 execute natively on Vulkan**, including GPU-resident `spacing`; **5 niche ufuncs — `bitwise_count`, `frexp`, `ldexp`, `gcd`, and `lcm` — are host-staged via NumPy** for exact multi-width integer/subnormal parity and appear in `device.stats()`). The sole excluded ufunc is datetime-only `np.isnat`.
  - Dispatches unary/binary ufuncs (including scalar-on-left expressions, `deg2rad`/`radians`, `rad2deg`/`degrees`, `fabs`, `logaddexp2`, `heaviside`, `divmod`, `modf`, `float_power`, `spacing`, `bitwise_count`, `frexp`, `ldexp`, `gcd`, `lcm`, `matvec`, and `vecmat` with complex conjugation).
  - Supports `reduce` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`, `np.logical_and`, `np.logical_or`, default `axis=0`), `accumulate` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`), and `outer` across binary ufuncs.
  - Supports GPU `out=` (including self-aliasing, broadcasting, `casting=` validation, `where=` paired with `out=`, and multi-output `out=(q, r)` / `(q, None)`).
  - Defers cleanly (`NotImplemented`) to third-party `__array_ufunc__` objects (in `inputs`, `out=`, or `where=`) and `np.ndarray` subclasses (e.g. `np.ma.MaskedArray`), both in `__array_ufunc__` and Python arithmetic/bitwise/comparison/`@` operators.
- **NEP-18 (`__array_function__`):**
  - Registers **204 unique handlers** covering **161 / 218** top-level `np` NEP-18 array functions (`35` explicit `NotImplemented`, `22` out of scope), **29 / 31** `np.linalg` functions (only `tensorinv`/`tensorsolve` unimplemented), and **16 / 16** array-consuming `np.fft` functions (`fftfreq`/`rfftfreq` are host creation helpers).
  - Dispatches standard array functions (`np.sum`, `np.clip`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, `np.select`, `np.isin`, `np.where` 1-arg and 3-arg, `np.reshape(..., copy=...)`, `*_like(..., shape=...)`, `np.can_cast(..., casting=...)`, `np.concatenate(..., axis=None)`, `np.tensordot`, `np.cross`, `np.einsum` (string subscripts + `out=`; `dtype=`/`order=`/`subok=`/interleaved list form return `NotImplemented`), `np.pad` (`constant`/`edge`/`reflect`/`symmetric`/`wrap`; `reflect_type="odd"`/callable/other modes return `NotImplemented`), `np.kron`, `np.cov`, `np.corrcoef`, `np.ptp`, `np.average`, `np.nanargmax`/`nanargmin`/`nancumsum`/`nancumprod`, `np.union1d`/`intersect1d`/`setdiff1d`/`setxor1d`, `np.shape`/`ndim`/`size`/`atleast_*d`, `np.fliplr`/`flipud`/`rot90`/`column_stack`/`dstack`/`array_split`/`hsplit`/`vsplit`/`dsplit`/`append`/`rollaxis`/`diagflat`/`ediff1d`/`extract`, `np.shares_memory`/`may_share_memory`/`copyto`/`fill_diagonal`, `np.iscomplex*`/`isreal*`/`isposinf`/`isneginf`/`real_if_close`/`common_type`/`array_equiv`/`fix`/`sinc`, `np.fft.*`, and `np.linalg.*`).
  - Supports GPU `out=` across reductions, `clip`, `round`, `concatenate`, `stack`, `trace`, `dot`, `outer`, scans, quantiles, `take`, `compress`, `ptp`, `fix`, `isposinf`/`isneginf`, `nanargmax`/`nanargmin`, `nancumsum`/`nancumprod`, and `einsum`.
  - Defers cleanly to `np.ndarray` subclasses and foreign `__array_function__` types (`t is np.ndarray`, not `issubclass(t, np.ndarray)`).
- **Residency & manifest:** composed NEP-13 + NEP-18 GPU hot-path pipelines run with zero host transfers between initial upload and final download (verified via `Device.stats()` and `PAHOE_TRACE=1`). `tests/conformance/numpy_protocol/test_numpy_manifest.py` machine-checks every ufunc and callable in `np.__all__`, `np.linalg.__all__`, and `np.fft.__all__` into disjoint `supported`, `out_of_scope`, `host_only`, and `explicit_not_implemented` buckets.

## Array model: copies, views & aliasing

`pahoe.Array` implements **true NumPy-style strided views** over its backing Vulkan buffer via signed element strides (`_elem_strides`), byte `.strides`, `.itemsize`, `.nbytes`, `.base`, `.is_c_contiguous`, `.writeable`, and `.contiguous()`.

| Expression | NumPy | `pahoehoe` (`pahoe.Array`) |
| --- | --- | --- |
| `a[1:]` / `a[:, 1:]` / `a[::-1]` / `a[:, ::2]` / `a[0]` / `a[..., None]` | view sharing memory | **O(1) strided view** sharing `_storage_buffer` (`.base is a`) |
| `a.T` / `a.mT` / `transpose` / `swapaxes` / `moveaxis` / `flip*` / `rot90` / `squeeze` / `expand_dims` | view sharing memory | **O(1) strided view** sharing `_storage_buffer` (`.base is a`) |
| `broadcast_to` / `diagonal` | read-only view | **O(1) read-only view** (`writeable=False`; writes raise `ValueError`) |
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

| Op | Domain | Max ULP | Median ULP | Max rel err | Max abs err (vs f64) |
| --- | --- | ---: | ---: | ---: | ---: |
| `exp` | `[-20, 20]` | 15 | 2.0 | 9.64e-07 | 4.55e+02 |
| `exp2` | `[-100, 100]` | 1 | 0.0 | 7.96e-08 | 5.11e+22 |
| `log` | `[1e-30, 1e30]` | 2 | 1.0 | 1.60e-07 | 9.19e-06 |
| `tanh` | `[-20, 20]` | 1184 | 0.0 | 1.13e-04 | 1.72e-07 |
| `sin` | `[-pi, pi]` | n/a (near zeros) | — | — | 2.66e-07 |
| `cos` | `[-pi, pi]` | n/a (near zeros) | — | — | 2.39e-07 |
| `sin` | `[0, 1e5]` | n/a (near zeros) | — | — | **7.00e-03** |
| `cos` | `[0, 1e5]` | n/a (near zeros) | — | — | **6.97e-03** |

- **`sum (2M f32)` (`N(0, 1)`):** GPU abs err vs `f64` = `7.62e-04`, NumPy abs err vs `f64` = `2.13e-04` (`3.6×` NumPy err).

### CPU — Mesa Lavapipe (Mesa 26.3.1, LLVM 23.1.6, Vulkan 1.4.363)

| Op | Domain | Max ULP | Median ULP | Max rel err | Max abs err (vs f64) |
| --- | --- | ---: | ---: | ---: | ---: |
| `exp` | `[-20, 20]` | 17 | 2.0 | 1.12e-06 | 4.54e+02 |
| `exp2` | `[-100, 100]` | 3 | 1.0 | 2.57e-07 | 1.97e+23 |
| `log` | `[1e-30, 1e30]` | 251 | 0.0 | 1.85e-05 | 6.57e-06 |
| `tanh` | `[-20, 20]` | 268 | 0.0 | 1.71e-05 | 1.41e-07 |
| `sin` | `[-pi, pi]` | n/a (near zeros) | — | — | 6.73e-08 |
| `cos` | `[-pi, pi]` | n/a (near zeros) | — | — | 7.42e-08 |
| `sin` | `[0, 1e5]` | n/a (near zeros) | — | — | 7.44e-08 |
| `cos` | `[0, 1e5]` | n/a (near zeros) | — | — | 7.37e-08 |

- **`sum (2M f32)` (`N(0, 1)`):** GPU abs err vs `f64` = `8.84e-04`, NumPy abs err vs `f64` = `2.13e-04` (`4.2×` NumPy err).

*Driver coverage note:* Intel ANV and NVIDIA rows are not yet recorded from `check_numerical_accuracy.py` (run it via `VK_DRIVER_FILES=...` on those hosts to append verified measurements).

- **Already hardened in custom Slang:** Cody–Waite / range-reduced `complex64` trig, mantissa/exponent-normalized complex inverse trig & logs, `atan2`-based scalar `asin`/`acos`, `sign(±0.0) == +0.0`, and IEEE `floor_divide`/`remainder`.
- **Known gaps:** real `float32` `sin`/`cos` still delegate to Vulkan builtins (drifting to `~7e-3` on `[0, 1e5]` on RADV), and `float32` reductions use parallel GPU tree summation rather than pairwise/Kahan accumulation. High-precision range-reduced `float32` trig is a candidate follow-up when users need wide-domain accuracy.

## Known limitations / host-staged fallbacks

- **Integer widths beyond `int32` & integer ufuncs:** `int8`, `int16`, `int64`, `uint8`, `uint16`, `uint32`, and `uint64` are stored natively in Vulkan buffers, but ops whose shaders assume 32-bit `int32` slots (plus `bitwise_count`, `frexp`, `ldexp`, `gcd`, and `lcm`) currently stage through host NumPy.
  - *Why:* Avoiding separate shader variants for 7 extra integer widths keeps SPIR-V compile time and runtime complexity small while preserving exact results.
- **Complex & >4D paths:** `complex128` transcendentals/`pow`, general `eig`/`eigvals`, >4D shape ops, and sub-32-bit packed slice assignment use host-staged fallbacks for correctness.
  - *Why:* Guarantees exact IEEE/LAPACK parity without inflating kernel maintenance for low-frequency edge paths.
- **Unimplemented calls:** unsupported ufunc methods (`at`, `reduceat`), `where=` without `out=`, `initial=` on reductions, and unimplemented NumPy array functions return `NotImplemented` cleanly so NumPy's protocol negotiation fails loudly or defers as specified.
  - *Why:* Returning `NotImplemented` avoids silently producing wrong or uninitialized outputs when full NumPy semantics aren't implemented.

## Reproduce / verify

```bash
# Focused NumPy protocol & residency conformance suite
pytest -v tests/conformance/numpy_protocol/

# Broader NumPy op parity suites
pytest -v tests/test_array.py tests/test_ops.py tests/test_sort_scan.py tests/test_fft.py

# Float32 ULP / wide-range trig / reduction drift table for the current Vulkan driver
python scripts/check_numerical_accuracy.py
```

`tests/conformance/numpy_protocol/test_numpy_protocols.py` verifies the non-subclass guarantee, NumPy 2.0 `__array__(copy=False)`, NEP-13 GPU dispatch (`__call__`, `reduce`, `accumulate`, `outer`, `out=`, `where=`, multi-output), foreign/`ndarray`-subclass deferral across ufuncs and operators, NEP-18 dispatch (including full `np.linalg.*` and `out=`), and zero-transfer residency via `Device.stats()`.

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
  - Registers **200 unique handlers** covering **157 / 218** top-level `np` NEP-18 array functions, **29 / 31** `np.linalg` functions (only `tensorinv`/`tensorsolve` unimplemented), and **16 / 16** array-consuming `np.fft` functions (`fftfreq`/`rfftfreq` are host creation helpers).
  - Dispatches standard array functions (`np.sum`, `np.clip`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, `np.select`, `np.isin`, `np.where` 1-arg and 3-arg, `np.reshape(..., copy=...)`, `*_like(..., shape=...)`, `np.can_cast(..., casting=...)`, `np.concatenate(..., axis=None)`, `np.tensordot`, `np.cross`, `np.einsum` (string subscripts + `out=`; `dtype=`/`order=`/`subok=`/interleaved list form return `NotImplemented`), `np.pad` (`constant`/`edge`/`reflect`/`symmetric`/`wrap`; `reflect_type="odd"`/callable/other modes return `NotImplemented`), `np.kron`, `np.cov`, `np.corrcoef`, `np.ptp`, `np.average`, `np.nanargmax`/`nanargmin`/`nancumsum`/`nancumprod`, `np.union1d`/`intersect1d`/`setdiff1d`/`setxor1d`, `np.shape`/`ndim`/`size`/`atleast_*d`, `np.fliplr`/`flipud`/`rot90`/`column_stack`/`dstack`/`array_split`/`hsplit`/`vsplit`/`dsplit`/`append`/`rollaxis`/`diagflat`/`ediff1d`/`extract`, `np.iscomplex*`/`isreal*`/`isposinf`/`isneginf`/`real_if_close`/`common_type`/`array_equiv`/`fix`/`sinc`, `np.fft.*`, and `np.linalg.*`).
  - Supports GPU `out=` across reductions, `clip`, `round`, `concatenate`, `stack`, `trace`, `dot`, `outer`, scans, quantiles, `take`, `compress`, `ptp`, `fix`, `isposinf`/`isneginf`, `nanargmax`/`nanargmin`, `nancumsum`/`nancumprod`, and `einsum`.
  - Defers cleanly to `np.ndarray` subclasses and foreign `__array_function__` types (`t is np.ndarray`, not `issubclass(t, np.ndarray)`).
- **Residency & manifest:** composed NEP-13 + NEP-18 GPU hot-path pipelines run with zero host transfers between initial upload and final download (verified via `Device.stats()` and `PAHOE_TRACE=1`). `tests/conformance/numpy_protocol/test_numpy_manifest.py` machine-checks every ufunc and callable in `np.__all__`, `np.linalg.__all__`, and `np.fft.__all__` into disjoint `supported`, `out_of_scope`, `host_only`, and `explicit_not_implemented` buckets.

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
```

`tests/conformance/numpy_protocol/test_numpy_protocols.py` verifies the non-subclass guarantee, NumPy 2.0 `__array__(copy=False)`, NEP-13 GPU dispatch (`__call__`, `reduce`, `accumulate`, `outer`, `out=`, `where=`, multi-output), foreign/`ndarray`-subclass deferral across ufuncs and operators, NEP-18 dispatch (including full `np.linalg.*` and `out=`), and zero-transfer residency via `Device.stats()`.

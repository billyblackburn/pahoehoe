# NumPy protocol compatibility surface (NEP-13 / NEP-18)

**Status:** implemented and conformance-tested on `pahoe.Array` as a compatibility layer over the same Vulkan + Slang kernel runtime (`__array__`, `__array_ufunc__`, `__array_function__`), kept separate from the strict Array API 2025.12 namespace.

## Entry points & contract

- **Non-`ndarray` subclass & NumPy 2.0 `__array__`:** `isinstance(x, np.ndarray)` is `False`. Explicit host conversion uses `.to_numpy()` or `np.asarray(x)`. `__array__(dtype=..., copy=...)` honors NumPy 2.0 semantics (`copy=False` raises `ValueError` loudly because device buffers cannot be aliased as host NumPy memory).
- **NEP-13 (`__array_ufunc__`):**
  - Dispatches unary/binary ufuncs (including scalar-on-left expressions, `deg2rad`/`radians`, `rad2deg`/`degrees`, `fabs`, `logaddexp2`, `heaviside`, `divmod`, `modf`, `float_power`, `matvec`, and `vecmat` with complex conjugation).
  - Supports `reduce` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`, `np.logical_and`, `np.logical_or`, default `axis=0`), `accumulate` (`np.add`, `np.multiply`, `np.maximum`, `np.minimum`), and `outer` across binary ufuncs.
  - Supports GPU `out=` (including self-aliasing, broadcasting, `casting=` validation, `where=` paired with `out=`, and multi-output `out=(q, r)` / `(q, None)`).
  - Defers cleanly (`NotImplemented`) to third-party `__array_ufunc__` objects (in `inputs`, `out=`, or `where=`) and `np.ndarray` subclasses (e.g. `np.ma.MaskedArray`), both in `__array_ufunc__` and Python arithmetic/bitwise/comparison/`@` operators.
- **NEP-18 (`__array_function__`):**
  - Dispatches standard array functions (`np.sum`, `np.clip`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, `np.select`, `np.isin`, `np.where` 1-arg and 3-arg, `np.reshape(..., copy=...)`, `*_like(..., shape=...)`, `np.can_cast(..., casting=...)`, `np.concatenate(..., axis=None)`, `np.tensordot`, `np.cross`, `np.fft.*`, and full `np.linalg.*` including `eig`/`eigvals`, `cross`, `diagonal`, `matmul`, `matrix_power`, `tensordot`, `matrix_transpose`, `outer`, `trace`, `vecdot`).
  - Supports GPU `out=` across reductions, `clip`, `round`, `concatenate`, `stack`, `trace`, `dot`, `outer`, scans, quantiles, `take`, and `compress`.
  - Defers cleanly to `np.ndarray` subclasses and foreign `__array_function__` types (`t is np.ndarray`, not `issubclass(t, np.ndarray)`).
- **Residency:** composed NEP-13 + NEP-18 GPU hot-path pipelines (including `out=`, `reduce`, `outer`, `linalg.matmul`, and `tensordot`) run with zero host transfers between initial upload and final download (verified via `Device.stats()` and `PAHOE_TRACE=1`).

## Known limitations / host-staged fallbacks

- **Integer widths beyond `int32`:** `int8`, `int16`, `int64`, `uint8`, `uint16`, `uint32`, and `uint64` are stored natively in Vulkan buffers, but ops whose shaders assume 32-bit `int32` slots currently stage through host NumPy.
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

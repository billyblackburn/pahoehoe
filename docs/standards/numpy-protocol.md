# NumPy protocol compatibility surface (NEP-13 / NEP-18)

**Status:** implemented on `pahoe.Array` as a compatibility layer over the same Vulkan + Slang kernel runtime (`__array_ufunc__` / `__array_function__`), kept separate from the strict Array API 2025.12 namespace.

## Entry points & contract

- **Non-`ndarray` subclass:** `isinstance(x, np.ndarray)` is `False`. Explicit host conversion stays `.to_numpy()` or `np.asarray(x)`.
- **NEP-13 (`__array_ufunc__`):** dispatches unary/binary ufuncs (including scalar-on-left expressions) plus `accumulate` for `np.add`, `np.multiply`, `np.maximum`, and `np.minimum`.
- **NEP-18 (`__array_function__`):** dispatches standard array functions (`np.sum`, `np.clip`, `np.sort`, `np.argsort`, `np.unique`, `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, `np.select`, `np.isin`, `np.fft.*`, `np.linalg.*`, …).
- **Residency:** composed GPU hot-path pipelines run with zero host transfers between initial upload and final download (verified via `Device.stats()` and `PAHOE_TRACE=1`).

## Known limitations / host-staged fallbacks

- **Integer widths beyond `int32`:** `int8`, `int16`, `int64`, `uint8`, `uint16`, `uint32`, and `uint64` are stored natively in Vulkan buffers, but ops whose shaders assume 32-bit `int32` slots currently stage through host NumPy.
- **Complex & >4D paths:** complex transcendentals/`pow`, >4D shape ops, and basic slice assignment use host-staged fallbacks for correctness.
- **Unimplemented calls:** unsupported ufunc methods or NumPy array functions return `NotImplemented` cleanly so NumPy's protocol negotiation fails loudly or defers as specified.

## Reproduce / verify

```bash
# Focused NEP-13 / NEP-18 protocol & residency conformance suite
pytest -v tests/conformance/numpy_protocol/

# Broader NumPy op parity suites
pytest -v tests/test_array.py tests/test_ops.py tests/test_sort_scan.py tests/test_fft.py
```

`tests/conformance/numpy_protocol/test_numpy_protocols.py` verifies the non-subclass guarantee, NEP-13 GPU dispatch and `accumulate`, `NotImplemented` fallbacks, core NEP-18 dispatch, and zero-transfer residency via `Device.stats()`.

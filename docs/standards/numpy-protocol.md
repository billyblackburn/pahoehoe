# NumPy protocol compatibility surface (NEP-13 / NEP-18)

**Status:** implemented in `pahoe.Array` as a compatibility layer on top of the same Vulkan
kernel runtime (`__array_ufunc__` / `__array_function__`), separate from the strict Array
API namespace.

- NEP-13: ufunc dispatch plus `accumulate` for `add` / `multiply` / `maximum` / `minimum`.
- NEP-18: array function dispatch (`np.exp`, `np.sort`, `np.argsort`, `np.unique`,
  `np.cumsum`, `np.quantile`, `np.histogram`, `np.searchsorted`, `np.select`, `np.isin`,
  `np.fft.*`, `np.linalg.*`, …).
- `Array` is not an ndarray subclass; explicit host conversion remains `.to_numpy()` /
  `np.asarray(x)`.

Tests live primarily in `tests/test_array.py`, `tests/test_ops.py`,
`tests/test_sort_scan.py`, and `tests/test_fft.py`.

Conformance tests: `tests/conformance/numpy_protocol/test_numpy_protocols.py`
(non-subclass guarantee, NEP-13 GPU dispatch + `accumulate`, `NotImplemented` fallbacks,
core NEP-18 dispatch, and zero-transfer residency via `Device.stats()`).

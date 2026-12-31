# NumPy protocol compatibility (NEP-13 / NEP-18)

Focused `__array__`, NEP-13 (`__array_ufunc__`), and NEP-18 (`__array_function__`) protocol
conformance tests live here:

- [`test_numpy_protocols.py`](test_numpy_protocols.py) — non-subclass guarantee, NumPy 2.0
  `__array__(copy=False)`, NEP-13 dispatch (`__call__`, extended ufuncs, `reduce` incl.
  `initial=`/`where=`, `accumulate`, `outer`, `at`, `reduceat`, GPU `out=`/`where=` without `out=`/multi-output),
  foreign/`ndarray`-subclass deferral across ufuncs and operators, NEP-18 dispatch (core ops,
  bug-fix regressions, `out=`, full `np.linalg.*`, `np.tensordot`, `np.cross`), true strided views /
  overlap safety / read-only guards / interop, full `ndarray` methods (in-place
  `sort()`/`partition()`, `.flat`, `.item()`, `.tolist()`, `.fill()`, reduction `out=`/`ddof=`),
  `DeviceStats.staged_ops`, opt-in `pahoe.cpu_fallback()`, and zero-transfer residency via `Device.stats()`.
- [`test_numpy_manifest.py`](test_numpy_manifest.py) — machine-checked `np.__all__` / `np.linalg` /
  `np.fft` manifest covering `105/105` numeric top-level ufuncs (`100` native Vulkan + `5`
  explicitly host-staged), `241` registered NEP-18 handlers (`196/218` top-level `np`, `0` explicit
  `NotImplemented`), exhaustive callable parity check across all `348` supported entries, 13-dtype
  promotion/casting matrix, `may_share_memory`/`shares_memory`/`copyto`/`fill_diagonal` parity, and
  direct-dunder `NotImplemented` + foreign deferral checks.
- [`test_numerical_parity.py`](test_numerical_parity.py) — differential parity tests vs CPU NumPy
  and `float64` reference for hardened `float32` trig/exp/hyperbolic/log/atan/asin/acos/wide-range trig,
  subnormals and signed zeros, `float64`/`complex64` specials, and IEEE `divide`/`atan2` edge cases.

Run directly with `pytest -v tests/conformance/numpy_protocol/`. Broader parity coverage remains
in [`tests/test_array.py`](../../test_array.py), [`tests/test_ops.py`](../../test_ops.py),
[`tests/test_sort_scan.py`](../../test_sort_scan.py), and
[`tests/test_fft.py`](../../test_fft.py).

See [`docs/standards/numpy-protocol.md`](../../../docs/standards/numpy-protocol.md) for the full
contract and host-staged fallbacks.

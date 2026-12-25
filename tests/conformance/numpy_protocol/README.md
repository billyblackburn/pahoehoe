# NumPy protocol compatibility (NEP-13 / NEP-18)

Focused NEP-13 (`__array_ufunc__`) and NEP-18 (`__array_function__`) protocol conformance tests
live here:

- [`test_numpy_protocols.py`](test_numpy_protocols.py) — non-subclass guarantee, GPU-resident
  ufunc dispatch, `accumulate` methods, `NotImplemented` fallback behavior, core NEP-18
  dispatch (`sum`, `clip`, `sort`, `cumsum`, `argsort`, `quantile`, `fft.rfft`, `linalg.norm`),
  and zero-transfer residency via `Device.stats()`.

Run directly with `pytest tests/conformance/numpy_protocol/`. Broader parity coverage remains
in `tests/test_array.py`, `tests/test_ops.py`, `tests/test_sort_scan.py`, and
`tests/test_fft.py`; see `docs/standards/numpy-protocol.md`.
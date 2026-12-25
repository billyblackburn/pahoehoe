# Array API 2023.12 conformance

Tests and the runner live here / alongside the standards docs:

- `tests/conformance/array_api/test_array_api_namespace.py` — namespace extensions,
  info introspection, complex/linalg/fft helpers.
- `tests/conformance/array_api/test_integer_dtypes.py` — native integer dtype surface
  (`int8/16/32/64`, `uint8/16/32/64`): creation, casts, promotion, scalar ops,
  reductions/scans, sorting/searching/set, indexing/shape, and linalg helpers.
- `tests/conformance/array_api/test_scipy2_array_api.py` — SciPy 2.0 Array API direct
  dispatch parity (skips unless SciPy >= 2.0 is installed).
- Official suite runner: `scripts/run_array_api_tests.sh` (clones
  `data-apis/array-api-tests`, pulls its `array-api` spec submodule, installs Hypothesis
  deps into a temp target, runs against `pahoe.array_api`).
- Status, baseline counts, and gap checklist: `docs/standards/array-api.md`.

Run repo-level conformance tests:

```bash
pytest tests/conformance
```

# Array API 2025.12 conformance

Focused repo-level tests for the Python Array API 2025.12 namespace:

- [`test_array_api_namespace.py`](test_array_api_namespace.py) — namespace identity and
  introspection, `finfo`/`iinfo`, `broadcast_shapes`/tuple returns, `linalg.eig`/`eigvals`,
  linalg/fft extensions, and complex helpers.
- [`test_integer_dtypes.py`](test_integer_dtypes.py) — all standard integer dtypes
  (`int8/16/32/64`, `uint8/16/32/64`): creation, casts, promotion, scalar ops,
  reductions/scans, sorting/searching/set, indexing/shape, and linalg helpers.
- [`test_scipy2_array_api.py`](test_scipy2_array_api.py) — SciPy 2.0 Array API direct-dispatch
  parity; skips unless SciPy >= 2.0 and NumPy >= 2.0 are installed.
- [`test_hardening_regressions.py`](test_hardening_regressions.py) — deep-fuzz regression
  coverage: complex64 huge-angle Payne-Hanek reduction (`exp`/`cosh`/`sinh`/`tanh`), complex
  `round` and cumulative sums/products, float32 scalar/broadcast division accuracy, >4D
  `where`/batched 5D `solve`, `expand_dims` `IndexError`, complex `unique_all`, and empty
  host-int boolean-mask setitem.

## Run

```bash
# Focused repo tests (add PAHOE_REQUIRE_VULKAN=1 to fail instead of skip)
pytest -v tests/conformance/array_api/

# Official full suite (clones data-apis/array-api-tests + spec into a temp target)
PYTHON=.pixi/envs/default/bin/python ../../../scripts/run_array_api_tests.sh

# Focused official modules
PYTHON=.pixi/envs/default/bin/python ../../../scripts/run_array_api_tests.sh \
  array_api_tests/test_has_names.py array_api_tests/test_signatures.py
```

---

- Status, baseline counts, and gap checklist: [`docs/standards/array-api.md`](../../../docs/standards/array-api.md)
- All conformance surfaces: [`tests/conformance/README.md`](../README.md) ·
  [`docs/standards/README.md`](../../../docs/standards/README.md)

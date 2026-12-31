# Standards conformance

Focused conformance tests for the four interoperability surfaces live here, sharing one
Vulkan/Slang runtime and one `pahoe.Array`.

- **Array API 2025.12** — [`array_api/`](array_api/) tests + official
  [`array-api-tests`](https://github.com/data-apis/array-api-tests) runner
  [`scripts/run_array_api_tests.sh`](../../scripts/run_array_api_tests.sh). Docs:
  [`docs/standards/array-api.md`](../../docs/standards/array-api.md).
- **DLPack** — [`dlpack/`](dlpack/) protocol tests (CPU-staged default + native `kDLVulkan`,
  12-dtype manifest, `stream=` & read-only flag enforcement). Docs:
  [`docs/standards/dlpack.md`](../../docs/standards/dlpack.md).
- **Arrow C Data & Stream** — [`arrow/`](arrow/) capsule, Kleene, lifetime, format-code manifest,
  and `Table.__arrow_c_stream__` tests. Wider integration suites live in
  [`tests/test_arrow.py`](../test_arrow.py), [`tests/test_arrow_table.py`](../test_arrow_table.py),
  and [`tests/test_interop.py`](../test_interop.py). Docs:
  [`docs/standards/arrow-c-data.md`](../../docs/standards/arrow-c-data.md).
- **NumPy protocols (NEP-13/18)** — [`numpy_protocol/`](numpy_protocol/) ufunc/function dispatch,
  residency, and machine-checked `np.__all__` manifest tests (`test_numpy_manifest.py`). Broader
  parity coverage lives in [`tests/test_array.py`](../test_array.py),
  [`tests/test_ops.py`](../test_ops.py), [`tests/test_fft.py`](../test_fft.py), and
  [`tests/test_sort_scan.py`](../test_sort_scan.py). Docs:
  [`docs/standards/numpy-protocol.md`](../../docs/standards/numpy-protocol.md).

## Quick checks

```bash
# Repo-level focused conformance tests (use PAHOE_REQUIRE_VULKAN=1 to fail instead of skip)
pytest -v tests/conformance/

# Official Python Array API 2025.12 full suite
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh
```

The project keeps one runtime/`Array`; conformance surfaces are modules, tests, and
documentation, not separate runtime forks. See [`docs/standards/README.md`](../../docs/standards/README.md)
for the surface matrix, vertical status, and roadmap.

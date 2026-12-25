# Standards conformance

Tests and docs are organized by interoperability standard, sharing one Vulkan/Slang
runtime and one `pahoe.Array`:

| Surface | Tests | Docs |
| --- | --- | --- |
| **Array API 2023.12** | `tests/conformance/array_api/` (+ `scripts/run_array_api_tests.sh`) | `docs/standards/array-api.md` |
| **DLPack** | `tests/conformance/dlpack/` | `docs/standards/dlpack.md` |
| **Arrow C Data** | scaffolded in `tests/conformance/arrow/` (integration coverage in `tests/test_arrow*.py`, `tests/test_interop.py`) | `docs/standards/arrow-c-data.md` |
| **NumPy protocols (NEP-13/18)** | scaffolded in `tests/conformance/numpy_protocol/` (coverage in `tests/test_array.py`, `tests/test_ops.py`, `tests/test_fft.py`, `tests/test_sort_scan.py`) | `docs/standards/numpy-protocol.md` |

Quick checks:

```bash
pytest tests/conformance                  # repo-level conformance tests
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh   # official Array API suite
```

The project keeps one runtime/`Array`; conformance surfaces are modules, tests, and
documentation, not separate runtime forks.

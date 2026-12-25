# Standards, Architecture Status & Roadmap

`pahoehoe` has **one horizontal core, four conformance surfaces, and lazy vertical adapters** — not separate repos. Every bridge shares one `pahoe.Array`, one buffer model, and one C11 Vulkan + Slang runtime with `numpy` as the only required dependency. **Each adapter uses only the surface(s) it needs — none requires all four.**

![Three-layer pahoehoe architecture: optional lazy vertical adapters over four conformance surfaces (Array API, DLPack, Arrow C Data, NumPy NEP-13/18) and one Vulkan/Slang core runtime](../assets/architecture.svg)

## Per-surface docs

- [`array-api.md`](array-api.md) — Python Array API 2023.12 namespace, baseline, gap checklist.
- [`dlpack.md`](dlpack.md) — DLPack protocol (CPU-staged default + zero-copy `kDLVulkan` via vendored `vkshare`).
- [`arrow-c-data.md`](arrow-c-data.md) — Arrow C Data Interface / `pahoe.arrow` notes.
- [`numpy-protocol.md`](numpy-protocol.md) — NEP-13 / NEP-18 NumPy compatibility layer.

Conformance tests live under `tests/conformance/`; see [`tests/conformance/README.md`](../../tests/conformance/README.md).

## Conformance surfaces (4)

- **Array API 2023.12** — [`pahoe.array_api`](../../python/pahoe/array.py),
  [`docs/standards/array-api.md`](array-api.md), [`tests/conformance/array_api/`](../../tests/conformance/array_api/).
  **1278 passed / 0 failed / 58 skipped** (at `max-examples=2` and `10`; `2475e2d` added all 8
  integer dtypes). Non-`int32` integer widths, complex transcendentals/`pow`, and >4D/slice
  assignment use host-staged fallbacks.
- **DLPack** — [`pahoe.dlpack`](../../python/pahoe/dlpack.py), [`docs/standards/dlpack.md`](dlpack.md),
  [`tests/conformance/dlpack/`](../../tests/conformance/dlpack/). CPU-staged default `(1, 0)` +
  zero-copy `kDLVulkan = 7` via vendored `vkshare` (v1.0 & legacy capsules, `OPAQUE_FD`/`DMA_BUF`,
  external timeline semaphores). Tested on RADV + VVL and Lavapipe + VVL.
- **Arrow C Data** — [`pahoe.arrow`](../../python/pahoe/arrow/),
  [`docs/standards/arrow-c-data.md`](arrow-c-data.md),
  [`tests/conformance/arrow/`](../../tests/conformance/arrow/). Implemented and tested
  (PyArrow/Polars/DuckDB/pandas/Geo) with focused capsule/Kleene/lifetime conformance tests.
- **NumPy NEP-13/18** — `pahoe.Array` ufunc/function tables,
  [`docs/standards/numpy-protocol.md`](numpy-protocol.md),
  [`tests/conformance/numpy_protocol/`](../../tests/conformance/numpy_protocol/). Working and
  tested compatibility layer with focused NEP-13/18 dispatch and residency conformance tests.

## Optional verticals & native extensions

- **SciPy 2.0** — `scipy_bridge.py` + direct Array API dispatch. Verified live against SciPy
  `2.0.0rc1` (Python 3.12, NumPy 2.5, `SCIPY_ARRAY_API` unset): direct Array API default dispatch
  across `scipy.special`, `scipy.fft`, `scipy.linalg`, `scipy.ndimage`, `scipy.signal`, and
  `scipy.stats` + `scipy_bridge.py` + `examples/scipy_quickstart.py` (RADV + VVL and Lavapipe +
  VVL).
- **PyTorch / sklearn / features** — `torch_bridge.py`, `sklearn.py`, `features/`. Optional
  bridges on top of the same `Array`; PyTorch path is host-staged DLPack.
- **Dataframe / Arrow engines** — `arrow/interop.py`, `arrow/table.py`.
  Polars/DuckDB/pandas/PyArrow/DataFusion/Lance/Narwhals/Ibis examples; already in the wider
  bridge lane, not conformance-critical.
- **Scientific I/O & geo** — `examples/plugins/*`, `arrow/geo.py`.
  Xarray/Zarr/HDF5/Dask/Rasterio/Pillow/scikit-image/soundfile/laspy/trimesh/py-pde/PyVista/GeoStack.
  Mostly example/CI-tested bridge scripts, not new runtime promises.
- **Domain/reference apps** — `apps/`, `mcmc.py`, `photonics.py`, `mini_llama.py`, `gguf.py`.
  Reference workloads/demos — intentionally not competing domain runtimes. `gguf`/`safetensors`
  are I/O + kernels only.
- **Native `pahoe` extensions** — `linalg`, `sparse`, `spatial`, `random`, `fft`, `ndimage`.
  Core library features beyond the Array API baseline; `linalg`/`fft` also surfaced through the
  namespace.

## Roadmap TODOs

### P0 — Conformance Surfaces
- [x] **Array API 2023.12:** Fix the 4 remaining `int64` signature-cascade failures (`2475e2d` — full suite now 1278 passed / 0 failed / 58 skipped; `tests/conformance/array_api/`).
- [ ] **Array API 2023.12:** Audit host-staged fallbacks (complex math, >4D / slice assignment) and keep honest docs (`docs/standards/array-api.md`).
- [x] **DLPack:** Wire `vkshare` external memory/semaphore into native `kDLVulkan` hooks (`pahoe.dlpack`, vendored `vkshare` commit `ea65d43`).
- [x] **DLPack:** Flip `kDLVulkan` capability flags once native roundtrip passes conformance tests (`tests/conformance/dlpack/`, 62 passed / 1 skipped).
- [x] **Arrow C Data:** Populate dedicated Arrow conformance suite (`tests/conformance/arrow/test_arrow_cdata_protocol.py`; integration suites kept in `test_arrow*.py` / `test_interop.py`).
- [x] **NumPy NEP-13/18:** Populate focused ufunc/function conformance tests (`tests/conformance/numpy_protocol/test_numpy_protocols.py`).

### P1 — Verticals & Bridges
- [x] **SciPy 2.0:** Run SciPy 2.0rc1 Array API dispatch verification on Python 3.12+ / NumPy 2.0+ (`scipy_bridge.py`, `test_scipy2_array_api.py` — RADV + VVL and Lavapipe + VVL, 65 passed / 0 skipped).
- [ ] **PyTorch / sklearn / features:** Upgrade `torch_bridge.py` from host-staged DLPack to native `kDLVulkan` after `vkshare` lands.
- [ ] **Dataframe / Arrow engines:** Maintain lazy-import smoke tests across Polars/DuckDB/pandas/PyArrow/DataFusion/Lance/Narwhals/Ibis (`arrow/interop.py`, `arrow/table.py`).
- [ ] **Scientific I/O & geo:** Keep scientific I/O & geo plugin scripts CI-tested without adding core runtime promises (`examples/plugins/*`, `arrow/geo.py`).

### P2 — Core & Reference Apps
- [ ] **Native `pahoe` extensions:** Keep `linalg` / `fft` namespace exports synced with Array API 2023.12 updates (`sparse`/`spatial`/`random`/`ndimage` native).
- [ ] **Domain / reference apps:** Keep reference workloads lean — no competing domain runtimes; `gguf`/`safetensors` stay I/O + kernels only (`apps/`, `mcmc.py`, `photonics.py`, `mini_llama.py`, `gguf.py`).

# pahoehoe tests

[Back to README](../README.md) · [Conformance tests](conformance/README.md) ·
[Standards & roadmap](../docs/standards/README.md) · [Shaders](../shaders/README.md)

The suite covers the four interoperability conformance surfaces, GPU kernels, optional ecosystem
integrations, native runtime hardening, and plain-Python app/integration smoke checks. Most tests require
a Vulkan ICD (Steam Deck RADV or Mesa Lavapipe); tests marked `vulkan` are skipped cleanly when no
device is available unless `PAHOE_REQUIRE_VULKAN=1` is set.

## Layout

- `conformance/` — focused conformance suites for the four standard surfaces:
  - `array_api/` — Python Array API 2025.12 namespace/integer/complex/SciPy 2.0 integration tests;
  - `dlpack/` — CPU-staged default `(1, 0)` + native zero-copy `kDLVulkan = 7` capsules;
  - `arrow/` — Arrow C Data capsules/Kleene null logic/lifetime;
  - `numpy_protocol/` — NumPy NEP-13 ufunc and NEP-18 array-function dispatch/residency.
- `test_array.py`, `test_indexing.py`, `test_sort_scan.py`, `test_ops.py`, `test_f64_ops.py` —
  Array API parity, indexing, sorting/scans, numerical kernels.
- `test_live_slang.py`, `test_ergonomics.py`, `test_cache.py` — in-process compilation/reflection,
  `%%slang` magic, unified `slang_kernel(...)` authoring, disk cache, and `pahoe.show()` formatting.
- `test_linalg.py`, `test_fft.py`, `test_sparse.py`, `test_spatial.py`, `test_random.py`,
  `test_ndimage.py`, `test_nn_kernels.py`, `test_autodiff.py`, `test_neural_field.py` — native
  extensions and kernel families.
- `test_arrow.py`, `test_arrow_table.py`, `test_interop.py`, `test_eda.py`, `test_features.py`,
  `test_sklearn.py`, `test_scipy_bridge.py`, `test_vertical_smoke.py` — optional ecosystem bridges
  (lazy `pytest.importorskip` for packages absent from an environment).
- `test_interop.py`, `test_hardening.py`, `test_memory_profile.py`, `test_cli.py` — external
  memory/DLPack interop, runtime safety/validation, memory accounting, and CLI doctor commands.
- `test_torch_bridge.py` — optional PyTorch/Slang autograd bridge (`pytest.importorskip("torch")`;
  missing-dependency/lazy-import checks run without PyTorch).
- `test_image.py` — `pahoe.Image` M0: capability probes, formats (`rgba8`…`rgba32f`, multi-plane
  `nv12`), linear/optimal/DRM modifier create/export/import, raw-FD and `ExternalImageHandle`
  ownership, zero-host-transfer GPU copies (checked via `Device.stats()`), cross-device
  zero-copy handoff, UUID mismatch rejection, and `SYNC_FD` producer/consumer sync; DRM cases
  skip honestly when the device lacks DMA-BUF/DRM modifier support (e.g., Lavapipe).
- `test_image_kernels.py` — M1 image/sampler kernel ABI: reflected `Texture2D`/`RWTexture2D`/
  `SamplerState` keyword dispatch, `pahoe.Sampler`, NV12 Y/UV `Image.plane()` views, mixed
  SSBO/image/sampler/push kernels, auto-grid/push inference, unused bindings, chained image
  dispatches, imported shared-image compute, usage/device/type validation, unsupported shader
  rejection, and sampler lifecycle; VVL-clean on RADV and Lavapipe.
- `test_networkx_backend.py` — optional NetworkX backend plugin conformance
  (`pytest.importorskip("networkx")`): lazy entry-point discovery, PageRank parity/dispatch,
  BFS edge/layer variants, weighted/unweighted shortest paths, connected/weak/strong
  components, graph conversion/attributes, and GPU dispatch assertions.
- `test_image_convert.py` — M2 GPU conversion/format/resize kernels: NV12↔RGBA8 parity across
  BT.601/BT.709 and full/limited ranges, Y/UV block averaging, roundtrip/flat-color
  bit-exactness, single-plane format matrix (`rgba8`/`rgba8_srgb`/`bgra8`/`r8`/`rg8`/
  `rgba16f`/`r32f`/`rgba32f`), nearest/linear resize and NV12 direct resize, default-usage
  source GPU staging, zero host-transfer pipelines, and validation errors.
- `test_apps.py` — plain-Python apps: one test per conformance-surface app (Array API Julia,
  NumPy Gray-Scott parity, Arrow C Data GPU filter/groupby, DLPack kDLVulkan zero-copy,
  `pahoe.Image` NV12/resize/kernel pipeline, NetworkX `backend="pahoe"`) and showcase apps
  (N-body, Gray-Scott, Slang Studio, Bayesian HMC, WRI power map), plus `_stream` HTML/MJPEG
  viewer checks; skips when optional deps/datasets are absent.
- `test_m3_demos.py` — M3 ecosystem demos: FFmpeg NV12 GPU conversion/resize with FFV1
  lossless parity + optional `h264_vulkan`, GStreamer Vulkan H.264 + raw NV12 fallback,
  Wayland presenter skip/run path, and the headless EGL zero-copy display demo; skips when
  CLI tools/display paths are absent.
- `test_c_sdk.py` — installs a standalone C SDK prefix (`pahoe.h`, CMake package, pkg-config)
  and builds/runs `examples/c/smoke.c` (Slang SSBO dispatch + `PahoeImage` roundtrip + M1
  `pahoe_kernel_create_ex`/`pahoe_dispatch_resources` image-kernel roundtrip) against it.
- `test_gguf.py`, `test_mini_llama.py`, `test_mcmc.py`, `test_simulations.py`,
  `test_maxwell_fdtd.py` — quantized/LLM, MCMC, and domain reference workloads.

`conftest.py` provides the module-scoped `device` fixture and applies the `vulkan` marker gating.
Optional dependencies in the full suite are installed via the pixi environment
(`scipy`, `pyarrow`, `polars`, `duckdb`, `Pillow`, etc.); the runtime itself only needs
`numpy`.

## Commands

Run from the repository root:

```bash
pixi run test                                         # full pytest suite on the default GPU
pixi run pytest -q tests/ --ignore=tests/conformance  # fast functional slice
pixi run pytest -q tests/conformance/                 # focused four-surface conformance
pixi run test-vvl                                     # full suite + Vulkan validation layers
pixi run test-lavapipe                                # full suite + VVL on Mesa Lavapipe (CPU)
pixi run test-lavapipe-bundle                         # same, while regenerating python/pahoe/_spv for wheels/sdists
```

On FreeBSD with a native Slang build outside the ports prefix, export `SLANG_ROOT=/path/to/slang`
(plus its library directory on `LD_LIBRARY_PATH`) before running `tests/test_c_sdk.py` so the C
SDK build uses the native `slang.h`/`libslang-compiler.so` instead of any Linuxulator copy under
`/usr/local`.

Official Python Array API 2025.12 suite (clones `array-api-tests` into `/tmp` and installs Hypothesis
deps into a temp target; no runtime dependency changes):

```bash
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh
# deeper fuzzing:
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh array_api_tests --max-examples=10 --disable-deadline -q
```

If the tests are already cloned under `/tmp/pahoe-array-api-tests`, you can run the same suite
directly without network access (from the repository root):

```bash
REPO="$PWD"
(cd /tmp/pahoe-array-api-tests && \
  PYTHONPATH="/tmp/pahoe-array-api-deps:/tmp/pahoe-array-api-tests" \
  ARRAY_API_TESTS_MODULE=pahoe.array_api ARRAY_API_TESTS_VERSION=2025.12 \
  "$REPO/.pixi/envs/default/bin/python" -m pytest \
    array_api_tests --max-examples=2 --disable-deadline -q)
```

Related checks:

```bash
pixi run lint                                  # ruff
pixi run python scripts/check_docs_sync.py     # SVG XML, roadmap counts, docs links
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `PAHOE_REQUIRE_VULKAN=1` | Fail instead of skipping when no Vulkan compute device is available |
| `PAHOE_VALIDATION=1` | Enable `VK_LAYER_KHRONOS_validation` |
| `PAHOE_FORCE_STAGING=1` | Force `DEVICE_LOCAL` + staging transfers even on unified-memory/APU devices |
| `PAHOE_TRACE=1` | Log dispatches and host ↔ device transfers to stderr |
| `PAHOE_CACHE_DIR=/path` | Override the SPIR-V + reflection JSON disk cache |
| `PAHOE_SLANGC=/path` | Override the `slangc` executable used by compile/fallback paths |
| `PAHOE_LIB` / `PAHOE_SLANG_LIB` | Override `libpahoe.so` / `libpahoe_slang.so` lookup |

## Adding tests

- Prefer deterministic inputs (`np.random.default_rng(seed)`), explicit dtype assertions, and
  comparisons against NumPy/Array API reference results.
- Mark GPU-requiring tests with `pytest.mark.vulkan` (or module `pytestmark`); use the `device`
  fixture where practical.
- For GPU-resident paths, assert zero surprises in `Device.stats()` (e.g. no unexpected uploads or
  downloads) when a host fallback would be a regression.
- Put standard-surface tests in the matching `tests/conformance/` folder and document known
  host-staged fallbacks in [`docs/standards/`](../docs/standards/README.md).
- Add optional-ecosystem checks with lazy `pytest.importorskip(...)` so missing extras skip cleanly.
- Run the focused slice on RADV and Lavapipe before sending changes; check `pixi run lint` and
  `scripts/check_docs_sync.py` too.

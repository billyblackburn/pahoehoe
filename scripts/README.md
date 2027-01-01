# pahoehoe scripts

[Back to README](../README.md) · [Array API conformance](../docs/standards/array-api.md) ·
[Tests](../tests/README.md) · [Documentation assets](../docs/assets/)

Helper scripts used for conformance verification, documentation checks, and media generation.
None are imported by the runtime.

## Scripts

### `run_array_api_tests.sh`

Runs the official [`data-apis/array-api-tests`](https://github.com/data-apis/array-api-tests) suite
against `pahoe.array_api` (target version `2025.12`). On first use it clones the tests into
`/tmp/pahoe-array-api-tests` and installs `pytest-json-report`, `hypothesis`, and `ndindex` into
`/tmp/pahoe-array-api-deps`; runtime dependencies of pahoehoe are untouched.

```bash
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh
# pass pytest options/modules through:
PYTHON=.pixi/envs/default/bin/python scripts/run_array_api_tests.sh \
  array_api_tests --max-examples=10 --disable-deadline -q
```

Override `ARRAY_API_TESTS_VERSION`, `ARRAY_API_TESTS_DIR`, `ARRAY_API_TESTS_DEPS`, or `PYTHON`
via environment variables. The CI workflow [`.github/workflows/array-api.yml`](../.github/workflows/array-api.yml)
runs the suite on Mesa Lavapipe + VVL for `x86_64` and `aarch64` (weekly + manual dispatch).
Current baseline: **1496 passed / 0 failed / 5 skipped** at `max-examples=2` and `10`.

### `check_docs_sync.py`

Validates documentation consistency before commits:

- SVG XML well-formedness for `docs/assets/*.svg`;
- roadmap checklist counts in `docs/standards/README.md` match `README.md` and `roadmap.svg`;
- the Array API baseline count (`1496`) appears in README/docs/SVG assets;
- relative markdown links in docs, examples, conformance READMEs, and top-level subfolder guides
  resolve to existing files/directories.

```bash
pixi run python scripts/check_docs_sync.py
```

### `check_numerical_accuracy.py`

Measures `float32` Vulkan/Slang numerical accuracy against a `float64`-evaluated reference rounded
to `float32` (`exp`, `exp2`, `log`, `tanh`, `sin`/`cos` on `[-pi, pi]` and `[0, 1e5]`, plus
`2M`-element `sum` reduction drift) using only stdlib + NumPy + pahoehoe:

```bash
python scripts/check_numerical_accuracy.py               # Markdown table for device 0
VK_DRIVER_FILES=/path/to/icd.json python scripts/check_numerical_accuracy.py --json
```

### `precompile_builtin_spv.py`

Records compiled built-in kernels during a pytest discovery workload (built-in `.slang` sources only;
inline/user kernels and `@pahoe.fuse` are never recorded) and writes a content-addressed precompiled
SPIR-V bundle (`manifest.json` + `spv/*.spv`) for the optional runtime lookup. The runtime validates
each entry against the shader source SHA-256, entry point, optimization level, and specialization,
falling back to normal Slang compilation on a miss; `tests/test_precompiled_spv.py` covers both
reflected and explicit-ABI paths. `--shipped-only` restricts the bundle to the 75 shader files
installed by the wheel (excluding repo-only `domains/`, `mini_llama.slang`, `gguf_quant.slang`, `hmc.slang`).
`pixi run test-lavapipe-bundle` runs the full Lavapipe suite through this recorder with
`--shipped-only --out python/pahoe/_spv`, so release wheels/sdists include a fresh wheel-scoped
bundle (the generated directory is gitignored; `pyproject.toml` explicitly includes
`manifest.json` and `spv/*.spv` via `sdist.include`). Source checkouts without a generated bundle
fall back transparently to Slang compilation. The recorder isolates discovery from any existing
bundle and does not write output if the discovery pytest run fails.

```bash
# Regenerate the wheel-scoped bundle while running the full Lavapipe + VVL suite:
pixi run test-lavapipe-bundle

# Or record an arbitrary discovery workload to a separate directory:
PYTHONPATH=python .pixi/envs/default/bin/python scripts/precompile_builtin_spv.py \
  --out /path/to/bundle --shipped-only -- \
  -q tests --ignore=tests/test_c_sdk.py

PAHOE_PRECOMPILED_DIR=/path/to/bundle PYTHONPATH=python \
  .pixi/envs/default/bin/python examples/quickstart.py
PAHOE_NO_PRECOMPILED=1 PYTHONPATH=python .pixi/envs/default/bin/python examples/quickstart.py
```

### `make_promo.py`

Renders optional 30-second promo assets locally from a live GPU N-body run and Slang renderer
(`docs/assets/promo.mp4`, `docs/assets/promo_poster.png`, and `docs/assets/promo_loop.gif` —
output binaries are gitignored, not tracked in the repo). Requires NumPy, pahoehoe with a
Vulkan device, Pillow, `ffmpeg` on `PATH`, and DejaVu fonts under `/usr/share/fonts/dejavu/`:

```bash
pixi run python scripts/make_promo.py
```

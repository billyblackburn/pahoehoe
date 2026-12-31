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

### `make_promo.py`

Renders optional 30-second promo assets locally from a live GPU N-body run and Slang renderer
(`docs/assets/promo.mp4`, `docs/assets/promo_poster.png`, and `docs/assets/promo_loop.gif` —
output binaries are gitignored, not tracked in the repo). Requires NumPy, pahoehoe with a
Vulkan device, Pillow, `ffmpeg` on `PATH`, and DejaVu fonts under `/usr/share/fonts/dejavu/`:

```bash
pixi run python scripts/make_promo.py
```

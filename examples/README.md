# pahoehoe examples

## Drop-in existing Python libraries

These stay in ordinary NumPy / SciPy APIs; `pahoehoe` only supplies the GPU backend.

- [`python_tooling.py`](python_tooling.py) — NumPy, PyArrow, Polars (`polars_expr` LazyFrame plugin), and DuckDB (`register_duckdb_udf` SQL UDF) working together on one simple NULL-preserving `x / y` ratio example (CI-tested).
- [`quickstart.py`](quickstart.py) — `np.exp`, `np.cumsum`, `np.argsort`, `np.quantile`, `np.fft.rfft2` on `pahoe.Array` (NumPy-only, CI-tested).
- [`scipy_quickstart.py`](scipy_quickstart.py) — standard `scipy.optimize.minimize(..., jac=True)` over a Slang `bwd_diff` objective via `pahoe.scipy_objective` (requires optional SciPy).
- [`scipy_lbfgs_photonics.py`](scipy_lbfgs_photonics.py) — 2D Maxwell FDTD inverse beam splitter using `scipy.optimize.minimize`, `pahoe.scipy_objective`, and the reusable `pahoe.photonic_fdtd(...)` handle (requires optional SciPy).

Full recipes and runnable per-package scripts live in [`plugins/`](plugins/) (guide:
[`plugins/README.md`](plugins/README.md)): NumPy, SciPy, Xarray, Polars, DuckDB,
PyArrow/GeoArrow, GeoPandas, Lonboard, Rasterio/COG, pandas, PyTorch, scikit-learn
handoff/preprocessing, ArviZ, IPython, marimo, HuggingFace `.safetensors`, and GGUF/MiniLlama.

## Custom kernels — no pluggable Python/Vulkan library

These exercise Slang kernels or GPU domain helpers that have **no drop-in Python package with a
zero-CUDA Vulkan backend** to plug into (as of Dec 2026). They are deliberately kept as custom
kernels in `pahoehoe`, behind reusable functions rather than raw shader boilerplate:

- [`maxwell_photonics.py`](maxwell_photonics.py) — Adam topology optimization using `pahoe.photonic_fdtd(...)` (Slang `bwd_diff` FDTD kernels, CI-tested).
- [`eda_power_plants.py`](eda_power_plants.py) — Polars/Arrow/DuckDB EDA with GPU profiling, drift, and `pahoe.eda.capacity_factor(...)`.
- [`mini_llama.py`](mini_llama.py) — pure-Slang Llama training + mixed Q4_0/Q8_0/F16 GGUF save/reload/inference (also `--gguf PATH` for existing llama GGUFs).

Pluggable alternatives outside the zero-CUDA Vulkan path:

| Domain | Existing packages | Backend |
|---|---|---|
| Photonics FDTD inverse design | FDTDX, BeamZ, TorchFDTD, Meep, Ceviche, Tidy3D | JAX/PyTorch CUDA or ROCm GPU; CPU; or cloud |
| Custom Slang kernels | SlangPy | Vulkan/D3D12/Metal/CUDA (kernel plumbing only, no photonics/EDA built in) |
| Transformer training | PyTorch + Transformers/PEFT; Hierarchos-Native (Rust/CLI) | CUDA/ROCm/MPS; Hierarchos uses Vulkan |
| GPU dataframes / EDA | cuDF + cudf-polars, hipDF | NVIDIA CUDA, AMD ROCm — not Vulkan |

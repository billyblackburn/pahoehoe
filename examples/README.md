# pahoehoe examples

[Back to README](../README.md) · [Integration guide](integrations/README.md) ·
[Standards & architecture](../docs/standards/README.md) · [Showcase](../docs/showcase.md)

## Drop-in existing Python libraries

These stay in ordinary NumPy / SciPy / Polars / DuckDB APIs; `pahoehoe` only supplies the GPU backend when needed.

- [`python_tooling.py`](python_tooling.py) — NumPy, PyArrow, Polars (`polars_expr` LazyFrame plugin), and DuckDB (`register_duckdb_udf` SQL UDF) working together on one simple NULL-preserving `x / y` ratio example (CI-tested).
- [`quickstart.py`](quickstart.py) — `np.exp`, `np.cumsum`, `np.argsort`, `np.quantile`, `np.fft.rfft2` on `pahoe.Array` (NumPy-only, CI-tested).
- [`scipy_quickstart.py`](scipy_quickstart.py) — standard `scipy.optimize.minimize(..., jac=True)` over a Slang `bwd_diff` objective via `pahoe.scipy_objective` (requires optional SciPy).
- [`chunked_budget.py`](chunked_budget.py) — VRAM-budgeted streaming reduction: sizes chunks from `Device.memory_info()` and profiles the block with `pahoe.advised()` (CI-tested).
- [`cross_process_ipc.py`](cross_process_ipc.py) — zero-copy cross-process Vulkan GPU compute over `AF_UNIX` `SCM_RIGHTS` using `vkinterop` buffer FDs + `SYNC_FD` (or `OPAQUE_FD` timeline fallback) with 0 worker host transfers (CI-tested).

Full recipes and runnable per-package scripts live in [`integrations/`](integrations/) — see the
[`integration guide`](integrations/README.md) for 32 tools grouped by conformance surface: NumPy, SciPy,
Xarray, Zarr, HDF5 (h5py), Dask, Polars, DuckDB, Narwhals, Ibis, DataFusion, Lance,
PyArrow/GeoArrow, GeoPandas, Lonboard, Rasterio/COG, Pandas, Pillow, scikit-image, soundfile, laspy, trimesh, py-pde, PyVista, DLPack, scikit-learn
handoff/preprocessing, ArviZ, IPython, marimo, and HuggingFace `.safetensors`.

## Out of scope — leave domain runtimes and solvers upstream

`pahoehoe` is a compute bridge, not a competing domain framework. Use established tools for
end-to-end domain runtimes; pahoehoe can accelerate individual kernels or interchange buffers with
them where useful:

| Domain | Upstream tools |
|---|---|
| Photonics FDTD / inverse design | FDTDX, BeamZ, TorchFDTD, Meep, Ceviche, Tidy3D |
| Transformer training / LLM inference | PyTorch + Transformers/PEFT, ExecuTorch (`.pte` + Vulkan delegate), llama.cpp; Hierarchos-Native |
| Dataframe EDA | Polars + Parquet, DuckDB (or cuDF/hipDF for CUDA/ROCm-native GPU engines; `pahoe.eda` is reference-only) |
| Custom shader authoring | Slang / SlangPy and native graphics/compute toolchains |

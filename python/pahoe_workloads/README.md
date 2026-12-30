# `pahoe_workloads` — repo-only reference workloads

Experimental reference workloads intentionally quarantined **outside** the core `pahoe`
package and **not shipped in the `pahoehoe` wheel**. They exist to exercise pahoehoe's
standards, Slang kernels, and bridges end-to-end in tests/examples; they are not production
framework replacements.

| Module | What it is | Prefer upstream |
| --- | --- | --- |
| `pahoe_workloads.sklearn` | Zero-dependency GPU estimators (`StandardScaler`, `PCA`, `LinearRegression`, `Ridge`, `LogisticRegression`, `GaussianMixture`, `DBSCAN`, `KMeans`/`NearestNeighbors` re-exports) | `scikit-learn` with `array_api_dispatch=True` |
| `pahoe_workloads.features` | Leakage-safe Arrow feature pipelines with JSON receipts | scikit-learn pipelines / polars / custom code |
| `pahoe_workloads.eda` | Profiling/drift helpers over Polars/DuckDB/PyArrow | Polars / DuckDB / ydata-profiling |
| `pahoe_workloads.mcmc` | Parallel-chain GPU HMC via Slang `bwd_diff()` | PyMC / NumPyro / Stan |
| `pahoe_workloads.mini_llama` | Tiny Llama-style training/checkpoint reference workload | PyTorch / Transformers / llama.cpp |
| `pahoe_workloads.gguf`, `pahoe_workloads.safetensors` | Zero-dependency format I/O helpers used by the reference workloads | `gguf` / `safetensors` |
| `pahoe_workloads.photonics` | FDTD inverse-design reference workload (`PhotonicFDTD`) | FDTDX / Tidy3D / Meep |

```python
from pahoe_workloads import mcmc, sklearn
```

These modules are available from a source checkout / editable install (via `python/` on
`sys.path`), but are excluded from the published `pahoehoe` package. Importing `pahoe` never
imports them.

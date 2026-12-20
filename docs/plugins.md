# pahoehoe plugin guide — stay in your existing Python tooling

`pahoehoe` has one required dependency (`numpy`) and pluggable, lazily-imported bridges for
the tools you already use. Install only the packages you actually use:

```bash
pip install pahoehoe                 # numpy + Vulkan/Slang runtime
pip install scipy torch pandas       # optional bridges
pip install pyarrow polars duckdb    # optional Arrow / dataframe bridges
pip install arviz geopandas lonboard ipython  # optional integrations
```

`import pahoe` only loads the core (`array`, `runtime`, `cache`, `slang_rt`). Optional packages
are imported only when the matching bridge function is called.

---

## NumPy

Move data to Vulkan once, then keep calling normal NumPy:

```python
import numpy as np
import pahoe

x_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float32)
x = pahoe.asarray(x_np)          # only pahoe-specific call: upload to Vulkan

y = np.exp(x)                    # NEP-13 ufunc
s = np.cumsum(x, axis=1)         # NEP-18 array function
idx = np.argsort(x, axis=1)      # stable bitonic/radix sort
q = np.quantile(x, 0.5, axis=1)
h, edges = np.histogram(x, bins=32)
X = np.fft.rfft2(x)              # complex64 GPU FFT

assert s.shape == x_np.shape
np.testing.assert_allclose(s.to_numpy(), np.cumsum(x_np, axis=1), atol=2e-3)
```

Also available: `np.sort`, `np.argsort`, `np.unique`, `np.searchsorted`, `np.diff`,
`np.gradient`, `np.trapezoid`, `np.percentile`, `np.median`, `np.nanmedian`, `np.bincount`,
`np.digitize`, `np.where`, `np.clip`, linear algebra ops, reductions, and the Python Array API
2023.12 namespace (`x.__array_namespace__()`).

---

## SciPy

Requires `pip install scipy`. SciPy owns the solver loop; `pahoehoe` adapts GPU callables to
SciPy's protocols.

### `scipy.optimize.minimize`

```python
from scipy.optimize import minimize
import pahoe

obj = pahoe.scipy_objective(loss_and_grad_gpu, shape=x0.shape, device=dev)
res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, bounds=bounds)
```

`loss_and_grad_gpu(x_gpu) -> (loss: float, grad: Array)` runs on Vulkan; `obj.fun` / `obj.jac`
share a one-entry cache so SciPy does not dispatch twice for the same point.

### `scipy.optimize.least_squares`

```python
from scipy.optimize import least_squares
import pahoe

rf = pahoe.scipy_residuals(res_and_jac_gpu, shape=x0.shape, device=dev)
res = least_squares(rf.fun, x0.ravel(), jac=rf.jac, method="trf", bounds=bounds)
```

### `scipy.sparse.linalg` (`cg`, `gmres`, `eigsh`, …)

```python
from scipy.sparse.linalg import cg
import pahoe

A = pahoe.linear_operator(
    matvec_gpu, shape=(N, N), grid_shape=(H, W), symmetric=True, device=dev
)
u, info = cg(A, b, rtol=1e-5, maxiter=200)
```

`linear_operator` returns a native `scipy.sparse.linalg.LinearOperator` when SciPy is installed
(and a zero-dep protocol-compatible object otherwise).

### `scipy.integrate.solve_ivp`

```python
from scipy.integrate import solve_ivp
import pahoe

rhs = pahoe.ode_rhs(heat_rhs_gpu, shape=(H, W), device=dev)
sol = solve_ivp(rhs, (0.0, 2.0), u0.ravel(), method="RK45", rtol=1e-4, atol=1e-6)
```

### `scipy.fft`

```python
import scipy.fft
import pahoe

with scipy.fft.set_backend(pahoe.fft.scipy_backend(device=dev)):
    X = scipy.fft.rfft2(x)
```

Shortcut wrappers `pahoe.minimize_slang`, `pahoe.least_squares_slang`, and
`pahoe.solve_ivp_slang` are also available.

Run [`examples/scipy_quickstart.py`](../examples/scipy_quickstart.py) or
[`examples/scipy_lbfgs_photonics.py`](../examples/scipy_lbfgs_photonics.py) for complete scripts.

---

## Polars

Requires `pip install polars` (plus `pyarrow` for the Arrow C Data handoff).

```python
import polars as pl
import pahoe
from pahoe import arrow as pa_gpu
from pahoe import eda

plants = pl.DataFrame({
    "plant": ["solar", "missing", "zero", "nuclear"],
    "gen_gwh": [87.6, None, 10.0, 20000.0],
    "cap_mw": [100.0, 50.0, 0.0, 2000.0],
})

audit = (
    plants.lazy()
    .with_columns(
        pa_gpu.polars_expr(
            lambda g, c: eda.capacity_factor(g, c),
            "gen_gwh",
            "cap_mw",
            return_dtype=pl.Float64,
            device=dev,
        ).alias("capacity_factor")
    )
    .filter(pl.col("capacity_factor") > 1.0)
    .collect()
)
print(audit)
```

Other Polars bridges:

```python
# Single-column plugin expression
lf.with_columns(
    pa_gpu.polars_expr(lambda col: pa_gpu.fill_null(col, 0.0), "x", return_dtype=pl.Float64).alias("x_filled")
)

# Column-level handoff Polars <-> GPU Arrow Column
col = pa_gpu.Column.from_arrow(plants["gen_gwh"], device=dev)
series = col.to_polars("gen_gwh")

# GPU EDA / drift; accepts Polars DataFrame/LazyFrame and exports back
prof = eda.profile(plants, device=dev)
drift = eda.compare(base_df, cur_df, device=dev)
drift_polars = drift.to_polars()
```

Your Polars query planner, joins, filters, and I/O stay in Polars; only the columns passed to
`polars_expr` / `polars_batch_fn` run on Vulkan. Polars' native
`collect(engine="gpu")` engine is CUDA/ROCm only (cuDF/hipDF), not Vulkan.

---

## DuckDB

Requires `pip install duckdb` plus `pyarrow`.

```python
import duckdb
import pahoe
from pahoe import arrow as pa_gpu
from pahoe import eda

con = duckdb.connect()
pa_gpu.register_duckdb_udf(
    con,
    "gpu_cf",
    lambda g, c: eda.capacity_factor(g, c),
    ["DOUBLE", "DOUBLE"],
    "DOUBLE",
    device=dev,
)

rows = con.execute("""
    SELECT plant, gpu_cf(gen_gwh, cap_mw) AS cf
    FROM (VALUES
        ('solar', 87.6, 100.0),
        ('missing', NULL, 50.0),
        ('zero', 10.0, 0.0),
        ('nuclear', 20000.0, 2000.0)
    ) t(plant, gen_gwh, cap_mw)
    ORDER BY plant
""").fetchall()
```

NULLs flow through DuckDB's Arrow UDF path into GPU validity bitmaps, so SQL NULL semantics are
preserved. Built-in GPU ops work too, e.g. `lambda a, b: pa_gpu.div(a, b)`.
`pahoe.eda.profile()` also accepts a DuckDB relation directly.

---

## PyArrow / GeoArrow / GeoParquet

Requires `pip install pyarrow` (add `geopandas` / `lonboard` for those exports).

```python
import pyarrow as pa
import polars as pl
from pahoe import arrow as pa_gpu

col = pa_gpu.Column.from_arrow(pa.array([1.0, None, 3.0], type=pa.float64()), device=dev)
assert col.to_pyarrow().to_pylist() == [1.0, None, 3.0]

geom = pa_gpu.points_from_lon_lat(
    pl.Series("lon", [-155.09, -122.33]),
    pl.Series("lat", [19.72, 47.61]),
    crs="EPSG:4326",
    device=dev,
)
table = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})
pa_gpu.to_geoparquet(table, "cities.parquet", bbox=[-155.09, 19.72, -122.33, 47.61])

gdf = pa_gpu.to_geopandas(table)       # requires geopandas
layer = pa_gpu.to_lonboard_layer(table)  # requires lonboard (marimo/Jupyter)
```

---

## pandas

Requires `pip install pandas` (and `pyarrow` for preferred Arrow handoff).

```python
import pandas as pd
import pahoe
from pahoe import arrow as pa_gpu

df = pd.DataFrame({"a": [10.0, None, 30.0], "b": [2.0, 4.0, None]})
df["ratio"] = pa_gpu.pandas_apply(pa_gpu.div, df["a"], df["b"], name="ratio")

col = pa_gpu.Column.from_pandas(df["ratio"], device=dev)
series = col.to_pandas(name="ratio")
```

`pahoe.eda.profile(df)` / `compare(...)` accept pandas DataFrames and export `.to_pandas()`;
`FeaturePipeline.transform(..., as_type="pandas")` returns a pandas DataFrame.

---

## PyTorch

Requires `pip install torch`. Handoff uses DLPack (CPU-staged) + Slang `bwd_diff()` kernels.

```python
import pahoe
from pahoe import torch

# Drop-in module backed by Vulkan/Slang kernels
rmsnorm = torch.torch_rmsnorm_module(512, device=dev)
y = rmsnorm(x_torch)

# Functional wrappers: torch_softmax, torch_log_softmax, torch_rmsnorm,
# torch_layernorm, torch_fused_attention (causal=True supported)
out = torch.torch_fused_attention(q, k, v, causal=True, device=dev)

# Custom differentiable Slang forward/backward as a torch.autograd.Function
slang_silu = pahoe.torch_slang_op(fwd_silu_gpu, bwd_silu_gpu, device=dev, name="SlangSiLU")
y = slang_silu(x_torch)
y.sum().backward()
```

---

## scikit-learn-style preprocessing

`pahoe.features` implements sklearn-style `fit` / `transform` / `get_params` / `set_params`
without importing scikit-learn. It reads/writes Polars, PyArrow, pandas, DuckDB, and NumPy.

```python
from pahoe import features as feat

pipe = feat.FeaturePipeline([
    feat.NumericImputer(["mw"], strategy="mean", add_indicator=True),
    feat.StandardScaler(["mw"]),
    feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
])
pipe.fit(train_df, device=dev)
transformed = pipe.transform(test_df, as_type="polars", device=dev)  # or "pandas"/"pyarrow"/"numpy"
receipt_json = pipe.to_json()
restored = feat.FeaturePipeline.from_json(receipt_json)
```

---

## ArviZ / Bayesian HMC

Requires `pip install arviz`.

```python
import numpy as np
import arviz as az
from pahoe import mcmc

x = np.linspace(-2.0, 2.0, 60).astype(np.float32)
y = (2.2 * x - 0.7 + np.random.default_rng(0).normal(0.0, 0.45, 60)).astype(np.float32)

res = mcmc.sample_hmc(
    "linear_regression", x=x, y=y,
    n_chains=128, n_warmup=150, n_draws=160, device=dev,
)
idata = res.to_arviz()
print(az.summary(idata))
```

For custom models, `pahoe.mcmc.sample_slang_hmc(logp_source, ["mu", "sigma"], data=obs, device=dev)`
accepts a `[Differentiable]` Slang `logp` function. `to_arviz()` uses `arviz.from_dict` exporting
the posterior in ArviZ/`xarray` layout; no direct PyMC import is required.

---

## Jupyter / IPython

```python
%load_ext pahoe.magic

%%slang my_kernel --entry scale_bias --device dev
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float s; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(256, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.s;
}
```

The cell compiles in-process, prints reflected bindings/push fields, and stores the `Kernel` in
`my_kernel` in the notebook namespace.

---

## HuggingFace `.safetensors` (no extra package)

`pahoehoe` ships its own zero-dependency `.safetensors` reader/writer and Llama checkpoint
loader; no `safetensors`, `transformers`, or `huggingface_hub` install is needed:

```python
from pahoe.mini_llama import MiniLlama
model = MiniLlama.from_hf_llama_safetensors("path/to/hf_llama_dir")
model.save_safetensors("mini_llama.safetensors")
```

---

## Honest scope notes

- **NumPy / SciPy / Polars / DuckDB / PyArrow / pandas** adapters bridge the operations listed in
  their sections above; they are not full reimplementations of every library feature on Vulkan.
- **Torch DLPack** handoff is CPU-staged in this version.
- **Polars GPU engine** (`engine="gpu"`) and **cuDF/hipDF** are NVIDIA/AMD-native engines, not
  Vulkan; `pahoehoe` plugs into Polars through inline expressions and Arrow columns instead.
- **PyTorch** and **SciPy** GPU calls require those optional packages to be installed; without
  them the corresponding bridge functions raise an actionable `ImportError`.
- **Custom-kernel domains** (photonics FDTD, EDA profiling kernels, pure-Slang MiniLlama) have
  no drop-in zero-CUDA Vulkan package yet; see [`examples/README.md`](../examples/README.md).

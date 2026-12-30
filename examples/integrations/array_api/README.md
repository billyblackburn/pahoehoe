# Array API 2025.12 integrations (`pahoe.array_api`)

[Back to integrations](../README.md) · [Standard doc](../../../docs/standards/array-api.md) · [Conformance tests](../../../tests/conformance/array_api/)

Libraries supporting the Python Array API standard dispatch directly onto `pahoe.Array` without extra glue — keeping intermediates on Vulkan.

## Quick start (native scikit-learn `array_api_dispatch`)

```python
import os
os.environ["SCIPY_ARRAY_API"] = "1"

import numpy as np
import pahoe
import sklearn
from sklearn.linear_model import Ridge

X_gpu = pahoe.asarray(np.random.default_rng(0).normal(size=(512, 16)).astype(np.float32))
y_gpu = pahoe.asarray(np.random.default_rng(1).normal(size=(512,)).astype(np.float32))

with sklearn.config_context(array_api_dispatch=True):
    model = Ridge(alpha=1.0).fit(X_gpu, y_gpu)
    pred = model.predict(X_gpu)  # stays a pahoe.Array on GPU
```

## Runnable scripts

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`scipy_example.py`](scipy_example.py) | SciPy 2.0 Array API dispatch + `scipy.optimize.minimize` over a GPU objective | `scipy` |
| [`sklearn_array_api_example.py`](sklearn_array_api_example.py) | Native `array_api_dispatch=True` (`StandardScaler`, `Ridge`, `PCA`, `GaussianNB`, `r2_score`) | `scikit-learn`, `scipy` |
| [`xarray_example.py`](xarray_example.py) | Labeled `DataArray` compute, `apply_ufunc` FFT, NetCDF round-trip | `xarray` |
| [`dask_example.py`](dask_example.py) | `map_blocks` chunk-by-chunk Vulkan compute | `dask` |
| [`einops_example.py`](einops_example.py) | `rearrange` / `reduce` / `repeat` on `pahoe.Array` via a tiny backend shim | `einops` |
| [`array_api_extra_example.py`](array_api_extra_example.py) | `one_hot`, `pad`, `cov`, `atleast_nd`, `isclose` | `array-api-extra` |
| [`pypde_example.py`](pypde_example.py) | Periodic diffusion parity vs GPU finite differences | `py-pde` |

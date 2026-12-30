# NumPy NEP-13 / NEP-18 integrations

[Back to integrations](../README.md) · [Standard doc](../../../docs/standards/numpy-protocol.md) · [Conformance tests](../../../tests/conformance/numpy_protocol/)

`pahoe.Array` implements NumPy's `__array_ufunc__` and `__array_function__` protocols so standard `np.*` code and NumPy-aware scientific libraries execute directly on Vulkan.

## Quick start

```python
import numpy as np
import pahoe

x = pahoe.asarray(np.linspace(0, 2 * np.pi, 1_000_000, dtype=np.float32))
y = np.sin(x) + np.cos(x)   # NEP-13 ufuncs stay on GPU
s = np.cumsum(y)            # NEP-18 array function stays on GPU
result = s.to_numpy()       # explicit host transfer only when needed
```

## Flagship scripts

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`numpy_example.py`](numpy_example.py) | Ufuncs, `np.fft`, sort, cumsum, quantile on `pahoe.Array` | NumPy only |
| [`numpy_gpu_demo.py`](numpy_gpu_demo.py) | Interactive NumPy-on-Vulkan compute stream demo (OBS-ready via `obs-vkinterop`) | NumPy only |
| [`pint_example.py`](pint_example.py) | Unit-aware `pint.Quantity` arrays directly over `pahoe.Array` (zero host transfers) | `pint` |
| [`emcee_example.py`](emcee_example.py) | Vectorized `emcee.EnsembleSampler` GPU log-posterior | `emcee` |
| [`optuna_example.py`](optuna_example.py) | Optuna TPE curve-fit over a GPU-resident dataset | `optuna` |
| [`pillow_example.py`](pillow_example.py) | PNG load/save with GPU luminance, FFT blur, Sobel edges | `pillow` |

Scientific I/O libraries (HDF5/h5py, Rasterio, scikit-image, soundfile, laspy, trimesh, PyVista) follow the same `pahoe.asarray` chunk/window pattern — see [`../ecosystem_guide.md`](../ecosystem_guide.md). For optional Jupyter/IPython helpers, see [`ipython_magic.md`](ipython_magic.md).

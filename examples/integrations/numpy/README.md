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

## Runnable scripts

**Core & scientific computing**

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`numpy_example.py`](numpy_example.py) | Ufuncs, `np.fft`, sort, cumsum, quantile on `pahoe.Array` | NumPy only |
| [`numpy_gpu_demo.py`](numpy_gpu_demo.py) | Interactive NumPy-on-Vulkan compute stream demo (OBS-ready via `obs-vkinterop`) | NumPy only |
| [`pint_example.py`](pint_example.py) | Unit-aware `pint.Quantity` arrays directly over `pahoe.Array` (zero host transfers) | `pint` |
| [`emcee_example.py`](emcee_example.py) | Vectorized `emcee.EnsembleSampler` GPU log-posterior | `emcee` |
| [`optuna_example.py`](optuna_example.py) | Optuna TPE curve-fit over a GPU-resident dataset | `optuna` |

**Scientific I/O, imaging, geometry & reference helpers**

| Script | What it shows | Optional dep |
| --- | --- | --- |
| [`h5py_example.py`](h5py_example.py) | Windowed HDF5 read, GPU transform, windowed write | `h5py` |
| [`rasterio_example.py`](rasterio_example.py) | Windowed GeoTIFF read, GPU NDVI, COG output | `rasterio` |
| [`pillow_example.py`](pillow_example.py) | PNG load/save with GPU luminance, FFT blur, Sobel edges | `pillow` |
| [`skimage_example.py`](skimage_example.py) | Otsu/labeling + GPU FFT blur and Sobel edges | `scikit-image` |
| [`soundfile_example.py`](soundfile_example.py) | WAV I/O with GPU FFT low-pass filtering | `soundfile` |
| [`laspy_example.py`](laspy_example.py) | LAS point-cloud radial math on GPU | `laspy` |
| [`trimesh_example.py`](trimesh_example.py) | GPU vertex normalization + PLY round-trip | `trimesh` |
| [`pyvista_example.py`](pyvista_example.py) | GPU height field + PyVista offscreen render | `pyvista` |
| [`sklearn_example.py`](sklearn_example.py) | GPU FFT features → NumPy handoff → native sklearn | `scikit-learn` |
| [`sklearn_style_example.py`](sklearn_style_example.py) | Repo-only `pahoe_workloads.features` `FeaturePipeline` | `polars`, `pyarrow` |
| [`arviz_example.py`](arviz_example.py) | Repo-only `pahoe_workloads.mcmc` → `to_arviz()` | `arviz` |
| [`safetensors_example.py`](safetensors_example.py) | Repo-only `pahoe_workloads.safetensors` save/load/metadata | NumPy only |

Also see [`ipython_magic.md`](ipython_magic.md) for optional Jupyter/IPython helpers.

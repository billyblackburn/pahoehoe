# Differences between `pahoe.Array` and NumPy

This page documents every **intentional** difference between `pahoe.Array` and `np.ndarray` — GPU hardware constraints, Array API 2025.12 rules, and explicit scope boundaries.

> **Contract:** If a difference is listed here, it is by design (same class of GPU rules as CuPy on CUDA/ROCm or JAX's *Sharp Bits*). If a behavior differs from NumPy and is **not** listed here (or in the out-of-scope list), treat it as a bug.
>
> For full NEP-13/18 conformance details, live handler coverage, and measured RADV/Lavapipe ULP tables, see [`numpy-protocol.md`](numpy-protocol.md).

> ### ⚠️ Sharp edge: Python literal defaults are 32-bit
>
> This is the difference most likely to produce **wrong numbers without an error** when porting NumPy code.
>
> ```python
> import numpy as np
> import pahoe
>
> v = [1.2345678901234567]
> np.array(v).dtype                                # float64
> pahoe.asarray(v).dtype                           # float32 (Array API default)
> pahoe.asarray(v).to_numpy()                      # array([1.2345679], dtype=float32)
> pahoe.asarray(v, dtype=pahoe.float64).to_numpy() # array([1.23456789])
> pahoe.asarray(np.array(v)).dtype                 # float64 (exact ndarray preservation)
> ```
>
> Lists, tuples, Python scalars, and dtype-less constructors (`pahoe.zeros`, `ones`, `empty`, `full`, `arange`, `linspace`, `eye`) follow Array API 2025.12 `default_dtypes()` (`float32`, `complex64`, `int32`, `bool`), not NumPy's 64-bit defaults. Python `float`/`complex` scalars mixed with integer or bool arrays also stay 32-bit, and NEP-18 functions that accept Python scalars/lists convert them with the same defaults (e.g. `np.select([cond], [5.0])` yields `float32`).
>
> **Workaround:** pass `dtype=pahoe.float64` / `dtype=pahoe.int64` explicitly (including to dtype-less constructors), or pass a NumPy array/scalar to `pahoe.asarray` (`pahoe.asarray(np.array([...]))`, `pahoe.asarray(np.float64(...))`), which preserves the exact dtype. `float64`/`complex128` still require a `shaderFloat64` device or `with pahoe.cpu_fallback():`.
>
> The 32-bit literal defaults are intentional: Array API 2025.12 `default_dtypes()` and the conformance suite pin them. They cannot be changed without breaking the Array API contract.

## Quick summary

| Area | NumPy (`np.ndarray`) | `pahoe.Array` | Notes / workaround |
| --- | --- | --- | --- |
| **Type & host transfer** | `np.ndarray` in host RAM | Non-subclass pinned to a `pahoe.Device` | `np.asarray(x)` / `x.to_numpy()` copy to host; `np.array(x, copy=False)` raises `ValueError` |
| **Python literal defaults** | `float64`, `int64`, `complex128` | `float32`, `int32`, `complex64` | `pahoe.asarray(np_arr)` preserves exact dtype; pass `dtype=` for literals |
| **Binary promotion** | `int32 + float32` → `float64` | `int32 + float32` → `float32` | Array API 2025.12 rule; also applies to `int32 + complex64` → `complex64`; NEP-18 `mean`/`var`/`cov`/unary int-to-float ufuncs promote to `float64` when supported |
| **Scalar promotion** | Python float/complex + int array → 64-bit | Default 32-bit float/complex; NumPy scalar objects keep concrete dtype | See §2; Python literals use Array API `default_dtypes()` |
| **Reduction accumulators** | `sum`/`prod` on int/bool → `int64`/`uint64` | Array API functions use `int32`/`uint32` (`pahoe.prod(bool)` → `bool`); NEP-18 `np.sum`/`np.prod` follow NumPy `int64`/`uint64` | NEP-18 integer reductions pay host-staged 64-bit accumulation when needed |
| **Index & count dtypes** | `int64` (64-bit Linux) | `int32` | Array API 2025.12 default index dtype (`argsort`, `argpartition`, `argmax`, `argmin`, `nonzero`, `where`, `searchsorted`, `digitize`, `bincount`, `histogram`, `matrix_rank`, `unique` indices/inverse/counts) |
| **0-d outputs** | Host NumPy scalar (`np.float32`, etc.) | GPU-resident 0-d `pahoe.Array` | Call `.item()` for a Python scalar |
| **`floor_divide(±inf, finite)`** | `NaN` | `±inf` | Array API 2025.12 rule |
| **`np.errstate`** | Raises / warns on FPU errors | Ignored on GPU | Ops yield IEEE `±inf` / `NaN` without traps or warnings |
| **Float → int (`NaN` / `±inf` / OOB)** | x86 `INT_MIN` | Driver-defined Vulkan/SPIR-V conversion | Same rule as CuPy on CUDA/ROCm; finite values match |
| **Duplicate fancy writes** | Sequential last-writer-wins | Parallel race (non-deterministic at scale) | Use `np.add.at(a, idx, vals)` (or `ufunc.at`) |
| **Raw buffer access** | Contiguous or strided host memory | `.buffer` requires exact-flat layout | Call `.contiguous()` on strided/offset views |
| **Unimplemented ops** | n/a | `NotImplemented` → `TypeError` | Opt in explicitly with `with pahoe.cpu_fallback():` |
| **Dispatch model** | Eager CPU loop | Batched GPU dispatches, no auto-fusion; explicit `@pahoe.fuse` | Use `@pahoe.fuse` for NumPy elementwise chains & terminal reductions, or `pahoe.elementwise()` / `.slang` kernels for custom fusion |

---

## 1. Non-`ndarray` type, device ownership & host transfer (`__array__`)

- `isinstance(x, np.ndarray)` is `False`. Each `pahoe.Array` lives on a single `pahoe.Device`.
- `np.asarray(x)` and `x.to_numpy()` copy device memory to a host NumPy array.
- `np.array(x, copy=False)` raises `ValueError` (NumPy 2.0 `__array__` contract) because Vulkan device buffers cannot be aliased as host NumPy memory.

## 2. Dtype defaults, promotion & `float16` / `float64`

- **Exact ndarray preservation:** `pahoe.asarray(np_ndarray)` and `np.generic` scalars preserve the exact NumPy dtype (`bool`, `int8..64`, `uint8..64`, `float32/64`, `complex64/128`) and never silently downcast.
- **Python literal defaults:** Lists, tuples, Python scalars, and dtype-less constructors (`zeros`/`ones`/`empty`/`full`/`arange`/`linspace`/`eye`) follow Array API 2025.12 `default_dtypes()` (`float32`, `complex64`, `int32`, `bool`) rather than NumPy's `float64`/`int64`. This can silently round values (see the sharp-edge box above). Pass `dtype=pahoe.float64` or `dtype=pahoe.int64` explicitly, or pass a NumPy array/scalar to preserve its dtype.
- **Mixed integer/float promotion:** `(int32/int64, float32)` and `(int32/int64, complex64)` binary ops and `result_type` stay `float32`/`complex64` (Array API 2025.12 rule; NumPy promotes to 64-bit). Float-promoting NEP-18 and ufunc ops (`np.mean`, `var`, `std`, `cov`, `corrcoef`, `average`, `sinc`, `spacing`, `fabs`, `frexp`, `ldexp`, `modf`, `deg2rad`/`rad2deg`, `heaviside`, `logaddexp2`, `np.linalg.*` on integer/bool arrays, and unary float-only ufuncs such as `np.sin`/`np.exp`/`np.acosh` on `int32/uint32/int64/uint64`) match NumPy `float64` promotion on `shaderFloat64`-capable GPUs.
- **Python scalar weak promotion vs NumPy scalars:** Python `int`/`bool` scalars are weak against an array operand, except an integer scalar never collapses into a `bool` array (`bool_array + 2` promotes out of bool; value arithmetic matches NumPy, with Array API's default `int32` in the operator/pahoe path). Python `float`/`complex` scalars with integer or bool arrays use default `float32`/`complex64` (NumPy uses 64-bit); binary float-only ufuncs on integer/bool arrays (`divide`, `atan2`, `hypot`, ...) likewise default to `float32`. NumPy scalar objects (`np.float32`, `np.float64`, `np.complex64`, ...) keep their concrete dtype as strong scalars (subject to the documented `int + float32` 32-bit rule). NEP-18 functions that accept Python scalars/lists convert them with Array API default dtypes (e.g. `np.select([cond], [5.0])` yields `float32`, not NumPy's `float64`).
- **`float16` is unsupported:** 8/16-bit integer and bool float-promoting ops promote to `float32` instead of NumPy's `float16` (or `float32` for `int16`), including `np.rint(bool/int8/int16)`.
- **Reduction result/accumulator dtypes:** Array API `pahoe.sum`/`pahoe.prod`/`cumsum`/`cumprod` accumulate sub-32-bit signed integers to `int32`, unsigned to `uint32`, and `pahoe.prod(bool)` returns `bool` (existing Array API contract). NEP-18 `np.sum`/`np.prod`/`np.nansum`/`np.nanprod` mirror NumPy accumulators (`int64`/`uint64`, bool → `int64`) through host-staged 64-bit integer reduction where needed; boolean `np.prod` returns `int64`, not `bool`.
- **Index & count return dtypes:** `argsort`, `argpartition`, `argmax`, `argmin`, `nonzero`, `flatnonzero`, `argwhere`, `where` (index tuple), `searchsorted`, `digitize`, `bincount`, `histogram` counts, `matrix_rank`, and `unique*` indices/inverse/counts return `int32` (Array API 2025.12 default index dtype) rather than 64-bit Linux NumPy's `int64`.
- **Quantile dtype rules:** `pahoe.quantile`/`percentile` return `float32` for `float32`/integer inputs (Array API default); NEP-18 `np.quantile`/`np.percentile`/`np.nanquantile`/`np.nanpercentile` follow NumPy dtype rules: discrete methods (`lower`, `higher`, `nearest`, `inverted_cdf`, `closest_observation`) preserve the input dtype, while interpolating methods promote integers to `float64` and honor strong `q` dtype (e.g. Python list/`float64` q promotes `float32` input to `float64`). All 13 Hyndman–Fan methods run on GPU (`pahoe.quantile(..., method=...)` too); `weights=` remains unsupported.
- **`float64` / `complex128` hardware gate:** On GPUs without `shaderFloat64`, `float64` and `complex128` raise `RuntimeError` mentioning `shaderFloat64` unless wrapped in `with pahoe.cpu_fallback():`.

```python
import numpy as np
import pahoe

v = [1.2345678901234567]
pahoe.asarray(v).dtype                   # float32 (Array API default)
pahoe.asarray(v).to_numpy()              # array([1.2345679], dtype=float32)
pahoe.asarray(v, dtype=pahoe.float64).dtype  # float64 (explicit opt-in)
pahoe.asarray(np.array(v)).dtype         # float64 (exact ndarray preservation)
```

## 3. 0-d `pahoe.Array` instead of NumPy scalars

Indexing a 1-D array (`a[0]`), full reductions (`np.sum(a)`), and 0-d ufunc outputs (`np.frexp(x0d)`) return a GPU-resident 0-d `pahoe.Array` (`.shape == ()`) instead of a host NumPy scalar (`np.float32`, etc.) so pipelines stay on the GPU without implicit readback. 0-d `pahoe.Array` supports Python scalar conversions (`float()`, `int()`, `complex()`, `format()`, and `round()`), while non-0-d arrays still raise `TypeError` on `round()`.

```python
import numpy as np
import pahoe

v = pahoe.asarray([10.0, 20.0])
s = np.sum(v)     # pahoe.Array, shape == ()
val = s.item()    # Python float: 30.0
```

## 4. Intentional Array API 2025.12 splits

- `floor_divide(±inf, finite)` returns `±inf` (Array API 2025.12) rather than NumPy's `NaN`.
- `Array.T` **matches NumPy** — it reverses all axes for every `ndim` (`0D`/`1D` identity views, `3D+` full reversal). Use `.mT` to swap only the last two axes.

## 5. GPU math, exceptions, `np.errstate` & duplicate-index writes

- **`np.errstate` is ignored on GPU:** GPUs do not provide per-kernel FPU trap flags. `with np.errstate(all="raise"):` does not raise `FloatingPointError` or emit `RuntimeWarning` for GPU float division by zero or `sqrt(-1)` — operations yield IEEE `±inf` / `NaN`. Integer `// 0`, `% 0`, `INT_MIN // -1`, and `INT_MIN % -1` match NumPy's values (`0`, `INT_MIN`, `0`) without Python warnings.
- **Complex special values follow Array API/C99 where noted:** e.g. `np.expm1(complex(inf, 0))` returns `inf+0j` (Array API/C99) where NumPy returns `inf+nanj`; complex special-value masks are applied consistently for `complex64`/`complex128`.
- **Out-of-range / `NaN` float→int casts:** Casting `NaN`, `±inf`, or out-of-range floats to integer dtypes (`astype(int32/uint32/int64)`) uses Vulkan/SPIR-V driver conversions (`ConvertFToS` / `ConvertFToU`), which are undefined/driver-dependent rather than x86 `INT_MIN`. For example, `float32([nan, inf, -inf]).astype(int32)` produces `[0, 2147483647, -2147483648]` on RADV/Lavapipe vs NumPy's `[-2147483648, -2147483648, -2147483648]`, and `float32 -> int64` on `±inf` differs between RADV and Lavapipe. Finite in-range casts match NumPy exactly. This is the same GPU rule documented by CuPy on CUDA/ROCm.
- **Duplicate fancy-index assignment (`a[idx] = vals`):** Parallel GPU scatter writes with duplicate indices race across threads, so last-writer-wins order is non-deterministic on large duplicate index arrays (same as CuPy). Use `np.add.at(a, idx, vals)` (or other `ufunc.at` methods) for deterministic unbuffered accumulation across duplicates.
- **Math tolerances & reduction order:** Hardened custom Slang `float32` transcendentals are `<= 6 ULP` across RADV and Lavapipe (see [`numpy-protocol.md`](numpy-protocol.md) for measured driver tables). `float32` `sum`/`mean` use Neumaier-compensated per-thread accumulation (`0.1–0.4×` NumPy's 2M-element error on RADV/Lavapipe), while `prod` uses plain parallel tree multiplication. Results satisfy documented tolerances rather than bitwise identity with CPU `libm`.
- **Where `pahoehoe` is stricter than CuPy/JAX:** Out-of-bounds GPU-array fancy indexing (`a[gpu_idx]`, both get and set) raises `IndexError` cleanly instead of silently wrapping (CuPy), clamping (JAX), or poisoning the GPU context (PyTorch). Singular `np.linalg.inv`/`solve` and non-positive-definite `np.linalg.cholesky` raise `np.linalg.LinAlgError` cleanly instead of silently returning `NaN`.

```python
import numpy as np
import pahoe

a = pahoe.zeros(4, dtype=pahoe.float32)
idx = pahoe.asarray(np.zeros(256, dtype=np.int32))
# Avoid a[idx] += 1.0 (buffered duplicate write); use ufunc.at:
np.add.at(a, idx, 1.0)
assert a[0].item() == 256.0
```

## 6. Views, strides, memory order & raw buffers

- Basic slicing, `.T`/`.mT`, `transpose`, `swapaxes`, `moveaxis`, `flip*`, `rot90`, `squeeze`, `expand_dims`, `broadcast_to`, `diagonal`, `sliding_window_view`, and compatible `reshape`/`ravel` return **O(1) strided views** sharing backing GPU memory (with overlap-safe writes).
- Accessing `.buffer` on a non-exact-flat view raises `ValueError` — call `.contiguous()` first.
- New allocations are C-contiguous (`a.copy(order="F")` validates `order` and matches values in a C-contiguous buffer; Fortran-contiguous views arise from `.T`, while `a.reshape(..., order="F")` and `a.tobytes("F")` match NumPy Fortran element order).
- `.flat` writes directly on contiguous arrays and stages writeback on transposed/strided views.
- Custom Slang kernels auto-materialize read-only view inputs but raise `ValueError` for writable non-contiguous view outputs.

```python
import pahoe

a = pahoe.arange(12, dtype=pahoe.float32).reshape(3, 4)
view = a.T
flat = view.contiguous()
raw_buf = flat.buffer   # OK; view.buffer raises ValueError
```

## 7. Fail-loud unsupported ops & out-of-scope domains

- Unsupported or out-of-scope `np.*` functions return `NotImplemented` → `TypeError` by default — there is no silent CPU fallback, and foreign wrappers (`np.ma.MaskedArray`, Pint, etc.) keep proper deferral.
- Wrap blocks in `with pahoe.cpu_fallback():` to opt into explicit host NumPy staging (tracked in `device.stats().staged_ops`).
- **Permanently out of scope:** `float16`, `datetime64`/`timedelta64`, strings (`np.strings`), `object` dtype, structured/record arrays (`np.rec`), masked arrays (`np.ma`), `np.polynomial`, and NumPy file/text I/O (`np.loadtxt`, `np.save*`).

```python
import numpy as np
import pahoe

x = pahoe.asarray([1.0, 2.0, 3.0])
with pahoe.cpu_fallback():
    y = np.polyval([1.0, 0.0], x)  # opt-in host staging, counted in staged_ops
```

## 8. Dispatch batching vs kernel fusion (performance gotcha)

Consecutive `np.*` calls batch into one Vulkan command buffer between syncs, but each op still launches its own shader and writes an intermediate buffer (**no automatic kernel fusion**). Small arrays (`< ~10k` elements) stay faster in CPU NumPy; even explicit fusion still pays a launch/sync floor on tiny inputs.

For explicit fusion, decorate a pure function with `@pahoe.fuse` (like `cupy.fuse`, not a lazy graph engine): it traces NumPy elementwise chains and terminal reductions (`sum`/`mean`/`max`/`min`/`prod`/`any`/`all` over `axis=None` or the last axis) into one hardened Slang kernel (two-stage map-reduce for large full reductions), passing scalar arguments as push constants and caching compiled kernels by dtype/broadcast/scalar-type signature. `pahoe.Array` stays eager; unsupported ops (`sort`, FFT, matmul, fancy indexing, data-dependent Python branching) raise `pahoe.FuseError`.

```python
import numpy as np
import pahoe

@pahoe.fuse
def mse(pred, target):
    return np.mean((pred - target) ** 2)

y = mse(pred_gpu, target_gpu)   # one or two dispatches, no intermediate elementwise VRAM
```

For custom kernels beyond NumPy ops, use `pahoe.elementwise()`, `pahoe.slang_kernel(...)`, or a `.slang` file. Measured Steam Deck RADV `1k / 10k / 100k / 1M` fusion numbers and the `1k` synced caveat live in [`benchmarks/README.md`](../../benchmarks/README.md#fusion-benchmark-steam-deck-radv).

---

Pinned by `test_numpy_differences_contract` in [`tests/conformance/numpy_protocol/test_numpy_protocols.py`](../../tests/conformance/numpy_protocol/test_numpy_protocols.py).

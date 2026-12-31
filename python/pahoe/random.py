"""Counter-based Philox4x32-10 GPU random number generator (``pahoe.random``).

Provides reproducible, cross-backend GPU sampling with zero required dependencies
beyond NumPy, plus GPU-resident ``bootstrap`` and ``permutation_test`` helpers.
"""

from __future__ import annotations

import builtins
import collections
import struct
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .array import (
    Array,
    _alloc_out,
    _as_gpu,
    _ops_dispatch,
    _pack_ops_pc,
    _prod,
    _rank_ops_dispatch_64,
    _require_float64,
    argsort,
    bool_,
    clip,
    concat,
    copy,
    cumsum,
    default_device,
    float32,
    float64,
    int32,
    mean,
    quantile,
    searchsorted,
    sqrt,
    std,
    zeros_like,
)
from .array import sum as gpu_sum
from .runtime import Device

BootstrapResult = collections.namedtuple(
    "BootstrapResult",
    ["confidence_interval", "bootstrap_distribution", "standard_error"],
)
PermutationTestResult = collections.namedtuple(
    "PermutationTestResult",
    ["statistic", "pvalue", "null_distribution"],
)


def _normalize_size(size: Optional[Union[int, Sequence[int]]]) -> Tuple[int, ...]:
    if size is None:
        return ()
    if isinstance(size, (int, np.integer)):
        n = int(size)
        if n < 0:
            raise ValueError(f"size must be non-negative (got {n})")
        return (n,)
    shp = tuple(int(s) for s in size)
    for s in shp:
        if s < 0:
            raise ValueError(f"size dimensions must be non-negative (got {shp})")
    return shp


def _pack_rng_pc(
    n: int,
    key0: int,
    key1: int,
    ctr_lo: int,
    ctr_hi: int,
    flags: int = 0,
    p0: float = 0.0,
    p1: float = 0.0,
    i0: int = 0,
    i1: int = 0,
) -> bytes:
    return struct.pack(
        "<6I2f2i2I",
        int(n),
        int(key0) & 0xFFFFFFFF,
        int(key1) & 0xFFFFFFFF,
        int(ctr_lo) & 0xFFFFFFFF,
        int(ctr_hi) & 0xFFFFFFFF,
        int(flags),
        float(p0),
        float(p1),
        int(i0),
        int(i1),
        0,
        0,
    )


def _pack_rng_pc64(
    n: int,
    key0: int,
    key1: int,
    ctr_lo: int,
    ctr_hi: int,
    flags: int = 0,
    p0: float = 0.0,
    p1: float = 0.0,
) -> bytes:
    return struct.pack(
        "<6I2d2I",
        int(n),
        int(key0) & 0xFFFFFFFF,
        int(key1) & 0xFFFFFFFF,
        int(ctr_lo) & 0xFFFFFFFF,
        int(ctr_hi) & 0xFFFFFFFF,
        int(flags),
        float(p0),
        float(p1),
        0,
        0,
    )


def _gather_1d(dev: Device, src: Array, indices: Array) -> Array:
    n = indices.size
    out_buf = _alloc_out(dev, indices.shape, src.dtype)
    if n > 0:
        src = src.contiguous()
        idx_flat = indices.reshape((n,)).contiguous()
        if src.dtype == float64:
            _rank_ops_dispatch_64(dev, "gather_f64", [src.buffer, idx_flat.buffer, None, out_buf], n, n=n)
        else:
            _ops_dispatch(
                dev,
                "gather_u32",
                [],
                [src.buffer, idx_flat.buffer, None, out_buf],
                n,
                _pack_ops_pc(n=n),
            )
    return Array(out_buf, indices.shape, dtype=src.dtype)


class Generator:
    """Counter-based Philox4x32-10 GPU random number generator."""

    def __init__(
        self,
        seed: Any = None,
        *,
        device: Optional[Device] = None,
        _seed_seq: Optional[np.random.SeedSequence] = None,
    ):
        self._seed_seq = _seed_seq if _seed_seq is not None else np.random.SeedSequence(seed)
        state = self._seed_seq.generate_state(2, dtype=np.uint32)
        self._key0: int = int(state[0])
        self._key1: int = int(state[1])
        self._ctr: int = 0
        self.device: Device = device or default_device()

    def _next_counter(self, n_blocks: int) -> Tuple[int, int]:
        ctr = self._ctr
        self._ctr = (self._ctr + builtins.max(1, int(n_blocks))) & 0xFFFFFFFFFFFFFFFF
        return ctr & 0xFFFFFFFF, (ctr >> 32) & 0xFFFFFFFF

    def spawn(self, n_children: int) -> List["Generator"]:
        """Spawn ``n_children`` independent child ``Generator`` instances."""
        n = int(n_children)
        if n < 0:
            raise ValueError(f"n_children must be non-negative (got {n})")
        return [Generator(_seed_seq=cs, device=self.device) for cs in self._seed_seq.spawn(n)]

    def _dispatch_f32(
        self,
        entry: str,
        shape: Tuple[int, ...],
        out_dtype: np.dtype,
        *,
        elems_per_thread: int = 4,
        p0: float = 0.0,
        p1: float = 0.0,
        i0: int = 0,
        i1: int = 0,
        in_buf: Any = None,
    ) -> Array:
        n = _prod(shape)
        out_buf = _alloc_out(self.device, shape, out_dtype)
        if n > 0:
            n_threads = (n + elems_per_thread - 1) // elems_per_thread
            clo, chi = self._next_counter(n_threads)
            kern = self.device.cached_kernel("random/philox.slang", entry=entry, num_buffers=2, push_bytes=48)
            kern.dispatch(
                [in_buf if in_buf is not None else out_buf, out_buf],
                ((n_threads + 255) // 256, 1, 1),
                push=_pack_rng_pc(n, self._key0, self._key1, clo, chi, 0, p0, p1, i0, i1),
            )
        return Array(out_buf, shape, dtype=out_dtype)

    def _dispatch_f64(
        self,
        entry: str,
        shape: Tuple[int, ...],
        *,
        p0: float = 0.0,
        p1: float = 0.0,
    ) -> Array:
        _require_float64(self.device, f"float64 random {entry}")
        n = _prod(shape)
        out_buf = _alloc_out(self.device, shape, float64)
        if n > 0:
            n_threads = (n + 1) // 2
            clo, chi = self._next_counter(n_threads)
            kern = self.device.cached_kernel("random/philox_f64.slang", entry=entry, num_buffers=2, push_bytes=48)
            kern.dispatch(
                [out_buf, out_buf],
                ((n_threads + 255) // 256, 1, 1),
                push=_pack_rng_pc64(n, self._key0, self._key1, clo, chi, 0, p0, p1),
            )
        return Array(out_buf, shape, dtype=float64)

    def random(self, size: Optional[Union[int, Sequence[int]]] = None, *, dtype: Any = float32) -> Array:
        return self.uniform(0.0, 1.0, size=size, dtype=dtype)

    def uniform(
        self,
        low: float = 0.0,
        high: float = 1.0,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        dt = np.dtype(dtype)
        shp = _normalize_size(size)
        if dt == float64:
            return self._dispatch_f64("rng_uniform_f64", shp, p0=float(low), p1=float(high))
        if dt == float32:
            return self._dispatch_f32("rng_uniform_f32", shp, float32, p0=float(low), p1=float(high))
        raise NotImplementedError(f"uniform supports float32 and float64 (got {dt})")

    def standard_normal(self, size: Optional[Union[int, Sequence[int]]] = None, *, dtype: Any = float32) -> Array:
        return self.normal(0.0, 1.0, size=size, dtype=dtype)

    def normal(
        self,
        loc: float = 0.0,
        scale: float = 1.0,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        sc = float(scale)
        if sc < 0.0:
            raise ValueError(f"scale must be non-negative (got {scale})")
        dt = np.dtype(dtype)
        shp = _normalize_size(size)
        if dt == float64:
            return self._dispatch_f64("rng_normal_f64", shp, p0=float(loc), p1=sc)
        if dt == float32:
            return self._dispatch_f32("rng_normal_f32", shp, float32, p0=float(loc), p1=sc)
        raise NotImplementedError(f"normal supports float32 and float64 (got {dt})")

    def integers(
        self,
        low: int,
        high: Optional[int] = None,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        endpoint: builtins.bool = False,
    ) -> Array:
        lo = int(low)
        if high is None:
            lo, hi = 0, lo
        else:
            hi = int(high)
        if endpoint:
            hi += 1
        if hi <= lo:
            raise ValueError(f"high must be greater than low (got low={lo}, high={hi})")
        shp = _normalize_size(size)
        return self._dispatch_f32("rng_integers_i32", shp, int32, i0=lo, i1=hi)

    def bernoulli(self, p: float = 0.5, size: Optional[Union[int, Sequence[int]]] = None) -> Array:
        pf = float(p)
        if pf < 0.0 or pf > 1.0:
            raise ValueError(f"p must be in [0, 1] (got {p})")
        shp = _normalize_size(size)
        return self._dispatch_f32("rng_bernoulli_bool", shp, bool_, p0=pf)

    def exponential(
        self,
        scale: float = 1.0,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        sc = float(scale)
        if sc < 0.0:
            raise ValueError(f"scale must be non-negative (got {scale})")
        dt = np.dtype(dtype)
        shp = _normalize_size(size)
        if dt == float64:
            return self._dispatch_f64("rng_exponential_f64", shp, p0=sc)
        if dt == float32:
            return self._dispatch_f32("rng_exponential_f32", shp, float32, p0=sc)
        raise NotImplementedError(f"exponential supports float32 and float64 (got {dt})")

    def gamma(
        self,
        shape: float,
        scale: float = 1.0,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        a = float(shape)
        sc = float(scale)
        if a <= 0.0:
            raise ValueError(f"shape must be positive (got {shape})")
        if sc < 0.0:
            raise ValueError(f"scale must be non-negative (got {scale})")
        dt = np.dtype(dtype)
        shp = _normalize_size(size)
        out = self._dispatch_f32("rng_gamma_f32", shp, float32, elems_per_thread=1, p0=a, p1=sc)
        return out.astype(float64) if dt == float64 else out

    def beta(
        self,
        a: float,
        b: float,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        if float(a) <= 0.0 or float(b) <= 0.0:
            raise ValueError(f"a and b must be positive (got a={a}, b={b})")
        dt = np.dtype(dtype)
        x = self.gamma(a, 1.0, size=size, dtype=float32)
        y = self.gamma(b, 1.0, size=size, dtype=float32)
        res = x / (x + y)
        return res.astype(float64) if dt == float64 else res

    def chisquare(
        self,
        df: float,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        if float(df) <= 0.0:
            raise ValueError(f"df must be positive (got {df})")
        return self.gamma(float(df) * 0.5, 2.0, size=size, dtype=dtype)

    def standard_t(
        self,
        df: float,
        size: Optional[Union[int, Sequence[int]]] = None,
        *,
        dtype: Any = float32,
    ) -> Array:
        dff = float(df)
        if dff <= 0.0:
            raise ValueError(f"df must be positive (got {df})")
        z = self.standard_normal(size=size, dtype=dtype)
        chi = self.chisquare(dff, size=size, dtype=dtype)
        return z / sqrt(chi / dff)

    def poisson(self, lam: float = 1.0, size: Optional[Union[int, Sequence[int]]] = None) -> Array:
        lf = float(lam)
        if lf < 0.0:
            raise ValueError(f"lam must be non-negative (got {lam})")
        shp = _normalize_size(size)
        return self._dispatch_f32("rng_poisson_i32", shp, int32, elems_per_thread=1, p0=lf)

    def binomial(self, n: int, p: float, size: Optional[Union[int, Sequence[int]]] = None) -> Array:
        ni = int(n)
        pf = float(p)
        if ni < 0:
            raise ValueError(f"n must be non-negative (got {n})")
        if pf < 0.0 or pf > 1.0:
            raise ValueError(f"p must be in [0, 1] (got {p})")
        shp = _normalize_size(size)
        return self._dispatch_f32("rng_binomial_i32", shp, int32, elems_per_thread=1, p0=pf, i0=ni)

    def _u32_keys(self, shape: Tuple[int, ...]) -> Array:
        return self._dispatch_f32("rng_u32_keys", shape, int32)

    def permutation(self, x: Any) -> Array:
        if isinstance(x, (int, np.integer)):
            n = int(x)
            if n < 0:
                raise ValueError(f"x must be non-negative (got {n})")
            if n == 0:
                return Array(_alloc_out(self.device, (0,), int32), (0,), dtype=int32)
            keys = self._u32_keys((n,))
            return argsort(keys, axis=-1)
        arr = _as_gpu(x, device=self.device)
        if arr.ndim == 0:
            raise ValueError("permutation requires a >= 1D array or integer")
        n = arr.shape[0]
        idx = self.permutation(n)
        if arr.ndim == 1:
            return _gather_1d(self.device, arr, idx)
        # Gather rows via host index order if ND (or flatten rows).
        idx_np = idx.to_numpy()
        return _as_gpu(arr.to_numpy()[idx_np], device=self.device)

    def choice(
        self,
        a: Any,
        size: Optional[Union[int, Sequence[int]]] = None,
        replace: builtins.bool = True,
        p: Any = None,
    ) -> Array:
        is_int = isinstance(a, (int, np.integer))
        if is_int:
            n = int(a)
            if n <= 0:
                raise ValueError(f"a must be positive (got {n})")
            src_arr: Optional[Array] = None
        else:
            src_arr = _as_gpu(a, device=self.device)
            if src_arr.ndim != 1 or src_arr.shape[0] == 0:
                raise ValueError(f"a must be a non-empty 1D array or positive int (got shape {src_arr.shape})")
            n = src_arr.shape[0]

        shp = _normalize_size(size)
        m = _prod(shp)
        if not replace and m > n:
            raise ValueError(f"Cannot take a larger sample ({m}) than population ({n}) when replace=False")

        if p is None:
            if replace:
                idx = self.integers(0, n, size=shp)
            else:
                perm = self.permutation(n)
                idx = perm[:m].reshape(shp)
        else:
            if not replace:
                raise NotImplementedError("Weighted choice with replace=False is not implemented")
            p_arr = _as_gpu(p, device=self.device)
            if p_arr.shape != (n,):
                raise ValueError(f"p shape must be ({n},), got {p_arr.shape}")
            p_f = p_arr if p_arr.dtype in (float32, float64) else p_arr.astype(float32)
            p_norm = p_f / gpu_sum(p_f)
            cdf = cumsum(p_norm)
            u = self.uniform(0.0, 1.0, size=shp, dtype=p_f.dtype)
            idx = clip(searchsorted(cdf, u, side="right"), 0, n - 1).astype(int32)

        if src_arr is None:
            return idx
        return _gather_1d(self.device, src_arr, idx)

    def dropout(self, x: Any, p: float = 0.5, *, training: builtins.bool = True) -> Array:
        arr = _as_gpu(x, device=self.device)
        pf = float(p)
        if pf < 0.0 or pf > 1.0:
            raise ValueError(f"dropout probability p must be in [0, 1] (got {p})")
        if not training or pf == 0.0:
            return copy(arr)
        if pf == 1.0:
            return zeros_like(arr)
        if arr.dtype != float32:
            raise NotImplementedError(f"dropout currently supports float32 arrays (got {arr.dtype})")
        inv_keep = 1.0 / (1.0 - pf)
        arr = arr.contiguous()
        return self._dispatch_f32("rng_dropout_f32", arr.shape, float32, p0=pf, p1=inv_keep, in_buf=arr.buffer)


def default_rng(seed: Any = None, *, device: Optional[Device] = None) -> Generator:
    """Create a Philox4x32-10 GPU random number generator."""
    return Generator(seed=seed, device=device)


def bootstrap(
    data: Any,
    statistic: Optional[Callable[..., Array]] = None,
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: Any = None,
    device: Optional[Device] = None,
) -> BootstrapResult:
    """GPU-batched nonparametric bootstrap confidence interval."""
    dev = device or (data.device if isinstance(data, Array) else default_device())
    x = _as_gpu(data, device=dev)
    if x.ndim != 1 or x.shape[0] == 0:
        raise ValueError(f"bootstrap expects a non-empty 1D array (got shape {x.shape})")
    stat_fn = (lambda a, axis: mean(a, axis=axis)) if statistic is None else statistic
    rng = default_rng(seed=seed, device=dev)
    n = x.shape[0]
    B = int(n_resamples)
    idx = rng.integers(0, n, size=(B, n))
    samples = _gather_1d(dev, x, idx)
    dist = stat_fn(samples, axis=1)
    alpha = 1.0 - float(confidence_level)
    ci = quantile(dist, [alpha * 0.5, 1.0 - alpha * 0.5])
    ci_np = ci.to_numpy()
    se = float(std(dist).to_numpy())
    return BootstrapResult((float(ci_np[0]), float(ci_np[1])), dist, se)


def permutation_test(
    x: Any,
    y: Any,
    *,
    n_resamples: int = 1000,
    alternative: str = "two-sided",
    seed: Any = None,
    device: Optional[Device] = None,
) -> PermutationTestResult:
    """GPU-batched two-sample permutation test on difference of means."""
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"alternative must be 'two-sided', 'less', or 'greater' (got {alternative!r})")
    dev = device or (x.device if isinstance(x, Array) else (y.device if isinstance(y, Array) else default_device()))
    xa = _as_gpu(x, device=dev)
    ya = _as_gpu(y, device=dev)
    if xa.ndim != 1 or ya.ndim != 1 or xa.shape[0] == 0 or ya.shape[0] == 0:
        raise ValueError("permutation_test expects non-empty 1D arrays x and y")
    nx, ny = xa.shape[0], ya.shape[0]
    nt = nx + ny
    B = int(n_resamples)
    pooled = concat([xa, ya], axis=0)
    obs = float((mean(xa) - mean(ya)).to_numpy())

    rng = default_rng(seed=seed, device=dev)
    keys = rng._u32_keys((B, nt))
    perms = argsort(keys, axis=1)
    gathered = _gather_1d(dev, pooled, perms)
    null_dist = mean(gathered[:, :nx], axis=1) - mean(gathered[:, nx:], axis=1)
    null_np = null_dist.to_numpy()
    if alternative == "two-sided":
        count = int(np.count_nonzero(np.abs(null_np) >= abs(obs) - 1e-12))
    elif alternative == "greater":
        count = int(np.count_nonzero(null_np >= obs - 1e-12))
    else:
        count = int(np.count_nonzero(null_np <= obs + 1e-12))
    pval = (count + 1.0) / (B + 1.0)
    return PermutationTestResult(obs, float(pval), null_dist)


__all__ = [
    "BootstrapResult",
    "Generator",
    "PermutationTestResult",
    "bootstrap",
    "default_rng",
    "permutation_test",
]

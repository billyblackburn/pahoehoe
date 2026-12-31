"""GPU-accelerated pairwise distances, k-nearest neighbors, VQ, and KMeans.

Zero required dependencies beyond NumPy — SciPy/scikit-learn protocols are matched
directly without importing them.
"""

from __future__ import annotations

import builtins
import math
import struct
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .array import (
    Array,
    _alloc_out,
    _as_gpu,
    _ops_dispatch,
    _pack_ops_pc,
    _peer_device,
    _require_float64,
    arange,
    argmin,
    asarray,
    clip,
    concat,
    default_device,
    float32,
    float64,
    full,
    int32,
    logical_or,
    matmul,
    minimum,
    sqrt,
    topk,
    transpose,
    where,
    zeros,
)
from .array import min as gpu_min
from .array import sum as gpu_sum
from .runtime import Device

_DEFAULT_MAX_CHUNK_BYTES = 32 * 1024 * 1024

_METRIC_ALIASES = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "cityblock": "cityblock",
    "manhattan": "cityblock",
    "l1": "cityblock",
    "chebyshev": "chebyshev",
    "linf": "chebyshev",
    "minkowski": "minkowski",
    "cosine": "cosine",
    "haversine": "haversine",
}

_F32_CDIST_ENTRIES = {
    "euclidean": "cdist_euclidean_f32",
    "sqeuclidean": "cdist_sqeuclidean_f32",
    "cityblock": "cdist_cityblock_f32",
    "chebyshev": "cdist_chebyshev_f32",
    "minkowski": "cdist_minkowski_f32",
}

_F64_CDIST_ENTRIES = {
    "euclidean": "cdist_euclidean_f64",
    "sqeuclidean": "cdist_sqeuclidean_f64",
    "cityblock": "cdist_cityblock_f64",
    "chebyshev": "cdist_chebyshev_f64",
    "dot": "cdist_dot_f64",
}


def _normalize_metric(metric: str, p: float = 2.0) -> Tuple[str, float]:
    key = metric.lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Unknown metric {metric!r}")
    canon = _METRIC_ALIASES[key]
    pf = float(p)
    if canon == "minkowski":
        if pf <= 0.0 or math.isnan(pf):
            raise ValueError(f"minkowski p must be positive (got {p!r})")
        if pf == 1.0:
            return "cityblock", 1.0
        if pf == 2.0:
            return "euclidean", 2.0
        if math.isinf(pf) and pf > 0.0:
            return "chebyshev", pf
    return canon, pf


def _pack_dist_pc(M: int, N: int, D: int, flags: int = 0, p: float = 2.0) -> bytes:
    return struct.pack("<4If3I", int(M), int(N), int(D), int(flags), float(p), 0, 0, 0)


def _cdist_work_dtype(xa: Array, xb: Array) -> np.dtype:
    return float64 if (xa.dtype == float64 or xb.dtype == float64) else float32


def _as_2d_float(x: Any, *, dev: Device, target_dtype: np.dtype, name: str) -> Array:
    arr = _as_gpu(x, device=dev)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (got shape {arr.shape})")
    if arr.dtype != target_dtype:
        arr = arr.astype(target_dtype)
    return arr


def _dispatch_cdist_kernel(
    dev: Device,
    x: Array,
    y: Array,
    metric: str,
    p: float,
    work_dtype: np.dtype,
) -> Array:
    M, D = x.shape
    N = y.shape[0]
    out_buf = _alloc_out(dev, (M, N), work_dtype)
    if M == 0 or N == 0:
        return Array(out_buf, (M, N), dtype=work_dtype)
    x = x.contiguous()
    y = y.contiguous()
    push = _pack_dist_pc(M, N, D, 0, p)
    if work_dtype == float64:
        entry = _F64_CDIST_ENTRIES.get(metric)
        if entry is None:
            raise NotImplementedError(f"metric {metric!r} (p={p}) is not implemented for float64")
        kern = dev.cached_kernel("spatial/distance_f64.slang", entry=entry, num_buffers=4, push_bytes=32)
        kern.dispatch([x.buffer, y.buffer, out_buf, out_buf], ((N + 31) // 32, (M + 31) // 32, 1), push=push)
    elif metric == "haversine":
        kern = dev.cached_kernel("spatial/distance.slang", entry="cdist_haversine_f32", num_buffers=4, push_bytes=32)
        kern.dispatch([x.buffer, y.buffer, out_buf, out_buf], ((N + 15) // 16, (M + 15) // 16, 1), push=push)
    else:
        entry = _F32_CDIST_ENTRIES[metric]
        kern = dev.cached_kernel("spatial/distance.slang", entry=entry, num_buffers=4, push_bytes=32)
        kern.dispatch([x.buffer, y.buffer, out_buf, out_buf], ((N + 63) // 64, (M + 63) // 64, 1), push=push)
    return Array(out_buf, (M, N), dtype=work_dtype)


def cdist(
    XA: Any,
    XB: Any,
    metric: str = "euclidean",
    *,
    p: float = 2.0,
    device: Optional[Device] = None,
) -> Array:
    """Compute pairwise distances between each pair of rows in 2D arrays ``XA`` and ``XB``."""
    canon, pf = _normalize_metric(metric, p)
    dev = device or _peer_device(XA, XB)
    raw_a = _as_gpu(XA, device=dev)
    raw_b = _as_gpu(XB, device=dev)
    if raw_a.ndim != 2 or raw_b.ndim != 2:
        raise ValueError(f"cdist requires 2D inputs (got {raw_a.shape} and {raw_b.shape})")
    if raw_a.shape[1] != raw_b.shape[1]:
        raise ValueError(f"cdist feature dimension mismatch: {raw_a.shape[1]} vs {raw_b.shape[1]}")
    work_dtype = _cdist_work_dtype(raw_a, raw_b)
    if work_dtype == float64:
        _require_float64(dev, f"float64 cdist({canon!r})")
        if canon == "haversine":
            raise NotImplementedError("haversine cdist is not implemented for float64")
        if canon == "minkowski":
            raise NotImplementedError(f"minkowski cdist with p={pf} is not implemented for float64")
    M, D = raw_a.shape
    N = raw_b.shape[0]
    if canon == "haversine" and D != 2:
        raise ValueError(f"haversine metric requires exactly 2 features (lat, lon in radians), got {D}")
    if M == 0 or N == 0:
        return Array(_alloc_out(dev, (M, N), work_dtype), (M, N), dtype=work_dtype)
    if D == 0:
        if canon == "cosine":
            return full((M, N), math.nan, dtype=work_dtype, device=dev)
        return zeros((M, N), dtype=work_dtype, device=dev)
    x = raw_a if raw_a.dtype == work_dtype else raw_a.astype(work_dtype)
    y = raw_b if raw_b.dtype == work_dtype else raw_b.astype(work_dtype)
    if canon == "cosine":
        nx = sqrt(gpu_sum(x * x, axis=1, keepdims=True))
        ny = sqrt(gpu_sum(y * y, axis=1, keepdims=True))
        xh = where(nx > 0.0, x / where(nx > 0.0, nx, 1.0), 0.0)
        yh = where(ny > 0.0, y / where(ny > 0.0, ny, 1.0), 0.0)
        if work_dtype == float64:
            dots = _dispatch_cdist_kernel(dev, xh, yh, "dot", 2.0, float64)
        else:
            dots = matmul(xh, transpose(yh))
        d = clip(1.0 - dots, 0.0, 2.0)
        zero_mask = logical_or(nx == 0.0, transpose(ny) == 0.0)
        return where(zero_mask, math.nan, d)
    return _dispatch_cdist_kernel(dev, x, y, canon, pf, work_dtype)


def _squareform_to_vec(mat: Array, dev: Device) -> Array:
    N = mat.shape[0]
    length = N * (N - 1) // 2
    out_buf = _alloc_out(dev, (length,), mat.dtype)
    if length > 0:
        mat = mat.contiguous()
        shader = "spatial/distance_f64.slang" if mat.dtype == float64 else "spatial/distance.slang"
        entry = "squareform_to_vec_f64" if mat.dtype == float64 else "squareform_to_vec_f32"
        kern = dev.cached_kernel(shader, entry=entry, num_buffers=4, push_bytes=32)
        kern.dispatch(
            [mat.buffer, mat.buffer, out_buf, out_buf],
            ((N + 15) // 16, (N + 15) // 16, 1),
            push=_pack_dist_pc(N, N, 0),
        )
    return Array(out_buf, (length,), dtype=mat.dtype)


def _squareform_to_mat(vec: Array, N: int, dev: Device) -> Array:
    out_buf = _alloc_out(dev, (N, N), vec.dtype)
    if N > 0:
        vec = vec.contiguous()
        shader = "spatial/distance_f64.slang" if vec.dtype == float64 else "spatial/distance.slang"
        entry = "squareform_to_mat_f64" if vec.dtype == float64 else "squareform_to_mat_f32"
        kern = dev.cached_kernel(shader, entry=entry, num_buffers=4, push_bytes=32)
        kern.dispatch(
            [vec.buffer, vec.buffer, out_buf, out_buf],
            ((N + 15) // 16, (N + 15) // 16, 1),
            push=_pack_dist_pc(N, N, 0),
        )
    return Array(out_buf, (N, N), dtype=vec.dtype)


def pdist(
    X: Any,
    metric: str = "euclidean",
    *,
    p: float = 2.0,
    device: Optional[Device] = None,
) -> Array:
    """Compute condensed pairwise distances between observations in 2D array ``X``."""
    dev = device or (_as_gpu(X).device if isinstance(X, Array) else default_device())
    x = _as_gpu(X, device=dev)
    if x.ndim != 2:
        raise ValueError(f"pdist requires a 2D array (got shape {x.shape})")
    work_dtype = float64 if x.dtype == float64 else float32
    if work_dtype == float64:
        _require_float64(dev, "float64 pdist")
    if x.shape[0] <= 1:
        _normalize_metric(metric, p)
        return Array(_alloc_out(dev, (0,), work_dtype), (0,), dtype=work_dtype)
    dmat = cdist(x, x, metric=metric, p=p, device=dev)
    return _squareform_to_vec(dmat, dev)


def squareform(
    X: Any,
    force: str = "no",
    checks: builtins.bool = True,
    *,
    device: Optional[Device] = None,
) -> Array:
    """Convert between a condensed 1D distance vector and a redundant 2D distance matrix on GPU."""
    del checks
    mode = force.lower()
    if mode not in ("no", "tomatrix", "tovector"):
        raise ValueError(f"Unknown force value {force!r}; expected 'no', 'tomatrix', or 'tovector'")
    dev = device or (_as_gpu(X).device if isinstance(X, Array) else default_device())
    arr = _as_gpu(X, device=dev)
    work_dtype = float64 if arr.dtype == float64 else float32
    if work_dtype == float64:
        _require_float64(dev, "float64 squareform")
    if arr.dtype != work_dtype:
        arr = arr.astype(work_dtype)
    if arr.ndim == 1:
        if mode == "tovector":
            raise ValueError("Cannot convert 1D array to condensed vector with force='tovector'")
        length = arr.shape[0]
        if length == 0:
            return Array(_alloc_out(dev, (0, 0), work_dtype), (0, 0), dtype=work_dtype)
        # Solve N * (N - 1) / 2 == length
        disc = 1 + 8 * length
        s = int(math.isqrt(disc))
        if s * s != disc or (s + 1) % 2 != 0:
            raise ValueError(f"Incompatible vector length {length}; must be N*(N-1)/2 for some integer N")
        N = (1 + s) // 2
        return _squareform_to_mat(arr, N, dev)
    if arr.ndim == 2:
        if mode == "tomatrix":
            raise ValueError("Cannot convert 2D array to square matrix with force='tomatrix'")
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"squareform requires a square 2D matrix (got shape {arr.shape})")
        return _squareform_to_vec(arr, dev)
    raise ValueError(f"squareform requires a 1D or 2D array (got shape {arr.shape})")


def pairwise_distances(
    X: Any,
    Y: Any = None,
    metric: str = "euclidean",
    *,
    p: float = 2.0,
    device: Optional[Device] = None,
) -> Array:
    """scikit-learn-style alias for :func:`cdist` (defaults ``Y=X``)."""
    return cdist(X, X if Y is None else Y, metric=metric, p=p, device=device)


def _nearest_centroid_f32(dev: Device, x: Array, y: Array, *, use_sqrt: builtins.bool) -> Tuple[Array, Array]:
    M, D = x.shape
    K = y.shape[0]
    labels_buf = _alloc_out(dev, (M,), int32)
    dists_buf = _alloc_out(dev, (M,), float32)
    if M > 0:
        x = x.contiguous()
        y = y.contiguous()
        kern = dev.cached_kernel("spatial/distance.slang", entry="nearest_centroid_f32", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [x.buffer, y.buffer, labels_buf, dists_buf],
            ((M + 255) // 256, 1, 1),
            push=_pack_dist_pc(M, K, D, 1 if use_sqrt else 0),
        )
    return Array(labels_buf, (M,), dtype=int32), Array(dists_buf, (M,), dtype=float32)


def pairwise_distances_argmin_min(
    X: Any,
    Y: Any,
    *,
    metric: str = "euclidean",
    p: float = 2.0,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    device: Optional[Device] = None,
) -> Tuple[Array, Array]:
    """Return ``(argmin, min_dist)`` for each row of ``X`` against rows of ``Y``."""
    canon, pf = _normalize_metric(metric, p)
    dev = device or _peer_device(X, Y)
    raw_x = _as_gpu(X, device=dev)
    raw_y = _as_gpu(Y, device=dev)
    if raw_x.ndim != 2 or raw_y.ndim != 2:
        raise ValueError(f"pairwise_distances_argmin_min requires 2D inputs (got {raw_x.shape} and {raw_y.shape})")
    if raw_x.shape[1] != raw_y.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {raw_x.shape[1]} vs {raw_y.shape[1]}")
    if raw_y.shape[0] == 0:
        raise ValueError("Y must contain at least one row")
    work_dtype = _cdist_work_dtype(raw_x, raw_y)
    if work_dtype == float64:
        _require_float64(dev, "float64 pairwise_distances_argmin_min")
    M = raw_x.shape[0]
    N = raw_y.shape[0]
    if M == 0:
        return (
            Array(_alloc_out(dev, (0,), int32), (0,), dtype=int32),
            Array(_alloc_out(dev, (0,), work_dtype), (0,), dtype=work_dtype),
        )
    x = raw_x if raw_x.dtype == work_dtype else raw_x.astype(work_dtype)
    y = raw_y if raw_y.dtype == work_dtype else raw_y.astype(work_dtype)
    if work_dtype == float32 and canon in ("euclidean", "sqeuclidean"):
        return _nearest_centroid_f32(dev, x, y, use_sqrt=(canon == "euclidean"))

    itemsize = int(work_dtype.itemsize)
    row_bytes = builtins.max(1, N * itemsize)
    chunk_m = builtins.max(1, builtins.min(M, int(max_chunk_bytes) // row_bytes))
    idx_parts = []
    dist_parts = []
    for start in range(0, M, chunk_m):
        stop = builtins.min(M, start + chunk_m)
        x_sub = x if (start == 0 and stop == M) else x[start:stop]
        d_sub = cdist(x_sub, y, metric=canon, p=pf, device=dev)
        idx_parts.append(argmin(d_sub, axis=1))
        dist_parts.append(gpu_min(d_sub, axis=1))
    if len(idx_parts) == 1:
        return idx_parts[0], dist_parts[0]
    return concat(idx_parts, axis=0), concat(dist_parts, axis=0)


def vq(obs: Any, code_book: Any, *, device: Optional[Device] = None) -> Tuple[Array, Array]:
    """Vector-quantize ``obs`` rows to the nearest row in ``code_book`` (SciPy ``cluster.vq.vq``)."""
    return pairwise_distances_argmin_min(obs, code_book, metric="euclidean", device=device)


def _gather_u32(dev: Device, src: Array, indices: Array) -> Array:
    n = indices.size
    out_buf = _alloc_out(dev, (n,), src.dtype)
    if n > 0:
        src = src.contiguous()
        indices = indices.contiguous()
        _ops_dispatch(
            dev,
            "gather_u32",
            [],
            [src.buffer, indices.buffer, None, out_buf],
            n,
            _pack_ops_pc(n=n),
        )
    return Array(out_buf, (n,), dtype=src.dtype)


def knn(
    X: Any,
    Q: Any = None,
    k: int = 5,
    *,
    metric: str = "euclidean",
    p: float = 2.0,
    return_distance: builtins.bool = True,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    device: Optional[Device] = None,
) -> Union[Tuple[Array, Array], Array]:
    """Exact GPU k-nearest neighbors with bounded-VRAM double chunking."""
    canon, pf = _normalize_metric(metric, p)
    dev = device or (_peer_device(X, Q) if Q is not None else (_as_gpu(X).device if isinstance(X, Array) else default_device()))
    raw_x = _as_gpu(X, device=dev)
    raw_q = raw_x if Q is None else _as_gpu(Q, device=dev)
    if raw_x.ndim != 2 or raw_q.ndim != 2:
        raise ValueError(f"knn requires 2D inputs (got {raw_x.shape} and {raw_q.shape})")
    if raw_x.shape[1] != raw_q.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {raw_x.shape[1]} vs {raw_q.shape[1]}")
    N = raw_x.shape[0]
    M = raw_q.shape[0]
    k_int = int(k)
    if k_int < 1 or k_int > N:
        raise ValueError(f"k must satisfy 1 <= k <= n_samples ({N}), got {k_int}")
    work_dtype = _cdist_work_dtype(raw_x, raw_q)
    if work_dtype == float64:
        _require_float64(dev, "float64 knn")
    if M == 0:
        empty_i = Array(_alloc_out(dev, (0, k_int), int32), (0, k_int), dtype=int32)
        if not return_distance:
            return empty_i
        empty_d = Array(_alloc_out(dev, (0, k_int), work_dtype), (0, k_int), dtype=work_dtype)
        return empty_d, empty_i

    x = raw_x if raw_x.dtype == work_dtype else raw_x.astype(work_dtype)
    q = raw_q if raw_q.dtype == work_dtype else raw_q.astype(work_dtype)

    itemsize = int(work_dtype.itemsize)
    budget_elems = builtins.max(k_int, int(max_chunk_bytes) // itemsize)
    if M * N <= budget_elems:
        q_chunk = M
        x_chunk = N
    elif N <= budget_elems:
        x_chunk = N
        q_chunk = builtins.max(1, budget_elems // N)
    else:
        q_chunk = builtins.max(1, builtins.min(M, int(math.isqrt(budget_elems))))
        x_chunk = builtins.max(k_int, builtins.min(N, budget_elems // q_chunk))

    d_chunks = []
    i_chunks = []
    for q_start in range(0, M, q_chunk):
        q_stop = builtins.min(M, q_start + q_chunk)
        q_len = q_stop - q_start
        q_sub = q if (q_start == 0 and q_stop == M) else q[q_start:q_stop]
        if x_chunk >= N:
            dmat = cdist(q_sub, x, metric=canon, p=pf, device=dev)
            bd, bi = topk(dmat, k_int, axis=1, largest=False)
        else:
            bd = None
            bi = None
            row_offsets = (arange(0, q_len, dtype=int32, device=dev) * (2 * k_int)).reshape((q_len, 1))
            for x_start in range(0, N, x_chunk):
                x_stop = builtins.min(N, x_start + x_chunk)
                x_sub = x[x_start:x_stop]
                k_blk = builtins.min(k_int, x_stop - x_start)
                d_blk = cdist(q_sub, x_sub, metric=canon, p=pf, device=dev)
                vals_b, idx_b = topk(d_blk, k_blk, axis=1, largest=False)
                idx_b = idx_b + x_start
                if bd is None:
                    bd, bi = vals_b, idx_b
                else:
                    assert bi is not None
                    cand_d = concat([bd, vals_b], axis=1)
                    cand_i = concat([bi, idx_b], axis=1)
                    width = cand_d.shape[1]
                    if width == 2 * k_int:
                        off = row_offsets
                    else:
                        off = (arange(0, q_len, dtype=int32, device=dev) * width).reshape((q_len, 1))
                    merged_d, pos = topk(cand_d, k_int, axis=1, largest=False)
                    flat_pos = (pos + off).reshape((q_len * k_int,))
                    merged_i = _gather_u32(dev, cand_i.reshape((q_len * width,)), flat_pos).reshape((q_len, k_int))
                    bd, bi = merged_d, merged_i
            assert bd is not None and bi is not None
        d_chunks.append(bd)
        i_chunks.append(bi)

    dists = d_chunks[0] if len(d_chunks) == 1 else concat(d_chunks, axis=0)
    idxs = i_chunks[0] if len(i_chunks) == 1 else concat(i_chunks, axis=0)
    if return_distance:
        return dists, idxs
    return idxs


class NearestNeighbors:
    """scikit-learn-compatible exact GPU nearest-neighbors estimator."""

    def __init__(
        self,
        n_neighbors: int = 5,
        *,
        metric: str = "euclidean",
        p: float = 2.0,
        max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
        device: Optional[Device] = None,
    ):
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.p = float(p)
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.device = device
        self._fit_X_gpu: Optional[Array] = None
        self._fit_was_gpu: builtins.bool = False

    def get_params(self, deep: builtins.bool = True) -> Dict[str, Any]:
        del deep
        return {
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
            "p": self.p,
            "max_chunk_bytes": self.max_chunk_bytes,
            "device": self.device,
        }

    def set_params(self, **params: Any) -> "NearestNeighbors":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for NearestNeighbors")
            setattr(self, key, value)
        return self

    def fit(self, X: Any, y: Any = None) -> "NearestNeighbors":
        del y
        dev = self.device or (X.device if isinstance(X, Array) else default_device())
        self._fit_was_gpu = isinstance(X, Array)
        arr = _as_gpu(X, device=dev)
        if arr.ndim != 2:
            raise ValueError(f"NearestNeighbors.fit expects a 2D array (got shape {arr.shape})")
        self._fit_X_gpu = arr
        self.n_samples_fit_ = int(arr.shape[0])
        self.n_features_in_ = int(arr.shape[1])
        return self

    def kneighbors(
        self,
        X: Any = None,
        n_neighbors: Optional[int] = None,
        return_distance: builtins.bool = True,
    ) -> Any:
        if self._fit_X_gpu is None:
            raise RuntimeError("NearestNeighbors is not fitted yet. Call fit(X) first.")
        k = self.n_neighbors if n_neighbors is None else int(n_neighbors)
        fit_x = self._fit_X_gpu
        dev = fit_x.device
        if X is None:
            return_gpu = self._fit_was_gpu
            if k < 1 or k >= fit_x.shape[0]:
                raise ValueError(
                    f"n_neighbors must satisfy 1 <= k < n_samples ({fit_x.shape[0]}) when X=None, got {k}"
                )
            d_all, i_all = knn(
                fit_x,
                fit_x,
                k=k + 1,
                metric=self.metric,
                p=self.p,
                return_distance=True,
                max_chunk_bytes=self.max_chunk_bytes,
                device=dev,
            )
            # Exclude self-match per row on host if returning NumPy, preserving neighbor order.
            d_np = d_all.to_numpy()
            i_np = i_all.to_numpy()
            n_rows = i_np.shape[0]
            out_i = np.empty((n_rows, k), dtype=np.int32)
            out_d = np.empty((n_rows, k), dtype=d_np.dtype)
            for row in range(n_rows):
                keep = i_np[row] != row
                if int(np.count_nonzero(keep)) >= k:
                    mask_idx = np.flatnonzero(keep)[:k]
                else:
                    # Fallback if duplicate rows somehow didn't include row itself in top k+1.
                    mask_idx = np.arange(k, dtype=np.intp)
                out_i[row] = i_np[row, mask_idx]
                out_d[row] = d_np[row, mask_idx]
            if return_gpu:
                i_res = asarray(out_i, dtype=int32, device=dev)
                if not return_distance:
                    return i_res
                return asarray(out_d, dtype=d_all.dtype, device=dev), i_res
            return (out_d, out_i) if return_distance else out_i

        return_gpu = isinstance(X, Array)
        q_arr = _as_gpu(X, device=dev)
        res = knn(
            fit_x,
            q_arr,
            k=k,
            metric=self.metric,
            p=self.p,
            return_distance=return_distance,
            max_chunk_bytes=self.max_chunk_bytes,
            device=dev,
        )
        if return_gpu:
            return res
        if return_distance:
            d_gpu, i_gpu = res
            return d_gpu.to_numpy(), i_gpu.to_numpy()
        return res.to_numpy()


def _init_centers_kmeans_pp(
    X_gpu: Array,
    K: int,
    rng: np.random.Generator,
    dev: Device,
) -> Array:
    M, D = X_gpu.shape
    first_idx = int(rng.integers(0, M))
    picked = [first_idx]
    c0 = X_gpu[first_idx : first_idx + 1]
    min_d2 = gpu_sum((X_gpu - c0) * (X_gpu - c0), axis=1)
    for _ in range(1, K):
        d2_np = np.maximum(min_d2.to_numpy().astype(np.float64), 0.0)
        total = float(d2_np.sum())
        if total > 0.0 and math.isfinite(total):
            probs = d2_np / total
            next_idx = int(rng.choice(M, p=probs))
        else:
            next_idx = int(rng.integers(0, M))
        picked.append(next_idx)
        ci = X_gpu[next_idx : next_idx + 1]
        d2_i = gpu_sum((X_gpu - ci) * (X_gpu - ci), axis=1)
        min_d2 = minimum(min_d2, d2_i)
    return concat([X_gpu[i : i + 1] for i in picked], axis=0)


class KMeans:
    """GPU-accelerated Lloyd KMeans with k-means++ initialization (scikit-learn compatible)."""

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        init: Any = "k-means++",
        n_init: int = 1,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        device: Optional[Device] = None,
    ):
        self.n_clusters = int(n_clusters)
        self.init = init
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.device = device
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: Optional[float] = None
        self.n_iter_: int = 0
        self.cluster_centers_gpu_: Optional[Array] = None
        self.labels_gpu_: Optional[Array] = None

    def get_params(self, deep: builtins.bool = True) -> Dict[str, Any]:
        del deep
        return {
            "n_clusters": self.n_clusters,
            "init": self.init,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
            "device": self.device,
        }

    def set_params(self, **params: Any) -> "KMeans":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for KMeans")
            setattr(self, key, value)
        return self

    def _run_once(
        self,
        X_gpu: Array,
        C_init: Array,
        dev: Device,
    ) -> Tuple[Array, Array, float, int]:
        M, D = X_gpu.shape
        K = C_init.shape[0]
        X_gpu = X_gpu.contiguous()
        C_gpu = C_init.contiguous()
        k_accum = dev.cached_kernel("spatial/distance.slang", entry="kmeans_accum_f32", num_buffers=4, push_bytes=32)
        k_fin = dev.cached_kernel("spatial/distance.slang", entry="kmeans_finalize_f32", num_buffers=4, push_bytes=32)
        pc_accum = _pack_dist_pc(M, K, D)
        pc_fin = _pack_dist_pc(M, K, D)
        grid_accum = ((M * D + 255) // 256, 1, 1)
        grid_fin = ((K * D + 255) // 256, 1, 1)
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            labels, dists2 = _nearest_centroid_f32(dev, X_gpu, C_gpu, use_sqrt=False)
            sums = zeros((K, D), dtype=float32, device=dev)
            counts = zeros((K,), dtype=int32, device=dev)
            k_accum.dispatch([X_gpu.buffer, labels.buffer, sums.buffer, counts.buffer], grid_accum, push=pc_accum)
            new_C_buf = _alloc_out(dev, (K, D), float32)
            k_fin.dispatch([sums.buffer, counts.buffer, new_C_buf, C_gpu.buffer], grid_fin, push=pc_fin)
            new_C = Array(new_C_buf, (K, D), dtype=float32)

            cnt_np = counts.to_numpy()
            empty_ids = np.flatnonzero(cnt_np == 0)
            if empty_ids.size > 0:
                d2_np = dists2.to_numpy()
                far_order = np.argsort(d2_np)[::-1]
                new_C_np = new_C.to_numpy().copy()
                lbl_np = labels.to_numpy()
                used = set()
                far_ptr = 0
                for cid in empty_ids:
                    while far_ptr < M and int(far_order[far_ptr]) in used:
                        far_ptr += 1
                    pick = int(far_order[far_ptr]) if far_ptr < M else int(cid % M)
                    used.add(pick)
                    far_ptr += 1
                    new_C_np[cid] = X_gpu[pick : pick + 1].to_numpy()[0]
                    lbl_np[pick] = int(cid)
                new_C = asarray(new_C_np, dtype=float32, device=dev)

            shift = float(gpu_sum((new_C - C_gpu) * (new_C - C_gpu)).to_numpy())
            C_gpu = new_C
            if shift <= self.tol and empty_ids.size == 0:
                break

        labels, dists2 = _nearest_centroid_f32(dev, X_gpu, C_gpu, use_sqrt=False)
        inertia = float(gpu_sum(dists2).to_numpy())
        return C_gpu, labels, inertia, n_iter

    def fit(self, X: Any, y: Any = None) -> "KMeans":
        del y
        dev = self.device or (X.device if isinstance(X, Array) else default_device())
        X_gpu = _as_2d_float(X, dev=dev, target_dtype=float32, name="X")
        M, D = X_gpu.shape
        K = self.n_clusters
        if K < 1 or K > M:
            raise ValueError(f"n_clusters must satisfy 1 <= K <= n_samples ({M}), got {K}")
        if self.n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {self.n_init}")
        rng = np.random.default_rng(self.random_state)

        explicit_init = not isinstance(self.init, str)
        n_runs = 1 if explicit_init else self.n_init
        best_inertia = math.inf
        best_state: Optional[Tuple[Array, Array, float, int]] = None
        for _ in range(n_runs):
            if explicit_init:
                C_init = _as_2d_float(self.init, dev=dev, target_dtype=float32, name="init")
                if C_init.shape != (K, D):
                    raise ValueError(f"init shape must be ({K}, {D}), got {C_init.shape}")
            elif self.init == "k-means++":
                C_init = _init_centers_kmeans_pp(X_gpu, K, rng, dev)
            elif self.init == "random":
                chosen = rng.choice(M, size=K, replace=False)
                C_init = concat([X_gpu[int(i) : int(i) + 1] for i in chosen], axis=0)
            else:
                raise ValueError(f"Unknown init={self.init!r}; expected 'k-means++', 'random', or a (K, D) array")
            state = self._run_once(X_gpu, C_init, dev)
            if state[2] < best_inertia:
                best_inertia = state[2]
                best_state = state

        assert best_state is not None
        C_gpu, labels_gpu, inertia, n_iter = best_state
        self.cluster_centers_gpu_ = C_gpu
        self.labels_gpu_ = labels_gpu
        self.cluster_centers_ = C_gpu.to_numpy()
        self.labels_ = labels_gpu.to_numpy()
        self.inertia_ = float(inertia)
        self.n_iter_ = int(n_iter)
        self.n_features_in_ = D
        return self

    def predict(self, X: Any) -> Any:
        if self.cluster_centers_gpu_ is None:
            raise RuntimeError("KMeans is not fitted yet. Call fit(X) first.")
        is_gpu = isinstance(X, Array)
        dev = self.cluster_centers_gpu_.device
        X_gpu = _as_2d_float(X, dev=dev, target_dtype=float32, name="X")
        labels_gpu, _ = _nearest_centroid_f32(dev, X_gpu, self.cluster_centers_gpu_, use_sqrt=False)
        return labels_gpu if is_gpu else labels_gpu.to_numpy()

    def fit_predict(self, X: Any, y: Any = None) -> Any:
        self.fit(X, y=y)
        return self.labels_gpu_ if isinstance(X, Array) else self.labels_

    def transform(self, X: Any) -> Any:
        if self.cluster_centers_gpu_ is None:
            raise RuntimeError("KMeans is not fitted yet. Call fit(X) first.")
        is_gpu = isinstance(X, Array)
        dev = self.cluster_centers_gpu_.device
        X_gpu = _as_2d_float(X, dev=dev, target_dtype=float32, name="X")
        dists = cdist(X_gpu, self.cluster_centers_gpu_, metric="euclidean", device=dev)
        return dists if is_gpu else dists.to_numpy()

    def score(self, X: Any, y: Any = None) -> float:
        del y
        if self.cluster_centers_gpu_ is None:
            raise RuntimeError("KMeans is not fitted yet. Call fit(X) first.")
        dev = self.cluster_centers_gpu_.device
        X_gpu = _as_2d_float(X, dev=dev, target_dtype=float32, name="X")
        _, dists2 = _nearest_centroid_f32(dev, X_gpu, self.cluster_centers_gpu_, use_sqrt=False)
        return -float(gpu_sum(dists2).to_numpy())


__all__ = [
    "KMeans",
    "NearestNeighbors",
    "cdist",
    "knn",
    "pairwise_distances",
    "pairwise_distances_argmin_min",
    "pdist",
    "squareform",
    "vq",
]

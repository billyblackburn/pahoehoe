"""GPU-accelerated scikit-learn-protocol-compatible estimators (zero extra dependencies).

Provides ``StandardScaler`` (dense 2D arrays; see ``pahoe_workloads.features.StandardScaler`` for
Arrow tables), ``PCA``, ``TruncatedSVD``, ``LinearRegression``, ``Ridge``,
``LogisticRegression``, ``GaussianMixture``, and ``DBSCAN``, plus re-exports of
``KMeans``, ``NearestNeighbors``, ``pairwise_distances``, and
``pairwise_distances_argmin_min`` from :mod:`pahoe.spatial`.

Zero required dependencies beyond NumPy — ``scikit-learn`` and ``scipy`` are never
imported. Estimators preserve GPU residency when given a ``pahoe.Array`` and return
NumPy arrays when given NumPy / array-like inputs.
"""

from __future__ import annotations

import builtins
import collections
import inspect
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from pahoe import linalg
from pahoe.array import (
    Array,
    _require_float64,
    arange,
    argmax,
    asarray,
    broadcast_to,
    concat,
    default_device,
    diagonal,
    exp,
    expand_dims,
    eye,
    flip,
    float32,
    float64,
    full,
    int32,
    log,
    logaddexp,
    logical_or,
    matmul,
    maximum,
    mean,
    ones,
    sqrt,
    squeeze,
    stack,
    var,
    where,
    zeros,
)
from pahoe.array import abs as gpu_abs
from pahoe.array import max as gpu_max
from pahoe.array import sum as gpu_sum
from pahoe.random import default_rng
from pahoe.runtime import Device
from pahoe.spatial import (
    KMeans,
    NearestNeighbors,
    cdist,
    pairwise_distances,
    pairwise_distances_argmin_min,
)

# ---------------------------------------------------------------------------
# Base estimator & shared helpers
# ---------------------------------------------------------------------------


class _BaseEstimator:
    """Minimal scikit-learn estimator base providing ``get_params`` / ``set_params``."""

    def get_params(self, deep: builtins.bool = True) -> Dict[str, Any]:
        del deep
        sig = inspect.signature(self.__init__)
        return {name: getattr(self, name) for name in sig.parameters if name != "self"}

    def set_params(self, **params: Any) -> Any:
        valid = self.get_params()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for {self.__class__.__name__}")
            setattr(self, key, value)
        return self

    def _check_fitted(self, attr: str) -> None:
        if getattr(self, attr, None) is None:
            raise RuntimeError(f"{self.__class__.__name__} is not fitted yet. Call fit() first.")


def _resolve_device(x: Any, device: Optional[Device]) -> Device:
    if device is not None:
        return device
    if isinstance(x, Array):
        return x.device
    return default_device()


def _resolve_2d(
    X: Any,
    *,
    dev: Device,
    dtype: Optional[np.dtype] = None,
    name: str = "X",
    op: str = "estimator",
) -> Tuple[Array, builtins.bool, Device, np.dtype]:
    is_gpu = isinstance(X, Array)
    x_np = None if is_gpu else np.asarray(X)
    if dtype is not None:
        dt = np.dtype(dtype)
    elif is_gpu:
        dt = float64 if np.dtype(X.dtype) == float64 else float32
    else:
        assert x_np is not None
        dt = float64 if x_np.dtype == float64 else float32
    if dt == float64:
        _require_float64(dev, f"float64 {op}")
    raw = X if is_gpu else asarray(x_np, dtype=dt, device=dev)
    if raw.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (got shape {raw.shape})")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty (got shape {raw.shape})")
    arr = raw if raw.dtype == dt else raw.astype(dt)
    return arr, is_gpu, dev, dt


def _resolve_1d_or_2d(
    y: Any,
    *,
    dev: Device,
    dtype: np.dtype,
    n_samples: int,
    name: str = "y",
) -> Tuple[Array, builtins.bool]:
    raw = y if isinstance(y, Array) else asarray(np.asarray(y), dtype=dtype, device=dev)
    if raw.ndim == 1:
        is_1d = True
    elif raw.ndim == 2:
        is_1d = False
    else:
        raise ValueError(f"{name} must be 1D or 2D (got shape {raw.shape})")
    if raw.shape[0] != n_samples:
        raise ValueError(f"Inconsistent sample count: X has {n_samples}, {name} has {raw.shape[0]}")
    if raw.shape[-1] == 0:
        raise ValueError(f"{name} must be non-empty (got shape {raw.shape})")
    arr = raw if raw.dtype == dtype else raw.astype(dtype)
    return arr, is_1d


def _resolve_sample_weight(
    sample_weight: Any,
    *,
    dev: Device,
    dtype: np.dtype,
    n_samples: int,
) -> Optional[Array]:
    if sample_weight is None:
        return None
    raw = (
        sample_weight
        if isinstance(sample_weight, Array)
        else asarray(np.asarray(sample_weight), dtype=dtype, device=dev)
    )
    if raw.ndim != 1 or raw.shape[0] != n_samples:
        raise ValueError(f"sample_weight must have shape ({n_samples},), got {raw.shape}")
    return raw if raw.dtype == dtype else raw.astype(dtype)


def _return_like(arr: Array, is_gpu: builtins.bool) -> Union[Array, np.ndarray]:
    return arr if is_gpu else arr.to_numpy()


def _mt(x: Array) -> Array:
    return x.mT


def _svd_flip_gpu(u: Optional[Array], vt: Array) -> Tuple[Optional[Array], Array]:
    """Deterministic sign flip on GPU matching sklearn (``u_based_decision=False``)."""
    K, D = vt.shape
    cols = arange(0, D, dtype=int32, device=vt.device).reshape((1, D))
    idx = argmax(gpu_abs(vt), axis=1).reshape((K, 1))
    max_vals = gpu_sum(where(cols == idx, vt, 0.0), axis=1)
    signs = where(max_vals < 0.0, -1.0, 1.0).astype(vt.dtype)
    vt_out = vt * expand_dims(signs, 1)
    u_out = (u * expand_dims(signs, 0)) if u is not None else None
    return u_out, vt_out


def _randomized_svd_gpu(
    M: Array,
    n_components: int,
    *,
    n_oversamples: int = 10,
    n_iter: int = 4,
    random_state: Any = None,
) -> Tuple[Array, Array, Array]:
    """Halko-Martinsson-Tropp randomized SVD running entirely on GPU."""
    dev = M.device
    dt = M.dtype
    n_samples, n_features = M.shape
    transposed = n_samples < n_features
    if transposed:
        M = M.T
        n_samples, n_features = M.shape

    n_random = builtins.min(builtins.min(n_samples, n_features), n_components + n_oversamples)
    rng = default_rng(random_state, device=dev)
    Q_init = rng.standard_normal((n_features, n_random), dtype=dt)
    Q = linalg.qr(matmul(M, Q_init), mode="reduced", device=dev).Q
    for _ in range(builtins.max(0, int(n_iter))):
        Q = linalg.qr(matmul(M.T, Q), mode="reduced", device=dev).Q
        Q = linalg.qr(matmul(M, Q), mode="reduced", device=dev).Q

    B = matmul(Q.T, M)
    u_hat, s, vt = linalg.svd(B, full_matrices=False, device=dev)
    u = matmul(Q, u_hat)

    u = u[:, :n_components]
    s = s[:n_components]
    vt = vt[:n_components, :]
    if transposed:
        u_t = vt.T
        vt_t = u.T
        u_t, vt_t = _svd_flip_gpu(u_t, vt_t)
        assert u_t is not None
        return u_t, s, vt_t
    u, vt = _svd_flip_gpu(u, vt)
    assert u is not None
    return u, s, vt


def _logsumexp_gpu(a: Array, axis: int = 1, keepdims: builtins.bool = False) -> Array:
    """Numerically stable GPU ``logsumexp`` for both ``float32`` and ``float64``."""
    m = gpu_max(a, axis=axis, keepdims=True)
    out = m + log(gpu_sum(exp(a - m), axis=axis, keepdims=True))
    return out if keepdims else squeeze(out, axis=axis)


def _r2_score_gpu(y_true: Array, y_pred: Array, sample_weight: Optional[Array] = None) -> float:
    """Coefficient of determination (uniform average across targets for 2D ``y``)."""
    dt = y_true.dtype
    dev = y_true.device
    yt = y_true if y_true.ndim == 2 else expand_dims(y_true, 1)
    yp = y_pred if y_pred.ndim == 2 else expand_dims(y_pred, 1)
    diff = yt - yp
    if sample_weight is not None:
        sw = expand_dims(sample_weight, 1)
        w_sum = gpu_sum(sw)
        y_mean = gpu_sum(sw * yt, axis=0, keepdims=True) / w_sum
        ss_res = gpu_sum(sw * (diff * diff), axis=0)
        ss_tot = gpu_sum(sw * ((yt - y_mean) * (yt - y_mean)), axis=0)
    else:
        y_mean = mean(yt, axis=0, keepdims=True)
        ss_res = gpu_sum(diff * diff, axis=0)
        ss_tot = gpu_sum((yt - y_mean) * (yt - y_mean), axis=0)
    zero_res = ss_res == 0.0
    zero_tot = ss_tot == 0.0
    safe_tot = where(zero_tot, ones(ss_tot.shape, dtype=dt, device=dev), ss_tot)
    r2 = where(zero_tot, where(zero_res, 1.0, 0.0), 1.0 - ss_res / safe_tot)
    return float(mean(r2).to_numpy())


def _as_alpha_vector(
    alpha: Any,
    n_targets: int,
    *,
    dev: Device,
    dtype: np.dtype,
) -> Tuple[np.ndarray, Array, builtins.bool]:
    """Validate and normalize scalar or per-target ``alpha``."""
    arr_np = np.asarray(alpha, dtype=dtype)
    if arr_np.ndim == 0:
        val = float(arr_np)
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")
        vec_np = np.full((n_targets,), val, dtype=dtype)
        return vec_np, full((n_targets,), val, dtype=dtype, device=dev), True
    if arr_np.ndim == 1:
        if arr_np.shape[0] != n_targets:
            raise ValueError(f"alpha length ({arr_np.shape[0]}) must match number of targets ({n_targets})")
        if np.any(arr_np < 0.0) or not np.all(np.isfinite(arr_np)):
            raise ValueError("All alpha entries must be finite and >= 0")
        return arr_np, asarray(arr_np, dtype=dtype, device=dev), False
    raise ValueError(f"alpha must be a scalar or 1D array, got shape {arr_np.shape}")


# ---------------------------------------------------------------------------
# StandardScaler (dense 2D arrays)
# ---------------------------------------------------------------------------


class StandardScaler(_BaseEstimator):
    """Standardize dense 2D arrays to zero mean and unit variance on GPU.

    Note: for Arrow / DataFrame tables, use :class:`pahoe_workloads.features.StandardScaler`.
    """

    def __init__(
        self,
        *,
        with_mean: builtins.bool = True,
        with_std: builtins.bool = True,
        device: Optional[Device] = None,
    ):
        self.with_mean = with_mean
        self.with_std = with_std
        self.device = device
        self.mean_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.n_samples_seen_: Optional[int] = None
        self.n_features_in_: Optional[int] = None
        self.mean_gpu_: Optional[Array] = None
        self.var_gpu_: Optional[Array] = None
        self.scale_gpu_: Optional[Array] = None

    def fit(self, X: Any, y: Any = None) -> "StandardScaler":
        del y
        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="StandardScaler.fit")
        N, D = X_gpu.shape
        if self.with_mean:
            mean_gpu = mean(X_gpu, axis=0)
            self.mean_gpu_ = mean_gpu
            self.mean_ = mean_gpu.to_numpy()
        else:
            self.mean_gpu_ = None
            self.mean_ = None

        if self.with_std:
            if self.with_mean and self.mean_gpu_ is not None:
                diff = X_gpu - self.mean_gpu_
                var_gpu = mean(diff * diff, axis=0)
            else:
                var_gpu = var(X_gpu, axis=0)
            std_gpu = sqrt(var_gpu)
            scale_gpu = where(std_gpu == 0.0, 1.0, std_gpu).astype(dt)
            self.var_gpu_ = var_gpu
            self.scale_gpu_ = scale_gpu
            self.var_ = var_gpu.to_numpy()
            self.scale_ = scale_gpu.to_numpy()
        else:
            self.var_gpu_ = None
            self.scale_gpu_ = None
            self.var_ = None
            self.scale_ = None

        self.n_samples_seen_ = int(N)
        self.n_features_in_ = int(D)
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("n_features_in_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="StandardScaler.transform")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        out = X_gpu
        if self.with_mean and self.mean_gpu_ is not None:
            out = out - self.mean_gpu_
        if self.with_std and self.scale_gpu_ is not None:
            out = out / self.scale_gpu_
        return _return_like(out, is_gpu)

    def fit_transform(self, X: Any, y: Any = None) -> Union[Array, np.ndarray]:
        return self.fit(X, y=y).transform(X)

    def inverse_transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("n_features_in_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="StandardScaler.inverse_transform")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        out = X_gpu
        if self.with_std and self.scale_gpu_ is not None:
            out = out * self.scale_gpu_
        if self.with_mean and self.mean_gpu_ is not None:
            out = out + self.mean_gpu_
        return _return_like(out, is_gpu)


# ---------------------------------------------------------------------------
# PCA & TruncatedSVD
# ---------------------------------------------------------------------------


class PCA(_BaseEstimator):
    """Principal Component Analysis running on GPU via ``pahoe.linalg``."""

    def __init__(
        self,
        n_components: Any = None,
        *,
        whiten: builtins.bool = False,
        svd_solver: str = "auto",
        tol: float = 0.0,
        iterated_power: Any = "auto",
        n_oversamples: int = 10,
        random_state: Any = None,
        device: Optional[Device] = None,
    ):
        self.n_components = n_components
        self.whiten = whiten
        self.svd_solver = svd_solver
        self.tol = tol
        self.iterated_power = iterated_power
        self.n_oversamples = n_oversamples
        self.random_state = random_state
        self.device = device
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.singular_values_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.noise_variance_: Optional[float] = None
        self.n_components_: Optional[int] = None
        self.n_features_in_: Optional[int] = None
        self.n_samples_: Optional[int] = None
        self.components_gpu_: Optional[Array] = None
        self.explained_variance_gpu_: Optional[Array] = None
        self.explained_variance_ratio_gpu_: Optional[Array] = None
        self.singular_values_gpu_: Optional[Array] = None
        self.mean_gpu_: Optional[Array] = None

    def _choose_solver(self, N: int, D: int, nc: Any) -> str:
        solver = self.svd_solver
        if solver not in ("auto", "full", "covariance_eigh", "randomized"):
            raise ValueError(
                f"Unknown svd_solver={solver!r}; expected 'auto', 'full', 'covariance_eigh', or 'randomized'"
            )
        if solver != "auto":
            return solver
        if isinstance(nc, (int, np.integer)) and not isinstance(nc, bool):
            if builtins.max(N, D) > 500 and int(nc) < 0.8 * builtins.min(N, D):
                return "randomized"
        if N > 500 and N >= 4 * D:
            return "covariance_eigh"
        return "full"

    def fit(self, X: Any, y: Any = None) -> "PCA":
        del y
        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="PCA.fit")
        N, D = X_gpu.shape
        min_dim = builtins.min(N, D)
        nc = self.n_components
        solver = self._choose_solver(N, D, nc)

        is_float_nc = isinstance(nc, (float, np.floating)) and not isinstance(nc, bool)
        if nc is None:
            k_req = min_dim
        elif is_float_nc:
            if not (0.0 < float(nc) < 1.0):
                raise ValueError(f"float n_components must be in (0, 1), got {nc!r}")
            if solver == "randomized":
                raise ValueError("n_components as a float variance ratio is not supported with svd_solver='randomized'")
            k_req = min_dim
        elif isinstance(nc, (int, np.integer)) and not isinstance(nc, bool):
            k_req = int(nc)
            if k_req < 0 or k_req > min_dim:
                raise ValueError(f"n_components={k_req} must be between 0 and min(n_samples, n_features)={min_dim}")
        else:
            raise ValueError(f"Invalid n_components={nc!r}")

        mean_gpu = mean(X_gpu, axis=0)
        Xc = X_gpu - mean_gpu
        denom = float(builtins.max(N - 1, 1))
        zero_s = zeros((), dtype=dt, device=dev)

        if solver == "randomized":
            if self.iterated_power == "auto":
                n_iter = 7 if k_req < 0.1 * min_dim else 4
            else:
                n_iter = int(self.iterated_power)
            if k_req == 0:
                s = Array(zeros((0,), dtype=dt, device=dev).buffer, (0,), dtype=dt)
                vt = Array(zeros((0, D), dtype=dt, device=dev).buffer, (0, D), dtype=dt)
            else:
                _, s, vt = _randomized_svd_gpu(
                    Xc,
                    k_req,
                    n_oversamples=int(self.n_oversamples),
                    n_iter=n_iter,
                    random_state=self.random_state,
                )
            total_var = float(gpu_sum(Xc * Xc).to_numpy()) / denom
            exp_var = (s * s) / denom
            exp_var_ratio = exp_var / total_var if total_var > 0.0 else zeros(exp_var.shape, dtype=dt, device=dev)
            k_final = k_req
            if k_final < min_dim:
                rem = total_var - float(gpu_sum(exp_var).to_numpy())
                noise_var = builtins.max(0.0, rem / float(min_dim - k_final))
            else:
                noise_var = 0.0
        else:
            if solver == "covariance_eigh":
                G = matmul(Xc.T, Xc)
                w, v = linalg.eigh(G, device=dev)
                w_desc = flip(w, axis=0)
                v_desc = flip(v, axis=1)
                w_desc = maximum(zero_s, w_desc)
                w_desc = w_desc[:min_dim]
                v_desc = v_desc[:, :min_dim]
                s_all = sqrt(w_desc)
                vt_all = v_desc.T
                _, vt_all = _svd_flip_gpu(None, vt_all)
            else:
                _, s_all, vt_all = linalg.svd(Xc, full_matrices=False, device=dev)
                _, vt_all = _svd_flip_gpu(None, vt_all)

            exp_var_all = (s_all * s_all) / denom
            total_var = float(gpu_sum(exp_var_all).to_numpy())
            if total_var > 0.0:
                exp_var_ratio_all = exp_var_all / total_var
            else:
                exp_var_ratio_all = zeros(exp_var_all.shape, dtype=dt, device=dev)

            if is_float_nc:
                ratio_np = exp_var_ratio_all.to_numpy()
                cum = np.cumsum(ratio_np)
                k_final = int(np.searchsorted(cum, float(nc), side="right") + 1)
                k_final = builtins.min(k_final, min_dim)
            else:
                k_final = k_req

            if k_final < min_dim:
                noise_var = float(mean(exp_var_all[k_final:]).to_numpy())
            else:
                noise_var = 0.0

            s = s_all[:k_final]
            vt = vt_all[:k_final, :]
            exp_var = exp_var_all[:k_final]
            exp_var_ratio = exp_var_ratio_all[:k_final]

        self.components_gpu_ = vt
        self.explained_variance_gpu_ = exp_var
        self.explained_variance_ratio_gpu_ = exp_var_ratio
        self.singular_values_gpu_ = s
        self.mean_gpu_ = mean_gpu

        self.components_ = vt.to_numpy()
        self.explained_variance_ = exp_var.to_numpy()
        self.explained_variance_ratio_ = exp_var_ratio.to_numpy()
        self.singular_values_ = s.to_numpy()
        self.mean_ = mean_gpu.to_numpy()
        self.noise_variance_ = float(noise_var)
        self.n_components_ = int(k_final)
        self.n_features_in_ = int(D)
        self.n_samples_ = int(N)
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("components_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="PCA.transform")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.mean_gpu_ is not None and self.components_gpu_ is not None
        assert self.explained_variance_gpu_ is not None
        Xc = X_gpu - self.mean_gpu_
        if self.n_components_ == 0:
            out = zeros((X_gpu.shape[0], 0), dtype=dt, device=dev)
        else:
            out = matmul(Xc, self.components_gpu_.T)
            if self.whiten:
                scale = sqrt(self.explained_variance_gpu_)
                safe = where(scale == 0.0, 1.0, scale)
                out = out / safe
        return _return_like(out, is_gpu)

    def fit_transform(self, X: Any, y: Any = None) -> Union[Array, np.ndarray]:
        return self.fit(X, y=y).transform(X)

    def inverse_transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("components_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        is_gpu = isinstance(X, Array)
        X_raw = X if is_gpu else asarray(np.asarray(X), dtype=dt, device=dev)
        if X_raw.ndim != 2 or X_raw.shape[1] != self.n_components_:
            raise ValueError(f"Expected 2D array with {self.n_components_} components, got {X_raw.shape}")
        Z = X_raw if X_raw.dtype == dt else X_raw.astype(dt)
        assert self.mean_gpu_ is not None and self.components_gpu_ is not None
        assert self.explained_variance_gpu_ is not None
        if self.n_components_ == 0:
            out = broadcast_to(expand_dims(self.mean_gpu_, 0), (Z.shape[0], self.n_features_in_))
        else:
            if self.whiten:
                Z = Z * sqrt(self.explained_variance_gpu_)
            out = matmul(Z, self.components_gpu_) + self.mean_gpu_
        return _return_like(out, is_gpu)

    def get_covariance(self) -> np.ndarray:
        self._check_fitted("components_gpu_")
        assert self.components_gpu_ is not None and self.explained_variance_gpu_ is not None
        assert self.n_features_in_ is not None and self.noise_variance_ is not None
        dt = self._fit_dtype_
        dev = self._fit_device_
        D = self.n_features_in_
        nv = float(self.noise_variance_)
        if self.n_components_ == 0:
            return (eye(D, dtype=dt, device=dev) * nv).to_numpy()
        comp = self.components_gpu_
        ev = self.explained_variance_gpu_
        exp_var_diff = maximum(zeros(ev.shape, dtype=dt, device=dev), ev - nv)
        cov = matmul(comp.T * expand_dims(exp_var_diff, 0), comp) + eye(D, dtype=dt, device=dev) * nv
        return cov.to_numpy()


class TruncatedSVD(_BaseEstimator):
    """Dimensionality reduction using truncated SVD without centering (on GPU)."""

    def __init__(
        self,
        n_components: int = 2,
        *,
        algorithm: str = "randomized",
        n_iter: int = 5,
        n_oversamples: int = 10,
        random_state: Any = None,
        tol: float = 0.0,
        device: Optional[Device] = None,
    ):
        self.n_components = n_components
        self.algorithm = algorithm
        self.n_iter = n_iter
        self.n_oversamples = n_oversamples
        self.random_state = random_state
        self.tol = tol
        self.device = device
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.singular_values_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.components_gpu_: Optional[Array] = None
        self.explained_variance_gpu_: Optional[Array] = None
        self.explained_variance_ratio_gpu_: Optional[Array] = None
        self.singular_values_gpu_: Optional[Array] = None

    def fit(self, X: Any, y: Any = None) -> "TruncatedSVD":
        self.fit_transform(X, y=y)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> Union[Array, np.ndarray]:
        del y
        dev = _resolve_device(X, self.device)
        X_gpu, is_gpu, dev, dt = _resolve_2d(X, dev=dev, op="TruncatedSVD.fit")
        N, D = X_gpu.shape
        k = int(self.n_components)
        min_dim = builtins.min(N, D)
        if k < 1 or k > min_dim:
            raise ValueError(f"n_components={k} must be between 1 and min(n_samples, n_features)={min_dim}")
        if self.algorithm == "randomized":
            u, s, vt = _randomized_svd_gpu(
                X_gpu,
                k,
                n_oversamples=int(self.n_oversamples),
                n_iter=int(self.n_iter),
                random_state=self.random_state,
            )
        elif self.algorithm in ("exact", "full"):
            u_all, s_all, vt_all = linalg.svd(X_gpu, full_matrices=False, device=dev)
            u_all, vt_all = _svd_flip_gpu(u_all, vt_all)
            assert u_all is not None
            u = u_all[:, :k]
            s = s_all[:k]
            vt = vt_all[:k, :]
        else:
            raise ValueError(f"Unknown algorithm={self.algorithm!r}; expected 'randomized', 'exact', or 'full'")

        X_trans = u * expand_dims(s, 0)
        exp_var = var(X_trans, axis=0)
        full_var = float(gpu_sum(var(X_gpu, axis=0)).to_numpy())
        exp_var_ratio = exp_var / full_var if full_var > 0.0 else zeros(exp_var.shape, dtype=dt, device=dev)

        self.components_gpu_ = vt
        self.singular_values_gpu_ = s
        self.explained_variance_gpu_ = exp_var
        self.explained_variance_ratio_gpu_ = exp_var_ratio

        self.components_ = vt.to_numpy()
        self.singular_values_ = s.to_numpy()
        self.explained_variance_ = exp_var.to_numpy()
        self.explained_variance_ratio_ = exp_var_ratio.to_numpy()
        self.n_features_in_ = int(D)
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return _return_like(X_trans, is_gpu)

    def transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("components_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="TruncatedSVD.transform")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.components_gpu_ is not None
        out = matmul(X_gpu, self.components_gpu_.T)
        return _return_like(out, is_gpu)

    def inverse_transform(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("components_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="TruncatedSVD.inverse_transform")
        if X_gpu.shape[1] != self.n_components:
            raise ValueError(f"Expected {self.n_components} components, got {X_gpu.shape[1]}")
        assert self.components_gpu_ is not None
        out = matmul(X_gpu, self.components_gpu_)
        return _return_like(out, is_gpu)


# ---------------------------------------------------------------------------
# LinearRegression & Ridge
# ---------------------------------------------------------------------------


def _preprocess_linear(
    X_gpu: Array,
    y_gpu: Array,
    *,
    fit_intercept: builtins.bool,
    sample_weight: Optional[Array],
) -> Tuple[Array, Array, Array, Array]:
    """Center (optionally weighted) and weight-scale ``X`` and ``y`` on GPU."""
    N, D = X_gpu.shape
    T = y_gpu.shape[1]
    dt = X_gpu.dtype
    dev = X_gpu.device
    if fit_intercept:
        if sample_weight is not None:
            sw = expand_dims(sample_weight, 1)
            w_sum = gpu_sum(sw)
            x_offset = squeeze(gpu_sum(sw * X_gpu, axis=0, keepdims=True) / w_sum, axis=0)
            y_offset = squeeze(gpu_sum(sw * y_gpu, axis=0, keepdims=True) / w_sum, axis=0)
        else:
            x_offset = mean(X_gpu, axis=0)
            y_offset = mean(y_gpu, axis=0)
        Xc = X_gpu - x_offset
        yc = y_gpu - y_offset
    else:
        x_offset = zeros((D,), dtype=dt, device=dev)
        y_offset = zeros((T,), dtype=dt, device=dev)
        Xc = X_gpu
        yc = y_gpu

    if sample_weight is not None:
        sw_sqrt = expand_dims(sqrt(sample_weight), 1)
        Xc = Xc * sw_sqrt
        yc = yc * sw_sqrt
    return Xc, yc, x_offset, y_offset


class LinearRegression(_BaseEstimator):
    """Ordinary least squares linear regression on GPU via ``pahoe.linalg.lstsq``."""

    def __init__(
        self,
        *,
        fit_intercept: builtins.bool = True,
        positive: builtins.bool = False,
        device: Optional[Device] = None,
    ):
        self.fit_intercept = fit_intercept
        self.positive = positive
        self.device = device
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Any = None
        self.rank_: Optional[int] = None
        self.singular_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.coef_gpu_: Optional[Array] = None
        self.intercept_gpu_: Optional[Array] = None

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "LinearRegression":
        if self.positive:
            raise NotImplementedError("LinearRegression(positive=True) is not implemented yet")
        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="LinearRegression.fit")
        N, D = X_gpu.shape
        y_raw, is_1d = _resolve_1d_or_2d(y, dev=dev, dtype=dt, n_samples=N)
        y_mat = expand_dims(y_raw, 1) if is_1d else y_raw
        sw = _resolve_sample_weight(sample_weight, dev=dev, dtype=dt, n_samples=N)

        Xc, yc, x_offset, y_offset = _preprocess_linear(
            X_gpu, y_mat, fit_intercept=self.fit_intercept, sample_weight=sw
        )
        w_mat, _, rank, singular = linalg.lstsq(Xc, yc, device=dev)  # (D, T)
        coef_2d = w_mat.T  # (T, D)
        if self.fit_intercept:
            intercept_1d = y_offset - matmul(coef_2d, x_offset)  # (T,)
        else:
            intercept_1d = zeros((y_mat.shape[1],), dtype=dt, device=dev)

        self.coef_gpu_ = squeeze(coef_2d, axis=0) if is_1d else coef_2d
        self.intercept_gpu_ = squeeze(intercept_1d, axis=0) if is_1d else intercept_1d
        self.coef_ = self.coef_gpu_.to_numpy()
        self.intercept_ = float(self.intercept_gpu_.to_numpy()) if is_1d else self.intercept_gpu_.to_numpy()
        self.rank_ = int(rank.to_numpy())
        self.singular_ = singular.to_numpy()
        self.n_features_in_ = int(D)
        self._is_1d_ = is_1d
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def predict(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="LinearRegression.predict")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.coef_gpu_ is not None and self.intercept_gpu_ is not None
        if self._is_1d_:
            out = matmul(X_gpu, self.coef_gpu_) + self.intercept_gpu_
        else:
            out = matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_
        return _return_like(out, is_gpu)

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, _, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="LinearRegression.score")
        y_gpu, _ = _resolve_1d_or_2d(y, dev=dev, dtype=dt, n_samples=X_gpu.shape[0])
        sw = _resolve_sample_weight(sample_weight, dev=dev, dtype=dt, n_samples=X_gpu.shape[0])
        y_pred = self.predict(X_gpu)
        assert isinstance(y_pred, Array)
        return _r2_score_gpu(y_gpu, y_pred, sample_weight=sw)


class Ridge(_BaseEstimator):
    """L2-regularized linear regression on GPU (``cholesky``, ``svd``, or matrix-free ``cg``)."""

    def __init__(
        self,
        alpha: Any = 1.0,
        *,
        fit_intercept: builtins.bool = True,
        solver: str = "auto",
        tol: float = 1e-4,
        max_iter: Optional[int] = None,
        device: Optional[Device] = None,
    ):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter
        self.device = device
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Any = None
        self.n_iter_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.coef_gpu_: Optional[Array] = None
        self.intercept_gpu_: Optional[Array] = None

    def _solve_svd(self, Xc: Array, yc: Array, alpha_np: np.ndarray, alpha_gpu: Array) -> Array:
        dev = Xc.device
        dt = Xc.dtype
        u, s, vt = linalg.svd(Xc, full_matrices=False, device=dev)
        ut_y = matmul(u.T, yc)  # (K, T)
        s2 = expand_dims(s * s, 1)  # (K, 1)
        s_col = expand_dims(s, 1)  # (K, 1)
        a_row = expand_dims(alpha_gpu, 0)  # (1, T)
        denom = s2 + a_row
        # Zero singular values with alpha=0 map to 0 (minimum-norm solution).
        if np.any(alpha_np == 0.0):
            s_max = float(gpu_max(s).to_numpy()) if s.size > 0 else 0.0
            cutoff = s_max * float(np.finfo(dt).eps) * builtins.max(Xc.shape[0], Xc.shape[1])
            valid = logical_or(s_col > cutoff, a_row > 0.0)
            safe_denom = where(valid, denom, ones(denom.shape, dtype=dt, device=dev))
            d = where(valid, s_col / safe_denom, zeros(denom.shape, dtype=dt, device=dev))
        else:
            d = s_col / denom
        return matmul(vt.T, d * ut_y)  # (D, T)

    def _solve_cholesky(self, Xc: Array, yc: Array, alpha_val: float) -> Array:
        dev = Xc.device
        dt = Xc.dtype
        N, D = Xc.shape
        if N >= D:
            G = matmul(Xc.T, Xc) + eye(D, dtype=dt, device=dev) * alpha_val
            rhs = matmul(Xc.T, yc)
            c = linalg.cho_factor(G, lower=True, device=dev)
            return linalg.cho_solve(c, rhs, device=dev)
        # Dual / Woodbury formulation when N < D
        K = matmul(Xc, Xc.T) + eye(N, dtype=dt, device=dev) * alpha_val
        c = linalg.cho_factor(K, lower=True, device=dev)
        dual = linalg.cho_solve(c, yc, device=dev)
        return matmul(Xc.T, dual)

    def _solve_cg(self, Xc: Array, yc: Array, alpha_gpu: Array) -> Tuple[Array, int]:
        dev = Xc.device
        dt = Xc.dtype
        N, D = Xc.shape
        T = yc.shape[1]
        a_row = expand_dims(alpha_gpu, 0)  # (1, T)
        b = matmul(Xc.T, yc)  # (D, T)
        x = zeros((D, T), dtype=dt, device=dev)
        r = b
        p = r
        rs_old = gpu_sum(r * r, axis=0)  # (T,)
        b_norm = sqrt(gpu_sum(b * b, axis=0))  # (T,)
        b_norm_np = b_norm.to_numpy()
        stop_tol = np.maximum(float(self.tol) * b_norm_np, float(self.tol))
        if np.all(np.sqrt(rs_old.to_numpy()) <= stop_tol):
            return x, 0

        max_it = int(self.max_iter) if self.max_iter is not None else builtins.max(10 * D, 50)
        iters = 0
        for it in range(1, max_it + 1):
            iters = it
            ap = matmul(Xc.T, matmul(Xc, p)) + a_row * p
            p_ap = gpu_sum(p * ap, axis=0)
            p_ap_np = p_ap.to_numpy()
            if np.all(p_ap_np <= 0.0):
                break
            safe_pap = where(p_ap > 0.0, p_ap, ones(p_ap.shape, dtype=dt, device=dev))
            step = where(p_ap > 0.0, rs_old / safe_pap, zeros(p_ap.shape, dtype=dt, device=dev))
            step_row = expand_dims(step, 0)
            x = x + step_row * p
            r = r - step_row * ap
            rs_new = gpu_sum(r * r, axis=0)
            if np.all(np.sqrt(rs_new.to_numpy()) <= stop_tol):
                break
            safe_old = where(rs_old > 0.0, rs_old, ones(rs_old.shape, dtype=dt, device=dev))
            beta = where(rs_old > 0.0, rs_new / safe_old, zeros(rs_old.shape, dtype=dt, device=dev))
            p = r + expand_dims(beta, 0) * p
            rs_old = rs_new
        return x, iters

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "Ridge":
        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="Ridge.fit")
        N, D = X_gpu.shape
        y_raw, is_1d = _resolve_1d_or_2d(y, dev=dev, dtype=dt, n_samples=N)
        y_mat = expand_dims(y_raw, 1) if is_1d else y_raw
        T = y_mat.shape[1]
        sw = _resolve_sample_weight(sample_weight, dev=dev, dtype=dt, n_samples=N)
        alpha_np, alpha_gpu, is_scalar_alpha = _as_alpha_vector(self.alpha, T, dev=dev, dtype=dt)

        solver = self.solver
        if solver not in ("auto", "cholesky", "svd", "cg"):
            raise ValueError(f"Unknown solver={solver!r}; expected 'auto', 'cholesky', 'svd', or 'cg'")

        Xc, yc, x_offset, y_offset = _preprocess_linear(
            X_gpu, y_mat, fit_intercept=self.fit_intercept, sample_weight=sw
        )

        self.n_iter_ = None
        if solver == "auto":
            solver = "cholesky" if (is_scalar_alpha and float(alpha_np[0]) > 0.0) else "svd"

        if solver == "cholesky":
            if is_scalar_alpha and float(alpha_np[0]) > 0.0:
                try:
                    w_mat = self._solve_cholesky(Xc, yc, float(alpha_np[0]))
                except np.linalg.LinAlgError:
                    w_mat = self._solve_svd(Xc, yc, alpha_np, alpha_gpu)
            elif not is_scalar_alpha and np.all(alpha_np > 0.0):
                cols = [self._solve_cholesky(Xc, yc[:, t : t + 1], float(alpha_np[t])) for t in range(T)]
                w_mat = concat(cols, axis=1)
            else:
                w_mat = self._solve_svd(Xc, yc, alpha_np, alpha_gpu)
        elif solver == "svd":
            w_mat = self._solve_svd(Xc, yc, alpha_np, alpha_gpu)
        else:
            w_mat, n_it = self._solve_cg(Xc, yc, alpha_gpu)
            self.n_iter_ = np.full((T,), n_it, dtype=np.int32)

        coef_2d = w_mat.T  # (T, D)
        if self.fit_intercept:
            intercept_1d = y_offset - matmul(coef_2d, x_offset)
        else:
            intercept_1d = zeros((T,), dtype=dt, device=dev)

        self.coef_gpu_ = squeeze(coef_2d, axis=0) if is_1d else coef_2d
        self.intercept_gpu_ = squeeze(intercept_1d, axis=0) if is_1d else intercept_1d
        self.coef_ = self.coef_gpu_.to_numpy()
        self.intercept_ = float(self.intercept_gpu_.to_numpy()) if is_1d else self.intercept_gpu_.to_numpy()
        self.n_features_in_ = int(D)
        self._is_1d_ = is_1d
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def predict(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="Ridge.predict")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.coef_gpu_ is not None and self.intercept_gpu_ is not None
        if self._is_1d_:
            out = matmul(X_gpu, self.coef_gpu_) + self.intercept_gpu_
        else:
            out = matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_
        return _return_like(out, is_gpu)

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, _, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="Ridge.score")
        y_gpu, _ = _resolve_1d_or_2d(y, dev=dev, dtype=dt, n_samples=X_gpu.shape[0])
        sw = _resolve_sample_weight(sample_weight, dev=dev, dtype=dt, n_samples=X_gpu.shape[0])
        y_pred = self.predict(X_gpu)
        assert isinstance(y_pred, Array)
        return _r2_score_gpu(y_gpu, y_pred, sample_weight=sw)


# ---------------------------------------------------------------------------
# LogisticRegression (100% GPU-resident L-BFGS)
# ---------------------------------------------------------------------------


def _gpu_lbfgs(
    loss_and_grad: Any,
    x0: Array,
    *,
    tol: float,
    max_iter: int,
    history_size: int = 10,
) -> Tuple[Array, int]:
    """GPU-resident L-BFGS with Armijo backtracking line search."""
    x = x0
    f, g = loss_and_grad(x)
    s_list: List[Array] = []
    y_list: List[Array] = []
    rho_list: List[float] = []
    m = history_size
    c1 = 1e-4

    def _dot(a: Array, b: Array) -> float:
        return float(gpu_sum(a * b).to_numpy())

    n_iter = 0
    for it in range(1, max_iter + 1):
        g_inf = float(gpu_max(gpu_abs(g)).to_numpy())
        if g_inf <= tol:
            break
        n_iter = it

        # Two-loop recursion on GPU vectors
        q = g
        k = len(s_list)
        alphas = [0.0] * k
        for i in range(k - 1, -1, -1):
            a_i = rho_list[i] * _dot(s_list[i], q)
            alphas[i] = a_i
            q = q - y_list[i] * a_i

        if k > 0:
            yy = _dot(y_list[-1], y_list[-1])
            sy = _dot(s_list[-1], y_list[-1])
            gamma = (sy / yy) if (yy > 0.0 and sy > 0.0) else 1.0
            r = q * gamma
        else:
            r = q

        for i in range(k):
            beta = rho_list[i] * _dot(y_list[i], r)
            r = r + s_list[i] * (alphas[i] - beta)

        d = -r
        dg = _dot(g, d)
        if not math.isfinite(dg) or dg >= 0.0:
            # Reset curvature history and take steepest descent
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            d = -g
            dg = _dot(g, d)
            if dg >= 0.0:
                break

        step = 1.0
        accepted = False
        x_new = x
        f_new = f
        g_new = g
        for _ in range(30):
            cand = x + d * step
            fc, gc = loss_and_grad(cand)
            if math.isfinite(fc) and fc <= f + c1 * step * dg:
                x_new, f_new, g_new = cand, fc, gc
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_vec = x_new - x
        y_vec = g_new - g
        sy = _dot(s_vec, y_vec)
        sn = math.sqrt(builtins.max(_dot(s_vec, s_vec), 0.0))
        yn = math.sqrt(builtins.max(_dot(y_vec, y_vec), 0.0))
        if math.isfinite(sy) and sy > 1e-12 * sn * yn:
            if len(s_list) == m:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_vec)
            y_list.append(y_vec)
            rho_list.append(1.0 / sy)

        x, f, g = x_new, f_new, g_new
    return x, n_iter


class LogisticRegression(_BaseEstimator):
    """Binary and multinomial logistic regression via GPU-resident L-BFGS."""

    def __init__(
        self,
        *,
        penalty: Optional[str] = "l2",
        C: float = 1.0,
        fit_intercept: builtins.bool = True,
        tol: float = 1e-4,
        max_iter: int = 100,
        solver: str = "lbfgs",
        device: Optional[Device] = None,
    ):
        self.penalty = penalty
        self.C = C
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.max_iter = max_iter
        self.solver = solver
        self.device = device
        self.classes_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.n_iter_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.coef_gpu_: Optional[Array] = None
        self.intercept_gpu_: Optional[Array] = None
        self._classes_gpu_: Optional[Array] = None

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "LogisticRegression":
        if self.penalty not in ("l2", None):
            raise ValueError(f"Unsupported penalty={self.penalty!r}; expected 'l2' or None")
        if float(self.C) <= 0.0 or not math.isfinite(float(self.C)):
            raise ValueError(f"C must be finite and > 0, got {self.C!r}")
        if self.solver != "lbfgs":
            raise ValueError(f"Unsupported solver={self.solver!r}; expected 'lbfgs'")

        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="LogisticRegression.fit")
        N, D = X_gpu.shape
        sw = _resolve_sample_weight(sample_weight, dev=dev, dtype=dt, n_samples=N)
        sw_vec = ones((N,), dtype=dt, device=dev) if sw is None else sw

        if isinstance(y, Array):
            y_np = y.to_numpy()
        else:
            y_np = np.asarray(y)
        if y_np.ndim != 1 or y_np.shape[0] != N:
            raise ValueError(f"y must be 1D of length {N}, got shape {y_np.shape}")
        classes, y_idx_np = np.unique(y_np, return_inverse=True)
        K = int(classes.shape[0])
        if K < 2:
            raise ValueError(f"LogisticRegression needs at least 2 classes, got {K}")

        reg = (1.0 / float(self.C)) if self.penalty == "l2" else 0.0
        zero_scalar = zeros((), dtype=dt, device=dev)
        one_scalar = ones((), dtype=dt, device=dev)
        fit_b = bool(self.fit_intercept)

        if K == 2:
            y01 = asarray(y_idx_np.astype(dt), dtype=dt, device=dev)
            param_len = D + (1 if fit_b else 0)
            theta0 = zeros((param_len,), dtype=dt, device=dev)

            def _binary_obj(theta: Array) -> Tuple[float, Array]:
                w = theta[:D]
                z = matmul(X_gpu, w)
                if fit_b:
                    b = theta[D]
                    z = z + b
                # Exact softplus via 0D dtype-matched scalar to preserve float64 precision.
                loss_data = gpu_sum(sw_vec * (logaddexp(zero_scalar, z) - y01 * z))
                loss_reg = 0.5 * reg * gpu_sum(w * w) if reg > 0.0 else zero_scalar
                loss_val = float((loss_data + loss_reg).to_numpy())
                p = one_scalar / (one_scalar + exp(-z))
                diff = sw_vec * (p - y01)
                grad_w = matmul(X_gpu.T, diff)
                if reg > 0.0:
                    grad_w = grad_w + w * reg
                if fit_b:
                    grad_b = gpu_sum(diff).reshape((1,))
                    grad = concat([grad_w, grad_b], axis=0)
                else:
                    grad = grad_w
                return loss_val, grad

            theta_opt, n_iter = _gpu_lbfgs(_binary_obj, theta0, tol=float(self.tol), max_iter=int(self.max_iter))
            coef_gpu = theta_opt[:D].reshape((1, D))
            intercept_gpu = theta_opt[D : D + 1] if fit_b else zeros((1,), dtype=dt, device=dev)
        else:
            y_oh_np = np.zeros((N, K), dtype=dt)
            y_oh_np[np.arange(N), y_idx_np] = 1.0
            y_oh = asarray(y_oh_np, dtype=dt, device=dev)
            sw_col = expand_dims(sw_vec, 1)
            stride = D + (1 if fit_b else 0)
            theta0 = zeros((K * stride,), dtype=dt, device=dev)

            def _multinomial_obj(theta: Array) -> Tuple[float, Array]:
                mat = theta.reshape((K, stride))
                W = mat[:, :D]
                Z = matmul(X_gpu, W.T)
                if fit_b:
                    b = mat[:, D]
                    Z = Z + b
                lse = _logsumexp_gpu(Z, axis=1, keepdims=True)
                log_p = Z - lse
                probs = exp(log_p)
                loss_data = -gpu_sum(sw_col * y_oh * log_p)
                loss_reg = 0.5 * reg * gpu_sum(W * W) if reg > 0.0 else zero_scalar
                loss_val = float((loss_data + loss_reg).to_numpy())
                diff = sw_col * (probs - y_oh)  # (N, K)
                grad_W = matmul(diff.T, X_gpu)  # (K, D)
                if reg > 0.0:
                    grad_W = grad_W + W * reg
                if fit_b:
                    grad_b = gpu_sum(diff, axis=0).reshape((K, 1))
                    grad = concat([grad_W, grad_b], axis=1).reshape((K * stride,))
                else:
                    grad = grad_W.reshape((K * stride,))
                return loss_val, grad

            theta_opt, n_iter = _gpu_lbfgs(
                _multinomial_obj, theta0, tol=float(self.tol), max_iter=int(self.max_iter)
            )
            mat_opt = theta_opt.reshape((K, stride))
            coef_gpu = mat_opt[:, :D]
            intercept_gpu = mat_opt[:, D] if fit_b else zeros((K,), dtype=dt, device=dev)

        self.classes_ = classes
        self.coef_gpu_ = coef_gpu
        self.intercept_gpu_ = intercept_gpu
        self.coef_ = coef_gpu.to_numpy()
        self.intercept_ = intercept_gpu.to_numpy()
        self.n_iter_ = np.array([n_iter], dtype=np.int32)
        self.n_features_in_ = int(D)
        if np.issubdtype(classes.dtype, np.bool_):
            self._classes_gpu_ = asarray(classes.astype(np.bool_), device=dev)
        elif np.issubdtype(classes.dtype, np.integer):
            self._classes_gpu_ = asarray(classes.astype(np.int32), dtype=int32, device=dev)
        elif np.issubdtype(classes.dtype, np.floating):
            self._classes_gpu_ = asarray(classes.astype(dt), dtype=dt, device=dev)
        else:
            self._classes_gpu_ = None
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def decision_function(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="LogisticRegression.decision_function")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.coef_gpu_ is not None and self.intercept_gpu_ is not None
        assert self.classes_ is not None
        scores = matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_
        if self.classes_.shape[0] == 2:
            scores = squeeze(scores, axis=1)
        return _return_like(scores, is_gpu)

    def predict_log_proba(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="LogisticRegression.predict_log_proba")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.coef_gpu_ is not None and self.intercept_gpu_ is not None
        assert self.classes_ is not None
        zero_s = zeros((), dtype=dt, device=dev)
        if self.classes_.shape[0] == 2:
            z = squeeze(matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_, axis=1)
            log_p1 = -logaddexp(zero_s, -z)
            log_p0 = -logaddexp(zero_s, z)
            out = stack([log_p0, log_p1], axis=1)
        else:
            Z = matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_
            out = Z - _logsumexp_gpu(Z, axis=1, keepdims=True)
        return _return_like(out, is_gpu)

    def predict_proba(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        is_gpu = isinstance(X, Array)
        log_p = self.predict_log_proba(X)
        if isinstance(log_p, Array):
            out = exp(log_p)
            return out if is_gpu else out.to_numpy()
        return np.exp(log_p)

    def predict(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("coef_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="LogisticRegression.predict")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.coef_gpu_ is not None and self.intercept_gpu_ is not None
        assert self.classes_ is not None
        K = self.classes_.shape[0]
        if K == 2:
            z = squeeze(matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_, axis=1)
            idx = (z > 0.0).astype(int32)
        else:
            Z = matmul(X_gpu, self.coef_gpu_.T) + self.intercept_gpu_
            idx = argmax(Z, axis=1)

        if is_gpu and self._classes_gpu_ is not None:
            cg = self._classes_gpu_
            if cg.dtype == np.dtype(np.bool_):
                return where(idx == 0, cg[0], cg[1])
            if K == 2:
                return where(idx == 0, cg[0], cg[1]).astype(cg.dtype)
            oh = (expand_dims(idx, 1) == arange(0, K, dtype=int32, device=dev)).astype(cg.dtype)
            return gpu_sum(oh * expand_dims(cg, 0), axis=1).astype(cg.dtype)
        return self.classes_[idx.to_numpy()]

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        preds = self.predict(X)
        pred_np = preds.to_numpy() if isinstance(preds, Array) else np.asarray(preds)
        y_np = y.to_numpy() if isinstance(y, Array) else np.asarray(y)
        correct = (pred_np == y_np).astype(np.float64)
        if sample_weight is not None:
            sw_np = sample_weight.to_numpy() if isinstance(sample_weight, Array) else np.asarray(sample_weight)
            return float(np.average(correct, weights=sw_np))
        return float(np.mean(correct))


# ---------------------------------------------------------------------------
# GaussianMixture (EM on GPU)
# ---------------------------------------------------------------------------

_DEFAULT_GMM_MAX_BATCH_BYTES = 32 * 1024 * 1024


class GaussianMixture(_BaseEstimator):
    """Gaussian Mixture Model trained with Expectation-Maximization on GPU."""

    def __init__(
        self,
        n_components: int = 1,
        *,
        covariance_type: str = "full",
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        n_init: int = 1,
        init_params: str = "kmeans",
        random_state: Any = None,
        device: Optional[Device] = None,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.random_state = random_state
        self.device = device
        self.weights_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covariances_: Optional[np.ndarray] = None
        self.precisions_cholesky_: Optional[np.ndarray] = None
        self.precisions_: Optional[np.ndarray] = None
        self.converged_: builtins.bool = False
        self.n_iter_: int = 0
        self.lower_bound_: float = -math.inf
        self.n_features_in_: Optional[int] = None
        self.weights_gpu_: Optional[Array] = None
        self.means_gpu_: Optional[Array] = None
        self.covariances_gpu_: Optional[Array] = None
        self.precisions_cholesky_gpu_: Optional[Array] = None
        self.precisions_gpu_: Optional[Array] = None

    def _validate_params(self, N: int) -> None:
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}")
        if self.n_components > N:
            raise ValueError(f"Expected n_samples >= n_components ({self.n_components}), got {N}")
        if self.covariance_type not in ("full", "tied", "diag", "spherical"):
            raise ValueError(
                f"Invalid covariance_type={self.covariance_type!r}; "
                "expected 'full', 'tied', 'diag', or 'spherical'"
            )
        if self.init_params not in ("kmeans", "random", "random_from_data"):
            raise ValueError(
                f"Invalid init_params={self.init_params!r}; expected 'kmeans', 'random', or 'random_from_data'"
            )
        if self.reg_covar < 0.0:
            raise ValueError(f"reg_covar must be >= 0, got {self.reg_covar}")
        if self.n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {self.n_init}")

    def _init_resp(self, X_gpu: Array, rng: np.random.Generator) -> Array:
        dev = X_gpu.device
        dt = X_gpu.dtype
        N, _ = X_gpu.shape
        K = int(self.n_components)
        if self.init_params == "kmeans":
            seed = int(rng.integers(0, 2**31 - 1))
            km = KMeans(n_clusters=K, n_init=1, random_state=seed, device=dev)
            km.fit(X_gpu)
            assert km.labels_gpu_ is not None
            k_ids = arange(0, K, dtype=int32, device=dev).reshape((1, K))
            return (expand_dims(km.labels_gpu_, 1) == k_ids).astype(dt)
        if self.init_params == "random_from_data":
            chosen = rng.choice(N, size=K, replace=False)
            centers = concat([X_gpu[int(i) : int(i) + 1] for i in chosen], axis=0)
            d2 = cdist(X_gpu, centers, metric="sqeuclidean", device=dev)
            labels = argmax(-d2, axis=1)
            k_ids = arange(0, K, dtype=int32, device=dev).reshape((1, K))
            return (expand_dims(labels, 1) == k_ids).astype(dt)
        # "random"
        gpu_rng = default_rng(int(rng.integers(0, 2**31 - 1)), device=dev)
        r = gpu_rng.uniform(0.0, 1.0, (N, K), dtype=dt)
        r = r + float(np.finfo(dt).eps)
        return r / gpu_sum(r, axis=1, keepdims=True)

    def _m_step(self, X_gpu: Array, resp: Array) -> Tuple[Array, Array, Array, Array]:
        dev = X_gpu.device
        dt = X_gpu.dtype
        N, D = X_gpu.shape
        K = int(self.n_components)
        eps_pad = 10.0 * float(np.finfo(dt).eps)
        nk = gpu_sum(resp, axis=0) + eps_pad  # (K,)
        weights = nk / float(N)
        means = matmul(resp.T, X_gpu) / expand_dims(nk, 1)  # (K, D)
        eye_d = eye(D, dtype=dt, device=dev)
        reg = float(self.reg_covar)
        ctype = self.covariance_type

        if ctype == "full":
            cov_list = []
            for k in range(K):
                diff = X_gpu - means[k : k + 1]
                rk = resp[:, k : k + 1]
                cov_k = matmul((rk * diff).T, diff) / nk[k] + eye_d * reg
                cov_list.append(cov_k)
            covs = stack(cov_list, axis=0)  # (K, D, D)
            L = linalg.cholesky(covs, upper=False, device=dev)
            eye_batch = broadcast_to(eye_d, (K, D, D))
            L_inv = linalg.solve_triangular(L, eye_batch, lower=True, device=dev)
            prec_chol = _mt(L_inv)
            return weights, means, covs, prec_chol

        if ctype == "tied":
            cov = zeros((D, D), dtype=dt, device=dev)
            for k in range(K):
                diff = X_gpu - means[k : k + 1]
                rk = resp[:, k : k + 1]
                cov = cov + matmul((rk * diff).T, diff)
            cov = cov / float(N) + eye_d * reg
            L = linalg.cholesky(cov, upper=False, device=dev)
            L_inv = linalg.solve_triangular(L, eye_d, lower=True, device=dev)
            prec_chol = L_inv.T
            return weights, means, cov, prec_chol

        # Centered per-component diagonal variances (avoids f32 cancellation).
        diag_list = []
        for k in range(K):
            diff = X_gpu - means[k : k + 1]
            rk = resp[:, k : k + 1]
            var_k = gpu_sum(rk * (diff * diff), axis=0) / nk[k] + reg
            diag_list.append(var_k)
        diag_covs = stack(diag_list, axis=0)  # (K, D)
        if ctype == "diag":
            prec_chol = 1.0 / sqrt(diag_covs)
            return weights, means, diag_covs, prec_chol
        # "spherical"
        sph = mean(diag_covs, axis=1)  # (K,)
        prec_chol = 1.0 / sqrt(sph)
        return weights, means, sph, prec_chol

    def _estimate_log_gaussian_prob(
        self,
        X_gpu: Array,
        means: Array,
        prec_chol: Array,
    ) -> Array:
        dev = X_gpu.device
        dt = X_gpu.dtype
        N, D = X_gpu.shape
        K = int(self.n_components)
        zero_s = zeros((), dtype=dt, device=dev)
        ctype = self.covariance_type
        itemsize = np.dtype(dt).itemsize

        if ctype == "full":
            log_det = gpu_sum(log(diagonal(prec_chol, axis1=-2, axis2=-1)), axis=-1)  # (K,)
            if K * N * D * itemsize <= _DEFAULT_GMM_MAX_BATCH_BYTES:
                diff = expand_dims(X_gpu, 0) - expand_dims(means, 1)  # (K, N, D)
                y = matmul(diff, prec_chol)  # (K, N, D)
                maha = gpu_sum(y * y, axis=2).T  # (N, K)
            else:
                cols = []
                for k in range(K):
                    diff_k = X_gpu - means[k : k + 1]
                    yk = matmul(diff_k, prec_chol[k])
                    cols.append(gpu_sum(yk * yk, axis=1))
                maha = stack(cols, axis=1)
        elif ctype == "tied":
            log_det_s = gpu_sum(log(diagonal(prec_chol, axis1=-2, axis2=-1)))
            log_det = broadcast_to(log_det_s.reshape((1,)), (K,))
            xp = matmul(X_gpu, prec_chol)
            mp = matmul(means, prec_chol)
            maha = cdist(xp, mp, metric="sqeuclidean", device=dev)
        elif ctype == "diag":
            log_det = gpu_sum(log(prec_chol), axis=1)
            prec2 = prec_chol * prec_chol
            maha = (
                matmul(X_gpu * X_gpu, prec2.T)
                - 2.0 * matmul(X_gpu, (means * prec2).T)
                + gpu_sum((means * means) * prec2, axis=1)
            )
            maha = maximum(zero_s, maha)
        else:
            log_det = log(prec_chol) * float(D)
            prec2 = prec_chol * prec_chol
            d2 = cdist(X_gpu, means, metric="sqeuclidean", device=dev)
            maha = d2 * expand_dims(prec2, 0)

        return (maha + float(D) * math.log(2.0 * math.pi)) * (-0.5) + expand_dims(log_det, 0)

    def _e_step(
        self,
        X_gpu: Array,
        weights: Array,
        means: Array,
        prec_chol: Array,
    ) -> Tuple[float, Array]:
        log_prob = self._estimate_log_gaussian_prob(X_gpu, means, prec_chol)
        w_log_prob = log_prob + expand_dims(log(weights), 0)
        log_prob_norm = _logsumexp_gpu(w_log_prob, axis=1, keepdims=True)
        log_resp = w_log_prob - log_prob_norm
        lower_bound = float(mean(log_prob_norm).to_numpy())
        return lower_bound, log_resp

    def _compute_precisions(self, prec_chol: Array) -> Array:
        if self.covariance_type == "full":
            return matmul(prec_chol, _mt(prec_chol))
        if self.covariance_type == "tied":
            return matmul(prec_chol, prec_chol.T)
        return prec_chol * prec_chol

    def _n_parameters(self) -> int:
        assert self.n_features_in_ is not None
        K = int(self.n_components)
        D = int(self.n_features_in_)
        if self.covariance_type == "full":
            cov_params = K * D * (D + 1) // 2
        elif self.covariance_type == "diag":
            cov_params = K * D
        elif self.covariance_type == "tied":
            cov_params = D * (D + 1) // 2
        else:
            cov_params = K
        return cov_params + K * D + (K - 1)

    def fit(self, X: Any, y: Any = None) -> "GaussianMixture":
        self.fit_predict(X, y=y)
        return self

    def fit_predict(self, X: Any, y: Any = None) -> Union[Array, np.ndarray]:
        del y
        dev = _resolve_device(X, self.device)
        X_gpu, is_gpu, dev, dt = _resolve_2d(X, dev=dev, op="GaussianMixture.fit")
        N, D = X_gpu.shape
        self._validate_params(N)
        rng = np.random.default_rng(self.random_state)

        best_lb = -math.inf
        best_state: Optional[Tuple[Array, Array, Array, Array, builtins.bool, int]] = None
        for _ in range(int(self.n_init)):
            resp = self._init_resp(X_gpu, rng)
            weights, means, covs, prec_chol = self._m_step(X_gpu, resp)
            prev_lb = -math.inf
            converged = False
            n_iter = 0
            for it in range(1, int(self.max_iter) + 1):
                n_iter = it
                lb, log_resp = self._e_step(X_gpu, weights, means, prec_chol)
                resp = exp(log_resp)
                weights, means, covs, prec_chol = self._m_step(X_gpu, resp)
                if abs(lb - prev_lb) < float(self.tol):
                    converged = True
                    prev_lb = lb
                    break
                prev_lb = lb

            if best_state is None or prev_lb > best_lb:
                best_lb = prev_lb
                best_state = (weights, means, covs, prec_chol, converged, n_iter)

        assert best_state is not None
        weights, means, covs, prec_chol, converged, n_iter = best_state
        precisions = self._compute_precisions(prec_chol)

        self.weights_gpu_ = weights
        self.means_gpu_ = means
        self.covariances_gpu_ = covs
        self.precisions_cholesky_gpu_ = prec_chol
        self.precisions_gpu_ = precisions

        self.weights_ = weights.to_numpy()
        self.means_ = means.to_numpy()
        self.covariances_ = covs.to_numpy()
        self.precisions_cholesky_ = prec_chol.to_numpy()
        self.precisions_ = precisions.to_numpy()
        self.converged_ = bool(converged)
        self.n_iter_ = int(n_iter)
        self.lower_bound_ = float(best_lb)
        self.n_features_in_ = int(D)
        self._fit_dtype_ = dt
        self._fit_device_ = dev

        return self.predict(X_gpu) if is_gpu else self.predict(X_gpu).to_numpy()

    def score_samples(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("means_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="GaussianMixture.score_samples")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.weights_gpu_ is not None and self.means_gpu_ is not None
        assert self.precisions_cholesky_gpu_ is not None
        log_prob = self._estimate_log_gaussian_prob(X_gpu, self.means_gpu_, self.precisions_cholesky_gpu_)
        w_log_prob = log_prob + expand_dims(log(self.weights_gpu_), 0)
        out = _logsumexp_gpu(w_log_prob, axis=1, keepdims=False)
        return _return_like(out, is_gpu)

    def score(self, X: Any, y: Any = None) -> float:
        del y
        s = self.score_samples(X)
        if isinstance(s, Array):
            return float(mean(s).to_numpy())
        return float(np.mean(s))

    def predict_proba(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("means_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="GaussianMixture.predict_proba")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.weights_gpu_ is not None and self.means_gpu_ is not None
        assert self.precisions_cholesky_gpu_ is not None
        _, log_resp = self._e_step(X_gpu, self.weights_gpu_, self.means_gpu_, self.precisions_cholesky_gpu_)
        out = exp(log_resp)
        return _return_like(out, is_gpu)

    def predict(self, X: Any) -> Union[Array, np.ndarray]:
        self._check_fitted("means_gpu_")
        dev = self._fit_device_
        dt = self._fit_dtype_
        X_gpu, is_gpu, _, _ = _resolve_2d(X, dev=dev, dtype=dt, op="GaussianMixture.predict")
        if X_gpu.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_gpu.shape[1]}")
        assert self.weights_gpu_ is not None and self.means_gpu_ is not None
        assert self.precisions_cholesky_gpu_ is not None
        log_prob = self._estimate_log_gaussian_prob(X_gpu, self.means_gpu_, self.precisions_cholesky_gpu_)
        w_log_prob = log_prob + expand_dims(log(self.weights_gpu_), 0)
        labels = argmax(w_log_prob, axis=1)
        return _return_like(labels, is_gpu)

    def bic(self, X: Any) -> float:
        N = X.shape[0]
        return -2.0 * self.score(X) * float(N) + self._n_parameters() * math.log(float(N))

    def aic(self, X: Any) -> float:
        N = X.shape[0]
        return -2.0 * self.score(X) * float(N) + 2.0 * self._n_parameters()

    def sample(self, n_samples: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        self._check_fitted("means_")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        assert self.weights_ is not None and self.means_ is not None and self.covariances_ is not None
        rng = np.random.default_rng(self.random_state)
        weights = self.weights_.astype(np.float64)
        weights = weights / weights.sum()
        counts = rng.multinomial(int(n_samples), weights)
        D = self.means_.shape[1]
        X_parts = []
        y_parts = []
        for k, cnt in enumerate(counts):
            if cnt == 0:
                continue
            mean_k = self.means_[k].astype(np.float64)
            if self.covariance_type == "full":
                cov_k = self.covariances_[k].astype(np.float64)
            elif self.covariance_type == "tied":
                cov_k = self.covariances_.astype(np.float64)
            elif self.covariance_type == "diag":
                cov_k = np.diag(self.covariances_[k].astype(np.float64))
            else:
                cov_k = np.eye(D, dtype=np.float64) * float(self.covariances_[k])
            X_parts.append(rng.multivariate_normal(mean_k, cov_k, size=int(cnt)))
            y_parts.append(np.full((int(cnt),), k, dtype=np.int32))
        return np.vstack(X_parts), np.concatenate(y_parts)


# ---------------------------------------------------------------------------
# DBSCAN (chunked GPU neighborhood queries)
# ---------------------------------------------------------------------------


class DBSCAN(_BaseEstimator):
    """Density-Based Spatial Clustering of Applications with Noise (chunked GPU distances)."""

    def __init__(
        self,
        eps: float = 0.5,
        *,
        min_samples: int = 5,
        metric: str = "euclidean",
        p: float = 2.0,
        max_chunk_bytes: int = 32 * 1024 * 1024,
        device: Optional[Device] = None,
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.p = p
        self.max_chunk_bytes = max_chunk_bytes
        self.device = device
        self.labels_: Optional[np.ndarray] = None
        self.core_sample_indices_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.labels_gpu_: Optional[Array] = None
        self.core_sample_indices_gpu_: Optional[Array] = None

    def fit(self, X: Any, y: Any = None) -> "DBSCAN":
        del y
        if float(self.eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps!r}")
        if int(self.min_samples) < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples!r}")
        dev = _resolve_device(X, self.device)
        X_gpu, _, dev, dt = _resolve_2d(X, dev=dev, op="DBSCAN.fit")
        N, D = X_gpu.shape
        is_precomputed = self.metric.lower() == "precomputed"
        if is_precomputed and N != D:
            raise ValueError(f"Precomputed distance matrix must be square (got shape {X_gpu.shape})")

        itemsize = np.dtype(dt).itemsize
        chunk_rows = builtins.max(1, builtins.min(N, int(self.max_chunk_bytes) // builtins.max(N * itemsize, 1)))
        min_s = int(self.min_samples)
        eps_val = float(self.eps)

        is_core = np.zeros((N,), dtype=np.bool_)
        neighbors: List[Optional[np.ndarray]] = [None] * N

        for start in range(0, N, chunk_rows):
            end = builtins.min(start + chunk_rows, N)
            if is_precomputed:
                d_chunk = X_gpu[start:end]
            else:
                d_chunk = cdist(X_gpu[start:end], X_gpu, metric=self.metric, p=self.p, device=dev)
            adj_chunk = d_chunk <= eps_val
            cnt_chunk = gpu_sum(adj_chunk.astype(int32), axis=1).to_numpy()
            core_local = np.flatnonzero(cnt_chunk >= min_s)
            if core_local.size > 0:
                adj_np = adj_chunk.to_numpy()
                for local_i in core_local:
                    gi = start + int(local_i)
                    is_core[gi] = True
                    neighbors[gi] = np.flatnonzero(adj_np[local_i])

        # Deterministic ascending-index BFS cluster expansion matching sklearn semantics.
        labels = np.full((N,), -1, dtype=np.int32)
        cluster_id = 0
        for i in range(N):
            if not is_core[i] or labels[i] != -1:
                continue
            labels[i] = cluster_id
            queue = collections.deque(int(j) for j in neighbors[i])  # type: ignore[arg-type]
            while queue:
                j = queue.popleft()
                if labels[j] == -1:
                    labels[j] = cluster_id
                    if is_core[j]:
                        for nb in neighbors[j]:  # type: ignore[union-attr]
                            nb_i = int(nb)
                            if labels[nb_i] == -1:
                                queue.append(nb_i)
            cluster_id += 1

        core_indices = np.flatnonzero(is_core).astype(np.int32)
        self.labels_ = labels
        self.core_sample_indices_ = core_indices
        self.labels_gpu_ = asarray(labels, dtype=int32, device=dev)
        self.core_sample_indices_gpu_ = asarray(core_indices, dtype=int32, device=dev)
        if is_precomputed or core_indices.size == 0:
            self.components_ = np.empty((0, 0 if is_precomputed else D), dtype=dt)
        else:
            self.components_ = X_gpu.to_numpy()[core_indices]
        self.n_features_in_ = int(D)
        self._fit_dtype_ = dt
        self._fit_device_ = dev
        return self

    def fit_predict(self, X: Any, y: Any = None) -> Union[Array, np.ndarray]:
        is_gpu = isinstance(X, Array)
        self.fit(X, y=y)
        assert self.labels_gpu_ is not None and self.labels_ is not None
        return self.labels_gpu_ if is_gpu else self.labels_


__all__ = [
    "DBSCAN",
    "GaussianMixture",
    "KMeans",
    "LinearRegression",
    "LogisticRegression",
    "NearestNeighbors",
    "PCA",
    "Ridge",
    "StandardScaler",
    "TruncatedSVD",
    "pairwise_distances",
    "pairwise_distances_argmin_min",
]

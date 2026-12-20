"""Zero-dependency SciPy `scipy.optimize` bridge for `[Differentiable]` Slang kernels.

Wraps any Vulkan/Slang forward + `bwd_diff()` objective into a SciPy-compatible
``(loss, grad)`` callable for ``scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)``,
handling:

- Automatic 1-D ``float64`` (SciPy/Fortran) <-> N-D ``float32``/``float64`` (Vulkan) conversion.
- ``jac=True`` combined calls AND separate ``obj.fun(x)`` / ``obj.jac(x)`` calls backed by a
  1-entry cache (so ``scipy.optimize.check_grad(obj.fun, obj.jac, x0)`` never dispatches twice).
- Built-in central finite-difference gradient check (``obj.check_grad(x0)``) with zero SciPy dep.
- Optional ``minimize_slang()`` convenience wrapper that lazily imports ``scipy.optimize``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .array import Array, asarray, default_device
from .runtime import Device


def _import_scipy_optimize() -> Any:
    try:
        from scipy import optimize
    except ImportError as exc:
        raise ImportError(
            "minimize_slang() requires optional dependency 'scipy'. Install with: pip install scipy"
        ) from exc
    return optimize


def _to_scalar_float(val: Any) -> float:
    if isinstance(val, Array):
        arr = val.to_numpy()
        if arr.size != 1:
            raise ValueError(f"Expected scalar loss (size 1), got pahoe.Array with shape {arr.shape}")
        return float(arr.reshape(-1)[0])
    if isinstance(val, np.ndarray):
        if val.size != 1:
            raise ValueError(f"Expected scalar loss (size 1), got ndarray with shape {val.shape}")
        return float(val.reshape(-1)[0])
    return float(val)


def _to_flat_f64(grad: Any, expected_size: int) -> np.ndarray:
    if isinstance(grad, Array):
        g = grad.to_numpy()
    else:
        g = np.asarray(grad)
    if g.size != expected_size:
        raise ValueError(f"Gradient size {g.size} (shape {g.shape}) does not match input size {expected_size}")
    return np.ascontiguousarray(g.reshape(-1), dtype=np.float64)


class ScipyObjective:
    """SciPy-compatible ``(loss, grad)`` wrapper around a Vulkan/Slang differentiable objective.

    Use directly with ``scipy.optimize.minimize(obj, x0, method="L-BFGS-B", jac=True)``,
    or pass ``obj.fun`` and ``obj.jac`` separately to any SciPy / NumPy optimizer.
    """

    def __init__(
        self,
        value_and_grad_fn: Callable[[Array], Tuple[Any, Any]],
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Any = np.float32,
        device: Optional[Device] = None,
        cache_last: bool = True,
        check_finite: bool = True,
    ) -> None:
        self._fn = value_and_grad_fn
        self._shape = tuple(int(d) for d in shape) if shape is not None else None
        self._dtype = np.dtype(dtype)
        self._device = device
        self._cache_last = bool(cache_last)
        self._check_finite = bool(check_finite)

        self.n_evals: int = 0
        self.total_ms: float = 0.0
        self.loss_history: List[float] = []
        self.best_loss: float = float("inf")
        self.best_x: Optional[np.ndarray] = None

        self._last_key: Optional[bytes] = None
        self._last_result: Optional[Tuple[float, np.ndarray]] = None

    def _resolve_device(self) -> Device:
        if self._device is None:
            self._device = default_device()
        return self._device

    def reset_stats(self) -> None:
        """Clear recorded evaluation counts, timing, loss history, and cache."""
        self.n_evals = 0
        self.total_ms = 0.0
        self.loss_history.clear()
        self.best_loss = float("inf")
        self.best_x = None
        self._last_key = None
        self._last_result = None

    def _eval(self, x: Union[np.ndarray, Sequence[float]]) -> Tuple[float, np.ndarray]:
        x_f64 = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        flat_f64 = x_f64.reshape(-1)

        if self._cache_last:
            key = flat_f64.tobytes()
            if self._last_key == key and self._last_result is not None:
                return self._last_result[0], self._last_result[1].copy()
        else:
            key = None

        target_shape = self._shape if self._shape is not None else x_f64.shape
        expected_size = int(np.prod(target_shape)) if target_shape else 1
        if flat_f64.size != expected_size:
            raise ValueError(
                f"Input size {flat_f64.size} does not match configured shape {target_shape} (size {expected_size})"
            )

        x_gpu = asarray(
            flat_f64.astype(self._dtype, copy=False).reshape(target_shape),
            dtype=self._dtype,
            device=self._resolve_device(),
        )

        t0 = time.perf_counter()
        raw = self._fn(x_gpu)
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise TypeError(
                "scipy_objective() expects value_and_grad_fn(x_gpu) to return a (loss, grad) 2-tuple"
            )
        loss_val = _to_scalar_float(raw[0])
        grad_f64 = _to_flat_f64(raw[1], flat_f64.size)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if self._check_finite and (not np.isfinite(loss_val) or not np.all(np.isfinite(grad_f64))):
            raise FloatingPointError(
                f"Non-finite loss ({loss_val}) or gradient returned by Slang objective at eval #{self.n_evals + 1}"
            )

        self.n_evals += 1
        self.total_ms += dt_ms
        self.loss_history.append(loss_val)
        if loss_val < self.best_loss:
            self.best_loss = loss_val
            self.best_x = flat_f64.reshape(target_shape).copy()

        if self._cache_last and key is not None:
            self._last_key = key
            self._last_result = (loss_val, grad_f64.copy())

        return loss_val, grad_f64

    def __call__(self, x: Union[np.ndarray, Sequence[float]]) -> Tuple[float, np.ndarray]:
        """Return ``(loss: float, grad: ndarray[float64])`` for ``minimize(..., jac=True)``."""
        return self._eval(x)

    def fun(self, x: Union[np.ndarray, Sequence[float]]) -> float:
        """Scalar objective ``f(x)`` (shares 1-entry cache with :meth:`jac`)."""
        loss_val, _ = self._eval(x)
        return loss_val

    def jac(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Flat ``float64`` gradient ``∇f(x)`` (shares 1-entry cache with :meth:`fun`)."""
        _, grad_f64 = self._eval(x)
        return grad_f64

    def check_grad(
        self,
        x0: Union[np.ndarray, Sequence[float]],
        *,
        eps: float = 1e-3,
        max_dims: int = 32,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Verify Slang ``bwd_diff()`` gradients against central finite differences.

        Works with zero SciPy dependency. Samples up to ``max_dims`` coordinates when
        ``x0.size > max_dims`` so large grids (e.g. FDTD permittivity fields) check quickly.
        """
        x_base = np.ascontiguousarray(np.asarray(x0, dtype=np.float64)).reshape(-1)
        _, analytic = self._eval(x_base)
        n = x_base.size
        if n <= max_dims:
            indices = np.arange(n, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n, size=max_dims, replace=False))

        fd = np.empty(indices.size, dtype=np.float64)
        for k, idx in enumerate(indices):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[idx] += eps
            xm[idx] -= eps
            fp, _ = self._eval(xp)
            fm, _ = self._eval(xm)
            fd[k] = (fp - fm) / (2.0 * eps)

        an_sub = analytic[indices]
        abs_err = np.abs(an_sub - fd)
        denom = np.maximum(np.maximum(np.abs(an_sub), np.abs(fd)), 1e-8)
        rel_err = abs_err / denom
        return {
            "checked_dims": int(indices.size),
            "total_dims": int(n),
            "max_abs_err": float(abs_err.max()) if abs_err.size else 0.0,
            "max_rel_err": float(rel_err.max()) if rel_err.size else 0.0,
            "analytic": an_sub,
            "finite_diff": fd,
        }


def scipy_objective(
    value_and_grad_fn: Callable[[Array], Tuple[Any, Any]],
    *,
    shape: Optional[Tuple[int, ...]] = None,
    dtype: Any = np.float32,
    device: Optional[Device] = None,
    cache_last: bool = True,
    check_finite: bool = True,
) -> ScipyObjective:
    """Wrap a Vulkan/Slang ``value_and_grad_fn(x_gpu) -> (loss, grad)`` for ``scipy.optimize``.

    Example
    -------
    ```python
    from scipy.optimize import minimize
    import pahoe

    obj = pahoe.scipy_objective(slang_loss_and_grad, shape=(40, 40))
    res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, bounds=[(1.0, 3.5)] * x0.size)
    ```
    """
    return ScipyObjective(
        value_and_grad_fn,
        shape=shape,
        dtype=dtype,
        device=device,
        cache_last=cache_last,
        check_finite=check_finite,
    )


def minimize_slang(
    value_and_grad_fn: Callable[[Array], Tuple[Any, Any]],
    x0: Union[np.ndarray, Sequence[float]],
    *,
    method: str = "L-BFGS-B",
    bounds: Any = None,
    options: Optional[dict[str, Any]] = None,
    dtype: Any = np.float32,
    device: Optional[Device] = None,
    callback: Optional[Callable[[np.ndarray], None]] = None,
    **minimize_kwargs: Any,
) -> Any:
    """Minimize a Vulkan/Slang differentiable objective with ``scipy.optimize.minimize``.

    Lazily imports ``scipy.optimize``. Preserves N-D input shape on ``result.x_shaped``
    and attaches the underlying :class:`ScipyObjective` as ``result.objective``.
    """
    optimize = _import_scipy_optimize()
    x0_arr = np.asarray(x0, dtype=np.float64)
    obj = scipy_objective(value_and_grad_fn, shape=x0_arr.shape, dtype=dtype, device=device)
    res = optimize.minimize(
        obj,
        x0_arr.reshape(-1),
        method=method,
        jac=True,
        bounds=bounds,
        options=options,
        callback=callback,
        **minimize_kwargs,
    )
    res.x_shaped = np.asarray(res.x, dtype=np.float64).reshape(x0_arr.shape)
    res.objective = obj
    return res

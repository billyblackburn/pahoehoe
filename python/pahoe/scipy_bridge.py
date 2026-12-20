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
            "minimize_slang()/least_squares_slang() requires optional dependency 'scipy'. "
            "Install with: pip install scipy"
        ) from exc
    return optimize


def _import_scipy_integrate() -> Any:
    try:
        from scipy import integrate
    except ImportError as exc:
        raise ImportError(
            "solve_ivp_slang() requires optional dependency 'scipy'. Install with: pip install scipy"
        ) from exc
    return integrate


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


class SlangLinearOperator:
    """Zero-dependency matrix-free linear operator backed by a Vulkan/Slang ``matvec`` kernel.

    Implements the ``scipy.sparse.linalg.LinearOperator`` protocol (``shape``, ``dtype``,
    ``matvec``, ``rmatvec``, ``matmat``, ``@``). Use :func:`linear_operator` to obtain a
    native ``scipy.sparse.linalg.LinearOperator`` instance when SciPy is installed.
    """

    def __init__(
        self,
        matvec_fn: Callable[[Array], Any],
        *,
        shape: Tuple[int, int],
        rmatvec_fn: Optional[Callable[[Array], Any]] = None,
        grid_shape: Optional[Tuple[int, ...]] = None,
        rmatvec_grid_shape: Optional[Tuple[int, ...]] = None,
        dtype: Any = np.float32,
        out_dtype: Any = np.float64,
        device: Optional[Device] = None,
        symmetric: bool = False,
    ) -> None:
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"shape must be a 2-tuple of positive ints, got {shape!r}")
        self.shape: Tuple[int, int] = (int(shape[0]), int(shape[1]))
        self._matvec_fn = matvec_fn
        if symmetric and rmatvec_fn is None:
            if self.shape[0] != self.shape[1]:
                raise ValueError(f"symmetric=True requires square shape, got {self.shape}")
            self._rmatvec_fn: Optional[Callable[[Array], Any]] = matvec_fn
        else:
            self._rmatvec_fn = rmatvec_fn

        self._grid_shape = tuple(int(d) for d in grid_shape) if grid_shape is not None else (self.shape[1],)
        if int(np.prod(self._grid_shape)) != self.shape[1]:
            raise ValueError(
                f"grid_shape {self._grid_shape} (size {int(np.prod(self._grid_shape))}) "
                f"does not match operator columns {self.shape[1]}"
            )
        if rmatvec_grid_shape is not None:
            self._rmatvec_grid_shape = tuple(int(d) for d in rmatvec_grid_shape)
        elif symmetric and grid_shape is not None:
            self._rmatvec_grid_shape = self._grid_shape
        else:
            self._rmatvec_grid_shape = (self.shape[0],)
        if int(np.prod(self._rmatvec_grid_shape)) != self.shape[0]:
            raise ValueError(
                f"rmatvec_grid_shape {self._rmatvec_grid_shape} does not match operator rows {self.shape[0]}"
            )

        self._gpu_dtype = np.dtype(dtype)
        self.dtype = np.dtype(out_dtype)
        self._device = device
        self.n_matvecs: int = 0
        self.n_rmatvecs: int = 0
        self.total_ms: float = 0.0

    def _resolve_device(self) -> Device:
        if self._device is None:
            self._device = default_device()
        return self._device

    def reset_stats(self) -> None:
        self.n_matvecs = 0
        self.n_rmatvecs = 0
        self.total_ms = 0.0

    def _apply(
        self,
        fn: Callable[[Array], Any],
        x: Union[np.ndarray, Sequence[float]],
        in_shape: Tuple[int, ...],
        out_size: int,
    ) -> np.ndarray:
        arr = np.asarray(x)
        was_col = arr.ndim == 2 and arr.shape[1] == 1
        flat = np.ascontiguousarray(arr.reshape(-1), dtype=self._gpu_dtype)
        expected_in = int(np.prod(in_shape))
        if flat.size != expected_in:
            raise ValueError(f"Vector size {flat.size} does not match expected size {expected_in}")

        x_gpu = asarray(flat.reshape(in_shape), dtype=self._gpu_dtype, device=self._resolve_device())
        t0 = time.perf_counter()
        raw = fn(x_gpu)
        y = raw.to_numpy() if isinstance(raw, Array) else np.asarray(raw)
        self.total_ms += (time.perf_counter() - t0) * 1000.0

        if y.size != out_size:
            raise ValueError(f"Operator output size {y.size} does not match expected size {out_size}")
        out = np.ascontiguousarray(y.reshape(-1), dtype=self.dtype)
        return out.reshape(out_size, 1) if was_col else out

    def matvec(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Compute ``A @ x`` on the Vulkan GPU."""
        out = self._apply(self._matvec_fn, x, self._grid_shape, self.shape[0])
        self.n_matvecs += 1
        return out

    def rmatvec(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Compute ``A^T @ x`` on the Vulkan GPU."""
        if self._rmatvec_fn is None:
            raise NotImplementedError(
                "rmatvec is not configured on this linear_operator(); pass rmatvec_fn=... or symmetric=True"
            )
        out = self._apply(self._rmatvec_fn, x, self._rmatvec_grid_shape, self.shape[1])
        self.n_rmatvecs += 1
        return out

    def matmat(self, X: np.ndarray) -> np.ndarray:
        """Compute ``A @ X`` column-by-column for a 2-D matrix ``X``."""
        mat = np.asarray(X)
        if mat.ndim == 1:
            return self.matvec(mat)
        if mat.ndim != 2 or mat.shape[0] != self.shape[1]:
            raise ValueError(f"Expected 2-D array with {self.shape[1]} rows, got shape {mat.shape}")
        cols = [self.matvec(mat[:, j]) for j in range(mat.shape[1])]
        return np.column_stack(cols) if cols else np.empty((self.shape[0], 0), dtype=self.dtype)

    def __matmul__(self, other: Any) -> np.ndarray:
        arr = np.asarray(other)
        return self.matmat(arr) if arr.ndim == 2 else self.matvec(arr)


def linear_operator(
    matvec_fn: Callable[[Array], Any],
    *,
    shape: Tuple[int, int],
    rmatvec_fn: Optional[Callable[[Array], Any]] = None,
    grid_shape: Optional[Tuple[int, ...]] = None,
    rmatvec_grid_shape: Optional[Tuple[int, ...]] = None,
    dtype: Any = np.float32,
    out_dtype: Any = np.float64,
    device: Optional[Device] = None,
    symmetric: bool = False,
    as_scipy: bool = True,
) -> Any:
    """Wrap a matrix-free Vulkan/Slang ``matvec_fn(v_gpu)`` as a ``scipy.sparse.linalg.LinearOperator``.

    Plugs directly into ``scipy.sparse.linalg.cg``, ``gmres``, ``bicgstab``, ``lsqr``,
    ``eigsh``, and ``svds`` with zero dense matrix assembly. When SciPy is not installed
    (or ``as_scipy=False``), returns a zero-dependency :class:`SlangLinearOperator`.

    Example
    -------
    ```python
    from scipy.sparse.linalg import cg
    import pahoe

    A = pahoe.linear_operator(poisson_stencil, shape=(N, N), grid_shape=(H, W), symmetric=True)
    u, info = cg(A, b, rtol=1e-5)
    ```
    """
    core = SlangLinearOperator(
        matvec_fn,
        shape=shape,
        rmatvec_fn=rmatvec_fn,
        grid_shape=grid_shape,
        rmatvec_grid_shape=rmatvec_grid_shape,
        dtype=dtype,
        out_dtype=out_dtype,
        device=device,
        symmetric=symmetric,
    )
    if not as_scipy:
        return core

    try:
        from scipy.sparse.linalg import LinearOperator as _ScipyLinearOperator
    except ImportError:
        return core

    class _PahoeScipyLinearOperator(_ScipyLinearOperator):
        def __init__(self, inner: SlangLinearOperator) -> None:
            super().__init__(dtype=inner.dtype, shape=inner.shape)
            self._inner = inner

        def _matvec(self, x: np.ndarray) -> np.ndarray:
            return self._inner.matvec(x)

        def _rmatvec(self, x: np.ndarray) -> np.ndarray:
            return self._inner.rmatvec(x)

        @property
        def n_matvecs(self) -> int:
            return self._inner.n_matvecs

        @property
        def n_rmatvecs(self) -> int:
            return self._inner.n_rmatvecs

        @property
        def total_ms(self) -> float:
            return self._inner.total_ms

        def reset_stats(self) -> None:
            self._inner.reset_stats()

    return _PahoeScipyLinearOperator(core)


class SlangOdeRhs:
    """Zero-dependency ODE/PDE right-hand-side wrapper ``dy/dt = f(t, y)`` for ``scipy.integrate.solve_ivp``.

    Converts SciPy's flat ``float64`` state vector to an N-D Vulkan :class:`Array`, calls
    a user Slang kernel, and returns a contiguous 1-D ``float64`` derivative vector.
    """

    def __init__(
        self,
        rhs_fn: Callable[[float, Array], Any],
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Any = np.float32,
        out_dtype: Any = np.float64,
        device: Optional[Device] = None,
        check_finite: bool = True,
    ) -> None:
        self._rhs_fn = rhs_fn
        self._shape = tuple(int(d) for d in shape) if shape is not None else None
        self._gpu_dtype = np.dtype(dtype)
        self.dtype = np.dtype(out_dtype)
        self._device = device
        self._check_finite = bool(check_finite)
        self.n_evals: int = 0
        self.total_ms: float = 0.0
        self.last_t: Optional[float] = None

    def _resolve_device(self) -> Device:
        if self._device is None:
            self._device = default_device()
        return self._device

    def reset_stats(self) -> None:
        """Clear recorded evaluation count, timing, and last timestamp."""
        self.n_evals = 0
        self.total_ms = 0.0
        self.last_t = None

    def __call__(self, t: float, y: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Evaluate ``dy/dt = f(t, y)`` on the Vulkan GPU and return a 1-D ``float64`` array."""
        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
        flat = y_arr.reshape(-1)
        target_shape = self._shape if self._shape is not None else y_arr.shape
        expected_size = int(np.prod(target_shape)) if target_shape else 1
        if flat.size != expected_size:
            raise ValueError(
                f"State size {flat.size} does not match configured shape {target_shape} (size {expected_size})"
            )

        y_gpu = asarray(
            flat.astype(self._gpu_dtype, copy=False).reshape(target_shape),
            dtype=self._gpu_dtype,
            device=self._resolve_device(),
        )
        t_val = float(t)
        t0 = time.perf_counter()
        raw = self._rhs_fn(t_val, y_gpu)
        dydt_arr = raw.to_numpy() if isinstance(raw, Array) else np.asarray(raw)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if dydt_arr.size != flat.size:
            raise ValueError(
                f"RHS output size {dydt_arr.size} (shape {dydt_arr.shape}) does not match state size {flat.size}"
            )
        dydt = np.ascontiguousarray(dydt_arr.reshape(-1), dtype=self.dtype)
        if self._check_finite and not np.all(np.isfinite(dydt)):
            raise FloatingPointError(
                f"Non-finite dy/dt returned by Slang ODE RHS at t={t_val} (eval #{self.n_evals + 1})"
            )

        self.n_evals += 1
        self.total_ms += dt_ms
        self.last_t = t_val
        return dydt


def ode_rhs(
    rhs_fn: Callable[[float, Array], Any],
    *,
    shape: Optional[Tuple[int, ...]] = None,
    dtype: Any = np.float32,
    out_dtype: Any = np.float64,
    device: Optional[Device] = None,
    check_finite: bool = True,
) -> SlangOdeRhs:
    """Wrap a Vulkan/Slang ``rhs_fn(t, y_gpu) -> dy_dt`` for ``scipy.integrate.solve_ivp``.

    Example
    -------
    ```python
    from scipy.integrate import solve_ivp
    import pahoe

    rhs = pahoe.ode_rhs(heat_rhs, shape=(H, W))
    sol = solve_ivp(rhs, (0.0, 2.0), u0.ravel(), method="RK45", rtol=1e-4, atol=1e-6)
    ```
    """
    return SlangOdeRhs(
        rhs_fn,
        shape=shape,
        dtype=dtype,
        out_dtype=out_dtype,
        device=device,
        check_finite=check_finite,
    )


def solve_ivp_slang(
    rhs_fn: Callable[[float, Array], Any],
    t_span: Tuple[float, float],
    y0: Union[np.ndarray, Sequence[float]],
    *,
    method: str = "RK45",
    t_eval: Any = None,
    dtype: Any = np.float32,
    device: Optional[Device] = None,
    **solve_ivp_kwargs: Any,
) -> Any:
    """Integrate a Vulkan/Slang ODE/PDE ``dy/dt = f(t, y)`` with ``scipy.integrate.solve_ivp``.

    Lazily imports ``scipy.integrate``. Attaches ``res.y_shaped`` with shape
    ``(*y0.shape, len(res.t))`` and the underlying :class:`SlangOdeRhs` as ``res.rhs``.
    """
    integrate = _import_scipy_integrate()
    y0_arr = np.asarray(y0, dtype=np.float64)
    rhs = ode_rhs(rhs_fn, shape=y0_arr.shape, dtype=dtype, device=device)
    res = integrate.solve_ivp(
        rhs,
        t_span,
        y0_arr.reshape(-1),
        method=method,
        t_eval=t_eval,
        **solve_ivp_kwargs,
    )
    res.y_shaped = np.asarray(res.y, dtype=np.float64).reshape(*y0_arr.shape, res.y.shape[1])
    res.rhs = rhs
    return res


class SlangResiduals:
    """Zero-dependency residual + Jacobian wrapper for ``scipy.optimize.least_squares``.

    Wraps a Vulkan/Slang ``res_and_jac_fn(x_gpu) -> (residuals, jacobian)`` callable,
    handling 1-D ``float64`` (SciPy) <-> N-D ``float32``/``float64`` (Vulkan) conversion
    and sharing a 1-entry cache between ``fun(x)`` and ``jac(x)``.
    """

    def __init__(
        self,
        res_and_jac_fn: Callable[[Array], Tuple[Any, Any]],
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Any = np.float32,
        out_dtype: Any = np.float64,
        device: Optional[Device] = None,
        cache_last: bool = True,
        check_finite: bool = True,
    ) -> None:
        self._fn = res_and_jac_fn
        self._shape = tuple(int(d) for d in shape) if shape is not None else None
        self._gpu_dtype = np.dtype(dtype)
        self.dtype = np.dtype(out_dtype)
        self._device = device
        self._cache_last = bool(cache_last)
        self._check_finite = bool(check_finite)

        self.n_evals: int = 0
        self.total_ms: float = 0.0
        self.cost_history: List[float] = []
        self.best_cost: float = float("inf")
        self.best_x: Optional[np.ndarray] = None

        self._last_key: Optional[bytes] = None
        self._last_result: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _resolve_device(self) -> Device:
        if self._device is None:
            self._device = default_device()
        return self._device

    def reset_stats(self) -> None:
        """Clear recorded evaluation counts, timing, cost history, and cache."""
        self.n_evals = 0
        self.total_ms = 0.0
        self.cost_history.clear()
        self.best_cost = float("inf")
        self.best_x = None
        self._last_key = None
        self._last_result = None

    def _eval(self, x: Union[np.ndarray, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
        x_f64 = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        flat_f64 = x_f64.reshape(-1)
        n = flat_f64.size

        if self._cache_last:
            key = flat_f64.tobytes()
            if self._last_key == key and self._last_result is not None:
                return self._last_result[0].copy(), self._last_result[1].copy()
        else:
            key = None

        target_shape = self._shape if self._shape is not None else x_f64.shape
        expected_size = int(np.prod(target_shape)) if target_shape else 1
        if n != expected_size:
            raise ValueError(
                f"Input size {n} does not match configured shape {target_shape} (size {expected_size})"
            )

        x_gpu = asarray(
            flat_f64.astype(self._gpu_dtype, copy=False).reshape(target_shape),
            dtype=self._gpu_dtype,
            device=self._resolve_device(),
        )

        t0 = time.perf_counter()
        raw = self._fn(x_gpu)
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise TypeError(
                "scipy_residuals() expects res_and_jac_fn(x_gpu) to return a (residuals, jacobian) 2-tuple"
            )
        r_raw, j_raw = raw
        r_arr = r_raw.to_numpy() if isinstance(r_raw, Array) else np.asarray(r_raw)
        j_arr = j_raw.to_numpy() if isinstance(j_raw, Array) else np.asarray(j_raw)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        r = np.ascontiguousarray(r_arr.reshape(-1), dtype=self.dtype)
        m = r.size
        j = np.ascontiguousarray(j_arr, dtype=self.dtype)
        if j.shape != (m, n):
            raise ValueError(f"Jacobian shape {j.shape} does not match expected shape ({m}, {n})")

        if self._check_finite and (not np.all(np.isfinite(r)) or not np.all(np.isfinite(j))):
            raise FloatingPointError(
                f"Non-finite residuals or Jacobian returned by Slang objective at eval #{self.n_evals + 1}"
            )

        cost = 0.5 * float(np.dot(r, r))
        self.n_evals += 1
        self.total_ms += dt_ms
        self.cost_history.append(cost)
        if cost < self.best_cost:
            self.best_cost = cost
            self.best_x = flat_f64.reshape(target_shape).copy()

        if self._cache_last and key is not None:
            self._last_key = key
            self._last_result = (r.copy(), j.copy())

        return r, j

    def __call__(self, x: Union[np.ndarray, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(residuals: (m,), jacobian: (m, n))`` as contiguous ``float64`` arrays."""
        return self._eval(x)

    def fun(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Residual vector ``r(x)`` with shape ``(m,)`` (shares 1-entry cache with :meth:`jac`)."""
        r, _ = self._eval(x)
        return r

    def jac(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Jacobian matrix ``J(x)`` with shape ``(m, n)`` (shares 1-entry cache with :meth:`fun`)."""
        _, j = self._eval(x)
        return j

    def check_jac(
        self,
        x0: Union[np.ndarray, Sequence[float]],
        *,
        eps: float = 1e-3,
        max_dims: int = 32,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Verify Slang Jacobian columns against central finite differences (zero SciPy dep)."""
        x_base = np.ascontiguousarray(np.asarray(x0, dtype=np.float64)).reshape(-1)
        _, analytic = self._eval(x_base)
        n = x_base.size
        if n <= max_dims:
            indices = np.arange(n, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n, size=max_dims, replace=False))

        fd = np.empty((analytic.shape[0], indices.size), dtype=np.float64)
        for k, idx in enumerate(indices):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[idx] += eps
            xm[idx] -= eps
            rp, _ = self._eval(xp)
            rm, _ = self._eval(xm)
            fd[:, k] = (rp - rm) / (2.0 * eps)

        an_sub = analytic[:, indices]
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


def scipy_residuals(
    res_and_jac_fn: Callable[[Array], Tuple[Any, Any]],
    *,
    shape: Optional[Tuple[int, ...]] = None,
    dtype: Any = np.float32,
    out_dtype: Any = np.float64,
    device: Optional[Device] = None,
    cache_last: bool = True,
    check_finite: bool = True,
) -> SlangResiduals:
    """Wrap a Vulkan/Slang ``res_and_jac_fn(x_gpu) -> (r, J)`` for ``scipy.optimize.least_squares``.

    Example
    -------
    ```python
    from scipy.optimize import least_squares
    import pahoe

    obj = pahoe.scipy_residuals(exp_res_and_jac, shape=x0.shape)
    res = least_squares(obj.fun, x0.ravel(), jac=obj.jac, method="trf")
    ```
    """
    return SlangResiduals(
        res_and_jac_fn,
        shape=shape,
        dtype=dtype,
        out_dtype=out_dtype,
        device=device,
        cache_last=cache_last,
        check_finite=check_finite,
    )


def least_squares_slang(
    res_and_jac_fn: Callable[[Array], Tuple[Any, Any]],
    x0: Union[np.ndarray, Sequence[float]],
    *,
    method: str = "trf",
    bounds: Any = (-np.inf, np.inf),
    dtype: Any = np.float32,
    device: Optional[Device] = None,
    **lsq_kwargs: Any,
) -> Any:
    """Solve nonlinear least squares on a Vulkan/Slang model via ``scipy.optimize.least_squares``.

    Lazily imports ``scipy.optimize``. Preserves N-D input shape on ``result.x_shaped``
    and attaches the underlying :class:`SlangResiduals` as ``result.residuals``.
    """
    optimize = _import_scipy_optimize()
    x0_arr = np.asarray(x0, dtype=np.float64)
    obj = scipy_residuals(res_and_jac_fn, shape=x0_arr.shape, dtype=dtype, device=device)
    res = optimize.least_squares(
        obj.fun,
        x0_arr.reshape(-1),
        jac=obj.jac,
        method=method,
        bounds=bounds,
        **lsq_kwargs,
    )
    res.x_shaped = np.asarray(res.x, dtype=np.float64).reshape(x0_arr.shape)
    res.residuals = obj
    return res

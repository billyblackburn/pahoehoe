"""GPU-accelerated CSR sparse matrices and native Krylov iterative solvers.

Supports ``float32`` and capability-gated ``float64`` with zero required
dependencies beyond NumPy.
"""

from __future__ import annotations

import builtins
import math
import struct
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from .array import (
    Array,
    _alloc_out,
    _as_gpu,
    _peer_device,
    _require_float64,
    asarray,
    copy,
    cumsum,
    default_device,
    diagonal,
    float32,
    float64,
    int32,
    matmul,
    stack,
    where,
    zeros,
    zeros_like,
)
from .array import sum as gpu_sum
from .runtime import Device

_SPMV_GROUP_AVG_NNZ = 12.0


def _pack_csr_pc(nrows: int, ncols: int, nrhs: int = 0, nnz: int = 0, flags: int = 0) -> bytes:
    return struct.pack("<8I", int(nrows), int(ncols), int(nrhs), int(nnz), int(flags), 0, 0, 0)


def _csr_shader(dt: np.dtype) -> Tuple[str, str]:
    if dt == float64:
        return "sparse/csr_f64.slang", "_f64"
    return "sparse/csr.slang", "_f32"


def _dot_gpu(x: Array, y: Array) -> float:
    return float(gpu_sum(x * y).to_numpy())


def _norm2_gpu(x: Array) -> float:
    return math.sqrt(builtins.max(0.0, _dot_gpu(x, x)))


class CSRMatrix:
    """GPU-resident Compressed Sparse Row (CSR) matrix (``float32`` or ``float64``)."""

    def __init__(
        self,
        data: Any,
        indices: Any,
        indptr: Any,
        shape: Tuple[int, int],
        *,
        device: Optional[Device] = None,
    ):
        if len(shape) != 2:
            raise ValueError(f"CSRMatrix shape must be 2D (got {shape})")
        nrows, ncols = int(shape[0]), int(shape[1])
        if nrows < 0 or ncols < 0:
            raise ValueError(f"CSRMatrix shape dimensions must be non-negative (got {shape})")

        dev = device or (data.device if isinstance(data, Array) else default_device())
        d_arr = _as_gpu(data, device=dev)
        i_arr = _as_gpu(indices, device=dev)
        p_arr = _as_gpu(indptr, device=dev)

        if d_arr.ndim != 1 or i_arr.ndim != 1 or p_arr.ndim != 1:
            raise ValueError("data, indices, and indptr must all be 1D arrays")
        if p_arr.shape[0] != nrows + 1:
            raise ValueError(f"indptr length must equal nrows + 1 ({nrows + 1}), got {p_arr.shape[0]}")
        if d_arr.shape[0] != i_arr.shape[0]:
            raise ValueError(f"data and indices must have equal length ({d_arr.shape[0]} vs {i_arr.shape[0]})")

        if d_arr.dtype == float64:
            _require_float64(dev, "float64 CSRMatrix")
        elif d_arr.dtype != float32:
            d_arr = d_arr.astype(float32)

        if i_arr.dtype != int32:
            i_arr = i_arr.astype(int32)
        if p_arr.dtype != int32:
            p_arr = p_arr.astype(int32)

        self.data: Array = d_arr.contiguous()
        self.indices: Array = i_arr.contiguous()
        self.indptr: Array = p_arr.contiguous()
        self.shape: Tuple[int, int] = (nrows, ncols)
        self.dtype: np.dtype = d_arr.dtype
        self.device: Device = dev
        self.nnz: int = int(d_arr.shape[0])
        self.ndim: int = 2

    @classmethod
    def from_scipy(
        cls,
        sp_mat: Any,
        *,
        dtype: Optional[Any] = None,
        device: Optional[Device] = None,
    ) -> "CSRMatrix":
        csr = sp_mat.tocsr() if hasattr(sp_mat, "tocsr") else sp_mat
        dt = np.dtype(dtype) if dtype is not None else (float64 if np.dtype(csr.data.dtype) == float64 else float32)
        dev = device or default_device()
        if dt == float64:
            _require_float64(dev, "float64 CSRMatrix")
        return cls(
            asarray(np.asarray(csr.data, dtype=dt), dtype=dt, device=dev),
            asarray(np.asarray(csr.indices, dtype=np.int32), dtype=int32, device=dev),
            asarray(np.asarray(csr.indptr, dtype=np.int32), dtype=int32, device=dev),
            (int(csr.shape[0]), int(csr.shape[1])),
            device=dev,
        )

    @classmethod
    def from_coo(
        cls,
        data: Any,
        row: Any,
        col: Any,
        shape: Tuple[int, int],
        *,
        dtype: Optional[Any] = None,
        device: Optional[Device] = None,
    ) -> "CSRMatrix":
        nrows, ncols = int(shape[0]), int(shape[1])
        d_np = data.to_numpy() if isinstance(data, Array) else np.asarray(data)
        r_np = (row.to_numpy() if isinstance(row, Array) else np.asarray(row)).astype(np.int64, copy=False)
        c_np = (col.to_numpy() if isinstance(col, Array) else np.asarray(col)).astype(np.int64, copy=False)
        if d_np.shape != r_np.shape or d_np.shape != c_np.shape or d_np.ndim != 1:
            raise ValueError("data, row, and col must be 1D arrays of equal length")
        dt = np.dtype(dtype) if dtype is not None else (float64 if d_np.dtype == float64 else float32)
        d_np = d_np.astype(dt, copy=False)
        dev = device or default_device()
        if dt == float64:
            _require_float64(dev, "float64 CSRMatrix")

        if d_np.size == 0:
            return cls(
                zeros((0,), dtype=dt, device=dev),
                zeros((0,), dtype=int32, device=dev),
                zeros((nrows + 1,), dtype=int32, device=dev),
                (nrows, ncols),
                device=dev,
            )

        if np.any(r_np < 0) or np.any(r_np >= nrows) or np.any(c_np < 0) or np.any(c_np >= ncols):
            raise ValueError("COO indices out of bounds for shape")

        # Sort by (row, col) and sum duplicate entries canonically.
        keys = r_np * ncols + c_np
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        d_s = d_np[order]
        r_s = r_np[order]
        c_s = c_np[order]

        is_new = np.empty(keys_s.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = keys_s[1:] != keys_s[:-1]
        starts = np.flatnonzero(is_new)
        uniq_data = np.add.reduceat(d_s, starts).astype(dt, copy=False)
        uniq_row = r_s[starts]
        uniq_col = c_s[starts].astype(np.int32, copy=False)

        indptr = np.zeros(nrows + 1, dtype=np.int32)
        np.add.at(indptr[1:], uniq_row, 1)
        np.cumsum(indptr, out=indptr)
        return cls(
            asarray(uniq_data, dtype=dt, device=dev),
            asarray(uniq_col, dtype=int32, device=dev),
            asarray(indptr, dtype=int32, device=dev),
            (nrows, ncols),
            device=dev,
        )

    @classmethod
    def from_dense(cls, arr: Any, *, device: Optional[Device] = None) -> "CSRMatrix":
        dev = device or (arr.device if isinstance(arr, Array) else default_device())
        a_np = arr.to_numpy() if isinstance(arr, Array) else np.asarray(arr)
        if a_np.ndim != 2:
            raise ValueError(f"from_dense requires a 2D array (got shape {a_np.shape})")
        dt = float64 if a_np.dtype == float64 else float32
        rows, cols = np.nonzero(a_np)
        return cls.from_coo(a_np[rows, cols], rows, cols, a_np.shape, dtype=dt, device=dev)

    def to_scipy(self) -> Any:
        import scipy.sparse as _sp

        return _sp.csr_matrix(
            (self.data.to_numpy(), self.indices.to_numpy(), self.indptr.to_numpy()),
            shape=self.shape,
        )

    def toarray(self) -> Array:
        nrows, ncols = self.shape
        out = zeros((nrows, ncols), dtype=self.dtype, device=self.device)
        if nrows > 0 and ncols > 0 and self.nnz > 0:
            shader, suffix = _csr_shader(self.dtype)
            kern = self.device.cached_kernel(shader, entry=f"csr_to_dense{suffix}", num_buffers=7, push_bytes=32)
            kern.dispatch(
                [
                    self.data.buffer,
                    self.indices.buffer,
                    self.indptr.buffer,
                    self.indptr.buffer,
                    out.buffer,
                    out.buffer,
                    out.buffer,
                ],
                ((nrows + 255) // 256, 1, 1),
                push=_pack_csr_pc(nrows, ncols, 0, self.nnz),
            )
        return out

    todense = toarray

    def diagonal(self) -> Array:
        nrows, ncols = self.shape
        dlen = builtins.min(nrows, ncols)
        out_buf = _alloc_out(self.device, (dlen,), self.dtype)
        if dlen > 0:
            shader, suffix = _csr_shader(self.dtype)
            kern = self.device.cached_kernel(shader, entry=f"csr_diag{suffix}", num_buffers=7, push_bytes=32)
            kern.dispatch(
                [
                    self.data.buffer,
                    self.indices.buffer,
                    self.indptr.buffer,
                    self.indptr.buffer,
                    out_buf,
                    out_buf,
                    out_buf,
                ],
                ((dlen + 255) // 256, 1, 1),
                push=_pack_csr_pc(nrows, ncols, 0, self.nnz),
            )
        return Array(out_buf, (dlen,), dtype=self.dtype)

    def transpose(self) -> "CSRMatrix":
        nrows, ncols = self.shape
        dev = self.device
        if self.nnz == 0:
            return CSRMatrix(
                zeros((0,), dtype=self.dtype, device=dev),
                zeros((0,), dtype=int32, device=dev),
                zeros((ncols + 1,), dtype=int32, device=dev),
                (ncols, nrows),
                device=dev,
            )
        col_counts = zeros((ncols,), dtype=int32, device=dev)
        k_cnt = dev.cached_kernel("sparse/csr.slang", entry="csr_transpose_count", num_buffers=7, push_bytes=32)
        k_cnt.dispatch(
            [
                self.indices.buffer,
                self.indices.buffer,
                self.indptr.buffer,
                self.indptr.buffer,
                col_counts.buffer,
                col_counts.buffer,
                col_counts.buffer,
            ],
            ((self.nnz + 255) // 256, 1, 1),
            push=_pack_csr_pc(nrows, ncols, 0, self.nnz),
        )
        out_indptr = cumsum(col_counts, include_initial=True)
        cursor = copy(out_indptr[:ncols])
        out_data_buf = _alloc_out(dev, (self.nnz,), self.dtype)
        out_idx_buf = _alloc_out(dev, (self.nnz,), int32)
        shader, suffix = _csr_shader(self.dtype)
        k_scat = dev.cached_kernel(shader, entry=f"csr_transpose_scatter{suffix}", num_buffers=7, push_bytes=32)
        k_scat.dispatch(
            [
                self.data.buffer,
                self.indices.buffer,
                self.indptr.buffer,
                self.indptr.buffer,
                out_data_buf,
                out_idx_buf,
                cursor.buffer,
            ],
            ((nrows + 255) // 256, 1, 1),
            push=_pack_csr_pc(nrows, ncols, 0, self.nnz),
        )
        return CSRMatrix(
            Array(out_data_buf, (self.nnz,), dtype=self.dtype),
            Array(out_idx_buf, (self.nnz,), dtype=int32),
            out_indptr,
            (ncols, nrows),
            device=dev,
        )

    @property
    def T(self) -> "CSRMatrix":
        return self.transpose()

    def _matvec_impl(self, x: Any, *, mode: str = "auto") -> Array:
        nrows, ncols = self.shape
        x_arr = _as_gpu(x, device=self.device)
        if x_arr.ndim != 1 or x_arr.shape[0] != ncols:
            raise ValueError(f"matvec shape mismatch: A={self.shape}, x={x_arr.shape}")
        work_dt = float64 if (self.dtype == float64 or x_arr.dtype == float64) else float32
        if work_dt == float64:
            _require_float64(self.device, "float64 CSR matvec")
        a_data = (self.data if self.data.dtype == work_dt else self.data.astype(work_dt)).contiguous()
        x_vec = (x_arr if x_arr.dtype == work_dt else x_arr.astype(work_dt)).contiguous()
        out_buf = _alloc_out(self.device, (nrows,), work_dt)
        if nrows > 0:
            shader, suffix = _csr_shader(work_dt)
            use_group = (mode == "group") or (mode == "auto" and (self.nnz / nrows) >= _SPMV_GROUP_AVG_NNZ)
            if use_group:
                entry = f"csr_spmv_group{suffix}"
                grid = ((nrows + 15) // 16, 1, 1)
            else:
                entry = f"csr_spmv_scalar{suffix}"
                grid = ((nrows + 255) // 256, 1, 1)
            kern = self.device.cached_kernel(shader, entry=entry, num_buffers=7, push_bytes=32)
            kern.dispatch(
                [a_data.buffer, self.indices.buffer, self.indptr.buffer, x_vec.buffer, out_buf, out_buf, out_buf],
                grid,
                push=_pack_csr_pc(nrows, ncols, 1, self.nnz),
            )
        return Array(out_buf, (nrows,), dtype=work_dt)

    def matvec(self, x: Any) -> Array:
        return self._matvec_impl(x, mode="auto")

    def rmatvec(self, x: Any) -> Array:
        return self.transpose().matvec(x)

    def matmat(self, B: Any) -> Array:
        nrows, ncols = self.shape
        b_arr = _as_gpu(B, device=self.device)
        if b_arr.ndim != 2 or b_arr.shape[0] != ncols:
            raise ValueError(f"matmat shape mismatch: A={self.shape}, B={b_arr.shape}")
        nrhs = b_arr.shape[1]
        work_dt = float64 if (self.dtype == float64 or b_arr.dtype == float64) else float32
        if work_dt == float64:
            _require_float64(self.device, "float64 CSR matmat")
        a_data = (self.data if self.data.dtype == work_dt else self.data.astype(work_dt)).contiguous()
        b_mat = (b_arr if b_arr.dtype == work_dt else b_arr.astype(work_dt)).contiguous()
        out_buf = _alloc_out(self.device, (nrows, nrhs), work_dt)
        if nrows > 0 and nrhs > 0:
            shader, suffix = _csr_shader(work_dt)
            kern = self.device.cached_kernel(shader, entry=f"csr_spmm{suffix}", num_buffers=7, push_bytes=32)
            kern.dispatch(
                [a_data.buffer, self.indices.buffer, self.indptr.buffer, b_mat.buffer, out_buf, out_buf, out_buf],
                ((nrhs + 15) // 16, (nrows + 15) // 16, 1),
                push=_pack_csr_pc(nrows, ncols, nrhs, self.nnz),
            )
        return Array(out_buf, (nrows, nrhs), dtype=work_dt)

    def __matmul__(self, other: Any) -> Array:
        arr = _as_gpu(other, device=self.device)
        if arr.ndim == 1:
            return self.matvec(arr)
        if arr.ndim == 2:
            return self.matmat(arr)
        raise ValueError(f"CSRMatrix @ expects 1D or 2D RHS (got shape {arr.shape})")

    def as_linear_operator(self) -> Any:
        from .scipy_bridge import linear_operator

        return linear_operator(
            self.shape,
            self.matvec,
            rmatvec_fn=self.rmatvec,
            dtype=self.dtype,
            device=self.device,
        )


# ---------------------------------------------------------------------------
# Operator / preconditioner helpers for iterative solvers
# ---------------------------------------------------------------------------

def _resolve_operator(A: Any, dev: Device) -> Tuple[Tuple[int, int], Callable[[Array], Array], np.dtype]:
    if isinstance(A, CSRMatrix):
        return A.shape, A.matvec, A.dtype
    if isinstance(A, Array):
        if A.ndim != 2:
            raise ValueError(f"Operator must be 2D (got shape {A.shape})")
        return A.shape, lambda v: matmul(A, v), A.dtype
    if hasattr(A, "matvec") and hasattr(A, "shape"):
        dt = float64 if getattr(A, "dtype", float32) == float64 else float32
        return (int(A.shape[0]), int(A.shape[1])), lambda v: _as_gpu(A.matvec(v), device=dev), dt
    arr = _as_gpu(A, device=dev)
    if arr.ndim != 2:
        raise ValueError(f"Operator must be 2D (got shape {arr.shape})")
    return arr.shape, lambda v: matmul(arr, v), arr.dtype


def _resolve_preconditioner(A: Any, M: Any, dt: np.dtype, dev: Device) -> Callable[[Array], Array]:
    if M is None:
        return lambda v: v
    if isinstance(M, str):
        if M.lower() != "jacobi":
            raise ValueError(f"Unknown preconditioner {M!r}; expected None, 'jacobi', or a callable/operator")
        if isinstance(A, CSRMatrix):
            d = A.diagonal()
        elif isinstance(A, Array):
            d = diagonal(A)
        else:
            d = diagonal(_as_gpu(A, device=dev))
        d = d if d.dtype == dt else d.astype(dt)
        inv_d = where(d != 0.0, 1.0 / where(d != 0.0, d, 1.0), 1.0)
        return lambda v: v * inv_d
    if hasattr(M, "matvec"):
        return lambda v: _as_gpu(M.matvec(v), device=dev)
    if callable(M):
        return lambda v: _as_gpu(M(v), device=dev)
    raise TypeError(f"Unsupported preconditioner type: {type(M).__name__}")


def _prep_solver_inputs(
    A: Any,
    b: Any,
    x0: Any,
    M: Any,
) -> Tuple[Device, int, np.dtype, Callable[[Array], Array], Callable[[Array], Array], Array, Array]:
    if isinstance(A, CSRMatrix):
        dev = A.device
    elif isinstance(A, Array):
        dev = A.device
    elif isinstance(b, Array):
        dev = b.device
    else:
        dev = _peer_device(b)
    shape, matvec, a_dt = _resolve_operator(A, dev)
    if shape[0] != shape[1]:
        raise ValueError(f"Linear solver requires a square operator (got {shape})")
    n = shape[0]
    b_arr = _as_gpu(b, device=dev)
    if b_arr.ndim != 1 or b_arr.shape[0] != n:
        raise ValueError(f"RHS shape mismatch: A={shape}, b={b_arr.shape}")
    dt = float64 if (a_dt == float64 or b_arr.dtype == float64 or (isinstance(x0, Array) and x0.dtype == float64)) else float32
    if dt == float64:
        _require_float64(dev, "float64 iterative solver")
    b_vec = b_arr if b_arr.dtype == dt else b_arr.astype(dt)
    if x0 is None:
        x_vec = zeros((n,), dtype=dt, device=dev)
    else:
        x_arr = _as_gpu(x0, device=dev)
        if x_arr.shape != (n,):
            raise ValueError(f"x0 shape mismatch: expected ({n},), got {x_arr.shape}")
        x_vec = copy(x_arr) if x_arr.dtype == dt else x_arr.astype(dt)
    psolve = _resolve_preconditioner(A, M, dt, dev)
    return dev, n, dt, matvec, psolve, b_vec, x_vec


# ---------------------------------------------------------------------------
# Native GPU iterative solvers: cg, bicgstab, gmres, eigsh
# ---------------------------------------------------------------------------

def cg(
    A: Any,
    b: Any,
    x0: Any = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
    M: Any = None,
) -> Tuple[Array, int]:
    """Preconditioned Conjugate Gradient solver keeping Krylov vectors on GPU."""
    _, n, _, matvec, psolve, b_vec, x = _prep_solver_inputs(A, b, x0, M)
    if n == 0:
        return x, 0
    b_norm = _norm2_gpu(b_vec)
    tol = builtins.max(float(rtol) * b_norm, float(atol))
    if b_norm == 0.0:
        return zeros_like(b_vec), 0
    iters = int(maxiter) if maxiter is not None else builtins.max(10 * n, 1)

    r = b_vec - matvec(x)
    if _norm2_gpu(r) <= tol:
        return x, 0
    z = psolve(r)
    p = z
    rz_old = _dot_gpu(r, z)

    for k in range(1, iters + 1):
        ap = matvec(p)
        denom = _dot_gpu(p, ap)
        if denom == 0.0 or not math.isfinite(denom):
            return x, k
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        if _norm2_gpu(r) <= tol:
            return x, 0
        z = psolve(r)
        rz_new = _dot_gpu(r, z)
        if rz_old == 0.0 or not math.isfinite(rz_new):
            return x, k
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
    return x, iters


def bicgstab(
    A: Any,
    b: Any,
    x0: Any = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
    M: Any = None,
) -> Tuple[Array, int]:
    """Preconditioned BiCGSTAB solver keeping Krylov vectors on GPU."""
    _, n, _, matvec, psolve, b_vec, x = _prep_solver_inputs(A, b, x0, M)
    if n == 0:
        return x, 0
    b_norm = _norm2_gpu(b_vec)
    tol = builtins.max(float(rtol) * b_norm, float(atol))
    if b_norm == 0.0:
        return zeros_like(b_vec), 0
    iters = int(maxiter) if maxiter is not None else builtins.max(10 * n, 1)

    r = b_vec - matvec(x)
    if _norm2_gpu(r) <= tol:
        return x, 0
    r_hat = copy(r)
    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    v = zeros_like(b_vec)
    p = zeros_like(b_vec)

    for k in range(1, iters + 1):
        rho = _dot_gpu(r_hat, r)
        if rho == 0.0 or not math.isfinite(rho):
            return x, k
        if k == 1:
            p = r
        else:
            if omega == 0.0:
                return x, k
            beta = (rho / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)
        p_hat = psolve(p)
        v = matvec(p_hat)
        rv = _dot_gpu(r_hat, v)
        if rv == 0.0 or not math.isfinite(rv):
            return x, k
        alpha = rho / rv
        s = r - alpha * v
        if _norm2_gpu(s) <= tol:
            x = x + alpha * p_hat
            return x, 0
        s_hat = psolve(s)
        t = matvec(s_hat)
        tt = _dot_gpu(t, t)
        if tt == 0.0 or not math.isfinite(tt):
            x = x + alpha * p_hat
            return x, k
        omega = _dot_gpu(t, s) / tt
        x = x + alpha * p_hat + omega * s_hat
        r = s - omega * t
        if _norm2_gpu(r) <= tol:
            return x, 0
        if omega == 0.0:
            return x, k
        rho_old = rho
    return x, iters


def gmres(
    A: Any,
    b: Any,
    x0: Any = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    restart: int = 20,
    maxiter: Optional[int] = None,
    M: Any = None,
) -> Tuple[Array, int]:
    """Restarted Preconditioned GMRES(m) with Modified Gram-Schmidt on GPU."""
    _, n, _, matvec, psolve, b_vec, x = _prep_solver_inputs(A, b, x0, M)
    if n == 0:
        return x, 0
    b_norm = _norm2_gpu(b_vec)
    tol = builtins.max(float(rtol) * b_norm, float(atol))
    if b_norm == 0.0:
        return zeros_like(b_vec), 0
    m = builtins.max(1, builtins.min(int(restart), n))
    outer_iters = int(maxiter) if maxiter is not None else builtins.max(10 * n, 1)

    for outer in range(1, outer_iters + 1):
        r = b_vec - matvec(x)
        r_norm = _norm2_gpu(r)
        if r_norm <= tol:
            return x, 0
        # Left-preconditioned GMRES: solve M A x = M b
        mr = psolve(r)
        beta = _norm2_gpu(mr)
        if beta == 0.0:
            return x, outer
        v_basis: List[Array] = [mr * (1.0 / beta)]
        h_mat = np.zeros((m + 1, m), dtype=np.float64)
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        g = np.zeros(m + 1, dtype=np.float64)
        g[0] = beta
        steps_done = 0

        for j in range(m):
            steps_done = j + 1
            w = psolve(matvec(v_basis[j]))
            for i in range(j + 1):
                hij = _dot_gpu(v_basis[i], w)
                h_mat[i, j] = hij
                w = w - hij * v_basis[i]
            h_next = _norm2_gpu(w)
            h_mat[j + 1, j] = h_next
            if h_next > 0.0:
                v_basis.append(w * (1.0 / h_next))

            # Apply previous Givens rotations to column j of H
            for i in range(j):
                tmp = cs[i] * h_mat[i, j] + sn[i] * h_mat[i + 1, j]
                h_mat[i + 1, j] = -sn[i] * h_mat[i, j] + cs[i] * h_mat[i + 1, j]
                h_mat[i, j] = tmp
            rho = math.hypot(h_mat[j, j], h_mat[j + 1, j])
            if rho == 0.0:
                cs[j], sn[j] = 1.0, 0.0
            else:
                cs[j] = h_mat[j, j] / rho
                sn[j] = h_mat[j + 1, j] / rho
            h_mat[j, j] = cs[j] * h_mat[j, j] + sn[j] * h_mat[j + 1, j]
            h_mat[j + 1, j] = 0.0
            g_tmp = cs[j] * g[j] + sn[j] * g[j + 1]
            g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1]
            g[j] = g_tmp

            if abs(g[j + 1]) <= tol or h_next == 0.0:
                break

        y = np.linalg.solve(h_mat[:steps_done, :steps_done], g[:steps_done])
        for j in range(steps_done):
            x = x + float(y[j]) * v_basis[j]
        if _norm2_gpu(b_vec - matvec(x)) <= tol:
            return x, 0
    return x, outer_iters


def _select_ritz_indices(w: np.ndarray, k: int, which: str) -> np.ndarray:
    if which == "LA":
        idx = np.argsort(w)[-k:]
    elif which == "SA":
        idx = np.argsort(w)[:k]
    elif which == "LM":
        idx = np.argsort(np.abs(w))[-k:]
    elif which == "SM":
        idx = np.argsort(np.abs(w))[:k]
    else:
        raise ValueError(f"which must be one of 'LA', 'SA', 'LM', 'SM' (got {which!r})")
    # Match ascending order for LA/SA and ascending magnitude for LM/SM.
    if which in ("LM", "SM"):
        return idx[np.argsort(np.abs(w[idx]))]
    return idx[np.argsort(w[idx])]


def eigsh(
    A: Any,
    k: int = 6,
    *,
    which: str = "LA",
    tol: float = 0.0,
    maxiter: Optional[int] = None,
    v0: Any = None,
) -> Tuple[Array, Array]:
    """Symmetric Lanczos eigensolver with full MGS reorthogonalization on GPU."""
    which_u = which.upper()
    if which_u not in ("LA", "SA", "LM", "SM"):
        raise ValueError(f"which must be one of 'LA', 'SA', 'LM', 'SM' (got {which!r})")
    dev = A.device if isinstance(A, (CSRMatrix, Array)) else default_device()
    shape, matvec, a_dt = _resolve_operator(A, dev)
    if shape[0] != shape[1]:
        raise ValueError(f"eigsh requires a square symmetric operator (got {shape})")
    n = shape[0]
    k_int = int(k)
    if k_int < 1 or k_int > n:
        raise ValueError(f"k must satisfy 1 <= k <= N ({n}), got {k_int}")
    if a_dt == float64:
        _require_float64(dev, "float64 eigsh")
    dt = a_dt

    if v0 is None:
        rng = np.random.default_rng(0)
        q0_np = rng.normal(size=(n,)).astype(dt)
        q0 = asarray(q0_np, dtype=dt, device=dev)
    else:
        q0 = _as_gpu(v0, device=dev)
        if q0.shape != (n,):
            raise ValueError(f"v0 shape mismatch: expected ({n},), got {q0.shape}")
        q0 = copy(q0) if q0.dtype == dt else q0.astype(dt)
    q0_norm = _norm2_gpu(q0)
    if q0_norm == 0.0:
        raise ValueError("v0 must be non-zero")
    q_list: List[Array] = [q0 * (1.0 / q0_norm)]

    tol_eff = (1e-10 if dt == float64 else 1e-4) if tol == 0.0 else float(tol)
    max_m = builtins.min(n, int(maxiter)) if maxiter is not None else builtins.min(n, builtins.max(10 * k_int, 64))
    init_m = builtins.min(max_m, builtins.max(2 * k_int + 1, 20))
    alphas: List[float] = []
    betas: List[float] = []
    rng_reorth = np.random.default_rng(1337)

    best_w: Optional[np.ndarray] = None
    best_y: Optional[np.ndarray] = None
    m_final = 0

    for j in range(max_m):
        m_final = j + 1
        w = matvec(q_list[j])
        if j > 0:
            w = w - betas[j - 1] * q_list[j - 1]
        a_j = _dot_gpu(q_list[j], w)
        alphas.append(a_j)
        w = w - a_j * q_list[j]

        # Full Modified Gram-Schmidt reorthogonalization on GPU (prevents ghost eigenvalues).
        for i in range(j + 1):
            c = _dot_gpu(q_list[i], w)
            w = w - c * q_list[i]

        b_j = _norm2_gpu(w)
        if b_j > (1e-13 if dt == float64 else 1e-6):
            betas.append(b_j)
            if j + 1 < max_m:
                q_list.append(w * (1.0 / b_j))
        else:
            betas.append(0.0)
            if j + 1 < max_m:
                # Invariant subspace reached: inject a random orthogonal vector and continue.
                r_vec = asarray(rng_reorth.normal(size=(n,)).astype(dt), dtype=dt, device=dev)
                for i in range(j + 1):
                    r_vec = r_vec - _dot_gpu(q_list[i], r_vec) * q_list[i]
                rn = _norm2_gpu(r_vec)
                if rn > 0.0:
                    q_list.append(r_vec * (1.0 / rn))
                else:
                    break

        if m_final >= init_m or m_final == max_m or betas[-1] == 0.0:
            t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
            if m_final > 1:
                off = np.asarray(betas[:-1], dtype=np.float64)
                t_mat += np.diag(off, 1) + np.diag(off, -1)
            ew, ev = np.linalg.eigh(t_mat)
            if m_final >= k_int:
                sel = _select_ritz_indices(ew, k_int, which_u)
                best_w = ew[sel]
                best_y = ev[:, sel]
                max_res = float(np.max(np.abs(betas[-1] * best_y[-1, :])))
                scale = float(np.max(np.abs(ew))) if ew.size > 0 else 1.0
                if max_res <= tol_eff * builtins.max(scale, 1.0) or m_final == max_m:
                    break

    assert best_w is not None and best_y is not None
    # Reconstruct eigenvectors V = Q_m @ Y_k on GPU.
    q_mat = stack(q_list[:m_final], axis=1)  # (N, m_final)
    y_gpu = asarray(best_y.astype(dt), dtype=dt, device=dev)
    vecs = matmul(q_mat, y_gpu)
    vals = asarray(best_w.astype(dt), dtype=dt, device=dev)
    return vals, vecs


__all__ = [
    "CSRMatrix",
    "bicgstab",
    "cg",
    "eigsh",
    "gmres",
]

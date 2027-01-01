"""GPU-accelerated batched dense linear algebra (float32 & capability-gated float64).

Provides NumPy/SciPy-compatible ``solve_triangular``, ``cholesky`` / ``cho_factor`` /
``cho_solve``, ``lu_factor`` / ``lu_solve``, ``solve``, ``inv``, ``det``, ``slogdet``,
``qr``, ``eig`` / ``eigvals``, ``eigh`` / ``eigvalsh``, ``svd`` / ``svdvals``, ``pinv``, ``lstsq``,
``matrix_rank``, ``cond``, ``norm`` / ``vector_norm`` / ``matrix_norm``, and ``multi_dot``.

Zero required dependencies beyond NumPy.
"""

from __future__ import annotations

import builtins
import collections
import math
import struct
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from .array import (
    Array,
    _alloc_out,
    _as_gpu,
    _broadcast_shapes,
    _is_host_int_dtype,
    _normalize_axis,
    _peer_device,
    _prod,
    _promote,
    _require_float64,
    arange,
    argsort,
    asarray,
    broadcast_to,
    complex128,
    concat,
    copy,
    default_device,
    diagonal,
    expand_dims,
    eye,
    float32,
    float64,
    full,
    int32,
    log,
    matmul,
    matrix_transpose,
    moveaxis,
    multiply,
    outer,
    permute_dims,
    reshape,
    sqrt,
    squeeze,
    stack,
    trace,
    tril,
    triu,
    vecdot,
    where,
    zeros,
)
from .array import abs as gpu_abs
from .array import any as gpu_any
from .array import max as gpu_max
from .array import min as gpu_min
from .array import prod as gpu_prod
from .array import sign as gpu_sign
from .array import sum as gpu_sum
from .runtime import Device

SlogdetResult = collections.namedtuple("SlogdetResult", ["sign", "logabsdet"])
QRResult = collections.namedtuple("QRResult", ["Q", "R"])
EighResult = collections.namedtuple("EighResult", ["eigenvalues", "eigenvectors"])
EigResult = collections.namedtuple("EigResult", ["eigenvalues", "eigenvectors"])
SVDResult = collections.namedtuple("SVDResult", ["U", "S", "Vh"])


def _pack_dense_pc(
    B: int,
    M: int,
    N: int,
    K: int = 0,
    flags: int = 0,
    stride0: int = 0,
    stride1: int = 0,
    pad: int = 0,
) -> bytes:
    return struct.pack(
        "<8I",
        int(B),
        int(M),
        int(N),
        int(K),
        int(flags),
        int(stride0),
        int(stride1),
        int(pad),
    )


def _linalg_dtype(arr: Array, dev: Device, op: str) -> Tuple[Array, np.dtype, str, str]:
    if arr.dtype == float64:
        _require_float64(dev, f"float64 {op}")
        return arr, float64, "linalg/dense_f64.slang", "_f64"
    if arr.dtype == float32:
        return arr, float32, "linalg/dense.slang", "_f32"
    if arr.dtype in (int32, np.dtype(np.bool_)) or _is_host_int_dtype(arr.dtype):
        return arr.astype(float32), float32, "linalg/dense.slang", "_f32"
    raise NotImplementedError(f"{op} is not implemented for dtype {arr.dtype}")


def _complex_host_real_dtype(arr: Array, dev: Device, op: str) -> np.dtype:
    """Gate complex128 on shaderFloat64 and return the real component dtype."""
    if arr.dtype == complex128:
        _require_float64(dev, f"complex128 {op}")
        return float64
    return float32


def _linalg_promote(a: Array, b: Array, dev: Device, op: str) -> Tuple[Array, Array, np.dtype, str, str]:
    dt = float64 if (a.dtype == float64 or b.dtype == float64) else float32
    if dt == float64:
        _require_float64(dev, f"float64 {op}")
    for name, arr in (("a", a), ("b", b)):
        if arr.dtype not in (float32, float64, int32, np.dtype(np.bool_)) and not _is_host_int_dtype(arr.dtype):
            raise NotImplementedError(f"{op} is not implemented for {name}.dtype={arr.dtype}")
    aa = a if a.dtype == dt else a.astype(dt)
    bb = b if b.dtype == dt else b.astype(dt)
    shader = "linalg/dense_f64.slang" if dt == float64 else "linalg/dense.slang"
    suffix = "_f64" if dt == float64 else "_f32"
    return aa, bb, dt, shader, suffix


def _mt(x: Array) -> Array:
    return x.mT


def _panel_size(dt: np.dtype) -> int:
    return 32 if dt == float64 else 64


def _reshape_to_3d(x: Array) -> Tuple[Array, Tuple[int, ...]]:
    batch_shape = x.shape[:-2]
    B = _prod(batch_shape) if batch_shape else 1
    return x.reshape((B, x.shape[-2], x.shape[-1])), batch_shape


def _gather_cols(dev: Device, src: Array, order: Array, shader: str, suffix: str) -> Array:
    B, M, N = src.shape
    out_buf = _alloc_out(dev, (B, M, N), src.dtype)
    total = B * M * N
    if total > 0:
        src = src.contiguous()
        order = order.contiguous()
        kern = dev.cached_kernel(shader, entry=f"gather_cols{suffix}", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [src.buffer, order.buffer, out_buf, out_buf],
            ((total + 255) // 256, 1, 1),
            push=_pack_dense_pc(B, M, N),
        )
    return Array(out_buf, (B, M, N), dtype=src.dtype)


# ---------------------------------------------------------------------------
# Triangular solve
# ---------------------------------------------------------------------------

def _trsm_single(
    dev: Device,
    a3: Array,
    b3: Array,
    *,
    lower: builtins.bool,
    trans: builtins.bool,
    unit_diagonal: builtins.bool,
    shader: str,
    suffix: str,
) -> Array:
    B, M, _ = a3.shape
    N = b3.shape[-1]
    out_buf = _alloc_out(dev, (B, M, N), a3.dtype)
    if B * M * N > 0:
        a3 = a3.contiguous()
        b3 = b3.contiguous()
        flags = (1 if lower else 0) | (2 if trans else 0) | (4 if unit_diagonal else 0)
        kern = dev.cached_kernel(shader, entry=f"trsm{suffix}", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [a3.buffer, b3.buffer, out_buf, out_buf],
            ((N + 63) // 64, B, 1),
            push=_pack_dense_pc(B, M, N, flags=flags),
        )
    return Array(out_buf, (B, M, N), dtype=a3.dtype)


def _trsm_blocked(
    dev: Device,
    a3: Array,
    b3: Array,
    *,
    lower: builtins.bool,
    trans: builtins.bool,
    unit_diagonal: builtins.bool,
    shader: str,
    suffix: str,
) -> Array:
    M = a3.shape[1]
    nb = _panel_size(a3.dtype)
    if M <= nb:
        return _trsm_single(dev, a3, b3, lower=lower, trans=trans, unit_diagonal=unit_diagonal, shader=shader, suffix=suffix)

    forward = lower != trans
    half = nb
    if forward:
        a11 = a3[:, :half, :half]
        a22 = a3[:, half:, half:]
        off = _mt(a3[:, :half, half:]) if trans else a3[:, half:, :half]
        b1 = b3[:, :half, :]
        b2 = b3[:, half:, :]
        x1 = _trsm_single(dev, a11, b1, lower=lower, trans=trans, unit_diagonal=unit_diagonal, shader=shader, suffix=suffix)
        b2_upd = b2 - matmul(off, x1)
        x2 = _trsm_blocked(dev, a22, b2_upd, lower=lower, trans=trans, unit_diagonal=unit_diagonal, shader=shader, suffix=suffix)
        return concat([x1, x2], axis=1)

    split = M - nb
    a11 = a3[:, :split, :split]
    a22 = a3[:, split:, split:]
    off = _mt(a3[:, split:, :split]) if trans else a3[:, :split, split:]
    b1 = b3[:, :split, :]
    b2 = b3[:, split:, :]
    x2 = _trsm_single(dev, a22, b2, lower=lower, trans=trans, unit_diagonal=unit_diagonal, shader=shader, suffix=suffix)
    b1_upd = b1 - matmul(off, x2)
    x1 = _trsm_blocked(dev, a11, b1_upd, lower=lower, trans=trans, unit_diagonal=unit_diagonal, shader=shader, suffix=suffix)
    return concat([x1, x2], axis=1)


def solve_triangular(
    a: Any,
    b: Any,
    *,
    trans: Union[int, str] = "N",
    lower: builtins.bool = False,
    unit_diagonal: builtins.bool = False,
    device: Optional[Device] = None,
) -> Array:
    """Solve ``op(a) @ x = b`` where ``a`` is triangular (supports batched inputs)."""
    dev = device or _peer_device(a, b)
    a_arr = _as_gpu(a, device=dev)
    b_arr = _as_gpu(b, device=dev)
    a_arr, b_arr, _, shader, suffix = _linalg_promote(a_arr, b_arr, dev, "solve_triangular")
    if a_arr.ndim < 2 or a_arr.shape[-1] != a_arr.shape[-2]:
        raise ValueError(f"solve_triangular expects square (..., M, M) matrix a (got {a_arr.shape})")
    M = a_arr.shape[-1]
    squeeze_rhs = b_arr.ndim == a_arr.ndim - 1
    if squeeze_rhs:
        if b_arr.shape[-1] != M:
            raise ValueError(f"solve_triangular shape mismatch: a={a_arr.shape}, b={b_arr.shape}")
        b_mat = expand_dims(b_arr, -1)
    elif b_arr.ndim == a_arr.ndim and b_arr.shape[-2] == M:
        b_mat = b_arr
    elif b_arr.ndim == 1 and b_arr.shape[0] == M:
        squeeze_rhs = True
        b_mat = b_arr.reshape((1,) * (a_arr.ndim - 2) + (M, 1))
    else:
        raise ValueError(f"solve_triangular shape mismatch: a={a_arr.shape}, b={b_arr.shape}")

    if trans in ("N", "n", 0, False):
        use_trans = False
    elif trans in ("T", "t", "C", "c", 1, True):
        use_trans = True
    else:
        raise ValueError(f"Invalid trans={trans!r}; expected 'N' or 'T'")

    batch_shape = np.broadcast_shapes(a_arr.shape[:-2], b_mat.shape[:-2])
    a_b = broadcast_to(a_arr, batch_shape + (M, M))
    b_b = broadcast_to(b_mat, batch_shape + (M, b_mat.shape[-1]))
    a3, _ = _reshape_to_3d(a_b)
    b3, _ = _reshape_to_3d(b_b)
    x3 = _trsm_blocked(
        dev, a3, b3, lower=bool(lower), trans=use_trans, unit_diagonal=bool(unit_diagonal), shader=shader, suffix=suffix
    )
    out = x3.reshape(batch_shape + (M, b_mat.shape[-1]))
    return squeeze(out, axis=-1) if squeeze_rhs else out


# ---------------------------------------------------------------------------
# Cholesky factorization & solve
# ---------------------------------------------------------------------------

def _chol_panel(dev: Device, a3: Array, shader: str, suffix: str) -> Tuple[Array, Array]:
    B, M, _ = a3.shape
    l3 = copy(a3)
    info_buf = _alloc_out(dev, (B,), int32)
    if B > 0 and M > 0:
        kern = dev.cached_kernel(shader, entry=f"chol_panel{suffix}", num_buffers=4, push_bytes=32)
        kern.dispatch([l3.buffer, l3.buffer, l3.buffer, info_buf], (B, 1, 1), push=_pack_dense_pc(B, M, M, stride0=M))
    elif B > 0:
        info_buf = zeros((B,), dtype=int32, device=dev).buffer
    return l3, Array(info_buf, (B,), dtype=int32)


def _chol_blocked(dev: Device, a3: Array, shader: str, suffix: str) -> Array:
    B, M, _ = a3.shape
    nb = _panel_size(a3.dtype)
    if M <= nb:
        l3, info = _chol_panel(dev, a3, shader, suffix)
        if B > 0 and bool(gpu_any(info != 0).to_numpy()):
            raise np.linalg.LinAlgError("Matrix is not positive definite")
        return tril(l3)
    a11 = a3[:, :nb, :nb]
    a21 = a3[:, nb:, :nb]
    a22 = a3[:, nb:, nb:]
    l11 = _chol_blocked(dev, a11, shader, suffix)
    l21_t = _trsm_single(dev, l11, _mt(a21), lower=True, trans=False, unit_diagonal=False, shader=shader, suffix=suffix)
    l21 = _mt(l21_t)
    a22_upd = a22 - matmul(l21, l21_t)
    l22 = _chol_blocked(dev, a22_upd, shader, suffix)
    top = concat([l11, zeros((B, nb, M - nb), dtype=a3.dtype, device=dev)], axis=2)
    bot = concat([l21, l22], axis=2)
    return concat([top, bot], axis=1)


def cholesky(a: Any, *, upper: builtins.bool = False, device: Optional[Device] = None) -> Array:
    """Compute the Cholesky decomposition of symmetric positive-definite matrix/batch ``a``."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        _complex_host_real_dtype(arr, dev, "cholesky")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise ValueError(f"cholesky requires square (..., M, M) input (got {arr.shape})")
        x_np = arr.to_numpy()
        if x_np.size == 0:
            return asarray(np.asarray(x_np, dtype=arr.dtype), dtype=arr.dtype, device=dev)
        l_np = np.linalg.cholesky(x_np).astype(arr.dtype, copy=False)
        res_np = np.swapaxes(l_np.conj(), -1, -2) if upper else l_np
        return asarray(np.ascontiguousarray(res_np, dtype=arr.dtype), dtype=arr.dtype, device=dev)
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "cholesky")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"cholesky requires square (..., M, M) input (got {arr.shape})")
    M = arr.shape[-1]
    if arr.size == 0:
        return Array(_alloc_out(dev, arr.shape, dt), arr.shape, dtype=dt)
    a3, batch_shape = _reshape_to_3d(arr)
    if M == 0:
        return Array(_alloc_out(dev, arr.shape, dt), arr.shape, dtype=dt)
    l3 = _chol_blocked(dev, a3, shader, suffix)
    res = l3.reshape(batch_shape + (M, M))
    return _mt(res) if upper else res


def cho_factor(a: Any, lower: builtins.bool = False, *, device: Optional[Device] = None) -> Tuple[Array, builtins.bool]:
    """SciPy-compatible ``cho_factor(a, lower=...)`` returning ``(c, lower)``."""
    return cholesky(a, upper=not lower, device=device), bool(lower)


def cho_solve(c_and_lower: Tuple[Array, builtins.bool], b: Any, *, device: Optional[Device] = None) -> Array:
    """SciPy-compatible ``cho_solve((c, lower), b)``."""
    c, lower = c_and_lower
    dev = device or _peer_device(c, b)
    if lower:
        y = solve_triangular(c, b, lower=True, trans="N", device=dev)
        return solve_triangular(c, y, lower=True, trans="T", device=dev)
    y = solve_triangular(c, b, lower=False, trans="T", device=dev)
    return solve_triangular(c, y, lower=False, trans="N", device=dev)


# ---------------------------------------------------------------------------
# Partial-pivoting LU, solve, inv, slogdet, det
# ---------------------------------------------------------------------------

def _lu_panel(dev: Device, lu3: Array, piv: Array, panel_n: int, k0: int, stride: int, shader: str, suffix: str) -> None:
    B, M, _ = lu3.shape
    if B == 0 or M == 0 or panel_n == 0:
        return
    kern = dev.cached_kernel(shader, entry=f"lu_panel{suffix}", num_buffers=4, push_bytes=32)
    kern.dispatch(
        [lu3.buffer, lu3.buffer, lu3.buffer, piv.buffer],
        (B, 1, 1),
        push=_pack_dense_pc(B, M - k0, panel_n, K=k0, stride0=stride),
    )


def _apply_pivots(
    dev: Device,
    piv: Array,
    mat3: Array,
    k0: int,
    k1: int,
    col_start: int,
    cols: int,
    shader: str,
    suffix: str,
) -> None:
    B, rows, stride = mat3.shape
    if B == 0 or cols == 0 or k1 <= k0:
        return
    piv = piv.contiguous()
    if not mat3._is_exact_flat:
        raise ValueError("_apply_pivots requires an exact-flat writable mat3")
    kern = dev.cached_kernel(shader, entry=f"apply_pivots{suffix}", num_buffers=4, push_bytes=32)
    kern.dispatch(
        [piv.buffer, piv.buffer, mat3.buffer, mat3.buffer],
        ((cols + 63) // 64, B, 1),
        push=_pack_dense_pc(B, rows, cols, K=k0, flags=k1, stride0=stride, stride1=col_start, pad=piv.shape[-1]),
    )


def _lu_blocked(dev: Device, a3: Array, shader: str, suffix: str) -> Tuple[Array, Array]:
    B, N, _ = a3.shape
    nb = _panel_size(a3.dtype)
    if N <= nb:
        lu3 = copy(a3)
        piv = zeros((B, N), dtype=int32, device=dev)
        _lu_panel(dev, lu3, piv, N, 0, N, shader, suffix)
        return lu3, piv

    b = nb
    lu_buf = copy(a3)
    piv_full = zeros((B, N), dtype=int32, device=dev)
    _lu_panel(dev, lu_buf, piv_full, b, 0, N, shader, suffix)
    _apply_pivots(dev, piv_full, lu_buf, 0, b, b, N - b, shader, suffix)

    l11 = lu_buf[:, :b, :b]
    l21 = lu_buf[:, b:, :b]
    a12 = lu_buf[:, :b, b:]
    a22 = lu_buf[:, b:, b:]

    u12 = _trsm_single(dev, l11, a12, lower=True, trans=False, unit_diagonal=True, shader=shader, suffix=suffix)
    a22_upd = a22 - matmul(l21, u12)
    lu22, piv22 = _lu_blocked(dev, a22_upd, shader, suffix)

    l21_piv = copy(l21)
    _apply_pivots(dev, piv22, l21_piv, 0, N - b, 0, b, shader, suffix)

    top = concat([l11, u12], axis=2)
    bot = concat([l21_piv, lu22], axis=2)
    return concat([top, bot], axis=1), concat([piv_full[:, :b], piv22 + b], axis=1)


def lu_factor(a: Any, *, device: Optional[Device] = None) -> Tuple[Array, Array]:
    """Compute partial-pivoting LU factorization returning ``(lu, piv)`` (0-based sequential row swaps)."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "lu_factor")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"lu_factor requires square (..., N, N) input (got {arr.shape})")
    N = arr.shape[-1]
    a3, batch_shape = _reshape_to_3d(arr)
    if arr.size == 0 or N == 0:
        return (
            Array(_alloc_out(dev, arr.shape, dt), arr.shape, dtype=dt),
            Array(_alloc_out(dev, batch_shape + (N,), int32), batch_shape + (N,), dtype=int32),
        )
    lu3, piv2 = _lu_blocked(dev, a3, shader, suffix)
    return lu3.reshape(batch_shape + (N, N)), piv2.reshape(batch_shape + (N,))


def lu_solve(
    lu_and_piv: Tuple[Array, Array],
    b: Any,
    trans: Union[int, str] = 0,
    *,
    device: Optional[Device] = None,
) -> Array:
    """Solve ``op(A) @ x = b`` from ``(lu, piv) = lu_factor(A)``."""
    lu, piv = lu_and_piv
    dev = device or _peer_device(lu, b)
    lu_arr, b_arr, dt, shader, suffix = _linalg_promote(lu, _as_gpu(b, device=dev), dev, "lu_solve")
    N = lu_arr.shape[-1]
    squeeze_rhs = b_arr.ndim == lu_arr.ndim - 1
    if squeeze_rhs:
        if b_arr.shape[-1] != N:
            raise ValueError(f"lu_solve shape mismatch: lu={lu_arr.shape}, b={b_arr.shape}")
        b_mat = expand_dims(b_arr, -1)
    elif b_arr.ndim == lu_arr.ndim and b_arr.shape[-2] == N:
        b_mat = b_arr
    elif b_arr.ndim == 1 and b_arr.shape[0] == N:
        squeeze_rhs = True
        b_mat = b_arr.reshape((1,) * (lu_arr.ndim - 2) + (N, 1))
    else:
        raise ValueError(f"lu_solve shape mismatch: lu={lu_arr.shape}, b={b_arr.shape}")

    if trans in (0, "N", "n", False):
        use_trans = False
    elif trans in (1, 2, "T", "t", "C", "c", True):
        use_trans = True
    else:
        raise ValueError(f"Invalid trans={trans!r}")

    batch_shape = np.broadcast_shapes(lu_arr.shape[:-2], b_mat.shape[:-2])
    lu3, _ = _reshape_to_3d(broadcast_to(lu_arr, batch_shape + (N, N)))
    piv2 = broadcast_to(piv, batch_shape + (N,)).reshape((lu3.shape[0], N))
    b3, _ = _reshape_to_3d(broadcast_to(b_mat, batch_shape + (N, b_mat.shape[-1])))

    if not use_trans:
        bp = copy(b3)
        _apply_pivots(dev, piv2, bp, 0, N, 0, bp.shape[-1], shader, suffix)
        y = _trsm_blocked(dev, lu3, bp, lower=True, trans=False, unit_diagonal=True, shader=shader, suffix=suffix)
        x = _trsm_blocked(dev, lu3, y, lower=False, trans=False, unit_diagonal=False, shader=shader, suffix=suffix)
    else:
        y = _trsm_blocked(dev, lu3, b3, lower=False, trans=True, unit_diagonal=False, shader=shader, suffix=suffix)
        x = _trsm_blocked(dev, lu3, y, lower=True, trans=True, unit_diagonal=True, shader=shader, suffix=suffix)
        # Apply inverse pivots (reverse order)
        for k in range(N - 1, -1, -1):
            _apply_pivots(dev, piv2, x, k, k + 1, 0, x.shape[-1], shader, suffix)
    out = x.reshape(batch_shape + (N, b_mat.shape[-1]))
    return squeeze(out, axis=-1) if squeeze_rhs else out


def solve(a: Any, b: Any, *, device: Optional[Device] = None) -> Array:
    """Solve a linear system ``a @ x = b`` on GPU (supports batched/broadcast matrices)."""
    dev = device or _peer_device(a, b)
    a_arr = _as_gpu(a, device=dev)
    b_arr = _as_gpu(b, device=dev)
    if a_arr.ndim < 2 or a_arr.shape[-2] != a_arr.shape[-1]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    N = a_arr.shape[-1]
    if b_arr.ndim == 1:
        if b_arr.shape[0] != N:
            raise ValueError(f"solve shape mismatch: a={a_arr.shape}, b={b_arr.shape}")
        squeeze_rhs = True
        b_mat = b_arr.reshape((1,) * (a_arr.ndim - 2) + (N, 1))
    elif b_arr.ndim >= 2 and b_arr.shape[-2] == N:
        squeeze_rhs = False
        b_mat = b_arr
    else:
        raise ValueError(f"solve shape mismatch: a={a_arr.shape}, b={b_arr.shape}")

    batch_shape = _broadcast_shapes(a_arr.shape[:-2], b_mat.shape[:-2])
    a_shape = batch_shape + (N, N)
    b_shape = batch_shape + (N, b_mat.shape[-1])
    a_full = broadcast_to(a_arr, a_shape) if a_arr.shape != a_shape else a_arr
    b_full = broadcast_to(b_mat, b_shape) if b_mat.shape != b_shape else b_mat
    out_shape = batch_shape + ((N,) if squeeze_rhs else (N, b_mat.shape[-1]))

    if np.issubdtype(a_full.dtype, np.complexfloating) or np.issubdtype(b_full.dtype, np.complexfloating):
        dt = _promote(a_full.dtype, b_full.dtype)
        if dt == complex128:
            _require_float64(dev, "complex128 solve")
        if b_full.size == 0:
            return Array(_alloc_out(dev, out_shape, dt), out_shape, dtype=dt)
        res_np = np.linalg.solve(
            a_full.to_numpy().astype(dt, copy=False),
            b_full.to_numpy().astype(dt, copy=False),
        )
        if squeeze_rhs:
            res_np = res_np[..., 0]
        return asarray(np.ascontiguousarray(res_np.astype(dt, copy=False)), dtype=dt, device=dev)

    a_rt, b_rt, dt, _, _ = _linalg_promote(a_full, b_full, dev, "solve")
    if b_rt.size == 0:
        return Array(_alloc_out(dev, out_shape, dt), out_shape, dtype=dt)
    lu, piv = lu_factor(a_rt, device=dev)
    diag = diagonal(lu, axis1=-2, axis2=-1)
    if diag.size > 0 and bool(gpu_any(diag == 0.0).to_numpy()):
        raise np.linalg.LinAlgError("Singular matrix")
    res = lu_solve((lu, piv), b_rt, device=dev)
    return squeeze(res, axis=-1) if squeeze_rhs else res

def inv(a: Any, *, device: Optional[Device] = None) -> Array:
    """Compute the multiplicative inverse of a square matrix or batch on GPU."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        _complex_host_real_dtype(arr, dev, "inv")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
        res_np = np.linalg.inv(arr.to_numpy()).astype(arr.dtype, copy=False)
        return asarray(np.ascontiguousarray(res_np), dtype=arr.dtype, device=dev)
    arr, dt, _, _ = _linalg_dtype(arr, dev, "inv")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    N = arr.shape[-1]
    id_mat = broadcast_to(eye(N, dtype=dt, device=dev), arr.shape)
    return solve(arr, id_mat, device=dev)


def slogdet(a: Any, *, device: Optional[Device] = None) -> SlogdetResult:
    """Compute the sign and natural log of the absolute value of the determinant on GPU."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "slogdet")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
        sign_np, logabs_np = np.linalg.slogdet(arr.to_numpy())
        return SlogdetResult(
            asarray(np.asarray(sign_np, dtype=arr.dtype), dtype=arr.dtype, device=dev),
            asarray(np.asarray(logabs_np, dtype=real_dt), dtype=real_dt, device=dev),
        )
    arr, dt, _, _ = _linalg_dtype(arr, dev, "slogdet")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    N = arr.shape[-1]
    batch_shape = arr.shape[:-2]
    if N == 0:
        return SlogdetResult(
            full(batch_shape, 1.0, dtype=dt, device=dev),
            full(batch_shape, 0.0, dtype=dt, device=dev),
        )
    lu, piv = lu_factor(arr, device=dev)
    diag = diagonal(lu, axis1=-2, axis2=-1)
    idx = arange(0, N, dtype=int32, device=dev)
    swaps = gpu_sum((piv != idx).astype(int32), axis=-1)
    parity_sign = where((swaps - (swaps // 2) * 2) == 0, 1.0, -1.0).astype(dt)
    is_zero = gpu_any(diag == 0.0, axis=-1)
    sign_val = where(is_zero, 0.0, parity_sign * gpu_prod(gpu_sign(diag), axis=-1))
    safe_abs = where(diag == 0.0, 1.0, gpu_abs(diag))
    logabs = where(is_zero, -math.inf, gpu_sum(log(safe_abs), axis=-1))
    return SlogdetResult(sign_val, logabs)


def det(a: Any, *, device: Optional[Device] = None) -> Array:
    """Compute the determinant of a square matrix or batch on GPU."""
    from .array import exp as gpu_exp

    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        _complex_host_real_dtype(arr, dev, "det")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
        res_np = np.asarray(np.linalg.det(arr.to_numpy()), dtype=arr.dtype)
        return asarray(res_np, dtype=arr.dtype, device=dev)
    s, logabs = slogdet(arr, device=dev)
    return where(s == 0.0, 0.0, s * gpu_exp(logabs))


# ---------------------------------------------------------------------------
# Householder QR
# ---------------------------------------------------------------------------

def qr(a: Any, mode: str = "reduced", *, device: Optional[Device] = None) -> Union[QRResult, Array]:
    """Compute the Householder QR factorization of matrix/batch ``a`` on GPU."""
    if mode not in ("reduced", "complete", "r", "raw"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'reduced', 'complete', 'r', or 'raw'")
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if mode == "raw" or np.issubdtype(arr.dtype, np.complexfloating):
        if mode == "raw" and not np.issubdtype(arr.dtype, np.complexfloating):
            arr, dt, _, _ = _linalg_dtype(arr, dev, "qr")
        else:
            _complex_host_real_dtype(arr, dev, "qr")
        if arr.ndim < 2:
            raise ValueError(f"qr requires at least 2D input (got shape {arr.shape})")
        dev._record_staged("qr")
        res = np.linalg.qr(arr.to_numpy(), mode=mode)
        if mode == "r":
            r_np = np.asarray(res, dtype=arr.dtype)
            return asarray(np.ascontiguousarray(r_np), dtype=arr.dtype, device=dev)
        if mode == "raw":
            h_np, tau_np = res
            dt = np.dtype(h_np.dtype)
            return (
                asarray(np.ascontiguousarray(h_np.astype(dt, copy=False)), dtype=dt, device=dev),
                asarray(np.ascontiguousarray(tau_np.astype(dt, copy=False)), dtype=dt, device=dev),
            )
        q_np, r_np = res
        return QRResult(
            asarray(np.ascontiguousarray(q_np.astype(arr.dtype, copy=False)), dtype=arr.dtype, device=dev),
            asarray(np.ascontiguousarray(r_np.astype(arr.dtype, copy=False)), dtype=arr.dtype, device=dev),
        )
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "qr")
    if arr.ndim < 2:
        raise ValueError(f"qr requires at least 2D input (got shape {arr.shape})")
    a3, batch_shape = _reshape_to_3d(arr)
    B, M, N = a3.shape
    K = builtins.min(M, N)
    if B == 0 or K == 0:
        if mode == "r":
            r_cols = N
            r_rows = K if mode == "reduced" else M
            return Array(_alloc_out(dev, batch_shape + (r_rows, r_cols), dt), batch_shape + (r_rows, r_cols), dtype=dt)
        q_cols = K if mode == "reduced" else M
        r_rows = K if mode == "reduced" else M
        q = Array(_alloc_out(dev, batch_shape + (M, q_cols), dt), batch_shape + (M, q_cols), dtype=dt)
        r = Array(_alloc_out(dev, batch_shape + (r_rows, N), dt), batch_shape + (r_rows, N), dtype=dt)
        return QRResult(q, r)

    r3 = copy(a3)
    tau_buf = _alloc_out(dev, (B, K), dt)
    k_hh = dev.cached_kernel(shader, entry=f"qr_householder{suffix}", num_buffers=4, push_bytes=32)
    k_hh.dispatch([r3.buffer, r3.buffer, r3.buffer, tau_buf], (B, 1, 1), push=_pack_dense_pc(B, M, N))

    r_mat = triu(r3[:, :K, :]) if mode in ("reduced", "r") else triu(r3)
    r_out = r_mat.reshape(batch_shape + r_mat.shape[-2:])
    if mode == "r":
        return r_out

    q_cols = K if mode == "reduced" else M
    q_buf = _alloc_out(dev, (B, M, q_cols), dt)
    k_q = dev.cached_kernel(shader, entry=f"qr_build_q{suffix}", num_buffers=4, push_bytes=32)
    k_q.dispatch([r3.buffer, tau_buf, q_buf, q_buf], (B, 1, 1), push=_pack_dense_pc(B, M, N, stride0=q_cols))
    q_out = Array(q_buf, batch_shape + (M, q_cols), dtype=dt)
    return QRResult(q_out, r_out)


# ---------------------------------------------------------------------------
# Symmetric eigendecomposition (cyclic parallel Jacobi)
# ---------------------------------------------------------------------------

def _eigh_core(dev: Device, a3: Array, uplo: str, compute_v: builtins.bool, shader: str, suffix: str) -> Tuple[Array, Optional[Array]]:
    B, N, _ = a3.shape
    if uplo == "L":
        sym = tril(a3) + _mt(tril(a3, k=-1))
    else:
        sym = triu(a3) + _mt(triu(a3, k=1))
    v_buf = _alloc_out(dev, (B, N, N), a3.dtype)
    if B > 0 and N > 0:
        sym = sym.contiguous()
        kern = dev.cached_kernel(shader, entry=f"eigh_jacobi{suffix}", num_buffers=4, push_bytes=32)
        kern.dispatch(
            [sym.buffer, sym.buffer, sym.buffer, v_buf],
            (B, 1, 1),
            push=_pack_dense_pc(B, N, N, flags=1 if compute_v else 0),
        )
    w = diagonal(sym, axis1=-2, axis2=-1)
    if not compute_v:
        order = argsort(w, axis=-1)
        # Sort eigenvalues via gather? Or simply use sort()!
        from .array import sort as gpu_sort

        return gpu_sort(w, axis=-1), None
    order = argsort(w, axis=-1)
    from .array import sort as gpu_sort

    w_sorted = gpu_sort(w, axis=-1)
    v_sorted = _gather_cols(dev, Array(v_buf, (B, N, N), dtype=a3.dtype), order, shader, suffix)
    return w_sorted, v_sorted


def eigh(a: Any, UPLO: str = "L", *, device: Optional[Device] = None) -> EighResult:
    """Compute eigenvalues and eigenvectors of a real symmetric matrix/batch on GPU."""
    uplo = UPLO.upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"UPLO must be 'L' or 'U' (got {UPLO!r})")
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "eigh")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
        dev._record_staged("eigh")
        w_np, v_np = np.linalg.eigh(arr.to_numpy(), UPLO=uplo)
        return EighResult(
            asarray(np.ascontiguousarray(w_np.astype(real_dt, copy=False)), dtype=real_dt, device=dev),
            asarray(np.ascontiguousarray(v_np.astype(arr.dtype, copy=False)), dtype=arr.dtype, device=dev),
        )
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "eigh")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    a3, batch_shape = _reshape_to_3d(arr)
    B, N, _ = a3.shape
    if B == 0 or N == 0:
        return EighResult(
            Array(_alloc_out(dev, batch_shape + (N,), dt), batch_shape + (N,), dtype=dt),
            Array(_alloc_out(dev, batch_shape + (N, N), dt), batch_shape + (N, N), dtype=dt),
        )
    w, v = _eigh_core(dev, a3, uplo, True, shader, suffix)
    assert v is not None
    return EighResult(w.reshape(batch_shape + (N,)), v.reshape(batch_shape + (N, N)))


def eigvalsh(a: Any, UPLO: str = "L", *, device: Optional[Device] = None) -> Array:
    """Compute eigenvalues of a real symmetric matrix/batch on GPU."""
    uplo = UPLO.upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"UPLO must be 'L' or 'U' (got {UPLO!r})")
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "eigvalsh")
        if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
            raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
        dev._record_staged("eigvalsh")
        w_np = np.linalg.eigvalsh(arr.to_numpy(), UPLO=uplo)
        return asarray(np.ascontiguousarray(w_np.astype(real_dt, copy=False)), dtype=real_dt, device=dev)
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "eigvalsh")
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    a3, batch_shape = _reshape_to_3d(arr)
    B, N, _ = a3.shape
    if B == 0 or N == 0:
        return Array(_alloc_out(dev, batch_shape + (N,), dt), batch_shape + (N,), dtype=dt)
    w, _ = _eigh_core(dev, a3, uplo, False, shader, suffix)
    return w.reshape(batch_shape + (N,))


def _eig_input(a: Any, device: Optional[Device], op: str) -> Tuple[Array, np.dtype, Device]:
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if arr.dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        _require_float64(dev, f"{op} complex128")
        out_dt = np.dtype(np.complex128)
    elif arr.dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        out_dt = np.dtype(np.complex64)
    elif arr.dtype in (np.dtype(np.int32), np.dtype(np.bool_)) or _is_host_int_dtype(arr.dtype):
        arr = arr.astype(np.float32)
        out_dt = np.dtype(np.complex64)
    else:
        raise NotImplementedError(f"{op} is not implemented for dtype {arr.dtype}")
    if arr.ndim < 2:
        raise ValueError(f"{op} requires at least 2D input (got shape {arr.shape})")
    if arr.shape[-1] != arr.shape[-2]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    return arr, out_dt, dev


def eig(a: Any, *, device: Optional[Device] = None) -> EigResult:
    """Compute eigenvalues and right eigenvectors of a real/complex matrix stack."""
    arr, out_dt, dev = _eig_input(a, device, "eig")
    x_np = arr.to_numpy()
    batch_shape = x_np.shape[:-2]
    n = x_np.shape[-1]
    out_w = np.empty(batch_shape + (n,), dtype=out_dt)
    out_v = np.empty(batch_shape + (n, n), dtype=out_dt)
    if n > 0:
        for idx in np.ndindex(batch_shape):
            w, v = np.linalg.eig(x_np[idx])
            out_w[idx] = np.asarray(w, dtype=out_dt)
            out_v[idx] = np.asarray(v, dtype=out_dt)
    return EigResult(
        asarray(out_w, dtype=out_dt, device=dev),
        asarray(out_v, dtype=out_dt, device=dev),
    )


def eigvals(a: Any, *, device: Optional[Device] = None) -> Array:
    """Compute eigenvalues of a real/complex matrix stack."""
    return eig(a, device=device).eigenvalues


# ---------------------------------------------------------------------------
# One-sided Jacobi SVD, pinv, lstsq, matrix_rank, cond
# ---------------------------------------------------------------------------

def _complete_orthonormal_cols(
    dev: Device,
    u_raw: Array,
    s_sorted: Array,
    eps: float,
    full_matrices: builtins.bool,
    shader: str,
    suffix: str,
) -> Array:
    B, M, K = u_raw.shape
    dt = u_raw.dtype
    target_cols = M if full_matrices else K
    s_max = gpu_max(s_sorted, axis=-1, keepdims=True)
    cutoff = where(s_max > 0.0, s_max * eps, 0.0)
    valid = s_sorted > cutoff
    has_zero = bool(gpu_any(s_sorted <= cutoff).to_numpy()) if B * K > 0 else False

    if not has_zero:
        if target_cols == K:
            return u_raw
        # Full-rank tall matrix: complement span(U) using QR on [U, I_M] without altering U.
        id_m = broadcast_to(eye(M, dtype=dt, device=dev), (B, M, M))
        q_full = qr(concat([u_raw, id_m], axis=2), mode="complete", device=dev).Q
        return concat([u_raw, q_full[:, :, K:M]], axis=2)

    # Rank-deficient case: build orthonormal nullspace basis of valid columns via eigh(I_M - U_v @ U_v^T).
    u_valid = where(expand_dims(valid, -2), u_raw, 0.0)
    id_m = broadcast_to(eye(M, dtype=dt, device=dev), (B, M, M))
    proj = id_m - matmul(u_valid, _mt(u_valid))
    _, evecs = _eigh_core(dev, proj, "L", True, shader, suffix)
    assert evecs is not None
    # eigh sorts ascending: nullspace of U_v (eigenvalue ~ 1) sits at the trailing columns.
    u_valid_np = u_valid.to_numpy()
    valid_np = valid.to_numpy()
    evecs_np = evecs.to_numpy()
    out_np = np.empty((B, M, target_cols), dtype=dt)
    for b in range(B):
        r = int(np.count_nonzero(valid_np[b]))
        if r > 0:
            out_np[b, :, :r] = u_valid_np[b, :, :r]
        need = target_cols - r
        if need > 0:
            out_np[b, :, r:target_cols] = evecs_np[b, :, M - need : M]
    return asarray(out_np, dtype=dt, device=dev)


def svd(
    a: Any,
    full_matrices: builtins.bool = True,
    compute_uv: builtins.bool = True,
    *,
    device: Optional[Device] = None,
) -> Union[SVDResult, Array]:
    """Compute Singular Value Decomposition ``a = U @ diag(S) @ Vh`` on GPU."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "svd")
        if arr.ndim < 2:
            raise ValueError(f"svd requires at least 2D input (got shape {arr.shape})")
        res = np.linalg.svd(
            arr.to_numpy(), full_matrices=full_matrices, compute_uv=compute_uv
        )
        if not compute_uv:
            s_np = np.asarray(res, dtype=real_dt)
            return asarray(s_np, dtype=real_dt, device=dev)
        u_np, s_np, vh_np = res
        return SVDResult(
            asarray(np.ascontiguousarray(u_np.astype(arr.dtype, copy=False)), dtype=arr.dtype, device=dev),
            asarray(np.asarray(s_np, dtype=real_dt), dtype=real_dt, device=dev),
            asarray(np.ascontiguousarray(vh_np.astype(arr.dtype, copy=False)), dtype=arr.dtype, device=dev),
        )
    arr, dt, shader, suffix = _linalg_dtype(arr, dev, "svd")
    if arr.ndim < 2:
        raise ValueError(f"svd requires at least 2D input (got shape {arr.shape})")
    a3, batch_shape = _reshape_to_3d(arr)
    B, M0, N0 = a3.shape
    K = builtins.min(M0, N0)
    if B == 0 or K == 0:
        s_out = Array(_alloc_out(dev, batch_shape + (K,), dt), batch_shape + (K,), dtype=dt)
        if not compute_uv:
            return s_out
        u_cols = M0 if full_matrices else K
        v_rows = N0 if full_matrices else K
        return SVDResult(
            Array(_alloc_out(dev, batch_shape + (M0, u_cols), dt), batch_shape + (M0, u_cols), dtype=dt),
            s_out,
            Array(_alloc_out(dev, batch_shape + (v_rows, N0), dt), batch_shape + (v_rows, N0), dtype=dt),
        )

    transposed = M0 < N0
    w3 = copy(_mt(a3)) if transposed else copy(a3)
    M, N = w3.shape[1], w3.shape[2]  # M >= N
    v_buf = _alloc_out(dev, (B, N, N), dt)
    kern = dev.cached_kernel(shader, entry=f"svd_jacobi{suffix}", num_buffers=4, push_bytes=32)
    kern.dispatch([w3.buffer, w3.buffer, w3.buffer, v_buf], (B, 1, 1), push=_pack_dense_pc(B, M, N))

    s_raw = sqrt(gpu_sum(w3 * w3, axis=1))
    order = argsort(s_raw, axis=-1, descending=True)
    from .array import sort as gpu_sort

    s_sorted = gpu_sort(s_raw, axis=-1, descending=True)
    s_out = s_sorted.reshape(batch_shape + (K,))
    if not compute_uv:
        return s_out

    w_sorted = _gather_cols(dev, w3, order, shader, suffix)
    v_sorted = _gather_cols(dev, Array(v_buf, (B, N, N), dtype=dt), order, shader, suffix)
    eps = 1e-12 if dt == float64 else 1e-5
    s_max = gpu_max(s_sorted, axis=-1, keepdims=True)
    cutoff = where(s_max > 0.0, s_max * eps, 0.0)
    safe_s = where(s_sorted > cutoff, s_sorted, 1.0)
    u_raw = where(expand_dims(s_sorted > cutoff, -2), w_sorted / expand_dims(safe_s, -2), 0.0)
    u_final = _complete_orthonormal_cols(dev, u_raw, s_sorted, eps, full_matrices, shader, suffix)
    vh_final = _mt(v_sorted)

    if transposed:
        return SVDResult(
            v_sorted.reshape(batch_shape + v_sorted.shape[-2:]),
            s_out,
            _mt(u_final).reshape(batch_shape + (u_final.shape[-1], u_final.shape[-2])),
        )
    return SVDResult(
        u_final.reshape(batch_shape + u_final.shape[-2:]),
        s_out,
        vh_final.reshape(batch_shape + vh_final.shape[-2:]),
    )


def svdvals(a: Any, *, device: Optional[Device] = None) -> Array:
    """Compute singular values of matrix/batch ``a`` on GPU."""
    return svd(a, compute_uv=False, device=device)  # type: ignore[return-value]


def pinv(
    a: Any,
    rcond: Any = None,
    hermitian: builtins.bool = False,
    *,
    rtol: Any = None,
    device: Optional[Device] = None,
) -> Array:
    """Compute the Moore-Penrose pseudoinverse of matrix/batch ``a`` on GPU."""
    dev = device or (_as_gpu(a).device if isinstance(a, Array) else default_device())
    arr = _as_gpu(a, device=dev)
    if hermitian or np.issubdtype(arr.dtype, np.complexfloating):
        if np.issubdtype(arr.dtype, np.complexfloating) and arr.dtype == complex128:
            _require_float64(dev, "complex128 pinv")
        if arr.dtype == float64:
            _require_float64(dev, "float64 pinv")
        dev._record_staged("pinv")
        x_np = arr.to_numpy()
        kw = {"hermitian": builtins.bool(hermitian)}
        if rtol is not None:
            res = np.linalg.pinv(x_np, rtol=rtol, **kw)
        elif rcond is not None:
            res = np.linalg.pinv(x_np, rcond=rcond, **kw)
        else:
            res = np.linalg.pinv(x_np, **kw)
        return asarray(res, dtype=arr.dtype, device=dev)
    arr, dt, _, _ = _linalg_dtype(arr, dev, "pinv")
    if arr.ndim < 2:
        raise ValueError(f"pinv requires at least 2D input (got shape {arr.shape})")
    u, s, vh = svd(arr, full_matrices=False, compute_uv=True, device=dev)
    M, N = arr.shape[-2], arr.shape[-1]
    if rtol is not None:
        tol_scale: Any = expand_dims(rtol, -1) if isinstance(rtol, Array) else rtol
    elif rcond is not None:
        tol_scale = rcond
    else:
        tol_scale = float(np.finfo(dt).eps) * builtins.max(M, N)
    s_max = gpu_max(s, axis=-1, keepdims=True)
    cutoff = s_max * tol_scale
    s_inv = where(s > cutoff, 1.0 / where(s > cutoff, s, 1.0), 0.0)
    return matmul(_mt(vh) * expand_dims(s_inv, -2), _mt(u))


def lstsq(
    a: Any,
    b: Any,
    rcond: Optional[float] = None,
    *,
    device: Optional[Device] = None,
) -> Tuple[Array, Array, Array, Array]:
    """Solve least-squares ``min ||a @ x - b||_2`` via GPU SVD."""
    dev = device or _peer_device(a, b)
    a_arr, b_arr, dt, _, _ = _linalg_promote(_as_gpu(a, device=dev), _as_gpu(b, device=dev), dev, "lstsq")
    if a_arr.ndim != 2:
        raise ValueError(f"lstsq requires a 2D matrix a (got shape {a_arr.shape})")
    M, N = a_arr.shape
    squeeze_rhs = b_arr.ndim == 1
    b_mat = expand_dims(b_arr, -1) if squeeze_rhs else b_arr
    if b_mat.ndim != 2 or b_mat.shape[0] != M:
        raise ValueError(f"lstsq shape mismatch: a={a_arr.shape}, b={b_arr.shape}")
    u, s, vh = svd(a_arr, full_matrices=False, compute_uv=True, device=dev)
    scale = float(np.finfo(dt).eps) * builtins.max(M, N) if rcond is None else float(rcond)
    s_max = gpu_max(s)
    cutoff = s_max * scale
    mask = s > cutoff
    rank = gpu_sum(mask.astype(int32))
    s_inv = where(mask, 1.0 / where(mask, s, 1.0), 0.0)
    x_mat = matmul(_mt(vh), expand_dims(s_inv, -1) * matmul(_mt(u), b_mat))
    r_int = int(rank.to_numpy()) if b_mat.size > 0 else 0
    if M > N and r_int == N:
        diff = b_mat - matmul(a_arr, x_mat)
        resid = gpu_sum(diff * diff, axis=0)
    else:
        resid = Array(_alloc_out(dev, (0,), dt), (0,), dtype=dt)
    x_out = squeeze(x_mat, axis=-1) if squeeze_rhs else x_mat
    return x_out, resid, rank, s


def matrix_rank(
    A: Any,
    tol: Optional[float] = None,
    *,
    rtol: Optional[float] = None,
    device: Optional[Device] = None,
) -> Array:
    """Compute the numerical rank of matrix/batch ``A`` via GPU SVD."""
    dev = device or (_as_gpu(A).device if isinstance(A, Array) else default_device())
    arr = _as_gpu(A, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        dt = _complex_host_real_dtype(arr, dev, "matrix_rank")
    else:
        arr, dt, _, _ = _linalg_dtype(arr, dev, "matrix_rank")
    if arr.ndim < 2:
        return (gpu_any(arr != 0.0)).astype(int32)
    s = svdvals(arr, device=dev)
    if s.size == 0:
        return zeros(arr.shape[:-2], dtype=int32, device=dev)
    if tol is not None:
        cutoff: Any = tol if isinstance(tol, Array) else float(tol)
    else:
        scale: Any = (
            float(np.finfo(dt).eps) * builtins.max(arr.shape[-2], arr.shape[-1])
            if rtol is None
            else (expand_dims(rtol, -1) if isinstance(rtol, Array) else float(rtol))
        )
        cutoff = gpu_max(s, axis=-1, keepdims=True) * scale
    return gpu_sum((s > cutoff).astype(int32), axis=-1)


def cond(x: Any, p: Any = None, *, device: Optional[Device] = None) -> Array:
    """Compute the condition number of matrix/batch ``x`` on GPU."""
    if p in (None, 2, -2):
        s = svdvals(x, device=device)
        s_hi = gpu_max(s, axis=-1)
        s_lo = gpu_min(s, axis=-1)
        safe_lo = where(s_lo == 0.0, 1.0, s_lo)
        ratio = where(s_lo == 0.0, math.inf, s_hi / safe_lo)
        return (1.0 / ratio) if p == -2 else ratio
    if p == "fro":
        return norm(x, ord="fro", axis=(-2, -1)) * norm(inv(x, device=device), ord="fro", axis=(-2, -1))
    return norm(x, ord=p, axis=(-2, -1)) * norm(inv(x, device=device), ord=p, axis=(-2, -1))


# ---------------------------------------------------------------------------
# Array API linalg helpers: tensordot, cross, matrix_power
# ---------------------------------------------------------------------------

def tensordot(x1: Any, x2: Any, /, *, axes: Any = 2) -> Array:
    """Array API ``linalg.tensordot(x1, x2, *, axes=2)`` on GPU."""
    a = _as_gpu(x1)
    b = _as_gpu(x2, device=a.device)
    if isinstance(axes, (int, np.integer)) and not isinstance(axes, (builtins.bool, np.bool_)):
        n = int(axes)
        if n < 0:
            raise ValueError(f"axes must be non-negative, got {n}")
        if n > a.ndim or n > b.ndim:
            raise ValueError(f"axes={n} exceeds input dimensions ({a.ndim}, {b.ndim})")
        axes_a = list(range(a.ndim - n, a.ndim)) if n else []
        axes_b = list(range(n)) if n else []
    else:
        try:
            axes_a_raw, axes_b_raw = axes
        except Exception as exc:
            raise ValueError("axes must be an int or a tuple of two sequences of ints") from exc
        axes_a = [_normalize_axis(ax, a.ndim) for ax in axes_a_raw]
        axes_b = [_normalize_axis(ax, b.ndim) for ax in axes_b_raw]
    if len(axes_a) != len(axes_b):
        raise ValueError("axes_a and axes_b must have the same length")
    if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
        raise ValueError("axes must not contain duplicate axes")
    for ax, bx in zip(axes_a, axes_b):
        if a.shape[ax] != b.shape[bx]:
            raise ValueError(
                f"contracted axes have mismatched sizes: {a.shape[ax]} vs {b.shape[bx]}"
            )
    free_a = [i for i in range(a.ndim) if i not in axes_a]
    free_b = [i for i in range(b.ndim) if i not in axes_b]
    out_shape = tuple(a.shape[i] for i in free_a) + tuple(b.shape[i] for i in free_b)
    result_dtype = _promote(a.dtype, b.dtype)
    if not axes_a:
        aa = reshape(a, a.shape + (1,) * b.ndim)
        bb = reshape(b, (1,) * a.ndim + b.shape)
        return multiply(aa, bb)
    k = _prod(tuple(a.shape[i] for i in axes_a))
    if k == 0 or _prod(out_shape) == 0:
        return zeros(out_shape, dtype=result_dtype, device=a.device)
    ap = permute_dims(a, tuple(free_a + axes_a))
    bp = permute_dims(b, tuple(axes_b + free_b))
    m = _prod(tuple(a.shape[i] for i in free_a))
    n_out = _prod(tuple(b.shape[i] for i in free_b))
    a2 = reshape(ap, (m, k))
    b2 = reshape(bp, (k, n_out))
    if result_dtype in (int32, np.dtype(np.bool_)):
        out = matmul(a2.astype(float32), b2.astype(float32)).astype(result_dtype)
    else:
        out = matmul(a2, b2)
    return reshape(out, out_shape)


def cross(x1: Any, x2: Any, /, *, axis: int = -1) -> Array:
    """Array API ``linalg.cross(x1, x2, *, axis=-1)`` for 3-component vectors on GPU."""
    a = _as_gpu(x1)
    b = _as_gpu(x2, device=a.device)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("cross requires at least one dimension")
    shape = _broadcast_shapes(a.shape, b.shape)
    ax = _normalize_axis(axis, len(shape))
    if shape[ax] != 3:
        raise ValueError(f"cross requires size 3 along axis {ax}, got {shape[ax]}")
    ap = moveaxis(broadcast_to(a, shape), ax, -1)
    bp = moveaxis(broadcast_to(b, shape), ax, -1)
    a0, a1, a2 = ap[..., 0], ap[..., 1], ap[..., 2]
    b0, b1, b2 = bp[..., 0], bp[..., 1], bp[..., 2]
    out = stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), axis=-1)
    return moveaxis(out, -1, ax)


def matrix_power(x: Any, n: int, /) -> Array:
    """Array API ``linalg.matrix_power(x, n)`` for square matrices/batches on GPU."""
    if isinstance(n, (builtins.bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"matrix_power requires an integer exponent, got {type(n).__name__}")
    n = int(n)
    a = _as_gpu(x)
    if a.ndim < 2:
        raise ValueError(f"matrix_power requires at least 2 dimensions, got shape {a.shape}")
    if a.shape[-2] != a.shape[-1]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    size = a.shape[-1]
    if a.ndim > 2 and n == 0:
        ident = eye(size, dtype=a.dtype, device=a.device)
        ident = reshape(ident, (1,) * (a.ndim - 2) + (size, size))
        return broadcast_to(ident, a.shape)
    if n == 0:
        return eye(size, dtype=a.dtype, device=a.device)
    if n < 0:
        a = inv(a)
        n = -n
    result: Optional[Array] = None
    base = a
    while n:
        if n & 1:
            result = base if result is None else matmul(result, base)
        n >>= 1
        if n:
            base = matmul(base, base)
    assert result is not None
    return result


# ---------------------------------------------------------------------------
# Norms and multi_dot
# ---------------------------------------------------------------------------

def vector_norm(
    x: Any,
    *,
    axis: Any = None,
    keepdims: builtins.bool = False,
    ord: Union[int, float] = 2,
    device: Optional[Device] = None,
) -> Array:
    dev = device or (_as_gpu(x).device if isinstance(x, Array) else default_device())
    arr = _as_gpu(x, device=dev)
    if ord == math.inf:
        real_dt = float64 if arr.dtype in (float64, complex128) else float32
        if axis is None and arr.size == 0:
            if real_dt == float64:
                _require_float64(dev, "float64 vector_norm")
            return zeros((), dtype=real_dt, device=dev)
        if axis is not None:
            ax = _normalize_axis(int(axis), arr.ndim)
            if arr.shape[ax] == 0:
                out_shape = list(arr.shape)
                if keepdims:
                    out_shape[ax] = 1
                else:
                    del out_shape[ax]
                if real_dt == float64:
                    _require_float64(dev, "float64 vector_norm")
                return zeros(tuple(out_shape), dtype=real_dt, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "vector_norm")
        a_np = np.abs(arr.to_numpy())
        ax = axis
        if ord == 2:
            res_np = np.sqrt(np.sum(a_np * a_np, axis=ax, keepdims=keepdims))
        elif ord == 1:
            res_np = np.sum(a_np, axis=ax, keepdims=keepdims)
        elif ord == math.inf:
            res_np = np.max(a_np, axis=ax, keepdims=keepdims)
        elif ord == -math.inf:
            res_np = np.min(a_np, axis=ax, keepdims=keepdims)
        elif ord == 0:
            res_np = np.sum(a_np != 0, axis=ax, keepdims=keepdims)
        else:
            pf = float(ord)
            res_np = np.sum(a_np ** pf, axis=ax, keepdims=keepdims) ** (1.0 / pf)
        return asarray(np.asarray(res_np, dtype=real_dt), dtype=real_dt, device=dev)
    arr, _, _, _ = _linalg_dtype(arr, dev, "vector_norm")
    if ord == 2:
        return sqrt(gpu_sum(arr * arr, axis=axis, keepdims=keepdims))
    if ord == 1:
        return gpu_sum(gpu_abs(arr), axis=axis, keepdims=keepdims)
    if ord == math.inf:
        return gpu_max(gpu_abs(arr), axis=axis, keepdims=keepdims)
    if ord == -math.inf:
        return gpu_min(gpu_abs(arr), axis=axis, keepdims=keepdims)
    if ord == 0:
        return gpu_sum((arr != 0.0).astype(arr.dtype), axis=axis, keepdims=keepdims)
    pf = float(ord)
    return gpu_sum(gpu_abs(arr) ** pf, axis=axis, keepdims=keepdims) ** (1.0 / pf)


def matrix_norm(
    x: Any,
    *,
    keepdims: builtins.bool = False,
    ord: Any = "fro",
    device: Optional[Device] = None,
) -> Array:
    dev = device or (_as_gpu(x).device if isinstance(x, Array) else default_device())
    arr = _as_gpu(x, device=dev)
    if np.issubdtype(arr.dtype, np.complexfloating):
        real_dt = _complex_host_real_dtype(arr, dev, "matrix_norm")
        res_np = np.linalg.norm(
            arr.to_numpy(), ord=ord, axis=(-2, -1), keepdims=keepdims
        )
        return asarray(np.asarray(res_np, dtype=real_dt), dtype=real_dt, device=dev)
    arr, _, _, _ = _linalg_dtype(arr, dev, "matrix_norm")
    if ord in ("fro", None):
        return sqrt(gpu_sum(arr * arr, axis=(-2, -1), keepdims=keepdims))
    if ord == "nuc":
        res = gpu_sum(svdvals(arr, device=dev), axis=-1)
        return expand_dims(expand_dims(res, -1), -1) if keepdims else res
    if ord == 2:
        res = gpu_max(svdvals(arr, device=dev), axis=-1)
        return expand_dims(expand_dims(res, -1), -1) if keepdims else res
    if ord == -2:
        res = gpu_min(svdvals(arr, device=dev), axis=-1)
        return expand_dims(expand_dims(res, -1), -1) if keepdims else res
    if ord == 1:
        col_sums = gpu_sum(gpu_abs(arr), axis=-2, keepdims=keepdims)
        return gpu_max(col_sums, axis=-1, keepdims=keepdims)
    if ord == -1:
        col_sums = gpu_sum(gpu_abs(arr), axis=-2, keepdims=keepdims)
        return gpu_min(col_sums, axis=-1, keepdims=keepdims)
    if ord == math.inf:
        row_sums = gpu_sum(gpu_abs(arr), axis=-1, keepdims=keepdims)
        return gpu_max(row_sums, axis=-2 if keepdims else -1, keepdims=keepdims)
    if ord == -math.inf:
        row_sums = gpu_sum(gpu_abs(arr), axis=-1, keepdims=keepdims)
        return gpu_min(row_sums, axis=-2 if keepdims else -1, keepdims=keepdims)
    raise ValueError(f"Invalid norm order {ord!r} for matrices")


def norm(
    x: Any,
    ord: Any = None,
    axis: Any = None,
    keepdims: builtins.bool = False,
    *,
    device: Optional[Device] = None,
) -> Array:
    """Compute vector or matrix norm on GPU matching ``np.linalg.norm``."""
    dev = device or (_as_gpu(x).device if isinstance(x, Array) else default_device())
    arr = _as_gpu(x, device=dev)
    if axis is None:
        if ord is not None and arr.ndim not in (1, 2):
            raise ValueError("Improper number of dimensions to norm.")
        if arr.ndim == 2 and ord not in (None,):
            return matrix_norm(arr, ord=ord, keepdims=keepdims, device=dev)
        if arr.ndim == 2 and ord is None:
            return matrix_norm(arr, ord="fro", keepdims=keepdims, device=dev)
        return vector_norm(arr, ord=2 if ord is None else ord, axis=None, keepdims=keepdims, device=dev)
    if isinstance(axis, tuple) and len(axis) == 2:
        ax0 = _normalize_axis(axis[0], arr.ndim)
        ax1 = _normalize_axis(axis[1], arr.ndim)
        if ax0 == ax1:
            raise ValueError("Duplicate axes given.")
        # Move the two norm axes to (-2, -1)
        rest = [i for i in range(arr.ndim) if i not in (ax0, ax1)]
        from .array import permute_dims

        perm = tuple(rest) + (ax0, ax1)
        moved = permute_dims(arr, perm)
        res = matrix_norm(moved, ord="fro" if ord is None else ord, keepdims=False, device=dev)
        if keepdims:
            out_shape = list(arr.shape)
            out_shape[ax0] = 1
            out_shape[ax1] = 1
            res = res.reshape(tuple(out_shape))
        return res
    return vector_norm(arr, ord=2 if ord is None else ord, axis=axis, keepdims=keepdims, device=dev)


def multi_dot(arrays: Sequence[Any], *, device: Optional[Device] = None) -> Array:
    """Compute the dot product of two or more arrays with optimal parenthesization."""
    arrs = list(arrays)
    n = len(arrs)
    if n < 2:
        raise ValueError("multi_dot requires at least 2 arrays")
    dev = device or _peer_device(*arrs)
    gpu_arrs: List[Array] = [_as_gpu(a, device=dev) for a in arrs]
    if n == 2:
        return matmul(gpu_arrs[0], gpu_arrs[1])
    # Matrix-chain DP for optimal cost ordering (matches np.linalg.multi_dot).
    first_1d = gpu_arrs[0].ndim == 1
    last_1d = gpu_arrs[-1].ndim == 1
    mats = list(gpu_arrs)
    if first_1d:
        mats[0] = expand_dims(mats[0], 0)
    if last_1d:
        mats[-1] = expand_dims(mats[-1], -1)
    dims = [m.shape[0] for m in mats] + [mats[-1].shape[1]]
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = math.inf
            best_k = i
            for k in range(i, j):
                c = cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if c < best:
                    best = c
                    best_k = k
            cost[i][j] = int(best)
            split[i][j] = best_k

    def _eval(i: int, j: int) -> Array:
        if i == j:
            return mats[i]
        k = split[i][j]
        return matmul(_eval(i, k), _eval(k + 1, j))

    res = _eval(0, n - 1)
    if first_1d and last_1d:
        return res.reshape(())
    if first_1d:
        return squeeze(res, axis=0)
    if last_1d:
        return squeeze(res, axis=-1)
    return res


__all__ = [
    "EigResult",
    "EighResult",
    "QRResult",
    "SVDResult",
    "SlogdetResult",
    "cho_factor",
    "cho_solve",
    "cholesky",
    "cond",
    "cross",
    "det",
    "diagonal",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "inv",
    "lstsq",
    "lu_factor",
    "lu_solve",
    "matmul",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_transpose",
    "multi_dot",
    "norm",
    "outer",
    "pinv",
    "qr",
    "slogdet",
    "solve",
    "solve_triangular",
    "svd",
    "svdvals",
    "tensordot",
    "trace",
    "vecdot",
    "vector_norm",
]

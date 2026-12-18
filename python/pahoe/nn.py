"""Subgroup-accelerated neural-network primitives backed by shaders/array/ml.slang."""

from __future__ import annotations

import math
import struct
from typing import Optional

import numpy as np

from .array import Array, _prod, permute_dims


def softmax(x: Array, axis: int = -1, *, log: bool = False) -> Array:
    """Numerically stable subgroup-accelerated softmax (or log-softmax) along ``axis``."""
    ax = axis % x.ndim
    if ax != x.ndim - 1:
        perm = list(range(x.ndim))
        perm[ax], perm[-1] = perm[-1], perm[ax]
        y = softmax(permute_dims(x, perm), axis=-1, log=log)
        return permute_dims(y, perm)

    D = x.shape[-1]
    rows = x.size // D
    dev = x.device
    out_buf = dev.buffer(x.shape, np.float32)
    kern = dev.cached_kernel("array/ml.slang", entry="softmax_last", num_buffers=4, push_bytes=24)
    push = struct.pack("<IIIIfI", rows, D, 1 if log else 0, 0, 0.0, 0)
    kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], (rows, 1, 1), push=push)
    return Array(out_buf, x.shape)


def log_softmax(x: Array, axis: int = -1) -> Array:
    """Numerically stable subgroup-accelerated log-softmax along ``axis``."""
    return softmax(x, axis=axis, log=True)


def rmsnorm(x: Array, weight: Array, eps: float = 1e-6) -> Array:
    """Subgroup-accelerated RMSNorm over the last dimension."""
    D = x.shape[-1]
    if weight.shape != (D,):
        raise ValueError(f"rmsnorm weight must have shape ({D},), got {weight.shape}")
    rows = x.size // D
    dev = x.device
    out_buf = dev.buffer(x.shape, np.float32)
    kern = dev.cached_kernel("array/ml.slang", entry="rmsnorm_last", num_buffers=4, push_bytes=24)
    push = struct.pack("<IIIIfI", rows, D, 0, 0, float(eps), 0)
    kern.dispatch([x.buffer, weight.buffer, weight.buffer, out_buf], (rows, 1, 1), push=push)
    return Array(out_buf, x.shape)


def layernorm(x: Array, weight: Array, bias: Array, eps: float = 1e-5) -> Array:
    """Subgroup-accelerated LayerNorm over the last dimension."""
    D = x.shape[-1]
    if weight.shape != (D,) or bias.shape != (D,):
        raise ValueError(f"layernorm weight/bias must have shape ({D},), got {weight.shape}/{bias.shape}")
    rows = x.size // D
    dev = x.device
    out_buf = dev.buffer(x.shape, np.float32)
    kern = dev.cached_kernel("array/ml.slang", entry="layernorm_last", num_buffers=4, push_bytes=24)
    push = struct.pack("<IIIIfI", rows, D, 0, 0, float(eps), 0)
    kern.dispatch([x.buffer, weight.buffer, bias.buffer, out_buf], (rows, 1, 1), push=push)
    return Array(out_buf, x.shape)


def fused_attention(
    q: Array,
    k: Array,
    v: Array,
    *,
    scale: Optional[float] = None,
    causal: bool = False,
) -> Array:
    """FlashAttention-style single-pass online-softmax attention (zero N x M VRAM matrix).

    Supports shapes ``(N, D)``, ``(H, N, D)``, or ``(B, H, N, D)`` with ``D <= 128``.
    """
    if q.ndim not in (2, 3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError(f"q, k, v must have matching rank 2..4 (got {q.shape}, {k.shape}, {v.shape})")
    N, D = q.shape[-2], q.shape[-1]
    M, Dk = k.shape[-2], k.shape[-1]
    if D != Dk or v.shape[-2] != M or v.shape[-1] != D:
        raise ValueError(f"Incompatible Q/K/V shapes: {q.shape}, {k.shape}, {v.shape}")
    if D > 128:
        raise ValueError(f"fused_attention supports head_dim D <= 128 (got {D})")
    if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2]:
        raise ValueError(f"Batch/head dims must match: {q.shape}, {k.shape}, {v.shape}")

    BH = _prod(q.shape[:-2]) if q.ndim > 2 else 1
    sc = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)

    dev = q.device
    out_buf = dev.buffer(q.shape, np.float32)
    kern = dev.cached_kernel("array/ml.slang", entry="fused_attention", num_buffers=4, push_bytes=24)
    push = struct.pack("<IIIIfI", BH, N, M, D, sc, 1 if causal else 0)
    kern.dispatch([q.buffer, k.buffer, v.buffer, out_buf], ((N + 3) // 4, BH, 1), push=push)
    return Array(out_buf, q.shape)


__all__ = ["softmax", "log_softmax", "rmsnorm", "layernorm", "fused_attention"]

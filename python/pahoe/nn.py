"""Subgroup-accelerated neural-network primitives backed by shaders/array/ml.slang."""

from __future__ import annotations

import math
import struct
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .array import (
    Array,
    _prod,
    arange,
    cos,
    expand_dims,
    float32,
    logaddexp,
    mean,
    permute_dims,
    silu,
    sin,
    sqrt,
    take,
    where,
    zeros,
)
from .array import abs as gpu_abs
from .array import sum as gpu_sum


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
    x = x.contiguous()
    out_buf = dev.buffer(x.shape, np.float32)
    entry = "softmax_last_w64" if D <= 1024 else "softmax_last"
    kern = dev.cached_kernel("array/ml.slang", entry=entry, num_buffers=4, push_bytes=24)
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
    x = x.contiguous()
    weight = weight.contiguous()
    out_buf = dev.buffer(x.shape, np.float32)
    entry = "rmsnorm_last_w64" if D <= 1024 else "rmsnorm_last"
    kern = dev.cached_kernel("array/ml.slang", entry=entry, num_buffers=4, push_bytes=24)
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
    x = x.contiguous()
    weight = weight.contiguous()
    bias = bias.contiguous()
    out_buf = dev.buffer(x.shape, np.float32)
    entry = "layernorm_last_w64" if D <= 1024 else "layernorm_last"
    kern = dev.cached_kernel("array/ml.slang", entry=entry, num_buffers=4, push_bytes=24)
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
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out_buf = dev.buffer(q.shape, np.float32)
    kern = dev.cached_kernel("array/ml.slang", entry="fused_attention", num_buffers=4, push_bytes=24)
    # aux2 bit 0 = causal; bit 1 = force the shared-memory sub-warp reduction
    # (Intel ANV Mesa 25.2.8 miscompiles subgroup ops in this kernel).
    flags = (1 if causal else 0) | (2 if int(dev.info().vendor_id) == 0x8086 else 0)
    push = struct.pack("<IIIIfI", BH, N, M, D, sc, flags)
    kern.dispatch([q.buffer, k.buffer, v.buffer, out_buf], ((N + 7) // 8, BH, 1), push=push)
    return Array(out_buf, q.shape)


_TORCH_OPS_SHADER = "nn/torch_ops.slang"


def _pack_torch_pc(
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    p4: int = 0,
    p5: int = 0,
    p6: int = 0,
    p7: int = 0,
    p8: int = 0,
    p9: int = 0,
    p10: int = 0,
    p11: int = 0,
    p12: int = 0,
    p13: int = 0,
    f0: float = 0.0,
    f1: float = 0.0,
) -> bytes:
    return struct.pack(
        "<8I2i4I2f",
        int(p0), int(p1), int(p2), int(p3), int(p4), int(p5), int(p6), int(p7),
        int(p8), int(p9), int(p10), int(p11), int(p12), int(p13), float(f0), float(f1),
    )


def _pair(val: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(val, (int, np.integer)):
        return int(val), int(val)
    seq = tuple(int(v) for v in val)
    if len(seq) != 2:
        raise ValueError(f"Expected int or length-2 sequence, got {val!r}")
    return seq[0], seq[1]


def conv1d(
    x: Array,
    weight: Array,
    bias: Optional[Array] = None,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> Array:
    """Batched 1D convolution ``(B, C_in, L_in)`` x ``(C_out, C_in/groups, K)`` on GPU."""
    if x.ndim != 3 or weight.ndim != 3:
        raise ValueError(f"conv1d expects 3D x and weight (got {x.shape}, {weight.shape})")
    B, C_in, L_in = x.shape
    C_out, cin_g, K = weight.shape
    if groups < 1 or C_in % groups != 0 or C_out % groups != 0 or cin_g != C_in // groups:
        raise ValueError(f"Incompatible conv1d channels/groups: C_in={C_in}, C_out={C_out}, cin_g={cin_g}, groups={groups}")
    if bias is not None and bias.shape != (C_out,):
        raise ValueError(f"conv1d bias must have shape ({C_out},), got {bias.shape}")
    L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    if L_out < 0:
        raise ValueError(f"Invalid conv1d output length {L_out}")
    dev = x.device
    out_shape = (B, C_out, L_out)
    out_buf = dev.buffer(out_shape, np.float32)
    n = B * C_out * L_out
    if n > 0:
        x = x.contiguous()
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="conv1d_f32", num_buffers=4, push_bytes=64)
        b_buf = bias.buffer if bias is not None else weight.buffer
        push = _pack_torch_pc(
            n, C_in, C_out, L_in, L_out, K, stride, groups,
            padding, 0, dilation, 1 if bias is not None else 0,
        )
        kern.dispatch([x.buffer, weight.buffer, b_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=float32)


def conv2d(
    x: Array,
    weight: Array,
    bias: Optional[Array] = None,
    *,
    stride: Union[int, Sequence[int]] = 1,
    padding: Union[int, Sequence[int]] = 0,
    dilation: Union[int, Sequence[int]] = 1,
    groups: int = 1,
) -> Array:
    """Batched 2D convolution ``(B, C_in, H, W)`` x ``(C_out, C_in/groups, KH, KW)`` on GPU."""
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError(f"conv2d expects 4D x and weight (got {x.shape}, {weight.shape})")
    B, C_in, H_in, W_in = x.shape
    C_out, cin_g, KH, KW = weight.shape
    if groups < 1 or C_in % groups != 0 or C_out % groups != 0 or cin_g != C_in // groups:
        raise ValueError(f"Incompatible conv2d channels/groups: C_in={C_in}, C_out={C_out}, cin_g={cin_g}, groups={groups}")
    if bias is not None and bias.shape != (C_out,):
        raise ValueError(f"conv2d bias must have shape ({C_out},), got {bias.shape}")
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    H_out = (H_in + 2 * ph - dh * (KH - 1) - 1) // sh + 1
    W_out = (W_in + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    if H_out < 0 or W_out < 0:
        raise ValueError(f"Invalid conv2d output shape ({H_out}, {W_out})")
    dev = x.device
    out_shape = (B, C_out, H_out, W_out)
    out_buf = dev.buffer(out_shape, np.float32)
    n = B * C_out * H_out * W_out
    if n > 0:
        x = x.contiguous()
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="conv2d_f32", num_buffers=4, push_bytes=64)
        b_buf = bias.buffer if bias is not None else weight.buffer
        push = _pack_torch_pc(
            n, C_in, C_out, groups, H_out, W_out, sh, sw,
            ph, pw,
            (dh & 0xFFFF) | ((dw & 0xFFFF) << 16),
            1 if bias is not None else 0,
            (H_in & 0xFFFF) | ((W_in & 0xFFFF) << 16),
            (KH & 0xFFFF) | ((KW & 0xFFFF) << 16),
        )
        kern.dispatch([x.buffer, weight.buffer, b_buf, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=float32)


def _pool2d(
    x: Array,
    kernel_size: Union[int, Sequence[int]],
    stride: Optional[Union[int, Sequence[int]]],
    padding: Union[int, Sequence[int]],
    mode: int,
) -> Array:
    if x.ndim != 4:
        raise ValueError(f"pool2d expects 4D input (B, C, H, W), got {x.shape}")
    B, C, H_in, W_in = x.shape
    KH, KW = _pair(kernel_size)
    sh, sw = (KH, KW) if stride is None else _pair(stride)
    ph, pw = _pair(padding)
    H_out = (H_in + 2 * ph - KH) // sh + 1
    W_out = (W_in + 2 * pw - KW) // sw + 1
    dev = x.device
    out_shape = (B, C, H_out, W_out)
    out_buf = dev.buffer(out_shape, np.float32)
    n = B * C * H_out * W_out
    if n > 0:
        x = x.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="pool2d_f32", num_buffers=4, push_bytes=64)
        push = _pack_torch_pc(
            n, C, 0, 0, H_out, W_out, sh, sw, ph, pw, 0, mode,
            (H_in & 0xFFFF) | ((W_in & 0xFFFF) << 16),
            (KH & 0xFFFF) | ((KW & 0xFFFF) << 16),
        )
        kern.dispatch([x.buffer, x.buffer, x.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, out_shape, dtype=float32)


def max_pool2d(
    x: Array,
    kernel_size: Union[int, Sequence[int]],
    *,
    stride: Optional[Union[int, Sequence[int]]] = None,
    padding: Union[int, Sequence[int]] = 0,
) -> Array:
    """2D max pooling on GPU over ``(B, C, H, W)``."""
    return _pool2d(x, kernel_size, stride, padding, mode=0)


def avg_pool2d(
    x: Array,
    kernel_size: Union[int, Sequence[int]],
    *,
    stride: Optional[Union[int, Sequence[int]]] = None,
    padding: Union[int, Sequence[int]] = 0,
    count_include_pad: bool = True,
) -> Array:
    """2D average pooling on GPU over ``(B, C, H, W)``."""
    return _pool2d(x, kernel_size, stride, padding, mode=2 if count_include_pad else 1)


def group_norm(
    x: Array,
    num_groups: int,
    weight: Optional[Array] = None,
    bias: Optional[Array] = None,
    *,
    eps: float = 1e-5,
) -> Array:
    """GroupNorm over ``(B, C, ...)`` on GPU."""
    if x.ndim < 2:
        raise ValueError(f"group_norm expects at least 2D input (got {x.shape})")
    B, C = x.shape[0], x.shape[1]
    G = int(num_groups)
    if G < 1 or C % G != 0:
        raise ValueError(f"num_groups ({G}) must divide channels ({C})")
    if weight is not None and bias is None or weight is None and bias is not None:
        raise ValueError("group_norm requires both weight and bias or neither")
    if weight is not None and (weight.shape != (C,) or bias.shape != (C,)):  # type: ignore[union-attr]
        raise ValueError(f"group_norm weight/bias must have shape ({C},)")
    S = _prod(x.shape[2:]) if x.ndim > 2 else 1
    dev = x.device
    out_buf = dev.buffer(x.shape, np.float32)
    n_wg = B * G
    if n_wg > 0:
        x = x.contiguous()
        if weight is not None:
            weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="group_norm_f32", num_buffers=4, push_bytes=64)
        w_buf = weight.buffer if weight is not None else x.buffer
        b_buf = bias.buffer if bias is not None else x.buffer
        push = _pack_torch_pc(n_wg, C, S, G, 0, 0, 0, 0, 0, 0, 0, 1 if weight is not None else 0, 0, 0, float(eps))
        kern.dispatch([x.buffer, w_buf, b_buf, out_buf], (n_wg, 1, 1), push=push)
    return Array(out_buf, x.shape, dtype=float32)


def batch_norm(
    x: Array,
    running_mean: Optional[Array] = None,
    running_var: Optional[Array] = None,
    weight: Optional[Array] = None,
    bias: Optional[Array] = None,
    *,
    eps: float = 1e-5,
) -> Array:
    """BatchNorm over ``(B, C, ...)`` on GPU (uses running stats when given, else batch stats)."""
    if x.ndim < 2:
        raise ValueError(f"batch_norm expects at least 2D input (got {x.shape})")
    C = x.shape[1]
    b_shape = (1, C) + (1,) * (x.ndim - 2)
    axes = (0,) + tuple(range(2, x.ndim))
    mu = running_mean.reshape(b_shape) if running_mean is not None else mean(x, axis=axes, keepdims=True)
    if running_var is not None:
        v = running_var.reshape(b_shape)
    else:
        diff = x - mu
        v = mean(diff * diff, axis=axes, keepdims=True)
    y = (x - mu) / sqrt(v + float(eps))
    if weight is not None:
        y = y * weight.reshape(b_shape)
    if bias is not None:
        y = y + bias.reshape(b_shape)
    return y


def embedding(weight: Array, indices: Array) -> Array:
    """Embedding table lookup on GPU: ``weight[indices]``."""
    if weight.ndim != 2:
        raise ValueError(f"embedding weight must be 2D (V, D), got {weight.shape}")
    return take(weight, indices, axis=0, mode="raise")


def swiglu(gate: Array, up: Array) -> Array:
    """SwiGLU activation on GPU: ``silu(gate) * up``."""
    return silu(gate) * up


def rope(x: Array, *, base: float = 10000.0, offset: int = 0) -> Array:
    """Rotary Positional Embedding (RoPE) on GPU for ``(..., T, D)`` (even ``D``)."""
    T, D = x.shape[-2], x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"rope requires even head_dim D, got {D}")
    half = D // 2
    dev = x.device
    pos = arange(offset, offset + T, dtype=float32, device=dev)
    idx = arange(0, half, dtype=float32, device=dev)
    inv_freq = (float(base) ** (-2.0 * idx / float(D)))
    angles = expand_dims(pos, 1) * expand_dims(inv_freq, 0)  # (T, half)
    c = cos(angles)
    s = sin(angles)
    x1 = x[..., :half]
    x2 = x[..., half:]
    from .array import concat

    return concat([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def _reduce_loss(per_elem: Array, reduction: str) -> Array:
    if reduction == "none":
        return per_elem
    if reduction == "sum":
        return gpu_sum(per_elem)
    if reduction == "mean":
        return mean(per_elem)
    raise ValueError(f"Invalid reduction={reduction!r}; expected 'none', 'sum', or 'mean'")


def cross_entropy(
    logits: Array,
    targets: Array,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> Array:
    """Numerically stable cross-entropy loss on GPU for ``logits (N, C)`` and ``int32 targets (N,)``."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(f"cross_entropy expects logits (N, C) and targets (N,), got {logits.shape}, {targets.shape}")
    N, C = logits.shape
    dev = logits.device
    out_buf = dev.buffer((N,), np.float32)
    if N > 0:
        logits = logits.contiguous()
        targets = targets.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="cross_entropy_f32", num_buffers=4, push_bytes=64)
        push = _pack_torch_pc(N, C, 0, 0, 0, 0, 0, 0, int(ignore_index))
        kern.dispatch([logits.buffer, targets.buffer, logits.buffer, out_buf], ((N + 255) // 256, 1, 1), push=push)
    per_row = Array(out_buf, (N,), dtype=float32)
    if reduction == "mean":
        valid = targets != int(ignore_index)
        cnt = gpu_sum(valid.astype(float32))
        safe_cnt = where(cnt > 0.0, cnt, 1.0)
        return gpu_sum(per_row) / safe_cnt
    return _reduce_loss(per_row, reduction)


def bce_with_logits(logits: Array, targets: Array, *, reduction: str = "mean") -> Array:
    """Binary cross-entropy with logits on GPU (exact softplus)."""
    zero_s = zeros((), dtype=logits.dtype, device=logits.device)
    per = logaddexp(zero_s, logits) - targets * logits
    return _reduce_loss(per, reduction)


def mse_loss(input: Array, target: Array, *, reduction: str = "mean") -> Array:
    """Mean squared error loss on GPU."""
    diff = input - target
    return _reduce_loss(diff * diff, reduction)


def l1_loss(input: Array, target: Array, *, reduction: str = "mean") -> Array:
    """L1 (mean absolute error) loss on GPU."""
    return _reduce_loss(gpu_abs(input - target), reduction)


def smooth_l1_loss(input: Array, target: Array, *, beta: float = 1.0, reduction: str = "mean") -> Array:
    """Smooth L1 (Huber) loss on GPU."""
    b = float(beta)
    if b <= 0.0:
        return l1_loss(input, target, reduction=reduction)
    diff = gpu_abs(input - target)
    per = where(diff < b, 0.5 * diff * diff / b, diff - 0.5 * b)
    return _reduce_loss(per, reduction)


def adamw_step(
    param: Array,
    grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    step: int,
    *,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> Tuple[Array, Array, Array]:
    """Fused GPU AdamW step (updates ``param`` in-place, returns ``(param, exp_avg, exp_avg_sq)``)."""
    b1, b2 = float(betas[0]), float(betas[1])
    t = max(1, int(step))
    new_m = exp_avg * b1 + grad * (1.0 - b1)
    new_v = exp_avg_sq * b2 + (grad * grad) * (1.0 - b2)
    bc1_inv = 1.0 / (1.0 - b1**t)
    bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - b2**t)

    n = param.size
    if not param._writeable:
        raise ValueError("assignment destination is read-only")
    if n > 0:
        dev = param.device
        grad = grad.contiguous()
        new_m = new_m.contiguous()
        new_v = new_v.contiguous()
        kern = dev.cached_kernel(_TORCH_OPS_SHADER, entry="adamw_param_f32", num_buffers=4, push_bytes=64)
        bc1_u = struct.unpack("<I", struct.pack("<f", bc1_inv))[0]
        bc2_u = struct.unpack("<I", struct.pack("<f", bc2_sqrt_inv))[0]
        eps_u = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        push = _pack_torch_pc(
            n, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            bc1_u, bc2_u, eps_u, 0,
            float(lr), float(weight_decay),
        )
        if param._is_exact_flat:
            kern.dispatch([grad.buffer, new_m.buffer, new_v.buffer, param.buffer], ((n + 255) // 256, 1, 1), push=push)
        else:
            from ._array_core import _write_into
            tmp = param.copy()
            kern.dispatch([grad.buffer, new_m.buffer, new_v.buffer, tmp.buffer], ((n + 255) // 256, 1, 1), push=push)
            _write_into(param, tmp, casting="unsafe")
    return param, new_m, new_v


__all__ = [
    "adamw_step",
    "avg_pool2d",
    "batch_norm",
    "bce_with_logits",
    "conv1d",
    "conv2d",
    "cross_entropy",
    "embedding",
    "fused_attention",
    "group_norm",
    "l1_loss",
    "layernorm",
    "log_softmax",
    "max_pool2d",
    "mse_loss",
    "rmsnorm",
    "rope",
    "smooth_l1_loss",
    "softmax",
    "swiglu",
]

"""Optional PyTorch `torch.autograd.Function` bridge for `[Differentiable]` Slang kernels.

Uses `pahoe.Array`'s DLPack protocol so a PyTorch model can drop in a single custom
Vulkan/Slang forward + `bwd_diff()` kernel without migrating the rest of the codebase.
Zero hard dependency on PyTorch (`torch` is imported lazily).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple, Union

from . import nn as _pahoe_nn
from .array import Array, default_device, from_dlpack
from .runtime import Device


def _import_torch(caller: str = "torch_slang_op()") -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"{caller} requires optional dependency 'torch'. Install with: pip install torch"
        ) from exc
    return torch


def _tensor_to_pahoe(t: Any, dev: Device) -> Array:
    """Convert a PyTorch Tensor (CPU or GPU) to a Vulkan `pahoe.Array` via DLPack."""
    t_cpu = t.detach()
    if hasattr(t_cpu, "cpu"):
        t_cpu = t_cpu.cpu()
    if hasattr(t_cpu, "contiguous"):
        t_cpu = t_cpu.contiguous()
    return from_dlpack(t_cpu, device=dev)


def _pahoe_to_tensor(arr: Array, torch_mod: Any, *, like: Any = None) -> Any:
    """Convert a Vulkan `pahoe.Array` back to a PyTorch Tensor via DLPack."""
    out = torch_mod.from_dlpack(arr)
    if like is not None and hasattr(out, "to"):
        target_dev = getattr(like, "device", None)
        target_dtype = getattr(like, "dtype", None)
        if target_dev is not None and target_dtype is not None:
            out = out.to(device=target_dev, dtype=target_dtype)
    return out


def torch_slang_op(
    forward_fn: Callable[..., Array],
    backward_fn: Callable[..., Union[Array, Sequence[Optional[Array]]]],
    *,
    device: Optional[Device] = None,
    name: str = "PahoeSlangOp",
) -> Callable[..., Any]:
    """Wrap Slang `forward_fn(*pahoe_inputs) -> Array` and `backward_fn(grad_out, *saved_inputs)`
    as a drop-in PyTorch autograd operation (`torch.autograd.Function.apply`).

    Example
    -------
    ```python
    slang_silu = pahoe.torch_slang_op(fwd_silu, bwd_silu)
    y = slang_silu(x_torch)       # runs Slang on Vulkan via DLPack
    y.sum().backward()            # runs Slang bwd_diff() on Vulkan
    ```
    """
    torch = _import_torch()
    dev = device or default_device()

    class _PahoeAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, *tensors: Any) -> Any:
            p_inputs = tuple(_tensor_to_pahoe(t, dev) for t in tensors)
            out_arr = forward_fn(*p_inputs)
            if not isinstance(out_arr, Array):
                raise TypeError(
                    f"{name} forward_fn must return a pahoe.Array, got {type(out_arr).__name__}"
                )
            ctx._pahoe_inputs = p_inputs
            ctx._torch_inputs = tensors
            return _pahoe_to_tensor(out_arr, torch, like=tensors[0] if tensors else None)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Tuple[Any, ...]:
            p_grad_out = _tensor_to_pahoe(grad_output, dev)
            raw_grads = backward_fn(p_grad_out, *ctx._pahoe_inputs)
            if isinstance(raw_grads, Array):
                grad_seq: Sequence[Optional[Array]] = (raw_grads,)
            else:
                grad_seq = tuple(raw_grads)

            if len(grad_seq) != len(ctx._torch_inputs):
                raise ValueError(
                    f"{name} backward_fn returned {len(grad_seq)} gradients for "
                    f"{len(ctx._torch_inputs)} inputs"
                )

            out_grads = []
            for g, orig_t in zip(grad_seq, ctx._torch_inputs):
                if g is None:
                    out_grads.append(None)
                else:
                    if not isinstance(g, Array):
                        raise TypeError(
                            f"{name} backward_fn gradients must be pahoe.Array or None, got {type(g).__name__}"
                        )
                    out_grads.append(_pahoe_to_tensor(g, torch, like=orig_t))
            return tuple(out_grads)

    _PahoeAutogradFn.__name__ = name
    return _PahoeAutogradFn.apply


def torch_softmax(x: Any, dim: int = -1, *, device: Optional[Device] = None) -> Any:
    """Drop-in PyTorch wrapper for subgroup-accelerated Vulkan ``pahoe.nn.softmax``."""
    torch = _import_torch("torch_softmax()")
    dev = device or default_device()
    out = _pahoe_nn.softmax(_tensor_to_pahoe(x, dev), axis=dim)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_log_softmax(x: Any, dim: int = -1, *, device: Optional[Device] = None) -> Any:
    """Drop-in PyTorch wrapper for subgroup-accelerated Vulkan ``pahoe.nn.log_softmax``."""
    torch = _import_torch("torch_log_softmax()")
    dev = device or default_device()
    out = _pahoe_nn.log_softmax(_tensor_to_pahoe(x, dev), axis=dim)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_rmsnorm(x: Any, weight: Any, eps: float = 1e-6, *, device: Optional[Device] = None) -> Any:
    """Drop-in PyTorch wrapper for subgroup-accelerated Vulkan ``pahoe.nn.rmsnorm``."""
    torch = _import_torch("torch_rmsnorm()")
    dev = device or default_device()
    out = _pahoe_nn.rmsnorm(_tensor_to_pahoe(x, dev), _tensor_to_pahoe(weight, dev), eps=eps)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_layernorm(x: Any, weight: Any, bias: Any, eps: float = 1e-5, *, device: Optional[Device] = None) -> Any:
    """Drop-in PyTorch wrapper for subgroup-accelerated Vulkan ``pahoe.nn.layernorm``."""
    torch = _import_torch("torch_layernorm()")
    dev = device or default_device()
    out = _pahoe_nn.layernorm(
        _tensor_to_pahoe(x, dev),
        _tensor_to_pahoe(weight, dev),
        _tensor_to_pahoe(bias, dev),
        eps=eps,
    )
    return _pahoe_to_tensor(out, torch, like=x)


def torch_fused_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: Optional[float] = None,
    causal: bool = False,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for FlashAttention-style Vulkan ``pahoe.nn.fused_attention``."""
    torch = _import_torch("torch_fused_attention()")
    dev = device or default_device()
    out = _pahoe_nn.fused_attention(
        _tensor_to_pahoe(q, dev),
        _tensor_to_pahoe(k, dev),
        _tensor_to_pahoe(v, dev),
        scale=scale,
        causal=causal,
    )
    return _pahoe_to_tensor(out, torch, like=q)


def torch_rmsnorm_module(
    normalized_shape: int,
    *,
    eps: float = 1e-6,
    device: Optional[Device] = None,
) -> Any:
    """Create a ``torch.nn.Module`` backed by Vulkan Slang ``pahoe.nn.rmsnorm``."""
    torch = _import_torch("torch_rmsnorm_module()")
    dim = int(normalized_shape)

    class PahoeRMSNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((dim,), dtype=torch.float32))
            self.eps = float(eps)
            self._pahoe_device = device

        def forward(self, x: Any) -> Any:
            return torch_rmsnorm(x, self.weight, eps=self.eps, device=self._pahoe_device)

    return PahoeRMSNorm()


def torch_layernorm_module(
    normalized_shape: int,
    *,
    eps: float = 1e-5,
    device: Optional[Device] = None,
) -> Any:
    """Create a ``torch.nn.Module`` backed by Vulkan Slang ``pahoe.nn.layernorm``."""
    torch = _import_torch("torch_layernorm_module()")
    dim = int(normalized_shape)

    class PahoeLayerNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((dim,), dtype=torch.float32))
            self.bias = torch.nn.Parameter(torch.zeros((dim,), dtype=torch.float32))
            self.eps = float(eps)
            self._pahoe_device = device

        def forward(self, x: Any) -> Any:
            return torch_layernorm(x, self.weight, self.bias, eps=self.eps, device=self._pahoe_device)

    return PahoeLayerNorm()


def torch_fused_attention_module(
    *,
    scale: Optional[float] = None,
    causal: bool = False,
    device: Optional[Device] = None,
) -> Any:
    """Create a ``torch.nn.Module`` backed by Vulkan Slang ``pahoe.nn.fused_attention``."""
    torch = _import_torch("torch_fused_attention_module()")

    class PahoeFusedAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = scale
            self.causal = bool(causal)
            self._pahoe_device = device

        def forward(self, q: Any, k: Any, v: Any) -> Any:
            return torch_fused_attention(q, k, v, scale=self.scale, causal=self.causal, device=self._pahoe_device)

    return PahoeFusedAttention()


def torch_conv1d(
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.conv1d``."""
    torch = _import_torch("torch_conv1d()")
    dev = device or default_device()
    b = _tensor_to_pahoe(bias, dev) if bias is not None else None
    out = _pahoe_nn.conv1d(
        _tensor_to_pahoe(x, dev), _tensor_to_pahoe(weight, dev), b,
        stride=stride, padding=padding, dilation=dilation, groups=groups,
    )
    return _pahoe_to_tensor(out, torch, like=x)


def torch_conv2d(
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.conv2d``."""
    torch = _import_torch("torch_conv2d()")
    dev = device or default_device()
    b = _tensor_to_pahoe(bias, dev) if bias is not None else None
    out = _pahoe_nn.conv2d(
        _tensor_to_pahoe(x, dev), _tensor_to_pahoe(weight, dev), b,
        stride=stride, padding=padding, dilation=dilation, groups=groups,
    )
    return _pahoe_to_tensor(out, torch, like=x)


def torch_max_pool2d(
    x: Any,
    kernel_size: Any,
    *,
    stride: Any = None,
    padding: Any = 0,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.max_pool2d``."""
    torch = _import_torch("torch_max_pool2d()")
    dev = device or default_device()
    out = _pahoe_nn.max_pool2d(_tensor_to_pahoe(x, dev), kernel_size, stride=stride, padding=padding)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_avg_pool2d(
    x: Any,
    kernel_size: Any,
    *,
    stride: Any = None,
    padding: Any = 0,
    count_include_pad: bool = True,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.avg_pool2d``."""
    torch = _import_torch("torch_avg_pool2d()")
    dev = device or default_device()
    out = _pahoe_nn.avg_pool2d(
        _tensor_to_pahoe(x, dev), kernel_size, stride=stride, padding=padding, count_include_pad=count_include_pad
    )
    return _pahoe_to_tensor(out, torch, like=x)


def torch_group_norm(
    x: Any,
    num_groups: int,
    weight: Any = None,
    bias: Any = None,
    *,
    eps: float = 1e-5,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.group_norm``."""
    torch = _import_torch("torch_group_norm()")
    dev = device or default_device()
    w = _tensor_to_pahoe(weight, dev) if weight is not None else None
    b = _tensor_to_pahoe(bias, dev) if bias is not None else None
    out = _pahoe_nn.group_norm(_tensor_to_pahoe(x, dev), num_groups, w, b, eps=eps)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_batch_norm(
    x: Any,
    running_mean: Any = None,
    running_var: Any = None,
    weight: Any = None,
    bias: Any = None,
    *,
    eps: float = 1e-5,
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.batch_norm``."""
    torch = _import_torch("torch_batch_norm()")
    dev = device or default_device()
    rm = _tensor_to_pahoe(running_mean, dev) if running_mean is not None else None
    rv = _tensor_to_pahoe(running_var, dev) if running_var is not None else None
    w = _tensor_to_pahoe(weight, dev) if weight is not None else None
    b = _tensor_to_pahoe(bias, dev) if bias is not None else None
    out = _pahoe_nn.batch_norm(_tensor_to_pahoe(x, dev), rm, rv, w, b, eps=eps)
    return _pahoe_to_tensor(out, torch, like=x)


def torch_embedding(indices: Any, weight: Any, *, device: Optional[Device] = None) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.embedding``."""
    torch = _import_torch("torch_embedding()")
    dev = device or default_device()
    out = _pahoe_nn.embedding(_tensor_to_pahoe(weight, dev), _tensor_to_pahoe(indices, dev))
    return _pahoe_to_tensor(out, torch, like=weight)


def torch_cross_entropy(
    logits: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    device: Optional[Device] = None,
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.cross_entropy``."""
    torch = _import_torch("torch_cross_entropy()")
    dev = device or default_device()
    out = _pahoe_nn.cross_entropy(
        _tensor_to_pahoe(logits, dev), _tensor_to_pahoe(targets, dev), ignore_index=ignore_index, reduction=reduction
    )
    return _pahoe_to_tensor(out, torch, like=logits)


def torch_bce_with_logits(
    logits: Any, targets: Any, *, reduction: str = "mean", device: Optional[Device] = None
) -> Any:
    """Drop-in PyTorch wrapper for Vulkan ``pahoe.nn.bce_with_logits``."""
    torch = _import_torch("torch_bce_with_logits()")
    dev = device or default_device()
    out = _pahoe_nn.bce_with_logits(_tensor_to_pahoe(logits, dev), _tensor_to_pahoe(targets, dev), reduction=reduction)
    return _pahoe_to_tensor(out, torch, like=logits)


def torch_mse_loss(input: Any, target: Any, *, reduction: str = "mean", device: Optional[Device] = None) -> Any:
    torch = _import_torch("torch_mse_loss()")
    dev = device or default_device()
    out = _pahoe_nn.mse_loss(_tensor_to_pahoe(input, dev), _tensor_to_pahoe(target, dev), reduction=reduction)
    return _pahoe_to_tensor(out, torch, like=input)


def torch_l1_loss(input: Any, target: Any, *, reduction: str = "mean", device: Optional[Device] = None) -> Any:
    torch = _import_torch("torch_l1_loss()")
    dev = device or default_device()
    out = _pahoe_nn.l1_loss(_tensor_to_pahoe(input, dev), _tensor_to_pahoe(target, dev), reduction=reduction)
    return _pahoe_to_tensor(out, torch, like=input)


def torch_smooth_l1_loss(
    input: Any, target: Any, *, beta: float = 1.0, reduction: str = "mean", device: Optional[Device] = None
) -> Any:
    torch = _import_torch("torch_smooth_l1_loss()")
    dev = device or default_device()
    out = _pahoe_nn.smooth_l1_loss(
        _tensor_to_pahoe(input, dev), _tensor_to_pahoe(target, dev), beta=beta, reduction=reduction
    )
    return _pahoe_to_tensor(out, torch, like=input)


def torch_adamw_step(
    param: Any,
    grad: Any,
    exp_avg: Any,
    exp_avg_sq: Any,
    step: int,
    *,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    device: Optional[Device] = None,
) -> Tuple[Any, Any, Any]:
    """Run a fused Vulkan AdamW step via DLPack and return updated ``(param, exp_avg, exp_avg_sq)``."""
    torch = _import_torch("torch_adamw_step()")
    dev = device or default_device()
    p, m, v = _pahoe_nn.adamw_step(
        _tensor_to_pahoe(param, dev),
        _tensor_to_pahoe(grad, dev),
        _tensor_to_pahoe(exp_avg, dev),
        _tensor_to_pahoe(exp_avg_sq, dev),
        step,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    return (
        _pahoe_to_tensor(p, torch, like=param),
        _pahoe_to_tensor(m, torch, like=exp_avg),
        _pahoe_to_tensor(v, torch, like=exp_avg_sq),
    )


def torch_linalg(op_name: str, *args: Any, device: Optional[Device] = None, **kwargs: Any) -> Any:
    """Bridge ``torch.linalg.<op_name>`` calls to GPU ``pahoe.linalg`` via DLPack."""
    from . import linalg as _linalg

    torch = _import_torch("torch_linalg()")
    fn = getattr(_linalg, op_name, None)
    if fn is None:
        raise ValueError(f"Unknown pahoe.linalg op {op_name!r}")
    dev = device or default_device()
    first_tensor = next((a for a in args if hasattr(a, "__dlpack__")), None)
    p_args = tuple(_tensor_to_pahoe(a, dev) if hasattr(a, "__dlpack__") else a for a in args)
    res = fn(*p_args, device=dev, **kwargs)

    def _wrap(obj: Any) -> Any:
        if isinstance(obj, Array):
            return _pahoe_to_tensor(obj, torch, like=first_tensor)
        if isinstance(obj, tuple):
            return type(obj)(*(_wrap(x) for x in obj)) if hasattr(obj, "_fields") else tuple(_wrap(x) for x in obj)
        return obj

    return _wrap(res)


def torch_conv2d_module(
    in_channels: int,
    out_channels: int,
    kernel_size: Any,
    *,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
    bias: bool = True,
    device: Optional[Device] = None,
) -> Any:
    """Create a ``torch.nn.Module`` backed by Vulkan ``pahoe.nn.conv2d``."""
    torch = _import_torch("torch_conv2d_module()")
    kh, kw = _pahoe_nn._pair(kernel_size)

    class PahoeConv2d(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros((out_channels, in_channels // groups, kh, kw), dtype=torch.float32)
            )
            self.bias = torch.nn.Parameter(torch.zeros((out_channels,), dtype=torch.float32)) if bias else None
            self.stride = stride
            self.padding = padding
            self.dilation = dilation
            self.groups = groups
            self._pahoe_device = device

        def forward(self, x: Any) -> Any:
            return torch_conv2d(
                x, self.weight, self.bias,
                stride=self.stride, padding=self.padding, dilation=self.dilation,
                groups=self.groups, device=self._pahoe_device,
            )

    return PahoeConv2d()


def torch_embedding_module(
    num_embeddings: int,
    embedding_dim: int,
    *,
    device: Optional[Device] = None,
) -> Any:
    """Create a ``torch.nn.Module`` backed by Vulkan ``pahoe.nn.embedding``."""
    torch = _import_torch("torch_embedding_module()")

    class PahoeEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros((int(num_embeddings), int(embedding_dim)), dtype=torch.float32)
            )
            self._pahoe_device = device

        def forward(self, indices: Any) -> Any:
            return torch_embedding(indices, self.weight, device=self._pahoe_device)

    return PahoeEmbedding()


__all__ = [
    "torch_adamw_step",
    "torch_avg_pool2d",
    "torch_batch_norm",
    "torch_bce_with_logits",
    "torch_conv1d",
    "torch_conv2d",
    "torch_conv2d_module",
    "torch_cross_entropy",
    "torch_embedding",
    "torch_embedding_module",
    "torch_fused_attention",
    "torch_fused_attention_module",
    "torch_group_norm",
    "torch_l1_loss",
    "torch_layernorm",
    "torch_layernorm_module",
    "torch_linalg",
    "torch_log_softmax",
    "torch_max_pool2d",
    "torch_mse_loss",
    "torch_rmsnorm",
    "torch_rmsnorm_module",
    "torch_slang_op",
    "torch_smooth_l1_loss",
    "torch_softmax",
]

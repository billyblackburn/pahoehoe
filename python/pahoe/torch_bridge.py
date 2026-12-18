"""Optional PyTorch `torch.autograd.Function` bridge for `[Differentiable]` Slang kernels.

Uses `pahoe.Array`'s DLPack protocol so a PyTorch model can drop in a single custom
Vulkan/Slang forward + `bwd_diff()` kernel without migrating the rest of the codebase.
Zero hard dependency on PyTorch (`torch` is imported lazily).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple, Union

from .array import Array, default_device, from_dlpack
from .runtime import Device


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch_slang_op() requires optional dependency 'torch'. Install with: pip install torch"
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

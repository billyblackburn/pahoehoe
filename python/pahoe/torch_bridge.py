"""Optional PyTorch <-> Slang autograd bridge.

Wraps a pair of Slang forward/backward callables (typically kernels compiled from
the same source using Slang's ``[Differentiable]`` + ``bwd_diff()``) as a
``torch.autograd.Function`` so custom Vulkan kernels participate in ordinary
PyTorch training loops.

PyTorch is imported lazily only when :func:`torch_slang_op` is called; ``import
pahoe`` and ``import pahoe.torch_bridge`` stay NumPy-only. This first milestone
transfers tensors through CPU-staged DLPack (zero-copy CUDA/ROCm via vendored
``vkinterop`` builds on the same callable interface).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple, Union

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


def _tensor_to_pahoe(t: Any, dev: Device, *, torch_mod: Any) -> Array:
    """Stage a PyTorch tensor into a Vulkan ``pahoe.Array`` through CPU DLPack.

    Non-contiguous tensors are made contiguous; gradients are detached; CUDA/other
    accelerator tensors are copied to CPU for this CPU-staged milestone and the
    result is returned to the original device after the Slang op.
    """
    if not isinstance(t, torch_mod.Tensor):
        raise TypeError(f"torch_slang_op inputs must be torch.Tensor, got {type(t).__name__}")
    t_cpu = t.detach()
    if hasattr(t_cpu, "cpu"):
        t_cpu = t_cpu.cpu()
    if hasattr(t_cpu, "contiguous"):
        t_cpu = t_cpu.contiguous()
    return from_dlpack(t_cpu, device=dev)


def _pahoe_to_tensor(
    arr: Array,
    torch_mod: Any,
    *,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Convert a Vulkan ``pahoe.Array`` back to a PyTorch tensor via CPU DLPack."""
    out = torch_mod.from_dlpack(arr)
    if device is not None or dtype is not None:
        kwargs: dict[str, Any] = {}
        if device is not None:
            kwargs["device"] = device
        if dtype is not None:
            kwargs["dtype"] = dtype
        out = out.to(**kwargs)
    return out


def torch_slang_op(
    forward_fn: Callable[..., Array],
    backward_fn: Callable[..., Union[Array, Sequence[Optional[Array]], None]],
    *,
    device: Optional[Device] = None,
    name: str = "PahoeSlangOp",
) -> Callable[..., Any]:
    """Wrap Slang forward/backward callables as a PyTorch autograd operation.

    Parameters
    ----------
    forward_fn:
        ``forward_fn(*pahoe_inputs) -> pahoe.Array``. It runs on Vulkan and returns
        a single ``pahoe.Array`` output. Scalar configuration should be captured
        in closures (for example kernel objects and launch parameters).
    backward_fn:
        ``backward_fn(grad_out, *saved_inputs) -> Array | Sequence[Optional[Array]] | None``.
        Returns one gradient per input (a sequence), a single Array for a one-input
        op, or ``None`` to mark all inputs as having no gradient. Each gradient must
        match the corresponding input's shape/dtype when converted back to torch.
    device:
        Optional Vulkan ``pahoe.Device``. If omitted, ``pahoe.default_device()`` is
        resolved when forward runs (so ``pahoe.use_device(...)`` scoping works) and
        reused for the backward pass.
    name:
        Human-readable ``torch.autograd.Function`` class name for diagnostics.

    Returns
    -------
    callable
        A drop-in callable accepting PyTorch tensors and returning a PyTorch tensor
        connected to autograd. Backward runs the Slang ``bwd_diff()`` kernel and
        returns gradients to PyTorch on the original input devices/dtypes.

    Notes
    -----
    * First-order autograd only; double backward is not supported.
    * For this milestone, tensors cross the PyTorch <-> Vulkan boundary through
      CPU-staged DLPack. The bridge's callable contract is unchanged when a future
      zero-copy ``vkinterop`` CUDA/ROCm transfer path is added.
    * Use ``pahoe.compile_kernel(source, entry="...")`` to compile forward and
      backward entries from one ``[Differentiable]`` Slang module; see
      ``examples/integrations/torch_slang_autograd_example.py``.
    """
    torch = _import_torch()

    # Resolve the optional device per invocation so use_device() scoping works.
    _fixed_device = device

    class _PahoeAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, *tensors: Any) -> Any:
            if not tensors:
                raise TypeError(f"{name} requires at least one torch.Tensor input")
            dev = _fixed_device if _fixed_device is not None else default_device()
            p_inputs = tuple(_tensor_to_pahoe(t, dev, torch_mod=torch) for t in tensors)
            out_arr = forward_fn(*p_inputs)
            if not isinstance(out_arr, Array):
                raise TypeError(
                    f"{name} forward_fn must return a pahoe.Array, got {type(out_arr).__name__}"
                )

            # Store only the device/dtype metadata for returning gradients; pahoe
            # arrays live until backward while PyTorch tensors are not retained.
            ctx._pahoe_inputs = p_inputs
            ctx._pahoe_device = dev
            ctx._torch_meta = tuple((t.device, t.dtype) for t in tensors)
            ctx._out_device = tensors[0].device

            return _pahoe_to_tensor(out_arr, torch, device=ctx._out_device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Tuple[Any, ...]:
            if grad_output is None:
                return tuple(None for _ in ctx._torch_meta)

            p_grad_out = _tensor_to_pahoe(grad_output, ctx._pahoe_device, torch_mod=torch)
            raw_grads = backward_fn(p_grad_out, *ctx._pahoe_inputs)
            if raw_grads is None:
                grad_seq: Tuple[Optional[Array], ...] = tuple(None for _ in ctx._torch_meta)
            elif isinstance(raw_grads, Array):
                if len(ctx._torch_meta) != 1:
                    raise ValueError(
                        f"{name} backward_fn returned a single pahoe.Array for "
                        f"{len(ctx._torch_meta)} inputs; return one gradient per input"
                    )
                grad_seq = (raw_grads,)
            else:
                grad_seq = tuple(raw_grads)
                if len(grad_seq) != len(ctx._torch_meta):
                    raise ValueError(
                        f"{name} backward_fn returned {len(grad_seq)} gradients for "
                        f"{len(ctx._torch_meta)} inputs"
                    )

            out_grads = []
            for g, (orig_device, orig_dtype) in zip(grad_seq, ctx._torch_meta):
                if g is None:
                    out_grads.append(None)
                elif not isinstance(g, Array):
                    raise TypeError(
                        f"{name} backward_fn gradients must be pahoe.Array or None, got {type(g).__name__}"
                    )
                else:
                    out_grads.append(
                        _pahoe_to_tensor(g, torch, device=orig_device, dtype=orig_dtype)
                    )
            return tuple(out_grads)

    _PahoeAutogradFn.__name__ = str(name)
    _PahoeAutogradFn.__qualname__ = str(name)
    return _PahoeAutogradFn.apply


__all__ = ["torch_slang_op"]

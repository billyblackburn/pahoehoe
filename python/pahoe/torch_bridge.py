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

import inspect
import re
from typing import Any, Callable, Optional, Sequence, Tuple, Union

from .array import Array, default_device, from_dlpack
from .runtime import Device

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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


def _normalize_op_qualname(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("torch_custom_op() name must be a non-empty string")
    raw = name.strip()
    if "::" in raw:
        parts = raw.split("::")
        if len(parts) != 2 or not all(_IDENT_RE.match(p) for p in parts):
            raise ValueError(
                f"Invalid torch_custom_op() name {name!r}; expected 'namespace::op_name' with valid identifiers"
            )
        return raw
    if not _IDENT_RE.match(raw):
        raise ValueError(
            f"Invalid torch_custom_op() name {name!r}; expected a valid identifier or 'namespace::op_name'"
        )
    return f"pahoe::{raw}"


def _infer_num_inputs(fn: Callable[..., Any], num_inputs: Optional[int]) -> int:
    if num_inputs is not None:
        n = int(num_inputs)
        if n < 1:
            raise ValueError(f"num_inputs must be >= 1, got {num_inputs!r}")
        return n
    sig = inspect.signature(fn)
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            raise ValueError(
                "torch_custom_op() cannot infer num_inputs from *args; pass num_inputs=<int> explicitly"
            )
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            count += 1
    if count < 1:
        raise ValueError("torch_custom_op() forward_fn must accept at least one positional tensor argument")
    return count


def _normalize_diff_indices(
    differentiable_inputs: Optional[Sequence[int]],
    n_inputs: int,
) -> Tuple[int, ...]:
    if differentiable_inputs is None:
        return tuple(range(n_inputs))
    out: list[int] = []
    seen: set[int] = set()
    for raw_idx in differentiable_inputs:
        idx = int(raw_idx)
        if idx < 0 or idx >= n_inputs:
            raise ValueError(
                f"differentiable_inputs index {idx} out of range for {n_inputs} inputs"
            )
        if idx in seen:
            raise ValueError(f"Duplicate index {idx} in differentiable_inputs")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _make_typed_tensor_fn(
    n_args: int,
    impl: Callable[..., Any],
    return_annotation: str,
    torch_mod: Any,
    fn_name: str,
) -> Callable[..., Any]:
    arg_names = [f"t{i}" for i in range(n_args)]
    sig_str = ", ".join(f"{arg}: torch.Tensor" for arg in arg_names)
    call_str = ", ".join(arg_names)
    ns: dict[str, Any] = {"torch": torch_mod, "_impl": impl}
    src = f"def {fn_name}({sig_str}) -> {return_annotation}:\n    return _impl({call_str})\n"
    exec(src, ns)  # noqa: S102 — validated synthetic signature for torch.library.infer_schema
    return ns[fn_name]


def torch_custom_op(
    name: str,
    forward_fn: Callable[..., Array],
    backward_fn: Optional[Callable[..., Union[Array, Sequence[Optional[Array]], None]]] = None,
    *,
    fake_fn: Optional[Callable[..., Any]] = None,
    num_inputs: Optional[int] = None,
    differentiable_inputs: Optional[Sequence[int]] = None,
    device: Optional[Device] = None,
    mutates_args: Sequence[str] = (),
) -> Any:
    """Register Slang forward/backward callables as a ``torch.library.custom_op``.

    Unlike :func:`torch_slang_op` (which builds an ad-hoc ``torch.autograd.Function``),
    ``torch_custom_op`` registers a schema-checked PyTorch custom operator with
    ``register_fake`` and (when ``backward_fn`` is provided) ``register_autograd``
    backed by a companion custom backward op. This enables zero-graph-break tracing
    under ``torch.compile(..., fullgraph=True)`` and passes ``torch.library.opcheck``.

    Parameters
    ----------
    name:
        Operator name (``"my_op"`` becomes ``"pahoe::my_op"``, or pass an explicit
        ``"namespace::op_name"``).
    forward_fn:
        ``forward_fn(*pahoe_inputs) -> pahoe.Array``.
    backward_fn:
        Optional ``backward_fn(grad_out, *pahoe_inputs) -> Array | Sequence[Optional[Array]] | None``.
        If omitted, a forward-only custom op is registered.
    fake_fn:
        Optional meta/fake-tensor shape & dtype propagator ``fake_fn(*fake_tensors) -> Tensor``.
        Defaults to ``torch.empty_like(t0)`` (exact match for shape/dtype-preserving ops).
    num_inputs:
        Explicit positional tensor input count. Inferred automatically from
        ``forward_fn``'s signature when ``*args`` is not used.
    differentiable_inputs:
        Optional sequence of input indices (default ``range(num_inputs)``) that receive
        gradients from ``backward_fn``. Use this when some inputs are non-differentiable
        so fake-tensor and runtime backward return lists match exactly under ``opcheck``.
    device:
        Optional Vulkan ``pahoe.Device`` (falls back to ``pahoe.default_device()`` per call,
        so ``pahoe.use_device(...)`` works).
    mutates_args:
        Forwarded to ``torch.library.custom_op(..., mutates_args=...)``.
    """
    torch = _import_torch("torch_custom_op()")
    qualname = _normalize_op_qualname(name)
    n_inputs = _infer_num_inputs(forward_fn, num_inputs)
    diff_indices = _normalize_diff_indices(differentiable_inputs, n_inputs)
    _fixed_device = device

    def _fwd_impl(*tensors: Any) -> Any:
        dev = _fixed_device if _fixed_device is not None else default_device()
        p_inputs = tuple(_tensor_to_pahoe(t, dev, torch_mod=torch) for t in tensors)
        out_arr = forward_fn(*p_inputs)
        if not isinstance(out_arr, Array):
            raise TypeError(
                f"{qualname} forward_fn must return a pahoe.Array, got {type(out_arr).__name__}"
            )
        return _pahoe_to_tensor(out_arr, torch, device=tensors[0].device)

    fwd_typed = _make_typed_tensor_fn(n_inputs, _fwd_impl, "torch.Tensor", torch, "_pahoe_fwd")
    custom_op = torch.library.custom_op(qualname, fwd_typed, mutates_args=tuple(mutates_args))

    def _fake_fwd_impl(*fake_tensors: Any) -> Any:
        if fake_fn is not None:
            return fake_fn(*fake_tensors)
        return torch.empty_like(fake_tensors[0])

    fake_fwd_typed = _make_typed_tensor_fn(
        n_inputs, _fake_fwd_impl, "torch.Tensor", torch, "_pahoe_fake_fwd"
    )
    custom_op.register_fake(fake_fwd_typed)

    if backward_fn is not None:
        if len(diff_indices) == 0:

            def _setup_empty(ctx: Any, inputs: Any, output: Any) -> None:
                pass

            def _bwd_empty(ctx: Any, grad_output: Any) -> Tuple[Any, ...]:
                return tuple(None for _ in range(n_inputs))

            custom_op.register_autograd(_bwd_empty, setup_context=_setup_empty)
            return custom_op

        bwd_qualname = f"{qualname}_backward"

        def _bwd_impl(grad_output: Any, *saved_tensors: Any) -> list[Any]:
            dev = _fixed_device if _fixed_device is not None else default_device()
            p_grad_out = _tensor_to_pahoe(grad_output, dev, torch_mod=torch)
            p_saved = tuple(_tensor_to_pahoe(t, dev, torch_mod=torch) for t in saved_tensors)
            raw_grads = backward_fn(p_grad_out, *p_saved)
            if raw_grads is None:
                raise ValueError(
                    f"{qualname} backward_fn returned None while differentiable_inputs={diff_indices}; "
                    "pass differentiable_inputs=() for non-differentiable ops"
                )
            if isinstance(raw_grads, Array):
                if n_inputs != 1:
                    raise ValueError(
                        f"{qualname} backward_fn returned a single pahoe.Array for "
                        f"{n_inputs} inputs; return one gradient per input"
                    )
                grad_seq: Tuple[Optional[Array], ...] = (raw_grads,)
            else:
                grad_seq = tuple(raw_grads)
                if len(grad_seq) != n_inputs:
                    raise ValueError(
                        f"{qualname} backward_fn returned {len(grad_seq)} gradients for {n_inputs} inputs"
                    )

            out_list: list[Any] = []
            for idx in diff_indices:
                g = grad_seq[idx]
                if g is None:
                    raise ValueError(
                        f"{qualname} backward_fn returned None for input {idx}, which is listed in "
                        f"differentiable_inputs={diff_indices}; omit index {idx} from differentiable_inputs "
                        "or return a zero pahoe.Array"
                    )
                if not isinstance(g, Array):
                    raise TypeError(
                        f"{qualname} backward_fn gradients must be pahoe.Array or None, got {type(g).__name__}"
                    )
                orig = saved_tensors[idx]
                out_list.append(_pahoe_to_tensor(g, torch, device=orig.device, dtype=orig.dtype))
            return out_list

        bwd_typed = _make_typed_tensor_fn(
            n_inputs + 1, _bwd_impl, "list[torch.Tensor]", torch, "_pahoe_bwd"
        )
        bwd_op = torch.library.custom_op(bwd_qualname, bwd_typed, mutates_args=())

        def _fake_bwd_impl(grad_output: Any, *saved_tensors: Any) -> list[Any]:
            return [torch.empty_like(saved_tensors[idx]) for idx in diff_indices]

        fake_bwd_typed = _make_typed_tensor_fn(
            n_inputs + 1, _fake_bwd_impl, "list[torch.Tensor]", torch, "_pahoe_fake_bwd"
        )
        bwd_op.register_fake(fake_bwd_typed)

        def _setup_context(ctx: Any, inputs: Any, output: Any) -> None:
            ctx.save_for_backward(*inputs)

        def _autograd_backward(ctx: Any, grad_output: Any) -> Tuple[Any, ...]:
            saved = ctx.saved_tensors
            computed = bwd_op(grad_output, *saved)
            by_idx = dict(zip(diff_indices, computed))
            return tuple(
                by_idx[i] if (i in by_idx and ctx.needs_input_grad[i]) else None
                for i in range(n_inputs)
            )

        custom_op.register_autograd(_autograd_backward, setup_context=_setup_context)

    return custom_op


def torch_compile_slang(
    fn: Callable[..., Any],
    *,
    fullgraph: bool = True,
    backend: Optional[str] = None,
    dynamic: Optional[bool] = None,
    **compile_kwargs: Any,
) -> Callable[..., Any]:
    """Compile a PyTorch callable using ``pahoe.torch_custom_op`` ops via ``torch.compile``.

    Defaults to ``fullgraph=True`` so any accidental graph break fails loudly rather than
    silently falling back to eager mode. PyTorch is imported lazily when called.
    """
    torch = _import_torch("torch_compile_slang()")
    kwargs: dict[str, Any] = dict(compile_kwargs)
    kwargs["fullgraph"] = bool(fullgraph)
    if backend is not None:
        kwargs["backend"] = backend
    if dynamic is not None:
        kwargs["dynamic"] = dynamic
    return torch.compile(fn, **kwargs)


__all__ = ["torch_slang_op", "torch_custom_op", "torch_compile_slang"]

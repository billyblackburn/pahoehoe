"""Clean PyTorch-protocol facade: ``pahoe.torch``.

Wraps :mod:`pahoe.torch_bridge`; PyTorch is imported lazily only when a wrapper
is actually called, never at module import time.
"""

from __future__ import annotations

from .torch_bridge import (
    torch_fused_attention,
    torch_fused_attention_module,
    torch_layernorm,
    torch_layernorm_module,
    torch_log_softmax,
    torch_rmsnorm,
    torch_rmsnorm_module,
    torch_slang_op,
    torch_softmax,
)

__all__ = [
    "torch_fused_attention",
    "torch_fused_attention_module",
    "torch_layernorm",
    "torch_layernorm_module",
    "torch_log_softmax",
    "torch_rmsnorm",
    "torch_rmsnorm_module",
    "torch_slang_op",
    "torch_softmax",
]

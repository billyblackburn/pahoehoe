"""Clean PyTorch-protocol facade: ``pahoe.torch``.

Wraps :mod:`pahoe.torch_bridge`; PyTorch is imported lazily only when a wrapper
is actually called, never at module import time.
"""

from __future__ import annotations

from .torch_bridge import (
    torch_adamw_step,
    torch_avg_pool2d,
    torch_batch_norm,
    torch_bce_with_logits,
    torch_conv1d,
    torch_conv2d,
    torch_conv2d_module,
    torch_cross_entropy,
    torch_embedding,
    torch_embedding_module,
    torch_fused_attention,
    torch_fused_attention_module,
    torch_group_norm,
    torch_l1_loss,
    torch_layernorm,
    torch_layernorm_module,
    torch_linalg,
    torch_log_softmax,
    torch_max_pool2d,
    torch_mse_loss,
    torch_rmsnorm,
    torch_rmsnorm_module,
    torch_slang_op,
    torch_smooth_l1_loss,
    torch_softmax,
)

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

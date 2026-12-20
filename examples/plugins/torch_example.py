"""PyTorch plugin: drop-in nn.Module / functional layers backed by Vulkan/Slang kernels.

Stepping in for: PyTorch layers that would normally run on CPU/CUDA — an RMSNorm module
(comparable to ``torch.nn.RMSNorm``) and causal fused attention (the role of
``torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)``, with a
``(H, N, D)`` / ``(B, H, N, D)`` tensor layout here). The returned objects are real
``torch.nn.Module`` instances; torch owns the Module/Tensor API, while the forward computation
is executed by Slang kernels on Vulkan. ``pahoe.torch_slang_op`` similarly steps in for a
custom ``torch.autograd.Function`` pair. Inputs/outputs stay ``torch.Tensor`` objects; the
bridge currently stages them through CPU memory + DLPack.

Requires optional PyTorch:
    pip install torch

Run:
    python examples/plugins/torch_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe import torch as pahoe_torch

# Check the optional dependency before creating any Vulkan resources.
try:
    import torch
except ImportError as exc:
    raise SystemExit("torch_example.py requires PyTorch: pip install torch") from exc


def main() -> None:
    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # RMSNorm module with a learnable weight of length 16 (initialized to ones) normalizes
    # over the last dimension of the input; (4, 16) in -> (4, 16) out as a torch.Tensor.
    x = torch.from_numpy(rng.standard_normal((4, 16)).astype(np.float32))
    rmsnorm = pahoe_torch.torch_rmsnorm_module(16, device=dev)
    y = rmsnorm(x)
    assert tuple(y.shape) == tuple(x.shape)

    # Fused attention takes (heads, seq, head_dim) = (2, 8, 16) here (head_dim <= 128).
    # causal=True masks future keys, so position i only attends to positions <= i;
    # the output tensor matches q's shape.
    q = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    k = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    v = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    attn = pahoe_torch.torch_fused_attention_module(causal=True, device=dev)
    out = attn(q, k, v)
    assert tuple(out.shape) == tuple(q.shape)
    print("torch_example.py OK")


if __name__ == "__main__":
    main()

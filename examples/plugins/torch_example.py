"""PyTorch plugin: drop-in nn.Module / functional layers backed by Vulkan/Slang kernels.

Requires optional PyTorch:
    pip install torch

Run:
    python examples/plugins/torch_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe import torch as pahoe_torch

try:
    import torch
except ImportError as exc:
    raise SystemExit("torch_example.py requires PyTorch: pip install torch") from exc


def main() -> None:
    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    x = torch.from_numpy(rng.standard_normal((4, 16)).astype(np.float32))
    rmsnorm = pahoe_torch.torch_rmsnorm_module(16, device=dev)
    y = rmsnorm(x)
    assert tuple(y.shape) == tuple(x.shape)

    q = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    k = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    v = torch.from_numpy(rng.standard_normal((2, 8, 16)).astype(np.float32))
    attn = pahoe_torch.torch_fused_attention_module(causal=True, device=dev)
    out = attn(q, k, v)
    assert tuple(out.shape) == tuple(q.shape)
    print("torch_example.py OK")


if __name__ == "__main__":
    main()

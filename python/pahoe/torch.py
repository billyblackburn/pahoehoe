"""Lazy PyTorch protocol facade: ``pahoe.torch``.

Exports the optional PyTorch/Slang autograd bridge. Importing this module does not
import PyTorch; the dependency is loaded only when an operation is invoked.
"""

from __future__ import annotations

from .torch_bridge import torch_compile_slang, torch_custom_op, torch_slang_op

__all__ = ["torch_slang_op", "torch_custom_op", "torch_compile_slang"]

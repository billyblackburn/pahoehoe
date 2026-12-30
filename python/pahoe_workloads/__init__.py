"""Repo-only reference / experimental workloads for pahoehoe (not shipped in the wheel).

These modules exercise pahoehoe's standards, kernels, and bridges end-to-end but are
intentionally kept out of the core ``pahoe`` package. They are reference demos, not
production framework replacements; prefer upstream libraries where they exist.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_SUBMODULES = frozenset(
    {
        "eda",
        "features",
        "gguf",
        "mcmc",
        "mini_llama",
        "photonics",
        "safetensors",
        "sklearn",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        value = import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_LAZY_SUBMODULES)

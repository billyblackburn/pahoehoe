"""pahoehoe (import pahoe) — Slang-first Vulkan compute runtime & SPIR-V cache."""

from __future__ import annotations

from .bench import gpu_slug, save_benchmark_json, time_ms
from .cache import CompileResult, cache_dir, clear_cache, compile_slang, shader_dir, shader_path, slangc_version
from .runtime import Buffer, Device, Kernel

__version__ = "0.1.0a1"

__all__ = [
    "__version__",
    "Buffer",
    "CompileResult",
    "Device",
    "Kernel",
    "cache_dir",
    "clear_cache",
    "compile_slang",
    "gpu_slug",
    "save_benchmark_json",
    "shader_dir",
    "shader_path",
    "slangc_version",
    "time_ms",
]

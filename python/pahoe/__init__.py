"""pahoehoe (import pahoe) — Slang-first Vulkan compute runtime, SPIR-V cache & live editor."""

from __future__ import annotations

from .bench import gpu_slug, save_benchmark_json, time_ms
from .cache import CompileResult, cache_dir, clear_cache, compile_slang, shader_dir, shader_path, slangc_version
from .editor import DEFAULT_LIVE_SHADER, SHADER_PRESETS, live_editor, parse_slider_hints, render_shader_rgba
from .runtime import Buffer, Device, Kernel
from .slang_rt import (
    BufferBinding,
    PushField,
    Reflection,
    RuntimeCompileResult,
    compile_source_inprocess,
    is_inprocess_slang_available,
)

__version__ = "0.1.0a1"

__all__ = [
    "__version__",
    "Buffer",
    "BufferBinding",
    "CompileResult",
    "DEFAULT_LIVE_SHADER",
    "SHADER_PRESETS",
    "Device",
    "Kernel",
    "PushField",
    "Reflection",
    "RuntimeCompileResult",
    "cache_dir",
    "clear_cache",
    "compile_slang",
    "compile_source_inprocess",
    "gpu_slug",
    "is_inprocess_slang_available",
    "live_editor",
    "render_shader_rgba",
    "save_benchmark_json",
    "shader_dir",
    "shader_path",
    "slangc_version",
    "time_ms",
]

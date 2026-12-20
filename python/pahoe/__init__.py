"""pahoehoe (import pahoe) — Slang-first Vulkan compute runtime, Array API 2023.12 & live editor."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from . import (
    array,
    arrow,
    bench,
    cache,
    eda,
    features,
    fft,
    mcmc,
    mini_llama,
    nn,
    runtime,
    slang_rt,
    testing,
    torch_bridge,
)
from .array import (
    Array,
    arange,
    array_api,
    asarray,
    default_device,
    from_dlpack,
    full,
    linspace,
    ones,
    zeros,
)
from .bench import gpu_slug, save_benchmark_json, time_ms, time_stats_ms
from .cache import CompileResult, cache_dir, clear_cache, compile_slang, shader_dir, shader_path, slangc_version
from .runtime import Buffer, Device, DeviceInfo, Kernel, compile_kernel, sync_all_devices
from .safetensors import load_safetensors, read_safetensors_metadata, save_safetensors
from .scipy_bridge import (
    ScipyObjective,
    SlangLinearOperator,
    SlangOdeRhs,
    SlangResiduals,
    least_squares_slang,
    linear_operator,
    minimize_slang,
    ode_rhs,
    scipy_objective,
    scipy_residuals,
    solve_ivp_slang,
)
from .slang_rt import (
    BufferBinding,
    PushField,
    Reflection,
    RuntimeCompileResult,
    UserAttribute,
    compile_source_inprocess,
    is_inprocess_slang_available,
)
from .torch_bridge import torch_slang_op

try:
    __version__ = _pkg_version("pahoehoe")
except PackageNotFoundError:
    __version__ = "0.1.2"


def __getattr__(name: str):
    """Lazy access to optional notebook editor helpers and flat array/nn aliases."""
    if name in ("DEFAULT_LIVE_SHADER", "SHADER_PRESETS", "live_editor", "parse_slider_hints", "render_shader_rgba"):
        from . import editor
        return getattr(editor, name)
    if hasattr(nn, name):
        return getattr(nn, name)
    if hasattr(array, name):
        return getattr(array, name)
    raise AttributeError(f"module 'pahoe' has no attribute {name!r}")


__all__ = [
    "__version__",
    # Submodules
    "array",
    "array_api",
    "arrow",
    "bench",
    "cache",
    "eda",
    "features",
    "fft",
    "mcmc",
    "mini_llama",
    "nn",
    "runtime",
    "slang_rt",
    "testing",
    "torch_bridge",
    # Core runtime
    "Buffer",
    "Device",
    "DeviceInfo",
    "Kernel",
    "ScipyObjective",
    "SlangLinearOperator",
    "SlangOdeRhs",
    "SlangResiduals",
    "compile_kernel",
    "default_device",
    "least_squares_slang",
    "linear_operator",
    "load_safetensors",
    "minimize_slang",
    "ode_rhs",
    "read_safetensors_metadata",
    "save_safetensors",
    "scipy_objective",
    "scipy_residuals",
    "solve_ivp_slang",
    "sync_all_devices",
    "torch_slang_op",
    # Core Array creation
    "Array",
    "arange",
    "asarray",
    "from_dlpack",
    "full",
    "linspace",
    "ones",
    "zeros",
    # Compiler & reflection
    "BufferBinding",
    "CompileResult",
    "PushField",
    "Reflection",
    "RuntimeCompileResult",
    "UserAttribute",
    "cache_dir",
    "clear_cache",
    "compile_slang",
    "compile_source_inprocess",
    "is_inprocess_slang_available",
    "shader_dir",
    "shader_path",
    "slangc_version",
    # Benchmarking
    "gpu_slug",
    "save_benchmark_json",
    "time_ms",
    "time_stats_ms",
]

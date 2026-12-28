"""pahoehoe (import pahoe) — Slang-first Vulkan compute runtime, Array API 2025.12 & live editor."""

from __future__ import annotations

from . import array, cache, runtime, slang_rt
from ._pretty import show
from .advise import AdvisedReport, advise_history, advised, clear_advise_history, format_bytes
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
    use_device,
    zeros,
)
from .cache import (
    CompileResult,
    cache_dir,
    clear_cache,
    compile_slang,
    shader_dir,
    shader_names,
    shader_path,
    shader_source,
    slangc_version,
)
from .kernels import build_slang_source, elementwise, slang_kernel
from .runtime import Buffer, Device, DeviceInfo, DeviceStats, Kernel, compile_kernel, sync_all_devices
from .slang_rt import (
    BufferBinding,
    PushField,
    Reflection,
    RuntimeCompileResult,
    UserAttribute,
    compile_source_inprocess,
    is_inprocess_slang_available,
)

_LAZY_SUBMODULES = frozenset(
    {
        "arrow",
        "bench",
        "dlpack",
        "eda",
        "editor",
        "features",
        "fft",
        "gguf",
        "image",
        "linalg",
        "magic",
        "mcmc",
        "mini_llama",
        "ndimage",
        "networkx_backend",
        "nn",
        "photonics",
        "random",
        "safetensors",
        "sampler",
        "scipy",
        "scipy_bridge",
        "sklearn",
        "sparse",
        "spatial",
        "testing",
        "torch",
        "torch_bridge",
    }
)

_LAZY_SYMBOLS = {
    # Random (Philox4x32-10 GPU RNG)
    "default_rng": ("random", "default_rng"),
    # Benchmarking
    "gpu_slug": ("bench", "gpu_slug"),
    "save_benchmark_json": ("bench", "save_benchmark_json"),
    "time_ms": ("bench", "time_ms"),
    "time_stats_ms": ("bench", "time_stats_ms"),
    # Safetensors I/O
    "load_safetensors": ("safetensors", "load_safetensors"),
    "read_safetensors_metadata": ("safetensors", "read_safetensors_metadata"),
    "save_safetensors": ("safetensors", "save_safetensors"),
    # GGUF I/O & quantized weights
    "GGUFReader": ("gguf", "GGUFReader"),
    "GGUFTensorInfo": ("gguf", "GGUFTensorInfo"),
    "GGUFWeight": ("gguf", "GGUFWeight"),
    "load_gguf": ("gguf", "load_gguf"),
    "save_gguf": ("gguf", "save_gguf"),
    "quantized_matmul": ("gguf", "quantized_matmul"),
    # SciPy protocol bridges
    "ScipyObjective": ("scipy_bridge", "ScipyObjective"),
    "SlangLinearOperator": ("scipy_bridge", "SlangLinearOperator"),
    "SlangOdeRhs": ("scipy_bridge", "SlangOdeRhs"),
    "SlangResiduals": ("scipy_bridge", "SlangResiduals"),
    "least_squares_slang": ("scipy_bridge", "least_squares_slang"),
    "linear_operator": ("scipy_bridge", "linear_operator"),
    "minimize_slang": ("scipy_bridge", "minimize_slang"),
    "ode_rhs": ("scipy_bridge", "ode_rhs"),
    "scipy_objective": ("scipy_bridge", "scipy_objective"),
    "scipy_residuals": ("scipy_bridge", "scipy_residuals"),
    "solve_ivp_slang": ("scipy_bridge", "solve_ivp_slang"),
    # 2D external-memory image surface (M0)
    "Image": ("image", "Image"),
    "ExternalImageHandle": ("image", "ExternalImageHandle"),
    "ImageCapabilities": ("image", "ImageCapabilities"),
    "ImagePlane": ("image", "ImagePlane"),
    "ImagePlaneLayout": ("image", "ImagePlaneLayout"),
    "Sampler": ("sampler", "Sampler"),
    # Optional PyTorch/Slang autograd bridge (torch imported lazily when invoked)
    "torch_compile_slang": ("torch_bridge", "torch_compile_slang"),
    "torch_custom_op": ("torch_bridge", "torch_custom_op"),
    "torch_slang_op": ("torch_bridge", "torch_slang_op"),
    # Photonics inverse-design helper (custom Slang FDTD + bwd_diff kernels)
    "PhotonicFDTD": ("photonics", "PhotonicFDTD"),
    "photonic_fdtd": ("photonics", "photonic_fdtd"),
    # Live editor helpers
    "DEFAULT_LIVE_SHADER": ("editor", "DEFAULT_LIVE_SHADER"),
    "SHADER_PRESETS": ("editor", "SHADER_PRESETS"),
    "live_editor": ("editor", "live_editor"),
    "parse_slider_hints": ("editor", "parse_slider_hints"),
    "render_shader_rgba": ("editor", "render_shader_rgba"),
}


def __getattr__(name: str):
    """Lazily resolve optional submodules, bridge symbols, and flat aliases (PEP 562)."""
    if name == "__version__":
        try:
            from importlib.metadata import PackageNotFoundError
            from importlib.metadata import version as _pkg_version
            value = _pkg_version("pahoehoe")
        except PackageNotFoundError:
            value = "0.4.0"
        globals()["__version__"] = value
        return value
    if name in _LAZY_SUBMODULES:
        from importlib import import_module
        value = import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    if name in _LAZY_SYMBOLS:
        module_name, attr = _LAZY_SYMBOLS[name]
        from importlib import import_module
        value = getattr(import_module(f".{module_name}", __name__), attr)
        globals()[name] = value
        return value
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Flat aliases: nn helpers (pahoe.softmax, pahoe.rmsnorm) and array helpers (pahoe.sum, ...).
    from . import nn as _nn
    if hasattr(_nn, name):
        value = getattr(_nn, name)
        globals()[name] = value
        return value
    if hasattr(array, name):
        return getattr(array, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    # Submodules
    "array",
    "array_api",
    "arrow",
    "dlpack",
    "bench",
    "cache",
    "eda",
    "features",
    "fft",
    "gguf",
    "image",
    "linalg",
    "mcmc",
    "mini_llama",
    "ndimage",
    "nn",
    "photonics",
    "random",
    "runtime",
    "scipy",
    "sklearn",
    "slang_rt",
    "sparse",
    "spatial",
    "testing",
    "torch",
    "torch_bridge",
    # Core runtime
    "AdvisedReport",
    "advise_history",
    "advised",
    "clear_advise_history",
    "format_bytes",
    "show",
    "Buffer",
    "Device",
    "DeviceInfo",
    "DeviceStats",
    "Kernel",
    "build_slang_source",
    "elementwise",
    "slang_kernel",
    "ScipyObjective",
    "SlangLinearOperator",
    "SlangOdeRhs",
    "SlangResiduals",
    "compile_kernel",
    "default_device",
    "use_device",
    "default_rng",
    "least_squares_slang",
    "linear_operator",
    "load_safetensors",
    "minimize_slang",
    "GGUFReader",
    "GGUFTensorInfo",
    "GGUFWeight",
    "load_gguf",
    "save_gguf",
    "quantized_matmul",
    "ode_rhs",
    "read_safetensors_metadata",
    "save_safetensors",
    "scipy_objective",
    "scipy_residuals",
    "solve_ivp_slang",
    "sync_all_devices",
    "torch_compile_slang",
    "torch_custom_op",
    "torch_slang_op",
    "PhotonicFDTD",
    "photonic_fdtd",
    # Core Array creation
    "Array",
    "Image",
    "ExternalImageHandle",
    "ImageCapabilities",
    "ImagePlane",
    "ImagePlaneLayout",
    "Sampler",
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
    "shader_names",
    "shader_path",
    "shader_source",
    "slangc_version",
    # Benchmarking
    "gpu_slug",
    "save_benchmark_json",
    "time_ms",
    "time_stats_ms",
]

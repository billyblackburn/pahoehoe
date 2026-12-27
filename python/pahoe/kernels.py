"""Boilerplate-free pure-Slang compute kernel builders.

Generates readable, standard Slang source code matching pahoehoe's strict Vulkan ABI
(contiguous set-0 bindings, push-constant struct ``pc``, optional auto ``pc.n`` guard),
and compiles it via :func:`pahoe.compile_kernel` so ``.slang_source``, ``.describe()``,
and ``.summary()`` all reflect the exact Slang code running on the GPU.
"""

from __future__ import annotations

import re
import textwrap
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .runtime import Device, Kernel, compile_kernel

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_ALLOWED_SLANG_TYPES = frozenset(
    {
        "float",
        "double",
        "half",
        "int",
        "uint",
        "bool",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int64_t",
        "uint64_t",
        "float2",
        "float3",
        "float4",
        "double2",
        "double3",
        "double4",
        "half2",
        "half4",
        "int2",
        "int3",
        "int4",
        "uint2",
        "uint3",
        "uint4",
    }
)

_TYPE_ALIASES: dict[str, str] = {
    "float32": "float",
    "f32": "float",
    "float64": "double",
    "f64": "double",
    "float16": "half",
    "f16": "half",
    "int32": "int",
    "i32": "int",
    "uint32": "uint",
    "u32": "uint",
    "int64": "int64_t",
    "i64": "int64_t",
    "uint64": "uint64_t",
    "u64": "uint64_t",
    "int16": "int16_t",
    "i16": "int16_t",
    "uint16": "uint16_t",
    "u16": "uint16_t",
    "int8": "int8_t",
    "i8": "int8_t",
    "uint8": "uint8_t",
    "u8": "uint8_t",
    "bool_": "bool",
}


def _validate_ident(name: str, kind: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"Invalid {kind} identifier {name!r}; expected [A-Za-z_][A-Za-z0-9_]*")
    return name


def _slang_scalar_type(spec: Any) -> str:
    """Normalize a Slang type string, Python scalar type, or NumPy dtype to a Slang type name."""
    if spec is float:
        return "float"
    if spec is int:
        return "int"
    if spec is bool:
        return "bool"
    if isinstance(spec, (np.dtype, type)) and (isinstance(spec, np.dtype) or issubclass(spec, np.generic)):
        dt_name = np.dtype(spec).name
        if dt_name in _TYPE_ALIASES:
            return _TYPE_ALIASES[dt_name]
        if dt_name in _ALLOWED_SLANG_TYPES:
            return dt_name
        raise ValueError(f"Unsupported dtype {spec!r} for Slang kernel generation")
    if not isinstance(spec, str):
        raise ValueError(f"Invalid Slang type specification {spec!r}")
    token = spec.strip()
    if not token:
        raise ValueError("Empty Slang type specification")
    if token in _ALLOWED_SLANG_TYPES:
        return token
    low = token.lower()
    if low in _TYPE_ALIASES:
        return _TYPE_ALIASES[low]
    raise ValueError(
        f"Unsupported Slang type {spec!r}; expected a Slang scalar/vector type (e.g. 'float', 'double', 'int', 'uint', 'float4') or NumPy dtype"
    )


def _parse_buffer_spec(name: str, spec: Any) -> tuple[str, str, str]:
    """Return ``(name, mode, slang_type)`` where ``mode`` is ``'ro'`` or ``'rw'``."""
    _validate_ident(name, "buffer")
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ValueError(f"Buffer spec tuple for {name!r} must be (mode, type), got {spec!r}")
        mode_raw, type_raw = spec
        mode = str(mode_raw).strip().lower()
        if mode not in ("ro", "rw"):
            raise ValueError(f"Invalid buffer mode {mode_raw!r} for {name!r}; expected 'ro' or 'rw'")
        return name, mode, _slang_scalar_type(type_raw)
    if isinstance(spec, str):
        parts = spec.strip().split()
        if len(parts) == 2:
            mode = parts[0].lower()
            if mode not in ("ro", "rw"):
                raise ValueError(f"Invalid buffer mode {parts[0]!r} for {name!r}; expected 'ro' or 'rw'")
            return name, mode, _slang_scalar_type(parts[1])
        if len(parts) == 1:
            return name, "ro", _slang_scalar_type(parts[0])
        raise ValueError(f"Invalid buffer spec {spec!r} for {name!r}; expected e.g. 'float', 'ro float', or 'rw float'")
    return name, "ro", _slang_scalar_type(spec)


def _normalize_threads(threads: Union[int, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(threads, (int, np.integer)):
        tx = int(threads)
        if tx < 1:
            raise ValueError(f"threads must be >= 1, got {tx}")
        return (tx, 1, 1)
    seq = tuple(int(v) for v in threads)
    if len(seq) < 1 or len(seq) > 3:
        raise ValueError(f"threads must be an int or 1..3-tuple, got {threads!r}")
    tx = seq[0]
    ty = seq[1] if len(seq) >= 2 else 1
    tz = seq[2] if len(seq) >= 3 else 1
    if tx < 1 or ty < 1 or tz < 1:
        raise ValueError(f"threadgroup dimensions must be >= 1, got {(tx, ty, tz)}")
    return (tx, ty, tz)


def build_slang_source(
    body: str,
    *,
    buffers: Mapping[str, Any],
    params: Optional[Mapping[str, Any]] = None,
    entry: str = "kernel",
    threads: Union[int, Sequence[int]] = (64, 1, 1),
    auto_guard: bool = True,
    helpers: str = "",
) -> str:
    """Generate clean, readable pure Slang source adhering to pahoehoe's strict Vulkan ABI."""
    _validate_ident(entry, "entry")
    if not buffers:
        raise ValueError("buffers must declare at least 1 storage buffer (pahoehoe allows 1..8 SSBOs on set 0)")
    if len(buffers) > 8:
        raise ValueError(f"buffers declares {len(buffers)} storage buffers; pahoehoe allows at most 8 SSBOs on set 0")

    tx, ty, tz = _normalize_threads(threads)
    parsed_bufs = [_parse_buffer_spec(name, spec) for name, spec in buffers.items()]

    lines: list[str] = []
    for idx, (bname, mode, slang_t) in enumerate(parsed_bufs):
        buf_cls = "RWStructuredBuffer" if mode == "rw" else "StructuredBuffer"
        lines.append(f"[[vk::binding({idx}, 0)]] {buf_cls}<{slang_t}> {bname};")

    param_items: list[tuple[str, str]] = []
    if params:
        for pname, ptype in params.items():
            _validate_ident(pname, "parameter")
            param_items.append((pname, _slang_scalar_type(ptype)))

    has_n = any(pname == "n" for pname, _ in param_items)
    if auto_guard and not has_n:
        param_items.insert(0, ("n", "uint"))

    if param_items:
        lines.append("")
        lines.append("struct Params {")
        for pname, ptype in param_items:
            lines.append(f"    {ptype} {pname};")
        lines.append("};")
        lines.append("[[vk::push_constant]] ConstantBuffer<Params> pc;")

    clean_helpers = textwrap.dedent(helpers).strip() if helpers else ""
    if clean_helpers:
        lines.append("")
        lines.append(clean_helpers)

    lines.append("")
    lines.append(f'[shader("compute")] [numthreads({tx}, {ty}, {tz})]')
    lines.append(f"void {entry}(uint3 tid : SV_DispatchThreadID) {{")
    if auto_guard:
        lines.append("    uint i = tid.x;")
        lines.append("    if (i >= pc.n) return;")
    clean_body = textwrap.dedent(body).strip("\n")
    if clean_body:
        for bline in clean_body.splitlines():
            lines.append(f"    {bline}" if bline.strip() else "")
    lines.append("}")
    return "\n".join(lines) + "\n"


def slang_kernel(
    body: str,
    *,
    buffers: Mapping[str, Any],
    params: Optional[Mapping[str, Any]] = None,
    entry: str = "kernel",
    threads: Union[int, Sequence[int]] = (64, 1, 1),
    auto_guard: bool = True,
    helpers: str = "",
    device: Optional[Device] = None,
    search_paths: Optional[Sequence[Any]] = None,
    specialize: Optional[Sequence[str]] = None,
    optimize: str | int = "default",
) -> Kernel:
    """Compile a boilerplate-free pure-Slang compute kernel.

    Generates standard Slang source (inspectable via ``kern.slang_source``) with contiguous
    set-0 bindings, push-constant struct ``pc``, and an optional ``uint i = tid.x; if (i >= pc.n) return;``
    tail guard, then compiles and caches it via :func:`pahoe.compile_kernel`.
    """
    src = build_slang_source(
        body,
        buffers=buffers,
        params=params,
        entry=entry,
        threads=threads,
        auto_guard=auto_guard,
        helpers=helpers,
    )
    return compile_kernel(
        src,
        entry=entry,
        device=device,
        search_paths=search_paths,
        specialize=specialize,
        optimize=optimize,
    )


def elementwise(
    expr: str,
    *,
    inputs: Union[str, Sequence[str], Mapping[str, Any]] = ("x",),
    out: Union[str, Tuple[str, Any]] = "out",
    dtype: Any = "float",
    params: Optional[Mapping[str, Any]] = None,
    entry: str = "elem",
    threads: Union[int, Sequence[int]] = 64,
    helpers: str = "",
    device: Optional[Device] = None,
    optimize: str | int = "default",
) -> Kernel:
    """Compile a fused pure-Slang elementwise kernel from a single expression.

    Input buffers and push-constant parameters are passed by plain name into a generated
    ``_expr(...)`` helper so expressions read like plain math (no ``[i]`` or ``pc.``).

    Example:
        >>> k = pahoe.elementwise("a * x + sin(y)", inputs=("x", "y"), params={"a": "float"})
        >>> k(x=x, y=y, out=out, a=2.5)
    """
    expr_clean = expr.strip().rstrip(";")
    if not expr_clean:
        raise ValueError("elementwise() expression cannot be empty")

    bufs: dict[str, Any] = {}
    input_items: list[tuple[str, str]] = []
    if isinstance(inputs, Mapping):
        for name, dt in inputs.items():
            ident = _validate_ident(name, "input buffer")
            slang_t = _slang_scalar_type(dt)
            bufs[ident] = ("ro", slang_t)
            input_items.append((ident, slang_t))
    elif isinstance(inputs, str):
        ident = _validate_ident(inputs, "input buffer")
        slang_t = _slang_scalar_type(dtype)
        bufs[ident] = ("ro", slang_t)
        input_items.append((ident, slang_t))
    else:
        slang_t = _slang_scalar_type(dtype)
        for name in inputs:
            ident = _validate_ident(name, "input buffer")
            bufs[ident] = ("ro", slang_t)
            input_items.append((ident, slang_t))

    if isinstance(out, tuple):
        if len(out) != 2:
            raise ValueError(f"out tuple must be (name, dtype), got {out!r}")
        out_name = _validate_ident(out[0], "output buffer")
        out_type = _slang_scalar_type(out[1])
    else:
        out_name = _validate_ident(out, "output buffer")
        out_type = _slang_scalar_type(dtype)

    if out_name in bufs:
        raise ValueError(f"Output buffer name {out_name!r} collides with an input buffer")

    param_items: list[tuple[str, str]] = []
    if params:
        for pname, ptype in params.items():
            p_ident = _validate_ident(pname, "parameter")
            if p_ident in bufs or p_ident == out_name:
                raise ValueError(f"Parameter name {p_ident!r} collides with a buffer name")
            param_items.append((p_ident, _slang_scalar_type(ptype)))

    bufs[out_name] = ("rw", out_type)

    sig_args = ", ".join(f"{t} {name}" for name, t in input_items + param_items)
    expr_helper = f"{out_type} _expr({sig_args}) {{\n    return ({expr_clean});\n}}"
    clean_helpers = textwrap.dedent(helpers).strip() if helpers else ""
    combined_helpers = f"{clean_helpers}\n\n{expr_helper}" if clean_helpers else expr_helper

    call_args = [f"{name}[i]" for name, _ in input_items] + [f"pc.{pname}" for pname, _ in param_items]
    body = f"{out_name}[i] = _expr({', '.join(call_args)});"
    return slang_kernel(
        body,
        buffers=bufs,
        params=params,
        entry=entry,
        threads=threads,
        auto_guard=True,
        helpers=combined_helpers,
        device=device,
        optimize=optimize,
    )

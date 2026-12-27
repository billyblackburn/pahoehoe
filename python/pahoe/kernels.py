"""Pure-Slang kernel authoring: one inline path for arbitrary Slang and generated boilerplate.

``slang_kernel`` is the general kernel entry point.  It accepts either:

* ``source=`` / ``module=`` — arbitrary Slang source text (inline or from a built-in / file
  module), or simply the first positional argument when ``buffers=`` is omitted, compiled
  through the same cached, reflected pipeline as every other kernel; or
* ``body=`` + ``buffers=`` — a compact body with generated set-0 bindings, push constants,
  and an optional dispatch guard.

``elementwise`` is only a thin expression shorthand over ``slang_kernel``.  Both return the
same :class:`pahoe.Kernel` with ``.slang_source``, ``.describe()``, ``.summary()``, keyword
dispatch, and raw ``dispatch()``.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .cache import shader_path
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


_BYTE_TYPES = frozenset({"byte", "bytes", "byteaddressbuffer", "rwbyteaddressbuffer"})


def _parse_buffer_spec(name: str, spec: Any) -> tuple[str, str, Optional[str]]:
    """Return ``(name, mode, slang_type)``.

    ``mode`` is ``'ro'`` / ``'rw'`` for typed buffers, or ``'ro_byte'`` / ``'rw_byte'`` for
    ``ByteAddressBuffer`` / ``RWByteAddressBuffer`` (use e.g. ``'rw byte'`` or ``('rw', 'byte')``).
    """
    _validate_ident(name, "buffer")

    def parse_mode_type(mode_raw: Any, type_raw: Any) -> tuple[str, str, Optional[str]]:
        mode = str(mode_raw).strip().lower()
        if mode not in ("ro", "rw"):
            raise ValueError(f"Invalid buffer mode {mode_raw!r} for {name!r}; expected 'ro' or 'rw'")
        if isinstance(type_raw, str) and type_raw.strip().lower() in _BYTE_TYPES:
            return name, ("ro_byte" if mode == "ro" else "rw_byte"), None
        return name, mode, _slang_scalar_type(type_raw)

    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ValueError(f"Buffer spec tuple for {name!r} must be (mode, type), got {spec!r}")
        return parse_mode_type(spec[0], spec[1])
    if isinstance(spec, str):
        parts = spec.strip().split()
        if len(parts) == 2:
            return parse_mode_type(parts[0], parts[1])
        if len(parts) == 1:
            if parts[0].lower() in _BYTE_TYPES:
                return name, "ro_byte", None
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
    entry_args: str = "uint3 tid : SV_DispatchThreadID",
) -> str:
    """Generate clean, readable pure Slang source adhering to pahoehoe's strict Vulkan ABI.

    For arbitrary declarations, entry-point signatures, or resources not covered by this
    shorthand, pass full Slang source to ``slang_kernel(source=...)`` (or
    ``slang_kernel(module=...)``) instead.
    """
    _validate_ident(entry, "entry")
    if not buffers:
        raise ValueError("buffers must declare at least 1 storage buffer (pahoehoe allows 1..8 SSBOs on set 0)")
    if len(buffers) > 8:
        raise ValueError(f"buffers declares {len(buffers)} storage buffers; pahoehoe allows at most 8 SSBOs on set 0")

    tx, ty, tz = _normalize_threads(threads)
    parsed_bufs = [_parse_buffer_spec(name, spec) for name, spec in buffers.items()]

    entry_args = (entry_args or "").strip()
    if not entry_args:
        raise ValueError("entry_args cannot be empty")
    if auto_guard and not re.search(r"\btid\b", entry_args):
        raise ValueError(
            "auto_guard=True emits 'uint i = tid.x;', so entry_args must declare an identifier "
            "named 'tid' (e.g. 'uint3 tid : SV_DispatchThreadID'); name it 'tid' or set auto_guard=False"
        )

    lines: list[str] = []
    for idx, (bname, mode, slang_t) in enumerate(parsed_bufs):
        if mode == "ro_byte":
            decl = "ByteAddressBuffer"
        elif mode == "rw_byte":
            decl = "RWByteAddressBuffer"
        else:
            buf_cls = "RWStructuredBuffer" if mode == "rw" else "StructuredBuffer"
            decl = f"{buf_cls}<{slang_t}>"
        lines.append(f"[[vk::binding({idx}, 0)]] {decl} {bname};")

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
    lines.append(f"void {entry}({entry_args}) {{")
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
    body: Optional[str] = None,
    *,
    buffers: Optional[Mapping[str, Any]] = None,
    params: Optional[Mapping[str, Any]] = None,
    source: Optional[str] = None,
    module: Optional[Union[str, Path]] = None,
    entry: Optional[str] = None,
    threads: Union[int, Sequence[int]] = (64, 1, 1),
    auto_guard: bool = True,
    helpers: str = "",
    entry_args: str = "uint3 tid : SV_DispatchThreadID",
    device: Optional[Device] = None,
    search_paths: Optional[Sequence[Any]] = None,
    specialize: Optional[Sequence[str]] = None,
    optimize: str | int = "default",
    use_cache: bool = True,
) -> Kernel:
    """Compile a pure-Slang compute kernel, inline or from a module.

    Three equivalent authoring modes return the same :class:`~pahoe.Kernel`:

    * **Arbitrary Slang, inline:** ``slang_kernel(source="...", entry="...")`` or simply
      ``slang_kernel("...", entry="...")`` when ``buffers=`` is omitted.  Full Slang
      declarations, ``ByteAddressBuffer`` / structured buffers, ``groupshared``, waves,
      barriers, atomics, differentiable helpers, imports via ``search_paths``, generic
      specialization, and custom entry signatures are all allowed; bindings must follow the
      pahoehoe ABI (set 0, contiguous 0..N-1, 1..8 SSBOs, push constants <=128 bytes).
    * **Built-in or file module:** ``slang_kernel(module="array/unary.slang", entry="unary_exp")``.
      Loads the file and compiles it through the same cached/reflected path.  Use
      :func:`pahoe.shader_source` to inspect or copy built-in Slang source.
    * **Generated boilerplate:** ``slang_kernel(body, buffers=..., params=...)``.  Generates
      contiguous typed/byte buffers, a ``pc`` push-constant struct, an optional
      ``if (i >= pc.n) return;`` guard, and a compute entry point (customisable with
      ``entry_args``).

    Source compilation is content-addressed cached on disk (and in memory per Device);
    ``use_cache=False`` bypasses both.
    """
    default_entry_args = "uint3 tid : SV_DispatchThreadID"
    if source is None and module is None and body is not None and buffers is None:
        # Positional full Slang source: slang_kernel("..."), distinguished from the
        # body-template form because that form always passes buffers={...}.
        source = body
        body = None
    raw_mode = source is not None or module is not None
    if raw_mode:
        if source is not None and module is not None:
            raise ValueError("Pass either source= or module= to slang_kernel(), not both")
        builder_args = {
            "body": body is not None,
            "buffers": buffers is not None,
            "params": params is not None,
            "helpers": bool(helpers),
            "entry_args": entry_args != default_entry_args,
            "threads": threads != (64, 1, 1),
            "auto_guard": auto_guard is not True,
        }
        used = [name for name, present in builder_args.items() if present]
        if used:
            raise ValueError(
                "slang_kernel(source=/module=) is the raw-Slang mode and cannot be combined with "
                + ", ".join(f"{name}=" for name in used)
            )
        paths: Optional[Sequence[Any]] = search_paths
        module_name: Optional[str] = None
        if module is not None:
            path = shader_path(module)
            source_code = path.read_text(encoding="utf-8")
            paths = [path.parent, *(search_paths or ())]
            module_name = path.stem
        else:
            assert source is not None
            source_code = source
        return compile_kernel(
            source_code,
            entry=entry,
            device=device,
            search_paths=paths,
            specialize=specialize,
            optimize=optimize,
            module_name=module_name,
            use_cache=use_cache,
        )

    if body is None:
        raise ValueError("slang_kernel() requires body=... with buffers=..., or source=/module=")
    if entry is None:
        entry = "kernel"
    bufs: Mapping[str, Any] = {} if buffers is None else buffers
    src = build_slang_source(
        body,
        buffers=bufs,
        params=params,
        entry=entry,
        threads=threads,
        auto_guard=auto_guard,
        helpers=helpers,
        entry_args=entry_args,
    )
    return compile_kernel(
        src,
        entry=entry,
        device=device,
        search_paths=search_paths,
        specialize=specialize,
        optimize=optimize,
        use_cache=use_cache,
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
    use_cache: bool = True,
) -> Kernel:
    """Compile a fused pure-Slang elementwise kernel from a single expression.

    This is a thin expression shorthand over :func:`slang_kernel`; it returns the same
    :class:`~pahoe.Kernel` with reflected ABI, ``.slang_source``, ``.describe()``, and
    keyword dispatch.  Input buffers and push-constant parameters are passed by plain name
    into a generated ``_expr(...)`` helper so expressions read like plain math (no ``[i]``
    or ``pc.``).  Use :func:`slang_kernel` directly for arbitrary Slang or generated
    stencils/reductions.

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
        use_cache=use_cache,
    )

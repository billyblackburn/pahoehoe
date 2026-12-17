"""In-process Slang compiler + reflection API wrapper (libpahoe_slang.so)."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from .cache import repo_root, shader_dir


class _PahoeSlangOutput(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_int32),
        ("spv_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("spv_size", ctypes.c_size_t),
        ("reflection_json", ctypes.c_char_p),
        ("diagnostics", ctypes.c_char_p),
    ]


@dataclass(frozen=True)
class BufferBinding:
    name: str
    binding: int
    set: int
    writable: bool


@dataclass(frozen=True)
class PushField:
    name: str
    dtype: str
    count: int
    offset: int
    size: int


@dataclass(frozen=True)
class Reflection:
    entry: str
    threadgroup: tuple[int, int, int]
    buffers: tuple[BufferBinding, ...]
    push_bytes: int
    push_fields: tuple[PushField, ...]

    def pack_push(self, values: dict[str, Any], *, strict: bool = False) -> bytes:
        """Pack keyword arguments into push-constant bytes using reflected offsets."""
        if self.push_bytes == 0:
            return b""
        buf = bytearray(self.push_bytes)
        fmt_map = {
            "float32": "f",
            "float64": "d",
            "int32": "i",
            "uint32": "I",
            "int64": "q",
            "uint64": "Q",
            "int16": "h",
            "uint16": "H",
            "int8": "b",
            "uint8": "B",
            "bool": "I",
        }
        for fld in self.push_fields:
            if fld.name not in values:
                if strict:
                    raise KeyError(f"Missing required push-constant argument {fld.name!r} ({fld.dtype})")
                continue
            fc = fmt_map.get(fld.dtype)
            if not fc:
                raise TypeError(f"Unsupported push-constant dtype {fld.dtype!r} for field {fld.name!r}")
            val = values[fld.name]
            if fld.count == 1:
                packed = struct.pack("<" + fc, val)
            else:
                seq = tuple(val)
                if len(seq) != fld.count:
                    raise ValueError(f"Field {fld.name!r} expects {fld.count} values, got {len(seq)}")
                packed = struct.pack("<" + fc * fld.count, *seq)
            buf[fld.offset : fld.offset + len(packed)] = packed
        return bytes(buf)


@dataclass(frozen=True)
class RuntimeCompileResult:
    ok: bool
    spv: bytes
    reflection: Optional[Reflection]
    diagnostics: str
    compile_ms: float


def _find_slang_lib() -> Optional[Path]:
    env_lib = os.environ.get("PAHOE_SLANG_LIB")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    here = Path(__file__).resolve().parent
    for cand in (
        here / "libpahoe_slang.so",
        repo_root() / "build" / "libpahoe_slang.so",
        repo_root() / "csrc" / "build" / "libpahoe_slang.so",
    ):
        if cand.is_file():
            return cand
    return None


_SLANG_LIB: Optional[ctypes.CDLL] = None
_SLANG_LOAD_ERROR: Optional[str] = None


def inprocess_slang_error() -> Optional[str]:
    """Return the load error string if libpahoe_slang.so failed to load, else None."""
    is_inprocess_slang_available()
    return _SLANG_LOAD_ERROR


def is_inprocess_slang_available() -> bool:
    """Return True only if libpahoe_slang.so and its Slang compiler deps actually load."""
    global _SLANG_LOAD_ERROR
    if _SLANG_LIB is not None:
        return True
    try:
        _slang_lib()
        _SLANG_LOAD_ERROR = None
        return True
    except (FileNotFoundError, OSError) as exc:
        _SLANG_LOAD_ERROR = str(exc)
        return False


def _slang_lib() -> ctypes.CDLL:
    global _SLANG_LIB
    if _SLANG_LIB is not None:
        return _SLANG_LIB
    p = _find_slang_lib()
    if p is None:
        raise FileNotFoundError(
            "libpahoe_slang.so not found. Build csrc/pahoe_slang.cpp against libslang-compiler.so."
        )
    lib = ctypes.CDLL(str(p))
    lib.pahoe_slang_compile_source.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_uint32,
    ]
    lib.pahoe_slang_compile_source.restype = ctypes.POINTER(_PahoeSlangOutput)
    lib.pahoe_slang_free_output.argtypes = [ctypes.POINTER(_PahoeSlangOutput)]
    lib.pahoe_slang_free_output.restype = None
    _SLANG_LIB = lib
    return lib


def compile_source_inprocess(
    source_code: str,
    *,
    entry: str = "main",
    module_name: str = "live_shader",
    search_paths: Optional[Iterable[str | Path]] = None,
) -> RuntimeCompileResult:
    """Compile a Slang source string in-process to SPIR-V and reflect its layout."""
    lib = _slang_lib()
    incs: list[Path] = [shader_dir() / "core", shader_dir()]
    if search_paths:
        incs.extend(Path(p).resolve() for p in search_paths)
    uniq: list[bytes] = []
    seen: set[Path] = set()
    for p in incs:
        if p.is_dir() and p not in seen:
            seen.add(p)
            uniq.append(str(p).encode("utf-8"))

    arr_t = ctypes.c_char_p * len(uniq)
    c_paths = arr_t(*uniq) if uniq else None

    t0 = time.perf_counter()
    ptr = lib.pahoe_slang_compile_source(
        module_name.encode("utf-8"),
        source_code.encode("utf-8"),
        entry.encode("utf-8"),
        c_paths,
        len(uniq),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    if not ptr:
        return RuntimeCompileResult(False, b"", None, "Out of memory in pahoe_slang_compile_source", elapsed_ms)

    try:
        out = ptr.contents
        diag = out.diagnostics.decode("utf-8", errors="replace") if out.diagnostics else ""
        if not out.ok:
            return RuntimeCompileResult(False, b"", None, diag, elapsed_ms)

        spv = bytes(ctypes.string_at(out.spv_bytes, out.spv_size)) if out.spv_size else b""
        refl_obj: Optional[Reflection] = None
        if out.reflection_json:
            raw = json.loads(out.reflection_json.decode("utf-8"))
            tg = tuple(int(v) for v in raw.get("threadgroup", [1, 1, 1]))
            bufs = tuple(
                sorted(
                    (
                        BufferBinding(
                            name=b["name"],
                            binding=int(b["binding"]),
                            set=int(b["set"]),
                            writable=bool(b["writable"]),
                        )
                        for b in raw.get("buffers", [])
                    ),
                    key=lambda x: x.binding,
                )
            )
            pfs = tuple(
                PushField(
                    name=f["name"],
                    dtype=f["dtype"],
                    count=int(f["count"]),
                    offset=int(f["offset"]),
                    size=int(f["size"]),
                )
                for f in raw.get("push_fields", [])
            )
            refl_obj = Reflection(
                entry=raw.get("entry", entry),
                threadgroup=(tg[0], tg[1], tg[2]),
                buffers=bufs,
                push_bytes=int(raw.get("push_bytes", 0)),
                push_fields=pfs,
            )
        return RuntimeCompileResult(True, spv, refl_obj, diag, elapsed_ms)
    finally:
        lib.pahoe_slang_free_output(ptr)

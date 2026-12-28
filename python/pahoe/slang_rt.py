"""In-process Slang compiler + reflection API wrapper (libpahoe_slang.so)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import struct
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

from .cache import cache_dir, repo_root, shader_dir


class _PahoeSlangOutput(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_int32),
        ("spv_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("spv_size", ctypes.c_size_t),
        ("reflection_json", ctypes.c_char_p),
        ("diagnostics", ctypes.c_char_p),
    ]


@dataclass(frozen=True)
class UserAttribute:
    name: str
    args: tuple[Any, ...] = ()


def _find_attr(attrs: tuple[UserAttribute, ...], name: str) -> Optional[UserAttribute]:
    for attr in attrs:
        if attr.name == name:
            return attr
    return None


@dataclass(frozen=True)
class BufferBinding:
    name: str
    binding: int
    set: int
    writable: bool
    used: bool = True
    attributes: tuple[UserAttribute, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)


@dataclass(frozen=True)
class ImageBinding:
    name: str
    binding: int
    set: int
    writable: bool
    used: bool = True
    shape: str = "2d"
    combined: bool = False
    is_array: bool = False
    multisample: bool = False
    shadow: bool = False
    result_type: str = ""
    scalar: str = ""
    channels: int = 0
    attributes: tuple[UserAttribute, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)


@dataclass(frozen=True)
class SamplerBinding:
    name: str
    binding: int
    set: int
    used: bool = True
    attributes: tuple[UserAttribute, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)


@dataclass(frozen=True)
class UnsupportedBinding:
    name: str
    binding: int
    set: int
    type_kind: int = 0
    shape: str = "none"
    attributes: tuple[UserAttribute, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)


@dataclass(frozen=True)
class PushField:
    name: str
    dtype: str
    count: int
    offset: int
    size: int
    attributes: tuple[UserAttribute, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)


@dataclass(frozen=True)
class Reflection:
    entry: str
    threadgroup: tuple[int, int, int]
    buffers: tuple[BufferBinding, ...]
    push_bytes: int
    push_fields: tuple[PushField, ...]
    push_used: bool = True
    attributes: tuple[UserAttribute, ...] = ()
    images: tuple[ImageBinding, ...] = ()
    samplers: tuple[SamplerBinding, ...] = ()
    unsupported: tuple[UnsupportedBinding, ...] = ()

    def find_attribute(self, name: str) -> Optional[UserAttribute]:
        return _find_attr(self.attributes, name)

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
                raise TypeError(
                    f"Push-constant field {fld.name!r} has layout dtype {fld.dtype!r} that reflection "
                    f"cannot pack as a scalar/vector; pass raw push=<{self.push_bytes} bytes> instead"
                )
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
    cache_hit: bool = False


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
    lib.pahoe_slang_compile_source_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_uint32,
        ctypes.c_int32,
    ]
    lib.pahoe_slang_compile_source_ex.restype = ctypes.POINTER(_PahoeSlangOutput)
    lib.pahoe_slang_free_output.argtypes = [ctypes.POINTER(_PahoeSlangOutput)]
    lib.pahoe_slang_free_output.restype = None
    _SLANG_LIB = lib
    return lib


_OPT_LEVELS = {"none": 0, "default": 1, "high": 2, "maximal": 3}


def _normalize_opt_level(optimize: Union[str, int]) -> int:
    if isinstance(optimize, bool):
        return 1 if optimize else 0
    if isinstance(optimize, int):
        if 0 <= optimize <= 3:
            return optimize
        raise ValueError(f"Optimization level int must be in 0..3 (got {optimize})")
    if isinstance(optimize, str):
        lvl = _OPT_LEVELS.get(optimize.lower())
        if lvl is not None:
            return lvl
    raise ValueError(
        f"Invalid optimize level {optimize!r}; expected 'none', 'default', 'high', 'maximal', or 0..3"
    )


def _parse_attrs(raw_list: Any) -> tuple[UserAttribute, ...]:
    if not raw_list:
        return ()
    return tuple(
        UserAttribute(name=str(a["name"]), args=tuple(a.get("args", ())))
        for a in raw_list
    )


def _attr_to_dict(attr: UserAttribute) -> dict[str, Any]:
    return {"name": attr.name, "args": list(attr.args)}


def _attr_from_dict(raw: Any) -> UserAttribute:
    return UserAttribute(name=str(raw["name"]), args=tuple(raw.get("args", ())))


def _reflection_to_json(refl: Reflection) -> str:
    return json.dumps(
        {
            "entry": refl.entry,
            "threadgroup": list(refl.threadgroup),
            "buffers": [
                {
                    "name": b.name,
                    "binding": b.binding,
                    "set": b.set,
                    "writable": b.writable,
                    "used": b.used,
                    "attributes": [_attr_to_dict(a) for a in b.attributes],
                }
                for b in refl.buffers
            ],
            "images": [
                {
                    "name": im.name,
                    "binding": im.binding,
                    "set": im.set,
                    "writable": im.writable,
                    "used": im.used,
                    "shape": im.shape,
                    "combined": im.combined,
                    "is_array": im.is_array,
                    "multisample": im.multisample,
                    "shadow": im.shadow,
                    "result_type": im.result_type,
                    "scalar": im.scalar,
                    "channels": im.channels,
                    "attributes": [_attr_to_dict(a) for a in im.attributes],
                }
                for im in refl.images
            ],
            "samplers": [
                {
                    "name": sm.name,
                    "binding": sm.binding,
                    "set": sm.set,
                    "used": sm.used,
                    "attributes": [_attr_to_dict(a) for a in sm.attributes],
                }
                for sm in refl.samplers
            ],
            "unsupported": [
                {
                    "name": ub.name,
                    "binding": ub.binding,
                    "set": ub.set,
                    "type_kind": ub.type_kind,
                    "shape": ub.shape,
                    "attributes": [_attr_to_dict(a) for a in ub.attributes],
                }
                for ub in refl.unsupported
            ],
            "push_bytes": refl.push_bytes,
            "push_used": refl.push_used,
            "push_fields": [
                {
                    "name": f.name,
                    "dtype": f.dtype,
                    "count": f.count,
                    "offset": f.offset,
                    "size": f.size,
                    "attributes": [_attr_to_dict(a) for a in f.attributes],
                }
                for f in refl.push_fields
            ],
            "attributes": [_attr_to_dict(a) for a in refl.attributes],
        }
    )


def _parse_reflection(raw: dict[str, Any], entry: str) -> Reflection:
    tg = tuple(int(v) for v in raw.get("threadgroup", [1, 1, 1]))
    bufs = tuple(
        sorted(
            (
                BufferBinding(
                    name=b["name"],
                    binding=int(b["binding"]),
                    set=int(b["set"]),
                    writable=bool(b["writable"]),
                    used=bool(b.get("used", True)),
                    attributes=tuple(_attr_from_dict(a) for a in (b.get("attributes") or ())),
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
            attributes=tuple(_attr_from_dict(a) for a in (f.get("attributes") or ())),
        )
        for f in raw.get("push_fields", [])
    )
    imgs = tuple(
        sorted(
            (
                ImageBinding(
                    name=im["name"],
                    binding=int(im["binding"]),
                    set=int(im["set"]),
                    writable=bool(im["writable"]),
                    used=bool(im.get("used", True)),
                    shape=str(im.get("shape", "2d")),
                    combined=bool(im.get("combined", False)),
                    is_array=bool(im.get("is_array", False)),
                    multisample=bool(im.get("multisample", False)),
                    shadow=bool(im.get("shadow", False)),
                    result_type=str(im.get("result_type", "")),
                    scalar=str(im.get("scalar", "")),
                    channels=int(im.get("channels", 0)),
                    attributes=tuple(_attr_from_dict(a) for a in (im.get("attributes") or ())),
                )
                for im in raw.get("images", [])
            ),
            key=lambda x: x.binding,
        )
    )
    samplers = tuple(
        sorted(
            (
                SamplerBinding(
                    name=sm["name"],
                    binding=int(sm["binding"]),
                    set=int(sm["set"]),
                    used=bool(sm.get("used", True)),
                    attributes=tuple(_attr_from_dict(a) for a in (sm.get("attributes") or ())),
                )
                for sm in raw.get("samplers", [])
            ),
            key=lambda x: x.binding,
        )
    )
    unsupported = tuple(
        sorted(
            (
                UnsupportedBinding(
                    name=ub.get("name", ""),
                    binding=int(ub.get("binding", 0)),
                    set=int(ub.get("set", 0)),
                    type_kind=int(ub.get("type_kind", 0)),
                    shape=str(ub.get("shape", "none")),
                    attributes=tuple(_attr_from_dict(a) for a in (ub.get("attributes") or ())),
                )
                for ub in raw.get("unsupported", [])
            ),
            key=lambda x: x.binding,
        )
    )
    return Reflection(
        entry=raw.get("entry", entry),
        threadgroup=(tg[0], tg[1], tg[2]) if len(tg) >= 3 else (1, 1, 1),
        buffers=bufs,
        push_bytes=int(raw.get("push_bytes", 0)),
        push_fields=pfs,
        push_used=bool(raw.get("push_used", True)),
        attributes=tuple(_attr_from_dict(a) for a in (raw.get("attributes") or ())),
        images=imgs,
        samplers=samplers,
        unsupported=unsupported,
    )


def _compiler_fingerprint() -> str:
    path = _find_slang_lib()
    if path is None:
        return "inprocess-slang"
    try:
        st = path.stat()
        return f"inprocess-slang:{path.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return "inprocess-slang"


_MODULE_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}


def _modules_digest(incs: Sequence[Path]) -> str:
    h = hashlib.sha256()
    seen: set[Path] = set()
    for inc in incs:
        if not inc.is_dir():
            continue
        for mod in sorted(inc.rglob("*.slang")):
            rp = mod.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                st = rp.stat()
            except OSError:
                continue
            key = (str(rp), st.st_mtime_ns, st.st_size)
            digest = _MODULE_DIGEST_CACHE.get(key)
            if digest is None:
                try:
                    digest = hashlib.sha256(rp.read_bytes()).hexdigest()
                except OSError:
                    continue
                _MODULE_DIGEST_CACHE[key] = digest
            h.update(str(mod.relative_to(inc)).encode("utf-8"))
            h.update(b"\0")
            h.update(digest.encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def _safe_cache_part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80] or "x"


def _spv_used_resource_names(spv: bytes) -> tuple[set[str], set[str]]:
    """Return ``(buffer_names, push_constant_names)`` actually emitted in SPIR-V.

    Multi-entry ``.slang`` modules can declare different resource sets at overlapping
    binding indices for different entry points; Slang's module-level reflection lists all
    of them, while the linked SPIR-V contains only the variables used by the selected
    entry point (retained with ``OpName`` debug names).
    """
    if len(spv) < 20 or len(spv) % 4 != 0:
        return set(), set()
    words = struct.unpack(f"<{len(spv) // 4}I", spv)
    if words[0] != 0x07230203:
        return set(), set()
    names: dict[int, str] = {}
    buf_ids: set[int] = set()
    push_ids: set[int] = set()
    i = 5
    nwords = len(words)
    while i < nwords:
        w = words[i]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or i + wc > nwords:
            break
        if op == 5 and wc >= 3:  # OpName
            raw = struct.pack(f"<{wc - 2}I", *words[i + 2 : i + wc])
            names[words[i + 1]] = raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")
        elif op == 59 and wc >= 4:  # OpVariable
            rid = words[i + 2]
            storage_class = words[i + 3]
            if storage_class in (2, 12):  # Uniform / StorageBuffer
                buf_ids.add(rid)
            elif storage_class == 9:  # PushConstant
                push_ids.add(rid)
        i += wc
    return ({names[i] for i in buf_ids if i in names}, {names[i] for i in push_ids if i in names})


def _spv_uses_image_or_sampler(spv: bytes) -> bool:
    """Return True if SPIR-V declares an OpTypeImage/OpTypeSampler/OpTypeSampledImage."""
    if len(spv) < 20 or len(spv) % 4 != 0:
        return False
    words = struct.unpack(f"<{len(spv) // 4}I", spv)
    if words[0] != 0x07230203:
        return False
    i = 5
    nwords = len(words)
    while i < nwords:
        w = words[i]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or i + wc > nwords:
            break
        if op in (25, 26, 27):  # OpTypeImage, OpTypeSampler, OpTypeSampledImage
            return True
        i += wc
    return False


def _filter_reflection_with_spv(refl: Reflection, spv: bytes) -> Reflection:
    """Drop overlapping module-level parameters not used by the selected entry point."""
    bindings = [b.binding for b in refl.buffers]
    if len(set(bindings)) == len(bindings):
        return refl
    used_names, _ = _spv_used_resource_names(spv)
    if not used_names:
        return refl
    filtered = tuple(b for b in refl.buffers if b.name in used_names)
    if not filtered:
        return refl
    return replace(refl, buffers=filtered)


def _source_cache_paths(entry: str, module_name: str, key: str) -> tuple[Path, Path]:
    stem = f"src_{_safe_cache_part(module_name)}_{_safe_cache_part(entry)}_{key}"
    d = cache_dir()
    return d / f"{stem}.spv", d / f"{stem}.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


_SCALAR_TYPE_ALIASES = {
    "half": "float16",
    "float": "float32",
    "double": "float64",
    "int": "int32",
    "uint": "uint32",
    "int8_t": "int8",
    "uint8_t": "uint8",
    "int16_t": "int16",
    "uint16_t": "uint16",
    "int32_t": "int32",
    "uint32_t": "uint32",
    "int64_t": "int64",
    "uint64_t": "uint64",
}


def _slangc_scalar_type(t: Any) -> tuple[str, int]:
    """Mirror csrc/pahoe_slang.cpp push-field reflection from slangc JSON."""
    if not isinstance(t, dict):
        return "unknown", 1
    kind = t.get("kind")
    if kind == "scalar":
        raw = str(t.get("scalarType", "unknown"))
        return _SCALAR_TYPE_ALIASES.get(raw, raw), 1
    if kind == "vector":
        dtype, _ = _slangc_scalar_type(t.get("elementType"))
        return dtype, int(t.get("elementCount", 1))
    return "unknown", 1


def _parse_slangc_reflection(raw: dict[str, Any], entry: str) -> Reflection:
    """Convert ``slangc -reflection-json`` output into pahoehoe's :class:`Reflection`."""
    entry_points = raw.get("entryPoints") or []
    entry_info = next((ep for ep in entry_points if ep.get("name") == entry), None)
    if entry_info is None and len(entry_points) == 1:
        entry_info = entry_points[0]

    tg_raw = (entry_info or {}).get("threadGroupSize") or [1, 1, 1]
    tg = tuple(int(v) for v in tg_raw)
    threadgroup = (tg[0], tg[1], tg[2]) if len(tg) >= 3 else (1, 1, 1)

    used_by_name: dict[str, bool] = {}
    for b in (entry_info or {}).get("bindings") or []:
        name = b.get("name")
        if not isinstance(name, str):
            continue
        binding = b.get("binding") or {}
        used_val = b.get("used", binding.get("used", None))
        if used_val is not None:
            used_by_name[name] = bool(used_val)

    buffers: list[BufferBinding] = []
    push_fields: list[PushField] = []
    push_bytes = 0

    for p in raw.get("parameters") or []:
        if not isinstance(p, dict):
            continue
        pname = str(p.get("name") or f"buf{len(buffers)}")
        binding = p.get("binding") or {}
        bkind = binding.get("kind")
        ptype = p.get("type") or {}
        if bkind == "pushConstantBuffer":
            elem = ptype.get("elementType") or {}
            evl_binding = ((ptype.get("elementVarLayout") or {}).get("binding")) or {}
            if "size" in evl_binding:
                push_bytes = int(evl_binding["size"])
            elif elem.get("sizes"):
                first = elem["sizes"][0] or {}
                if "value" in first:
                    push_bytes = int(first["value"])
            for f in elem.get("fields") or []:
                if not isinstance(f, dict):
                    continue
                fb = f.get("binding") or {}
                dtype, count = _slangc_scalar_type(f.get("type"))
                push_fields.append(
                    PushField(
                        name=str(f.get("name") or ""),
                        dtype=dtype,
                        count=count,
                        offset=int(fb.get("offset", 0)),
                        size=int(fb.get("size", 0)),
                    )
                )
            if push_bytes == 0 and push_fields:
                push_bytes = max(f.offset + f.size for f in push_fields)
            continue

        if bkind != "descriptorTableSlot" and ptype.get("kind") != "resource":
            continue
        if "index" not in binding:
            continue
        access = ptype.get("access")
        writable = access in ("readWrite", "write")
        buffers.append(
            BufferBinding(
                name=pname,
                binding=int(binding["index"]),
                set=int(binding.get("space", binding.get("set", 0))),
                writable=writable,
                used=used_by_name.get(pname, True),
            )
        )

    return Reflection(
        entry=entry_info.get("name", entry) if entry_info else entry,
        threadgroup=threadgroup,
        buffers=tuple(sorted(buffers, key=lambda x: x.binding)),
        push_bytes=push_bytes,
        push_fields=tuple(push_fields),
        push_used=push_bytes > 0,
    )


def compile_source_inprocess(
    source_code: str,
    *,
    entry: str = "main",
    module_name: str = "live_shader",
    search_paths: Optional[Iterable[str | Path]] = None,
    specialize: Optional[Sequence[str]] = None,
    optimize: Union[str, int] = "default",
    use_cache: bool = True,
) -> RuntimeCompileResult:
    """Compile a Slang source string in-process to SPIR-V and reflect its layout.

    Parameters
    ----------
    specialize:
        Optional sequence of Slang type names (e.g. ``"DoubleOp"``) or compile-time
        value expressions (e.g. ``"64"``) bound via ``IComponentType::specialize``.
    optimize:
        ``"none"`` (0), ``"default"`` (1), ``"high"`` (2), or ``"maximal"`` (3).
    """
    lib = _slang_lib()
    opt_level = _normalize_opt_level(optimize)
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

    spec_list = [str(s).encode("utf-8") for s in (specialize or ())]
    spec_t = ctypes.c_char_p * len(spec_list)
    c_specs = spec_t(*spec_list) if spec_list else None

    cache_key: Optional[str] = None
    spv_path: Optional[Path] = None
    json_path: Optional[Path] = None
    if use_cache:
        h = hashlib.sha256()
        h.update(b"pahoe-source-v1\n")
        h.update(f"ver={_compiler_fingerprint()}\nentry={entry}\nmodule={module_name}\nopt={opt_level}\n".encode("utf-8"))
        for spec in (specialize or ()):
            h.update(f"spec={spec}\n".encode("utf-8"))
        h.update(b"--MODULES--\n")
        h.update(_modules_digest([Path(p) for p in incs]).encode("ascii"))
        h.update(b"\n--SRC--\n")
        h.update(source_code.encode("utf-8"))
        cache_key = h.hexdigest()[:32]
        spv_path, json_path = _source_cache_paths(entry, module_name, cache_key)
        if spv_path.is_file() and json_path.is_file():
            try:
                t0 = time.perf_counter()
                spv_cached = spv_path.read_bytes()
                refl_cached = _parse_reflection(json.loads(json_path.read_text(encoding="utf-8")), entry)
                refl_cached = _filter_reflection_with_spv(refl_cached, spv_cached)
                return RuntimeCompileResult(
                    True,
                    spv_cached,
                    refl_cached,
                    "",
                    (time.perf_counter() - t0) * 1e3,
                    True,
                )
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass

    t0 = time.perf_counter()
    ptr = lib.pahoe_slang_compile_source_ex(
        module_name.encode("utf-8"),
        source_code.encode("utf-8"),
        entry.encode("utf-8"),
        c_paths,
        len(uniq),
        c_specs,
        len(spec_list),
        opt_level,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    if not ptr:
        return RuntimeCompileResult(False, b"", None, "Out of memory in pahoe_slang_compile_source_ex", elapsed_ms)

    try:
        out = ptr.contents
        diag = out.diagnostics.decode("utf-8", errors="replace") if out.diagnostics else ""
        if not out.ok:
            return RuntimeCompileResult(False, b"", None, diag, elapsed_ms)

        spv = bytes(ctypes.string_at(out.spv_bytes, out.spv_size)) if out.spv_size else b""
        refl_obj: Optional[Reflection] = None
        if out.reflection_json:
            raw = json.loads(out.reflection_json.decode("utf-8"))
            refl_obj = _filter_reflection_with_spv(_parse_reflection(raw, entry), spv)
        if use_cache and cache_key and spv_path is not None and json_path is not None:
            try:
                if refl_obj is not None:
                    _atomic_write_bytes(json_path, _reflection_to_json(refl_obj).encode("utf-8"))
                else:
                    json_path.unlink(missing_ok=True)
                _atomic_write_bytes(spv_path, spv)
            except OSError:
                pass
        return RuntimeCompileResult(True, spv, refl_obj, diag, elapsed_ms, False)
    finally:
        lib.pahoe_slang_free_output(ptr)


def compile_source_slangc(
    source_code: str,
    *,
    entry: str = "main",
    module_name: str = "live_shader",
    search_paths: Optional[Iterable[str | Path]] = None,
    specialize: Optional[Sequence[str]] = None,
    optimize: Union[str, int] = "default",
    use_cache: bool = True,
) -> RuntimeCompileResult:
    """Fallback inline-source compiler using the external ``slangc`` executable.

    Used only when ``libpahoe_slang.so`` cannot be loaded.  Reflection is parsed from
    ``slangc -reflection-json`` and cached alongside the SPIR-V (without custom user
    attributes, which require the in-process compiler); link-time ``specialize`` is
    not supported by this path and raises loudly.
    """
    from .cache import compile_slang, find_slangc

    opt_level = _normalize_opt_level(optimize)
    if specialize:
        raise RuntimeError(
            "Link-time specialization (specialize=...) requires the in-process Slang compiler "
            "(libpahoe_slang.so); install/build the pahoehoe native extension or omit specialize=."
        )
    if opt_level > 1:
        raise RuntimeError(
            "Using optimize= above 'default' with the slangc fallback requires the in-process "
            "Slang compiler (libpahoe_slang.so); use optimize='default' or 'none' instead."
        )
    try:
        find_slangc()
    except FileNotFoundError as exc:
        err = inprocess_slang_error()
        detail = f" (in-process compiler error: {err})" if err else ""
        raise FileNotFoundError(
            "No Slang compiler available for inline kernels: libpahoe_slang.so could not be loaded "
            f"and slangc was not found{detail}."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="pahoe_inline_") as td:
        src_file = Path(td) / f"{_safe_cache_part(module_name)}.slang"
        src_file.write_text(source_code, encoding="utf-8")
        inc_dirs = [Path(p) for p in search_paths] if search_paths is not None else None
        cr = compile_slang(
            src_file,
            entry=entry,
            include_dirs=inc_dirs,
            use_cache=use_cache,
            opt_level=0,
            want_reflection=True,
        )
    refl_obj: Optional[Reflection] = None
    if cr.reflection_json:
        refl_obj = _filter_reflection_with_spv(_parse_slangc_reflection(json.loads(cr.reflection_json), entry), cr.spv)
    return RuntimeCompileResult(True, cr.spv, refl_obj, "", cr.compile_ms, cr.cache_hit)

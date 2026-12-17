"""Content-addressed SHA-256 disk cache for Slang -> SPIR-V compilation.

Hashes the .slang source file, all .slang modules in the include search paths,
the entry point, target/profile, slangc compiler version, and extra flags so
slangc is only invoked when inputs actually change.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

DEFAULT_PROFILE = "glsl_450"
DEFAULT_TARGET = "spirv"


@dataclass(frozen=True)
class CompileResult:
    spv: bytes
    spv_path: Path
    cache_key: str
    cache_hit: bool
    compile_ms: float


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "shaders").is_dir() and (p / "csrc").is_dir():
            return p
    return here.parent


def shader_dir() -> Path:
    pkg_shaders = Path(__file__).resolve().parent / "_shaders"
    if pkg_shaders.is_dir():
        return pkg_shaders
    return repo_root() / "shaders"


def shader_path(rel: str | Path) -> Path:
    p = Path(rel)
    if p.is_file():
        return p.resolve()
    candidate = shader_dir() / p
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"Slang shader not found: {rel} (checked {candidate})")


def cache_dir() -> Path:
    override = os.environ.get("PAHOE_CACHE_DIR")
    base = Path(override) if override else (Path.home() / ".cache" / "pahoehoe" / "spv")
    base.mkdir(parents=True, exist_ok=True)
    return base


def clear_cache() -> int:
    d = cache_dir()
    removed = 0
    for f in d.glob("*.spv"):
        f.unlink(missing_ok=True)
        removed += 1
    return removed


def find_slangc() -> str:
    for var in ("PAHOE_SLANGC", "SLANGC"):
        env_bin = os.environ.get(var)
        if env_bin and Path(env_bin).is_file():
            return env_bin
    found = shutil.which("slangc")
    if found:
        return found
    conda_prefix = os.environ.get("CONDA_PREFIX")
    candidates = []
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "bin" / "slangc")
    candidates.append(repo_root() / ".pixi" / "envs" / "default" / "bin" / "slangc")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        "slangc not found in PATH, CONDA_PREFIX, or PAHOE_SLANGC/SLANGC. "
        "Install shader-slang (e.g. `pixi install`) to compile .slang shaders."
    )


_SLANGC_VER_CACHE: dict[str, str] = {}


def slangc_version(slangc_bin: Optional[str] = None) -> str:
    try:
        exe = slangc_bin or find_slangc()
    except FileNotFoundError:
        from .slang_rt import is_inprocess_slang_available

        if is_inprocess_slang_available():
            return "inprocess-slang"
        raise
    if exe not in _SLANGC_VER_CACHE:
        proc = subprocess.run([exe, "-v"], capture_output=True, text=True, check=False)
        ver = (proc.stdout.strip() or proc.stderr.strip() or "unknown").splitlines()[0]
        _SLANGC_VER_CACHE[exe] = ver
    return _SLANGC_VER_CACHE[exe]


def _compute_cache_key(
    src_path: Path,
    entry: str,
    target: str,
    profile: str,
    include_dirs: Sequence[Path],
    defines: Sequence[str],
    extra_flags: Sequence[str],
    compiler_ver: str,
) -> str:
    h = hashlib.sha256()
    h.update(f"ver={compiler_ver}\nentry={entry}\ntarget={target}\nprofile={profile}\n".encode())
    for d in defines:
        h.update(f"D={d}\n".encode())
    for fl in extra_flags:
        h.update(f"F={fl}\n".encode())
    h.update(b"--SRC--\n")
    h.update(src_path.read_bytes())
    # Hash any .slang module files in include dirs so module edits invalidate cache.
    seen: set[Path] = set()
    for inc in include_dirs:
        if not inc.is_dir():
            continue
        for mod in sorted(inc.rglob("*.slang")):
            rp = mod.resolve()
            if rp in seen or rp == src_path.resolve():
                continue
            seen.add(rp)
            h.update(f"--MOD:{mod.relative_to(inc)}--\n".encode())
            h.update(rp.read_bytes())
    return h.hexdigest()[:32]


def compile_slang(
    source: str | Path,
    *,
    entry: str = "main",
    target: str = DEFAULT_TARGET,
    profile: str = DEFAULT_PROFILE,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    use_cache: bool = True,
) -> CompileResult:
    """Compile a ``.slang`` compute shader to SPIR-V with content-addressed caching."""
    src_path = shader_path(source)
    inc_list = [shader_dir() / "core", shader_dir(), src_path.parent]
    if include_dirs:
        inc_list.extend(Path(p).resolve() for p in include_dirs)
    # Deduplicate while preserving order
    uniq_incs: list[Path] = []
    for p in inc_list:
        if p.is_dir() and p not in uniq_incs:
            uniq_incs.append(p)

    exe: Optional[str]
    try:
        exe = find_slangc()
        ver = slangc_version(exe)
    except FileNotFoundError:
        from .slang_rt import is_inprocess_slang_available

        if target == DEFAULT_TARGET and not defines and not extra_flags and is_inprocess_slang_available():
            exe = None
            ver = "inprocess-slang"
        else:
            raise

    key = _compute_cache_key(src_path, entry, target, profile, uniq_incs, defines, extra_flags, ver)
    out_spv = cache_dir() / f"{src_path.stem}_{entry}_{key}.spv"

    if use_cache and out_spv.is_file() and out_spv.stat().st_size > 0:
        t0 = time.perf_counter()
        data = out_spv.read_bytes()
        return CompileResult(
            spv=data,
            spv_path=out_spv,
            cache_key=key,
            cache_hit=True,
            compile_ms=(time.perf_counter() - t0) * 1e3,
        )

    if exe is None:
        from .slang_rt import compile_source_inprocess

        res = compile_source_inprocess(
            src_path.read_text(encoding="utf-8"),
            entry=entry,
            module_name=src_path.stem,
            search_paths=uniq_incs,
        )
        if not res.ok or not res.spv:
            raise RuntimeError(f"In-process Slang compile failed for {src_path.name}:{entry}\n{res.diagnostics}")
        out_spv.write_bytes(res.spv)
        return CompileResult(
            spv=res.spv,
            spv_path=out_spv,
            cache_key=key,
            cache_hit=False,
            compile_ms=res.compile_ms,
        )

    cmd = [
        exe,
        str(src_path),
        "-target",
        target,
        "-profile",
        profile,
        "-stage",
        "compute",
        "-entry",
        entry,
        "-emit-spirv-directly",
        "-fvk-use-entrypoint-name",
        "-O0",
        "-o",
        str(out_spv),
    ]
    for inc in uniq_incs:
        cmd.extend(["-I", str(inc)])
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.extend(extra_flags)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    if proc.returncode != 0 or not out_spv.is_file():
        raise RuntimeError(
            f"slangc failed (rc={proc.returncode}) for {src_path.name}:{entry}\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr.strip()}"
        )
    return CompileResult(
        spv=out_spv.read_bytes(),
        spv_path=out_spv,
        cache_key=key,
        cache_hit=False,
        compile_ms=elapsed_ms,
    )

#!/usr/bin/env python3
"""Prototype recorder/builder for precompiled built-in SPIR-V bundles.

Runs a discovery workload (pytest args after ``--``) in the same process, records
every built-in kernel actually loaded by ``Device.load_slang`` /
``Device.cached_specialized_kernel`` / ``Device.load_slang_source``, and writes
a content-addressed manifest + SPIR-V bundle for the runtime precompiled lookup.

Usage:
    python scripts/precompile_builtin_spv.py --out /path/to/bundle -- \
        -q tests --ignore=tests/test_c_sdk.py

Pass ``--shipped-only`` to restrict the bundle to the shader files installed by
the wheel (excludes repo-only ``domains/``, ``nn/mini_llama.slang``,
``nn/gguf_quant.slang`` and ``nn/hmc.slang``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import pahoe.runtime as runtime_mod  # noqa: E402
from pahoe.cache import (  # noqa: E402
    precompiled_explicit_key,
    precompiled_source_key,
    shader_dir,
    shader_path,
)
from pahoe.slang_rt import _normalize_opt_level, _reflection_to_json  # noqa: E402


def _shader_source_index() -> tuple[dict[str, list[str]], dict[str, str]]:
    root = shader_dir().resolve()
    by_hash: dict[str, list[str]] = {}
    sha_by_rel: dict[str, str] = {}
    for path in sorted(root.rglob("*.slang")):
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        by_hash.setdefault(h, []).append(rel)
        sha_by_rel[rel] = h
    return by_hash, sha_by_rel


def _normalize_rel_builtin(path: Path) -> str | None:
    root = shader_dir().resolve()
    try:
        return path.resolve().relative_to(root).as_posix()
    except (OSError, ValueError):
        return None


def _is_shipped_shader(rel: str) -> bool:
    """Mirror the CMake wheel ``_shaders/`` exclusions."""
    return not (
        rel.startswith("domains/")
        or rel in {"nn/mini_llama.slang", "nn/gguf_quant.slang", "nn/hmc.slang"}
    )


def _kernel_artifacts(kern: runtime_mod.Kernel) -> tuple[bytes, dict | None, float]:
    spv = b""
    compile_ms = 0.0
    if kern.runtime_compile_info is not None and kern.runtime_compile_info.spv:
        spv = bytes(kern.runtime_compile_info.spv)
        compile_ms = float(kern.runtime_compile_info.compile_ms or 0.0)
    elif kern.compile_info is not None and kern.compile_info.spv:
        spv = bytes(kern.compile_info.spv)
        compile_ms = float(kern.compile_info.compile_ms or 0.0)
    refl = None
    if kern.reflection is not None:
        refl = json.loads(_reflection_to_json(kern.reflection))
    if not spv:
        raise RuntimeError(f"kernel {kern.entry} produced no SPIR-V bytes to record")
    return spv, refl, compile_ms


def main() -> int:
    argv = sys.argv[1:]
    if "--" in argv:
        idx = argv.index("--")
        own_args, pytest_args = argv[:idx], argv[idx + 1 :]
    else:
        own_args, pytest_args = argv, []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output bundle directory")
    parser.add_argument("--no-clean", action="store_true", help="keep existing files in --out")
    parser.add_argument("--shipped-only", action="store_true", help="only record shaders shipped in the wheel")
    ns = parser.parse_args(own_args)
    if not pytest_args:
        parser.error("provide discovery pytest arguments after `--`")

    # Ensure discovery uses real compilation, never an existing precompiled bundle.
    os.environ.pop("PAHOE_PRECOMPILED_DIR", None)

    debug_records: dict[str, dict] = {}
    source_by_hash, sha_by_rel = _shader_source_index()

    def record(key: str, *, rel: str, entry: str, optimize: int, specialize: tuple[str, ...], kind: str, kern: runtime_mod.Kernel) -> None:
        if ns.shipped_only and not _is_shipped_shader(rel):
            return
        spv, refl, compile_ms = _kernel_artifacts(kern)
        spv_sha = hashlib.sha256(spv).hexdigest()
        rec = {
            "kind": kind,
            "module": rel,
            "source_sha256": sha_by_rel[rel],
            "entry": entry,
            "optimize": int(optimize),
            "specialize": list(specialize),
            "spv_sha256": spv_sha,
            "spv_bytes": spv,
            "reflection": refl,
            "num_buffers": int(kern.num_buffers),
            "push_bytes": int(kern.push_bytes),
            "compile_ms": compile_ms,
        }
        old = debug_records.get(key)
        if old is not None:
            if old["spv_sha256"] != spv_sha:
                raise RuntimeError(f"non-deterministic SPIR-V for {key}: {old['spv_sha256']} vs {spv_sha}")
            return
        debug_records[key] = rec

    orig_load_slang = runtime_mod.Device.load_slang
    orig_load_slang_source = runtime_mod.Device.load_slang_source
    orig_cached_specialized = runtime_mod.Device.cached_specialized_kernel

    def wrapped_load_slang(self, source, *, entry="main", num_buffers, push_bytes=0, include_dirs=None, defines=(), extra_flags=(), use_cache=True):
        kern = orig_load_slang(
            self,
            source,
            entry=entry,
            num_buffers=num_buffers,
            push_bytes=push_bytes,
            include_dirs=include_dirs,
            defines=defines,
            extra_flags=extra_flags,
            use_cache=use_cache,
        )
        if not defines and not extra_flags:
            try:
                path = shader_path(source)
            except FileNotFoundError:
                return kern
            rel = _normalize_rel_builtin(path)
            if rel is not None:
                if kern.reflection is not None:
                    key = precompiled_source_key(rel, entry, optimize=1, specialize=())
                    record(key, rel=rel, entry=entry, optimize=1, specialize=(), kind="source", kern=kern)
                else:
                    key = precompiled_explicit_key(
                        rel, entry, optimize=0, num_buffers=int(num_buffers), push_bytes=int(push_bytes)
                    )
                    record(
                        key,
                        rel=rel,
                        entry=entry,
                        optimize=0,
                        specialize=(),
                        kind="explicit",
                        kern=kern,
                    )
        return kern

    def wrapped_load_slang_source(self, source_code, *, entry="main", module_name="live_shader", search_paths=None, specialize=None, optimize="default", use_cache=True):
        kern = orig_load_slang_source(
            self,
            source_code,
            entry=entry,
            module_name=module_name,
            search_paths=search_paths,
            specialize=specialize,
            optimize=optimize,
            use_cache=use_cache,
        )
        if kern.reflection is not None:
            h = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
            rels = source_by_hash.get(h)
            if rels:
                # Prefer the copy matching the caller's module name when duplicate
                # shader bodies exist across files.
                candidates = [r for r in rels if Path(r).stem == module_name] or list(rels)
                spec_key = tuple(str(s) for s in (specialize or ()))
                opt_key = _normalize_opt_level(optimize)
                for rel in candidates:
                    key = precompiled_source_key(rel, entry, optimize=opt_key, specialize=spec_key)
                    record(
                        key,
                        rel=rel,
                        entry=entry,
                        optimize=opt_key,
                        specialize=spec_key,
                        kind="source",
                        kern=kern,
                    )
        return kern

    def wrapped_cached_specialized(self, rel_path, *, entry="main", specialize=(), optimize="high", use_cache=True):
        kern = orig_cached_specialized(
            self,
            rel_path,
            entry=entry,
            specialize=specialize,
            optimize=optimize,
            use_cache=use_cache,
        )
        p = Path(rel_path) if Path(rel_path).is_file() else shader_path(str(rel_path))
        rel = _normalize_rel_builtin(p)
        if rel is not None and kern.reflection is not None:
            spec_key = tuple(str(s) for s in specialize)
            opt_key = _normalize_opt_level(optimize)
            key = precompiled_source_key(rel, entry, optimize=opt_key, specialize=spec_key)
            record(
                key,
                rel=rel,
                entry=entry,
                optimize=opt_key,
                specialize=spec_key,
                kind="source",
                kern=kern,
            )
        return kern

    runtime_mod.Device.load_slang = wrapped_load_slang
    runtime_mod.Device.load_slang_source = wrapped_load_slang_source
    runtime_mod.Device.cached_specialized_kernel = wrapped_cached_specialized

    t0 = time.perf_counter()
    rc = int(pytest.main(pytest_args))
    elapsed = time.perf_counter() - t0

    out_dir: Path = ns.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ns.no_clean:
        shutil.rmtree(out_dir / "spv", ignore_errors=True)
        (out_dir / "manifest.json").unlink(missing_ok=True)
    spv_dir = out_dir / "spv"
    spv_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: dict[str, dict] = {}
    spv_paths: dict[str, str] = {}
    total_raw = 0
    by_kind: dict[str, int] = {}
    modules: set[str] = set()
    for key in sorted(debug_records):
        rec = debug_records[key]
        spv = rec["spv_bytes"]
        sha = rec["spv_sha256"]
        if sha not in spv_paths:
            fname = f"{sha}.spv"
            (spv_dir / fname).write_bytes(spv)
            spv_paths[sha] = f"spv/{fname}"
            total_raw += len(spv)
        manifest_entries[key] = {
            "kind": rec["kind"],
            "module": rec["module"],
            "source_sha256": rec["source_sha256"],
            "entry": rec["entry"],
            "optimize": rec["optimize"],
            "specialize": rec["specialize"],
            "spv": spv_paths[sha],
            "reflection": rec["reflection"],
            "num_buffers": rec["num_buffers"],
            "push_bytes": rec["push_bytes"],
            "compile_ms_observed": round(rec["compile_ms"], 3),
        }
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
        modules.add(rec["module"])

    source_index = {
        h: [rel for rel in rels if (not ns.shipped_only or _is_shipped_shader(rel))]
        for h, rels in sorted(source_by_hash.items())
    }
    source_index = {h: rels for h, rels in source_index.items() if rels}
    manifest = {
        "format": 1,
        "generator": "scripts/precompile_builtin_spv.py",
        "source_index": source_index,
        "entries": manifest_entries,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )
    manifest_bytes = (out_dir / "manifest.json").stat().st_size
    total_bundle = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary = {
        "pytest_rc": rc,
        "discovery_seconds": round(elapsed, 2),
        "shipped_only": bool(ns.shipped_only),
        "entries": len(manifest_entries),
        "unique_spv": len(spv_paths),
        "spv_bytes": total_raw,
        "manifest_bytes": manifest_bytes,
        "bundle_bytes": total_bundle,
        "by_kind": by_kind,
        "modules": len(modules),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("precompiled bundle written:", out_dir)
    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

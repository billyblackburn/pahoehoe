"""Tests for optional precompiled built-in SPIR-V bundles."""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np
import pahoe
import pahoe.cache as cache
import pahoe.runtime as runtime
import pytest

pytestmark = pytest.mark.vulkan


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_bundle(bundle_dir, entries: dict, source_index: dict) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": 1,
        "generator": "tests/test_precompiled_spv.py",
        "source_index": source_index,
        "entries": entries,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _store_spv(bundle_dir, spv: bytes, ref: dict) -> str:
    spv_dir = bundle_dir / "spv"
    spv_dir.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(spv).hexdigest() + ".spv"
    (spv_dir / name).write_bytes(spv)
    ref["spv"] = f"spv/{name}"
    return ref["spv"]


def _require_slang() -> None:
    if not pahoe.is_inprocess_slang_available():
        pytest.skip("in-process Slang compiler not available to build test bundle")


def test_precompiled_source_hit_dispatches_without_slang(tmp_path, monkeypatch):
    _require_slang()
    rel = "ops/axpby_act.slang"
    entry = "axpby_gelu"
    source = cache.shader_path(rel).read_text(encoding="utf-8")
    res = pahoe.compile_source_inprocess(source, entry=entry, module_name="axpby_act", optimize=1)
    assert res.ok and res.reflection is not None and res.spv

    bundle = tmp_path / "bundle"
    ref = {
        "kind": "source",
        "module": rel,
        "source_sha256": _sha(source),
        "entry": entry,
        "optimize": 1,
        "specialize": [],
        "num_buffers": len(res.reflection.buffers),
        "push_bytes": res.reflection.push_bytes,
        "reflection": json.loads(pahoe.slang_rt._reflection_to_json(res.reflection)),
    }
    _store_spv(bundle, res.spv, ref)
    key = cache.precompiled_source_key(rel, entry, optimize=1, specialize=())
    _write_bundle(bundle, {key: ref}, {_sha(source): [rel]})
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))
    monkeypatch.setenv("PAHOE_NO_PRECOMPILED", "0")

    # Any attempt to invoke a runtime Slang compiler fails the test loudly.
    def _no_compile(*args, **kwargs):
        raise AssertionError("precompiled kernel unexpectedly fell back to Slang compilation")

    monkeypatch.setattr(runtime, "compile_source_inprocess", _no_compile)
    monkeypatch.setattr(runtime, "compile_source_slangc", _no_compile)

    with pahoe.Device() as dev:
        kern = dev.cached_kernel(rel, entry=entry, num_buffers=3, push_bytes=12)
        assert kern.runtime_compile_info is not None
        assert kern.runtime_compile_info.cache_hit is True
        assert kern.reflection is not None and kern.reflection.entry == entry
        assert kern.slang_source == source
        assert kern.num_buffers == 3 and kern.push_bytes == 12

        rng = np.random.default_rng(3)
        a = rng.normal(size=8).astype(np.float32)
        b = rng.normal(size=8).astype(np.float32)
        ba = dev.from_numpy(a)
        bb = dev.from_numpy(b)
        bout = dev.buffer((8,), np.float32)
        kern.dispatch([ba, bb, bout], (1, 1, 1), push=struct.pack("<Iff", 8, 1.25, -0.75))
        z = 1.25 * a - 0.75 * b
        c = np.sqrt(2.0 / np.pi)
        expected = 0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * z**3)))
        np.testing.assert_allclose(bout.to_numpy(), expected.astype(np.float32), rtol=1e-5, atol=1e-5)

        # Custom include paths could shadow imported modules; precompiled records
        # must not bypass source compilation in that case.
        with pytest.raises(AssertionError, match="unexpectedly fell back"):
            dev.load_slang_source(
                source,
                entry=entry,
                module_name="axpby_act",
                search_paths=[tmp_path],
            )


def test_precompiled_stale_source_hash_falls_back_to_compiler(tmp_path, monkeypatch):
    rel = "ops/axpby_act.slang"
    entry = "axpby_relu"
    source = cache.shader_path(rel).read_text(encoding="utf-8")
    bundle = tmp_path / "bundle"
    ref = {
        "kind": "source",
        "module": rel,
        "source_sha256": "0" * 64,
        "entry": entry,
        "optimize": 1,
        "specialize": [],
        "num_buffers": 3,
        "push_bytes": 12,
        "reflection": {
            "entry": entry,
            "threadgroup": [256, 1, 1],
            "buffers": [],
            "images": [],
            "samplers": [],
            "unsupported": [],
            "push_bytes": 12,
            "push_used": True,
            "push_fields": [],
            "attributes": [],
        },
    }
    _store_spv(bundle, b"\x03\x02\x23\x07" + b"\x00" * 16, ref)
    key = cache.precompiled_source_key(rel, entry, optimize=1, specialize=())
    _write_bundle(bundle, {key: ref}, {_sha(source): [rel]})
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))

    def _fallback(*args, **kwargs):
        raise RuntimeError("compiler fallback reached")

    monkeypatch.setattr(runtime, "compile_source_inprocess", _fallback)
    monkeypatch.setattr(runtime, "compile_source_slangc", _fallback)
    with pahoe.Device() as dev:
        with pytest.raises(RuntimeError, match="compiler fallback reached"):
            dev.cached_kernel(rel, entry=entry, num_buffers=3, push_bytes=12)


@pytest.mark.parametrize("compiler_error", [FileNotFoundError, OSError])
def test_precompiled_explicit_abi_works_without_slang(tmp_path, monkeypatch, compiler_error):
    _require_slang()
    rel = "array/int_ops.slang"
    entry = "int_binary"
    source = cache.shader_path(rel).read_text(encoding="utf-8")
    compiled = pahoe.compile_slang(rel, entry=entry, use_cache=True)
    assert compiled.spv

    bundle = tmp_path / "bundle"
    ref = {
        "kind": "explicit",
        "module": rel,
        "source_sha256": _sha(source),
        "entry": entry,
        "optimize": 0,
        "specialize": [],
        "num_buffers": 3,
        "push_bytes": 80,
        "reflection": None,
    }
    _store_spv(bundle, compiled.spv, ref)
    key = cache.precompiled_explicit_key(rel, entry, optimize=0, num_buffers=3, push_bytes=80)
    _write_bundle(bundle, {key: ref}, {_sha(source): [rel]})
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))

    # Simulate a runtime with neither libpahoe_slang nor slangc.
    monkeypatch.setattr(runtime, "is_inprocess_slang_available", lambda: False)

    def _no_slangc(*args, **kwargs):
        raise compiler_error("no usable Slang compiler in this runtime")

    monkeypatch.setattr(runtime, "compile_source_slangc", _no_slangc)

    with pahoe.Device() as dev:
        kern = dev.load_slang(rel, entry=entry, num_buffers=3, push_bytes=80)
        assert kern.reflection is None
        assert kern.num_buffers == 3 and kern.push_bytes == 80
        assert kern.compile_info is not None and kern.compile_info.cache_hit is True


def test_precompiled_manifest_validation_and_disable(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text('{"format": 999, "entries": {}, "source_index": {}}', encoding="utf-8")
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))
    assert cache.precompiled_dir() == bundle
    assert cache.load_precompiled_manifest() is None
    assert cache.precompiled_lookup_source_text("void main() {}", "main", optimize=1) is None

    # Invalid override directory fails closed to no precompiled bundle.
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(tmp_path / "missing"))
    assert cache.precompiled_dir() is None

    # Explicit kill switch overrides a valid bundle directory.
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))
    monkeypatch.setenv("PAHOE_NO_PRECOMPILED", "1")
    assert cache.precompiled_dir() is None


def test_precompiled_specialized_source_lookup_key(tmp_path, monkeypatch):
    rel = "array/scan.slang"
    source = cache.shader_path(rel).read_text(encoding="utf-8")
    bundle = tmp_path / "bundle"
    ref = {
        "kind": "source",
        "module": rel,
        "source_sha256": _sha(source),
        "entry": "scan_tile",
        "optimize": 2,
        "specialize": ["AddF32"],
        "num_buffers": 3,
        "push_bytes": 32,
        "reflection": {"entry": "scan_tile"},
    }
    _store_spv(bundle, b"\x03\x02\x23\x07" + b"\x00" * 16, ref)
    key = cache.precompiled_source_key(rel, "scan_tile", optimize=2, specialize=("AddF32",))
    _write_bundle(bundle, {key: ref}, {_sha(source): [rel]})
    monkeypatch.setenv("PAHOE_PRECOMPILED_DIR", str(bundle))
    hit = cache.precompiled_lookup_source_text(
        source, "scan_tile", optimize=2, specialize=["AddF32"]
    )
    assert hit is not None and hit["entry"] == "scan_tile"
    assert cache.precompiled_lookup_source_text(
        source, "scan_tile", optimize=2, specialize=["AddF64"]
    ) is None
    assert cache.precompiled_lookup_source_text(
        "different source", "scan_tile", optimize=2, specialize=["AddF32"]
    ) is None

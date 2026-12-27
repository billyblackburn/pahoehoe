"""Tests for the content-addressed Slang -> SPIR-V disk cache."""

from __future__ import annotations

import pahoe
import pytest


def test_content_addressed_spv_cache_miss_then_hit(tmp_path, monkeypatch):
    monkeypatch.setenv("PAHOE_CACHE_DIR", str(tmp_path))

    r1 = pahoe.compile_slang("ops/axpby_act.slang", entry="axpby_silu")
    assert r1.cache_hit is False
    assert r1.spv_path.is_file()
    assert len(r1.spv) > 0 and len(r1.spv) % 4 == 0

    r2 = pahoe.compile_slang("ops/axpby_act.slang", entry="axpby_silu")
    assert r2.cache_hit is True
    assert r2.cache_key == r1.cache_key
    assert r2.spv == r1.spv
    assert r2.compile_ms < r1.compile_ms

    # Different entry point produces a distinct cache key
    r3 = pahoe.compile_slang("ops/axpby_act.slang", entry="axpby_relu")
    assert r3.cache_key != r1.cache_key
    assert r3.cache_hit is False


def test_inline_source_disk_cache_miss_then_hit_and_clear(tmp_path, monkeypatch):
    if not pahoe.is_inprocess_slang_available():
        pytest.skip("in-process Slang compiler not available")
    monkeypatch.setenv("PAHOE_CACHE_DIR", str(tmp_path))
    src = """
    [[vk::binding(0, 0)]] StructuredBuffer<float> x;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
    struct Params { uint n; float scale; };
    [[vk::push_constant]] ConstantBuffer<Params> pc;
    [shader("compute")] [numthreads(64, 1, 1)]
    void inline_k(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.scale;
    }
    """
    r1 = pahoe.compile_source_inprocess(src, entry="inline_k", module_name="inline_cache_mod")
    assert r1.ok and r1.cache_hit is False
    assert r1.reflection is not None
    suffix_by_name = {p.name: p for p in tmp_path.iterdir()}
    assert any(name.endswith(".spv") for name in suffix_by_name)
    assert any(name.endswith(".json") for name in suffix_by_name)

    r2 = pahoe.compile_source_inprocess(src, entry="inline_k", module_name="inline_cache_mod")
    assert r2.ok and r2.cache_hit is True
    assert r2.spv == r1.spv
    assert r2.reflection == r1.reflection
    assert r2.compile_ms < r1.compile_ms

    # Different entry point => distinct cache entry (compilation fails loudly, not cached)
    bad = pahoe.compile_source_inprocess(src, entry="missing_entry", module_name="inline_cache_mod")
    assert bad.ok is False and bad.reflection is None

    removed = pahoe.clear_cache()
    assert removed >= 1
    assert not list(tmp_path.iterdir())


def test_inline_source_cache_invalidates_on_module_change(tmp_path, monkeypatch):
    if not pahoe.is_inprocess_slang_available():
        pytest.skip("in-process Slang compiler not available")
    cache = tmp_path / "cache"
    mods = tmp_path / "mods"
    mods.mkdir()
    monkeypatch.setenv("PAHOE_CACHE_DIR", str(cache))
    mod = mods / "mymod.slang"
    mod.write_text("module mymod;\npublic float scale(float v) { return v * 2.0f; }\n", encoding="utf-8")
    src = """
    import mymod;
    [[vk::binding(0, 0)]] StructuredBuffer<float> x;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
    [shader("compute")] [numthreads(32, 1, 1)]
    void inline_mod_k(uint3 tid : SV_DispatchThreadID) {
        out[tid.x] = scale(x[tid.x]);
    }
    """
    r1 = pahoe.compile_source_inprocess(src, entry="inline_mod_k", module_name="inline_mod", search_paths=[mods])
    assert r1.ok and r1.cache_hit is False
    r2 = pahoe.compile_source_inprocess(src, entry="inline_mod_k", module_name="inline_mod", search_paths=[mods])
    assert r2.ok and r2.cache_hit is True

    mod.write_text("module mymod;\npublic float scale(float v) { return v * 3.0f + 1.0f; }\n", encoding="utf-8")
    r3 = pahoe.compile_source_inprocess(src, entry="inline_mod_k", module_name="inline_mod", search_paths=[mods])
    assert r3.ok and r3.cache_hit is False
    assert r3.spv != r1.spv
    r4 = pahoe.compile_source_inprocess(src, entry="inline_mod_k", module_name="inline_mod", search_paths=[mods])
    assert r4.ok and r4.cache_hit is True
    assert r4.spv == r3.spv

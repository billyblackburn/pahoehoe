"""Tests for the content-addressed Slang -> SPIR-V disk cache."""

from __future__ import annotations

import pahoe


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

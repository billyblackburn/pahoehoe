"""Memory accounting, low-level advised() profiling, and chunked-budget examples."""

from __future__ import annotations

import gc

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_memory_info_accounting_pool_and_peak(dev):
    gc.collect()
    dev.sync()
    dev.trim_pool()
    dev.reset_peak_memory()
    base = dev.memory_info()
    expected_keys = {
        "allocated_bytes",
        "reserved_bytes",
        "pool_bytes",
        "pending_bytes",
        "staging_bytes",
        "peak_bytes",
        "total_bytes",
        "free_bytes",
        "heap_budget_bytes",
        "heap_usage_bytes",
        "live_buffers",
        "total_allocs",
        "total_frees",
        "upload_bytes",
        "download_bytes",
        "dispatches",
        "has_memory_budget",
        "allocated_mb",
        "reserved_mb",
        "pool_mb",
        "peak_mb",
        "total_mb",
        "free_mb",
    }
    assert expected_keys <= set(base)
    assert base["allocated_bytes"] == 0
    assert base["pool_bytes"] == 0
    assert base["reserved_bytes"] == 0
    assert base["peak_bytes"] == 0
    assert base["total_bytes"] > 0
    assert base["live_buffers"] == 0
    if base["has_memory_budget"]:
        assert isinstance(base["free_bytes"], int) and base["free_bytes"] >= 0
        assert base["free_mb"] is not None
    else:
        assert base["free_bytes"] is None and base["free_mb"] is None

    dev.reset_stats()
    a = pahoe.ones((1024,), dtype=pahoe.float32, device=dev)
    info_a = dev.memory_info()
    assert info_a["allocated_bytes"] >= 4096
    assert info_a["reserved_bytes"] >= info_a["allocated_bytes"]
    assert info_a["peak_bytes"] >= info_a["reserved_bytes"]
    assert info_a["live_buffers"] == 1
    assert info_a["upload_bytes"] == 0

    b = pahoe.exp(a + 1.0)
    out = b.to_numpy()
    info_b = dev.memory_info()
    assert info_b["download_bytes"] == out.nbytes
    assert info_b["dispatches"] >= 2
    assert info_b["live_buffers"] == 2
    assert info_b["allocated_bytes"] > info_a["allocated_bytes"]
    peak_before_release = info_b["peak_bytes"]
    np.testing.assert_allclose(out, np.exp(np.ones(1024, dtype=np.float32) + 1.0), rtol=1e-5, atol=1e-5)

    del a, b
    gc.collect()
    dev.sync()
    info_pooled = dev.memory_info()
    assert info_pooled["allocated_bytes"] == 0
    assert info_pooled["live_buffers"] == 0
    assert info_pooled["pool_bytes"] > 0
    assert info_pooled["reserved_bytes"] >= info_pooled["pool_bytes"]
    assert info_pooled["peak_bytes"] >= peak_before_release

    dev.trim_pool()
    info_trimmed = dev.memory_info()
    assert info_trimmed["pool_bytes"] == 0
    assert info_trimmed["allocated_bytes"] == 0
    # Discrete GPUs retain the reusable host-visible transfer staging allocation (staging_bytes).
    assert info_trimmed["reserved_bytes"] == info_trimmed["staging_bytes"]
    assert info_trimmed["peak_bytes"] >= peak_before_release
    assert info_trimmed["total_frees"] > info_a["total_frees"]

    dev.reset_peak_memory()
    assert dev.memory_info()["peak_bytes"] == info_trimmed["reserved_bytes"]
    summary = dev.memory_summary()
    assert "Vulkan Memory Summary" in summary
    assert "Peak Reserved" in summary
    assert "H2D / D2H Copy" in summary


def test_advised_report_hints_history_and_output(dev, capsys):
    gc.collect()
    dev.sync()
    dev.trim_pool()
    pahoe.clear_advise_history()
    x = pahoe.asarray(np.linspace(-2.0, 2.0, 1024, dtype=np.float32), device=dev)
    dev.sync()

    with pahoe.advised("resident", device=dev, quiet=True) as rep:
        y = pahoe.exp(pahoe.abs(x)) * 2.0
        z = pahoe.sum(y)
        s = pahoe.cumsum(y)
    assert rep.elapsed_ms > 0.0
    assert rep.dispatches > 0
    assert rep.uploads == 0 and rep.upload_bytes == 0
    assert rep.downloads == 0 and rep.download_bytes == 0
    assert rep.syncs == 0
    assert any("GPU-resident block" in hint for hint in rep.hints)
    assert isinstance(z, pahoe.Array) and isinstance(s, pahoe.Array)
    d = rep.to_dict()
    assert d["label"] == "resident" and d["dispatches"] == rep.dispatches
    assert "AdvisedReport(" in repr(rep)
    assert "resident:" in str(rep)

    with pahoe.advised("bounce", device=dev, quiet=True) as rep2:
        tmp = pahoe.asarray(np.ones(1024, dtype=np.float32), device=dev)
        _ = tmp.to_numpy()
    assert rep2.uploads >= 1 and rep2.upload_bytes == 4096
    assert rep2.downloads == 1 and rep2.download_bytes == 4096
    assert any("download" in hint for hint in rep2.hints)
    assert any("upload" in hint for hint in rep2.hints)

    with pahoe.advised("explicit-sync", device=dev, quiet=True) as rep3:
        _ = x + 1.0
        dev.sync()
    assert rep3.syncs == 1

    with pahoe.advised("quiet", device=dev, quiet=True, history=False):
        _ = x * 3.0
    assert capsys.readouterr().out == ""

    with pahoe.advised("loud", device=dev, quiet=False, history=False) as rep4:
        _ = x * 4.0
    out = capsys.readouterr().out
    assert "loud:" in out and "dispatch(es)" in out
    assert rep4.dispatches >= 1

    labels = [item["label"] for item in pahoe.advise_history()]
    assert labels == ["resident", "bounce", "explicit-sync"]
    pahoe.clear_advise_history()
    assert pahoe.advise_history() == []
    assert pahoe.format_bytes(4096) == "4.0 KB"

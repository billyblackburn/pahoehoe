"""Unit tests for benchmark timing statistics (CPU-only)."""

from __future__ import annotations

import pahoe


def test_time_stats_ms_reports_spread_and_median():
    stats = pahoe.time_stats_ms(lambda: None, warmup=1, repeats=5)
    assert set(stats) == {"min", "median", "p95", "max"}
    assert 0.0 <= stats["min"] <= stats["median"] <= stats["p95"] <= stats["max"]
    assert pahoe.time_ms(lambda: None, warmup=1, repeats=3) >= 0.0

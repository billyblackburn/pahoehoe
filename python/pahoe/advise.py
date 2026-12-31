"""Lightweight vkops-style block profiling for pahoehoe.

``advised("label")`` times a block, diffs device dispatch/transfer counters and
memory accounting around it, and emits actionable hints without adding hidden
CPU fallbacks or requiring optional dependencies.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from . import runtime
from ._pretty import render_box
from .runtime import Device, DeviceStats


def format_bytes(n: float | int) -> str:
    """Human-readable byte count."""
    v = float(n)
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v < 1024:
        return f"{sign}{v:.0f} B"
    if v < 1024 * 1024:
        return f"{sign}{v / 1024:.1f} KB"
    if v < 1024 * 1024 * 1024:
        return f"{sign}{v / (1024 * 1024):.2f} MB"
    return f"{sign}{v / (1024 * 1024 * 1024):.2f} GB"


@dataclass
class AdvisedReport:
    """Telemetry populated when an :func:`advised` block exits."""

    label: str
    elapsed_ms: float = 0.0
    dispatches: int = 0
    uploads: int = 0
    upload_bytes: int = 0
    downloads: int = 0
    download_bytes: int = 0
    syncs: int = 0
    staged_ops: int = 0
    allocs: int = 0
    allocated_delta_bytes: int = 0
    reserved_delta_bytes: int = 0
    pool_delta_bytes: int = 0
    peak_bytes: int = 0
    hints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "elapsed_ms": self.elapsed_ms,
            "dispatches": self.dispatches,
            "uploads": self.uploads,
            "upload_bytes": self.upload_bytes,
            "downloads": self.downloads,
            "download_bytes": self.download_bytes,
            "syncs": self.syncs,
            "staged_ops": self.staged_ops,
            "allocs": self.allocs,
            "allocated_delta_bytes": self.allocated_delta_bytes,
            "reserved_delta_bytes": self.reserved_delta_bytes,
            "pool_delta_bytes": self.pool_delta_bytes,
            "peak_bytes": self.peak_bytes,
            "hints": list(self.hints),
        }

    def summary(self) -> str:
        lines = [
            f"{self.label}: {self.elapsed_ms:.3f} ms, {self.dispatches} dispatch(es), "
            f"{self.uploads} upload(s) {format_bytes(self.upload_bytes)}, "
            f"{self.downloads} download(s) {format_bytes(self.download_bytes)}, "
            f"{self.syncs} explicit sync(s)"
            + (f", {self.staged_ops} staged op(s)" if self.staged_ops > 0 else "")
        ]
        if self.allocs or self.allocated_delta_bytes or self.reserved_delta_bytes or self.pool_delta_bytes:
            lines.append(
                "  memory: "
                f"{self.allocs} new alloc(s), live {format_bytes(self.allocated_delta_bytes)}, "
                f"reserved {format_bytes(self.reserved_delta_bytes)}, "
                f"pool {format_bytes(self.pool_delta_bytes)}, peak {format_bytes(self.peak_bytes)}"
            )
        lines.extend(f"  hint: {hint}" for hint in self.hints)
        return "\n".join(lines)

    def box(self, *, color: Optional[bool] = None) -> str:
        """Return a formatted Unicode box summary of this profiling report."""
        exec_rows = [
            ("elapsed", f"{self.elapsed_ms:.3f} ms"),
            ("dispatches", f"{self.dispatches:,}"),
            ("uploads", f"{self.uploads:,} ({format_bytes(self.upload_bytes)})"),
            ("downloads", f"{self.downloads:,} ({format_bytes(self.download_bytes)})"),
            ("syncs", f"{self.syncs:,}"),
        ]
        if self.staged_ops > 0:
            exec_rows.append(("staged_ops", f"{self.staged_ops:,}"))
        sections: list[tuple[Optional[str], list[tuple[str, str]]]] = [("Timing & Traffic", exec_rows)]
        if self.allocs or self.allocated_delta_bytes or self.reserved_delta_bytes or self.pool_delta_bytes:
            mem_rows = [
                ("new allocs", f"{self.allocs:,}"),
                ("live delta", format_bytes(self.allocated_delta_bytes)),
                ("reserved delta", format_bytes(self.reserved_delta_bytes)),
                ("pool delta", format_bytes(self.pool_delta_bytes)),
                ("peak", format_bytes(self.peak_bytes)),
            ]
            sections.append(("Memory", mem_rows))
        if self.hints:
            sections.append(("Hints", [("", h) for h in self.hints]))
        return render_box(f"Advised · {self.label}", sections, color=color)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"AdvisedReport(label={self.label!r}, elapsed_ms={self.elapsed_ms:.3f}, "
            f"dispatches={self.dispatches}, upload_bytes={self.upload_bytes}, "
            f"download_bytes={self.download_bytes}, syncs={self.syncs})"
        )


_HISTORY: Deque[Dict[str, Any]] = deque(maxlen=128)
_HISTORY_LOCK = threading.Lock()


def advise_history() -> List[Dict[str, Any]]:
    """Return recorded ``advised()`` reports as dictionaries (oldest first)."""
    with _HISTORY_LOCK:
        return [dict(item) for item in _HISTORY]


def clear_advise_history() -> None:
    """Remove all recorded ``advised()`` history entries."""
    with _HISTORY_LOCK:
        _HISTORY.clear()


def _zero_memory() -> Dict[str, object]:
    return {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "pool_bytes": 0,
        "pending_bytes": 0,
        "staging_bytes": 0,
        "peak_bytes": 0,
        "total_bytes": 0,
        "total_allocs": 0,
        "total_frees": 0,
        "live_buffers": 0,
    }


def _snapshot(dev: Device) -> tuple[DeviceStats, Dict[str, object]]:
    stats = dev.stats()
    if not dev._ptr:
        return stats, _zero_memory()
    return stats, dev.memory_info()


def _target_devices(device: Optional[Device]) -> List[Device]:
    if device is not None:
        return [device]
    live = [d for d in list(runtime._LIVE_DEVICES) if d._ptr]
    if live:
        return live
    from .array import default_device

    return [default_device()]


@contextmanager
def advised(
    label: str = "block",
    *,
    device: Optional[Device] = None,
    quiet: bool = False,
    history: bool = True,
    sync: bool = True,
):
    """Profile a block of pahoehoe work and yield an :class:`AdvisedReport`.

    Example::

        with pahoe.advised("preprocessing") as rep:
            y = (a + 1.0) * 2.0
        print(rep.dispatches, rep.upload_bytes, rep.download_bytes, rep.hints)

    By default all live devices are sampled; pass ``device=dev`` to target one
    explicitly. Unless ``sync=False``, the target devices are flushed at block
    exit so ``elapsed_ms`` includes queued GPU completion (the automatic final
    sync is not counted in ``report.syncs``). Set ``quiet=True`` to suppress the
    printed summary; ``history=False`` skips the module-level history buffer.
    """
    targets = _target_devices(device)
    before_stats: Dict[Device, DeviceStats] = {}
    before_mem: Dict[Device, Dict[str, object]] = {}
    for dev in targets:
        st, mem = _snapshot(dev)
        before_stats[dev] = st
        before_mem[dev] = mem

    report = AdvisedReport(label=label)
    t0 = time.perf_counter()
    try:
        yield report
    finally:
        # Include any devices created inside the block when sampling globally.
        if device is None:
            for dev in list(runtime._LIVE_DEVICES):
                if dev._ptr and dev not in before_stats:
                    targets.append(dev)
                    before_stats[dev] = DeviceStats()
                    before_mem[dev] = _zero_memory()
        auto_syncs = 0
        if sync:
            for dev in targets:
                if dev._ptr:
                    try:
                        dev.sync()
                        auto_syncs += 1
                    except Exception:
                        pass
        report.elapsed_ms = (time.perf_counter() - t0) * 1e3

        uploads = upload_bytes = downloads = download_bytes = syncs = staged_ops = 0
        dispatches = allocs = 0
        alloc_delta = reserved_delta = pool_delta = peak_sum = 0
        for dev in targets:
            if dev._ptr:
                st_after, mem_after = _snapshot(dev)
            else:
                st_after, mem_after = before_stats[dev], before_mem[dev]
            st_before = before_stats[dev]
            mem_before = before_mem[dev]
            uploads += max(0, st_after.uploads - st_before.uploads)
            upload_bytes += max(0, st_after.upload_bytes - st_before.upload_bytes)
            downloads += max(0, st_after.downloads - st_before.downloads)
            download_bytes += max(0, st_after.download_bytes - st_before.download_bytes)
            syncs += max(0, st_after.syncs - st_before.syncs)
            staged_ops += max(0, st_after.staged_ops - st_before.staged_ops)
            dispatches += max(0, st_after.dispatches - st_before.dispatches)
            allocs += max(0, int(mem_after["total_allocs"]) - int(mem_before["total_allocs"]))
            alloc_delta += int(mem_after["allocated_bytes"]) - int(mem_before["allocated_bytes"])
            reserved_delta += int(mem_after["reserved_bytes"]) - int(mem_before["reserved_bytes"])
            pool_delta += int(mem_after["pool_bytes"]) - int(mem_before["pool_bytes"])
            peak_sum += int(mem_after["peak_bytes"])
        syncs = max(0, syncs - auto_syncs)

        report.dispatches = dispatches
        report.uploads = uploads
        report.upload_bytes = upload_bytes
        report.downloads = downloads
        report.download_bytes = download_bytes
        report.syncs = syncs
        report.staged_ops = staged_ops
        report.allocs = allocs
        report.allocated_delta_bytes = alloc_delta
        report.reserved_delta_bytes = reserved_delta
        report.pool_delta_bytes = pool_delta
        report.peak_bytes = peak_sum

        hints: List[str] = []
        if downloads:
            hints.append(
                f"{downloads} host download(s) ({format_bytes(download_bytes)}); "
                "downloads flush queued work and force a round trip — keep results on GPU between ops."
            )
        if uploads:
            hints.append(
                f"{uploads} host upload(s) ({format_bytes(upload_bytes)}); "
                "upload inputs once outside hot loops (or use larger streaming chunks)."
            )
        if syncs:
            hints.append(f"{syncs} explicit sync(s) waited for the GPU; batch work before syncing.")
        if dispatches >= 8 and (uploads or downloads or syncs):
            hints.append(
                f"{dispatches} dispatch(es) mixed with host transfers/syncs; "
                "batch or queue GPU work between boundaries."
            )
        if allocs >= 8 and not downloads:
            hints.append(
                f"{allocs} new buffer allocation(s); warm up once or reuse arrays to avoid allocation churn."
            )
        if staged_ops:
            hints.append(f"{staged_ops} host-staged op(s) ran via NumPy fallback.")
        if dispatches == 0 and uploads == 0 and downloads == 0 and syncs == 0:
            if report.elapsed_ms >= 0.1:
                hints.append("no GPU work or host transfers were detected in this block.")
        elif dispatches and uploads == 0 and downloads == 0 and syncs == 0:
            hints.append(f"GPU-resident block: {dispatches} dispatch(es), zero host transfers.")
        report.hints = hints

        if history:
            with _HISTORY_LOCK:
                _HISTORY.append(report.to_dict())
        if not quiet:
            print(report.summary())

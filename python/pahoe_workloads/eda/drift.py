"""Structured dataset drift and schema diff comparison (`pahoe_workloads.eda.compare`)."""

from __future__ import annotations

import builtins
import math
from typing import Any, Dict, List, Optional

from pahoe.runtime import Device

from .models import ColumnProfile, DatasetProfile, DriftAlert, DriftReport
from .profiler import profile


def _rebin_counts(src_edges: List[float], src_counts: List[int], ref_edges: List[float]) -> List[float]:
    """Project a histogram onto `ref_edges` by overlap fraction for comparable PSI."""
    out = [0.0] * (len(ref_edges) - 1)
    for i, c in enumerate(src_counts):
        if c == 0:
            continue
        s0, s1 = src_edges[i], src_edges[i + 1]
        if s1 <= s0:
            # Point mass: place in matching bin
            placed = False
            for j in range(len(out)):
                if ref_edges[j] <= s0 <= ref_edges[j + 1]:
                    out[j] += float(c)
                    placed = True
                    break
            if not placed:
                out[0 if s0 < ref_edges[0] else -1] += float(c)
            continue
        span = s1 - s0
        # Clamp tails outside reference range into edge bins
        if s1 <= ref_edges[0]:
            out[0] += float(c)
            continue
        if s0 >= ref_edges[-1]:
            out[-1] += float(c)
            continue
        if s0 < ref_edges[0]:
            out[0] += float(c) * ((ref_edges[0] - s0) / span)
        if s1 > ref_edges[-1]:
            out[-1] += float(c) * ((s1 - ref_edges[-1]) / span)
        for j in range(len(out)):
            r0, r1 = ref_edges[j], ref_edges[j + 1]
            ov = builtins.min(s1, r1) - builtins.max(s0, r0)
            if ov > 0.0:
                out[j] += float(c) * (ov / span)
    return out


def _histogram_psi(base: ColumnProfile, cand: ColumnProfile) -> Optional[float]:
    if not base.histogram or not cand.histogram:
        return None
    b_edges = base.histogram["edges"]
    b_counts = [float(x) for x in base.histogram["counts"]]
    c_counts = _rebin_counts(cand.histogram["edges"], cand.histogram["counts"], b_edges)
    tb = builtins.sum(b_counts)
    tc = builtins.sum(c_counts)
    if tb <= 0.0 or tc <= 0.0:
        return None
    eps = 1e-6
    psi = 0.0
    for pb_raw, pc_raw in zip(b_counts, c_counts):
        pb = builtins.max(pb_raw / tb, eps)
        pc = builtins.max(pc_raw / tc, eps)
        psi += (pc - pb) * math.log(pc / pb)
    return float(psi)


def compare(
    baseline: Any,
    candidate: Any,
    *,
    null_rate_threshold: float = 0.05,
    mean_z_threshold: float = 0.5,
    psi_threshold: float = 0.2,
    device: Optional[Device] = None,
) -> DriftReport:
    """Compare two DatasetProfiles (or raw tables) and emit a structured DriftReport."""
    base_p = baseline if isinstance(baseline, DatasetProfile) else profile(baseline, device=device)
    cand_p = candidate if isinstance(candidate, DatasetProfile) else profile(candidate, device=device)

    alerts: List[DriftAlert] = []
    deltas: Dict[str, Dict[str, Any]] = {}

    base_names = set(base_p.columns.keys())
    cand_names = set(cand_p.columns.keys())

    for name in sorted(base_names - cand_names):
        alerts.append(DriftAlert(name, "schema_removed", "critical", f"Column {name!r} removed in candidate"))
    for name in sorted(cand_names - base_names):
        alerts.append(DriftAlert(name, "schema_added", "info", f"Column {name!r} added in candidate"))

    for name in sorted(base_names & cand_names):
        b = base_p.columns[name]
        c = cand_p.columns[name]
        col_delta: Dict[str, Any] = {}

        if b.dtype != c.dtype:
            alerts.append(
                DriftAlert(name, "dtype_changed", "critical", f"Dtype changed: {b.dtype} -> {c.dtype}")
            )
            col_delta["dtype_changed"] = [b.dtype, c.dtype]

        if b.metadata != c.metadata:
            alerts.append(
                DriftAlert(
                    name,
                    "metadata_changed",
                    "critical",
                    f"Extension/CRS metadata changed: {b.metadata} -> {c.metadata}",
                )
            )
            col_delta["metadata_changed"] = [b.metadata, c.metadata]

        null_delta = c.null_rate - b.null_rate
        col_delta["null_rate_delta"] = null_delta
        if abs(null_delta) >= null_rate_threshold:
            alerts.append(
                DriftAlert(
                    name,
                    "null_rate_shift",
                    "warning",
                    f"Null rate shifted by {null_delta * 100:+.1f} pp ({b.null_rate * 100:.1f}% -> {c.null_rate * 100:.1f}%)",
                    metric=abs(null_delta),
                )
            )

        if (
            b.mean is not None
            and c.mean is not None
            and b.std is not None
            and math.isfinite(b.mean)
            and math.isfinite(c.mean)
            and math.isfinite(b.std)
            and b.std > 0.0
        ):
            z_shift = (c.mean - b.mean) / b.std
            col_delta["mean_z_shift"] = z_shift
            if abs(z_shift) >= mean_z_threshold:
                alerts.append(
                    DriftAlert(
                        name,
                        "mean_shift",
                        "warning",
                        f"Mean shifted by {z_shift:+.2f} sigma ({b.mean:.4g} -> {c.mean:.4g})",
                        metric=abs(z_shift),
                    )
                )

        psi = _histogram_psi(b, c)
        if psi is not None:
            col_delta["psi"] = psi
            if psi >= psi_threshold:
                alerts.append(
                    DriftAlert(
                        name,
                        "psi_drift",
                        "warning",
                        f"Histogram PSI={psi:.3f} >= {psi_threshold}",
                        metric=psi,
                    )
                )

        deltas[name] = col_delta

    passed = not any(a.severity in ("warning", "critical") for a in alerts)
    return DriftReport(
        baseline_fingerprint=base_p.receipt.data_fingerprint,
        candidate_fingerprint=cand_p.receipt.data_fingerprint,
        passed=passed,
        alerts=alerts,
        column_deltas=deltas,
    )

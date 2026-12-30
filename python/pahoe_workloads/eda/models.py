"""Structured, JSON/Arrow-serializable EDA profile and drift report models."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to JSON-safe strings so json.dumps never emits invalid JSON."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, bytes):
        return obj.hex()
    return obj


@dataclass
class Receipt:
    """Reproducibility and provenance receipt for an EDA run."""

    pahoehoe_version: str
    timestamp_utc: str
    source_kind: str
    device: str
    driver: str
    seed: int
    row_count: int
    column_count: int
    schema_fingerprint: str
    data_fingerprint: str

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json(asdict(self))


@dataclass
class ColumnProfile:
    """Structured per-column EDA summary (JSON/Arrow-ready)."""

    name: str
    dtype: str
    arrow_format: str
    length: int
    null_count: int
    null_rate: float
    backend: str  # "gpu" | "cpu"
    metadata: Dict[str, str] = field(default_factory=dict)
    # Numeric stats
    count: int = 0
    nan_count: int = 0
    inf_count: int = 0
    zero_count: int = 0
    neg_count: int = 0
    min: Optional[Any] = None
    max: Optional[Any] = None
    sum: Optional[float] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    quantiles: Optional[Dict[str, Optional[float]]] = None
    quantiles_method: Optional[str] = None  # "exact" | "histogram"
    histogram: Optional[Dict[str, List[Any]]] = None
    # Boolean stats
    true_count: Optional[int] = None
    false_count: Optional[int] = None
    true_rate: Optional[float] = None
    # String / binary / categorical stats
    distinct_count: Optional[int] = None
    distinct_method: Optional[str] = None  # "exact" | "gpu_fnv1a_64"
    min_bytes: Optional[int] = None
    max_bytes: Optional[int] = None
    mean_bytes: Optional[float] = None
    empty_count: Optional[int] = None
    top_values: Optional[List[Dict[str, Any]]] = None
    # Spatial / nested stats
    bbox: Optional[List[float]] = None  # [min_x, min_y, max_x, max_y]
    crs: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        compact = {k: v for k, v in raw.items() if v is not None and v != {} and v != []}
        for k in ("name", "dtype", "arrow_format", "length", "null_count", "null_rate", "backend"):
            compact[k] = raw[k]
        compact["warnings"] = list(self.warnings)
        if self.metadata:
            compact["metadata"] = dict(self.metadata)
        return _sanitize_json(compact)


@dataclass
class DatasetProfile:
    """Complete structured EDA artifact with JSON, Arrow, and Markdown renderers."""

    receipt: Receipt
    columns: Dict[str, ColumnProfile]
    correlations: Dict[str, Dict[str, float]] = field(default_factory=dict)
    sample: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json({
            "receipt": self.receipt.to_dict(),
            "columns": {k: v.to_dict() for k, v in self.columns.items()},
            "correlations": self.correlations,
            "sample": self.sample,
            "warnings": list(self.warnings),
        })

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def _summary_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for c in self.columns.values():
            rows.append({
                "name": c.name,
                "dtype": c.dtype,
                "length": c.length,
                "null_count": c.null_count,
                "null_rate": c.null_rate,
                "backend": c.backend,
                "min": None if c.min is None else str(c.min),
                "max": None if c.max is None else str(c.max),
                "mean": c.mean if (c.mean is not None and math.isfinite(c.mean)) else None,
                "std": c.std if (c.std is not None and math.isfinite(c.std)) else None,
                "distinct_count": c.distinct_count,
                "warnings": "; ".join(c.warnings),
            })
        return rows

    def to_arrow(self) -> Any:
        """Export per-column summary table as a PyArrow Table."""
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "to_arrow() requires optional dependency 'pyarrow'. Install with: pip install pyarrow"
            ) from exc
        return pa.Table.from_pylist(self._summary_rows())

    def to_polars(self) -> Any:
        """Export per-column summary table as a Polars DataFrame."""
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "to_polars() requires optional dependency 'polars'. Install with: pip install polars"
            ) from exc
        return pl.DataFrame(self._summary_rows())

    def to_pandas(self) -> Any:
        """Export per-column summary table as a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_pandas() requires optional dependency 'pandas'. Install with: pip install pandas"
            ) from exc
        return pd.DataFrame(self._summary_rows())

    def to_markdown(self) -> str:
        r = self.receipt
        lines = [
            f"### Dataset Profile ({r.row_count:,} rows × {r.column_count} cols)",
            f"- **Source:** `{r.source_kind}` | **Device:** `{r.device}` (`{r.driver}`) | **Seed:** `{r.seed}`",
            f"- **Schema SHA:** `{r.schema_fingerprint[:12]}` | **Data SHA:** `{r.data_fingerprint[:12]}`",
            "",
            "| Column | Dtype | Null % | Min | Mean | Std | Max | Distinct | Backend | Warnings |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for c in self.columns.values():
            def _fmt(v: Any) -> str:
                if v is None:
                    return "—"
                if isinstance(v, float):
                    if math.isnan(v):
                        return "NaN"
                    if math.isinf(v):
                        return "Inf" if v > 0 else "-Inf"
                    return f"{v:.4g}"
                return str(v)

            warn_s = ", ".join(c.warnings) if c.warnings else "—"
            lines.append(
                f"| `{c.name}` | `{c.dtype}` | {c.null_rate * 100:.1f}% | "
                f"{_fmt(c.min)} | {_fmt(c.mean)} | {_fmt(c.std)} | {_fmt(c.max)} | "
                f"{_fmt(c.distinct_count)} | `{c.backend}` | {warn_s} |"
            )
        if self.warnings:
            lines.append("")
            lines.append("**Warnings:**")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"DatasetProfile(rows={self.receipt.row_count}, cols={self.receipt.column_count}, "
            f"warnings={len(self.warnings)}, sha={self.receipt.data_fingerprint[:10]})"
        )


@dataclass
class DriftAlert:
    """Single actionable schema or distribution drift finding."""

    column: str
    kind: str  # schema_added | schema_removed | dtype_changed | metadata_changed | null_rate_shift | mean_shift | psi_drift
    severity: str  # "info" | "warning" | "critical"
    message: str
    metric: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json(asdict(self))


@dataclass
class DriftReport:
    """Structured comparison between a baseline and candidate DatasetProfile."""

    baseline_fingerprint: str
    candidate_fingerprint: str
    passed: bool
    alerts: List[DriftAlert]
    column_deltas: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json({
            "baseline_fingerprint": self.baseline_fingerprint,
            "candidate_fingerprint": self.candidate_fingerprint,
            "passed": self.passed,
            "alert_count": len(self.alerts),
            "alerts": [a.to_dict() for a in self.alerts],
            "column_deltas": self.column_deltas,
        })

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def _alert_rows(self) -> List[Dict[str, Any]]:
        return [
            {
                "severity": a.severity,
                "column": a.column,
                "kind": a.kind,
                "metric": a.metric if (a.metric is not None and math.isfinite(a.metric)) else None,
                "message": a.message,
            }
            for a in self.alerts
        ]

    def to_arrow(self) -> Any:
        """Export drift alerts as a typed PyArrow Table (even when 0 alerts)."""
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "to_arrow() requires optional dependency 'pyarrow'. Install with: pip install pyarrow"
            ) from exc
        schema = pa.schema([
            ("severity", pa.string()),
            ("column", pa.string()),
            ("kind", pa.string()),
            ("metric", pa.float64()),
            ("message", pa.string()),
        ])
        return pa.Table.from_pylist(self._alert_rows(), schema=schema)

    def to_polars(self) -> Any:
        """Export drift alerts as a typed Polars DataFrame (even when 0 alerts)."""
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "to_polars() requires optional dependency 'polars'. Install with: pip install polars"
            ) from exc
        schema = {
            "severity": pl.String,
            "column": pl.String,
            "kind": pl.String,
            "metric": pl.Float64,
            "message": pl.String,
        }
        return pl.DataFrame(self._alert_rows(), schema=schema)

    def to_pandas(self) -> Any:
        """Export drift alerts as a pandas DataFrame (with fixed columns even when 0 alerts)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_pandas() requires optional dependency 'pandas'. Install with: pip install pandas"
            ) from exc
        return pd.DataFrame(self._alert_rows(), columns=["severity", "column", "kind", "metric", "message"])

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "DRIFT DETECTED"
        lines = [
            f"### Drift Report: **{status}** ({len(self.alerts)} alerts)",
            f"- **Baseline:** `{self.baseline_fingerprint[:12]}` → **Candidate:** `{self.candidate_fingerprint[:12]}`",
        ]
        if self.alerts:
            lines.append("")
            lines.append("| Severity | Column | Kind | Details |")
            lines.append("|---|---|---|---|")
            for a in self.alerts:
                lines.append(f"| `{a.severity}` | `{a.column}` | `{a.kind}` | {a.message} |")
        return "\n".join(lines)

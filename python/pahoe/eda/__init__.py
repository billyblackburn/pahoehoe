"""pahoe.eda — GPU-accelerated, agent-native exploratory data analysis.

Profiles Polars DataFrames/LazyFrames, PyArrow Tables, DuckDB Relations, or
Arrow Columns into structured, JSON/Arrow/Markdown artifacts with deterministic
seeded samples, SHA-256 receipts, spatial bounding boxes, and drift reports.
"""

from .derived import capacity_factor, capacity_factor_expr
from .drift import compare
from .models import ColumnProfile, DatasetProfile, DriftAlert, DriftReport, Receipt
from .profiler import profile

__all__ = [
    "ColumnProfile",
    "DatasetProfile",
    "DriftAlert",
    "DriftReport",
    "Receipt",
    "capacity_factor",
    "capacity_factor_expr",
    "compare",
    "profile",
]

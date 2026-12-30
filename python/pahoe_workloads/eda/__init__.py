"""Reference/optional GPU EDA helpers (not the recommended production EDA path).

Real-world EDA — Parquet I/O, profiling, drift/PSI, capacity-factor expressions — should
stay in Polars/DuckDB/Arrow. This module remains as internal reference workloads and powers
the optional CLI profiling/drift commands; it is not intended to replace dataframe EDA
libraries. Ingests Polars/PyArrow/DuckDB inputs and exports Arrow/Polars/pandas when used
directly.
"""

from .derived import capacity_factor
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
    "compare",
    "profile",
]

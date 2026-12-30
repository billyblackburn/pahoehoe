"""Engine-agnostic table ingestion for pahoe_workloads.eda via Arrow.

Accepts Polars DataFrame/LazyFrame, PyArrow Table/RecordBatch, DuckDB Relation,
or a mapping of column names to `pahoe.arrow.Column` / Arrow arrays / NumPy arrays.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, List, Optional, Tuple

import numpy as np
from pahoe.arrow import Column
from pahoe.arrow.schema import ArrowField
from pahoe.runtime import Device


def ingest_table(data: Any, *, device: Optional[Device] = None) -> Tuple[List[Tuple[str, Column]], str]:
    """Normalize any supported tabular object to `([(name, Column), ...], source_kind)`."""
    cls_mod = type(data).__module__
    cls_name = type(data).__name__

    # 1. Polars LazyFrame
    if cls_mod.startswith("polars") and cls_name == "LazyFrame":
        df = data.collect()
        cols, _ = ingest_table(df, device=device)
        return cols, "polars.LazyFrame"

    # 2. Polars DataFrame
    if cls_mod.startswith("polars") and cls_name == "DataFrame":
        cols: List[Tuple[str, Column]] = []
        for name in data.columns:
            s = data.get_column(name)
            col = Column.from_arrow(s, device=device)
            if col.name != name:
                col.field = ArrowField(
                    name=name,
                    dtype=col.field.dtype,
                    nullable=col.field.nullable,
                    metadata=col.field.metadata,
                )
            cols.append((name, col))
        return cols, "polars.DataFrame"

    # 3. DuckDB Relation
    if cls_mod.startswith("duckdb") and hasattr(data, "arrow"):
        pa_tbl = data.arrow()
        if hasattr(pa_tbl, "read_all"):
            pa_tbl = pa_tbl.read_all()
        cols, _ = ingest_table(pa_tbl, device=device)
        return cols, "duckdb.Relation"

    # 4. PyArrow Table / RecordBatch
    if cls_mod.startswith("pyarrow") and hasattr(data, "schema") and hasattr(data, "column"):
        cols = []
        for i, fld in enumerate(data.schema):
            arr = data.column(i)
            if hasattr(arr, "combine_chunks"):
                arr = arr.combine_chunks()
            col = Column.from_arrow(arr, device=device)
            pa_meta = {
                k.decode("utf-8", errors="replace"): v.decode("utf-8", errors="replace")
                for k, v in (fld.metadata or {}).items()
            }
            merged_meta = dict(col.field.metadata)
            merged_meta.update(pa_meta)
            col.field = ArrowField.make(
                fld.name,
                col.field.dtype,
                nullable=fld.nullable,
                metadata=merged_meta,
            )
            cols.append((fld.name, col))
        return cols, f"pyarrow.{cls_name}"

    # 5. pandas DataFrame (zero hard dep; prefer Arrow conversion when available)
    if cls_mod.startswith("pandas") and (
        cls_name == "DataFrame" or (hasattr(data, "columns") and hasattr(data, "__getitem__"))
    ):
        try:
            import pyarrow as pa

            pa_tbl = pa.Table.from_pandas(data, preserve_index=False)
            cols, _ = ingest_table(pa_tbl, device=device)
            return cols, "pandas.DataFrame"
        except (ImportError, TypeError, AttributeError):
            cols = []
            for name in data.columns:
                col_obj = data[name]
                arr = np.asarray(col_obj.to_numpy() if hasattr(col_obj, "to_numpy") else col_obj)
                cols.append((str(name), Column.from_numpy(arr, name=str(name), device=device)))
            return cols, "pandas.DataFrame"

    # 6. Generic Arrow C Stream tabular producer (__arrow_c_stream__)
    if hasattr(data, "__arrow_c_stream__"):
        import pyarrow as pa

        pa_tbl = pa.table(data)
        cols, _ = ingest_table(pa_tbl, device=device)
        return cols, f"{cls_mod}.{cls_name}"

    # 7. Mapping of column_name -> Column / Arrow array / NumPy array
    if isinstance(data, Mapping):
        cols = []
        for name, val in data.items():
            if isinstance(val, Column):
                col = Column.from_arrow(val, device=device)
            elif isinstance(val, np.ndarray):
                col = Column.from_numpy(val, name=str(name), device=device)
            elif hasattr(val, "__arrow_c_array__") or hasattr(val, "__arrow_c_stream__"):
                col = Column.from_arrow(val, device=device)
            else:
                raise TypeError(
                    f"Column {name!r} has unsupported type {type(val).__name__!r}. "
                    f"Expected pahoe.arrow.Column, Arrow array, Polars Series, or 1D NumPy array."
                )
            if col.name != str(name):
                col.field = ArrowField(
                    name=str(name),
                    dtype=col.field.dtype,
                    nullable=col.field.nullable,
                    metadata=col.field.metadata,
                )
            cols.append((str(name), col))
        return cols, "mapping"

    raise TypeError(
        f"Unsupported tabular input of type {cls_mod}.{cls_name}. "
        f"Pass a Polars DataFrame/LazyFrame, pandas DataFrame, PyArrow Table, DuckDB Relation, "
        f"__arrow_c_stream__ producer, or dict of Columns."
    )

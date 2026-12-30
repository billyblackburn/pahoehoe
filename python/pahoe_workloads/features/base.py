"""Base interfaces, receipts, and strict validation helpers for pahoe_workloads.features."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from pahoe.arrow import Column
from pahoe.runtime import Device

from ..eda.models import _sanitize_json

_VALID_OUTPUT_TYPES = ("pyarrow", "polars", "pandas", "columns", "numpy")


def _format_output_table(cur: Dict[str, Column], out_kind: str) -> Any:
    if out_kind == "columns":
        return cur
    if out_kind == "pyarrow":
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "output_type='pyarrow' requires optional dependency 'pyarrow'. Install with: pip install pyarrow"
            ) from exc
        return pa.table({k: v for k, v in cur.items()})
    if out_kind == "polars":
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "output_type='polars' requires optional dependency 'polars'. Install with: pip install polars"
            ) from exc
        return pl.DataFrame({k: v.to_polars(k) for k, v in cur.items()})
    if out_kind == "pandas":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "output_type='pandas' requires optional dependency 'pandas'. Install with: pip install pandas"
            ) from exc
        try:
            import pyarrow as pa

            return pa.table({k: v for k, v in cur.items()}).to_pandas()
        except (ImportError, AttributeError, TypeError):
            return pd.DataFrame({k: v.to_list() for k, v in cur.items()})
    if out_kind == "numpy":
        import numpy as np

        arrays = [col.to_numpy().astype(np.float64, copy=False) for col in cur.values()]
        return np.column_stack(arrays) if arrays else np.empty((0, 0), dtype=np.float64)
    raise ValueError(f"Unsupported as_type={out_kind!r}; expected one of {_VALID_OUTPUT_TYPES}")


class NotFittedError(RuntimeError):
    """Raised when transform() is called on an unfitted Transformer or FeaturePipeline."""


@dataclass(frozen=True)
class FitReceipt:
    """Immutable provenance receipt emitted by FeaturePipeline.fit(train)."""

    pahoehoe_version: str
    timestamp_utc: str
    source_kind: str
    device: str
    driver: str
    train_row_count: int
    train_schema_fingerprint: str
    train_data_fingerprint: str
    input_columns: Tuple[str, ...]
    output_columns: Tuple[str, ...]
    output_dtypes: Dict[str, str]
    step_names: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json(asdict(self))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _require_columns(cols: Mapping[str, Column], required: Sequence[str], step_name: str) -> None:
    missing = [c for c in required if c not in cols]
    if missing:
        avail = sorted(cols.keys())
        raise KeyError(
            f"{step_name}: missing required column(s) {missing}. Available columns: {avail}"
        )


class Transformer(ABC):
    """Base class for leakage-safe Arrow-native feature transformers."""

    kind: str = "transformer"

    def __init__(self, columns: Sequence[str]):
        if isinstance(columns, str):
            columns = [columns]
        if not columns:
            raise ValueError(f"{self.__class__.__name__} requires at least one column name")
        self.columns: Tuple[str, ...] = tuple(str(c) for c in columns)
        self._fitted: bool = False
        self._input_dtypes: Dict[str, str] = {}
        self._input_metadata: Dict[str, Dict[str, str]] = {}

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError(
                f"{self.__class__.__name__} is not fitted. Call fit(train_data) before transform()."
            )

    def _record_input_schema(self, cols: Mapping[str, Column]) -> None:
        _require_columns(cols, self.columns, self.__class__.__name__)
        self._input_dtypes = {c: str(cols[c].dtype) for c in self.columns}
        self._input_metadata = {c: dict(cols[c].metadata) for c in self.columns}

    def validate_inputs(self, cols: Mapping[str, Column]) -> None:
        """Strictly validate presence, dtype compatibility, and CRS/extension metadata."""
        self._require_fitted()
        _require_columns(cols, self.columns, self.__class__.__name__)
        for c in self.columns:
            expected_meta = self._input_metadata.get(c, {})
            actual_meta = cols[c].metadata
            if expected_meta != actual_meta:
                raise ValueError(
                    f"{self.__class__.__name__} on column {c!r}: extension/CRS metadata mismatch "
                    f"(fitted={expected_meta!r}, got={actual_meta!r})."
                )

    def fit(self, X: Any, y: Any = None, *, device: Optional[Device] = None) -> "Transformer":
        """scikit-learn estimator protocol: fit strictly on training data `X`."""
        _ = y
        from pahoe.array import default_device

        from ..eda.io import ingest_table

        dev = device or default_device()
        raw_cols, _ = ingest_table(X, device=dev)
        self.fit_columns(dict(raw_cols), device=dev)
        return self

    def transform(
        self,
        X: Any,
        *,
        as_type: str = "pyarrow",
        device: Optional[Device] = None,
    ) -> Any:
        """scikit-learn estimator protocol: transform `X` using frozen fitted parameters."""
        if as_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(f"Unsupported as_type={as_type!r}; expected one of {_VALID_OUTPUT_TYPES}")
        from pahoe.array import default_device

        from ..eda.io import ingest_table

        dev = device or default_device()
        raw_cols, _ = ingest_table(X, device=dev)
        out_cols = self.transform_columns(dict(raw_cols), device=dev)
        return _format_output_table(out_cols, as_type)

    def fit_transform(
        self,
        X: Any,
        y: Any = None,
        *,
        as_type: str = "pyarrow",
        device: Optional[Device] = None,
    ) -> Any:
        """scikit-learn estimator protocol: fit on `X` and return transformed output."""
        return self.fit(X, y, device=device).transform(X, as_type=as_type, device=device)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """scikit-learn estimator protocol: return constructor hyperparameters."""
        _ = deep
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and not k.endswith("_")}

    def set_params(self, **params: Any) -> "Transformer":
        """scikit-learn estimator protocol: update hyperparameters and reset fit state."""
        valid = self.get_params()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for {self.__class__.__name__}")
            if key == "columns":
                value = tuple(str(c) for c in ([value] if isinstance(value, str) else value))
            setattr(self, key, value)
        self._fitted = False
        return self

    @abstractmethod
    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        """Learn parameters strictly from training columns."""

    @abstractmethod
    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        """Apply frozen learned parameters without mutating internal state."""

    @abstractmethod
    def state_dict(self) -> Dict[str, Any]:
        """Serialize configuration + learned parameters to a JSON-safe dict."""

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "Transformer":
        """Reconstruct a fitted Transformer from its JSON-safe state_dict."""

"""Base interfaces, receipts, and strict validation helpers for pahoe.features."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

from ..arrow import Column
from ..eda.models import _sanitize_json
from ..runtime import Device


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

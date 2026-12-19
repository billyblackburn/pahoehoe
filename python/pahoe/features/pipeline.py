"""Leakage-safe, JSON-serializable Arrow-native FeaturePipeline."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..array import default_device
from ..arrow import Column
from ..eda.io import ingest_table
from ..eda.models import _sanitize_json
from ..runtime import Device
from .base import FitReceipt, NotFittedError, Transformer
from .transforms import TRANSFORMER_REGISTRY


def _pahoe_version() -> str:
    try:
        return _pkg_version("pahoehoe")
    except PackageNotFoundError:
        return "0.1.0a2"


def _fingerprint_columns(cols: Dict[str, Column]) -> tuple[str, str]:
    schema_payload = json.dumps(
        [(k, cols[k].dtype.format, cols[k].metadata) for k in sorted(cols)],
        sort_keys=True,
    ).encode("utf-8")
    schema_sha = hashlib.sha256(schema_payload).hexdigest()

    # Deterministic lightweight data fingerprint (length, null_count, first/last elements)
    summary = {}
    for k in sorted(cols):
        c = cols[k]
        vals = c.to_list()
        head = vals[:3]
        tail = vals[-3:] if len(vals) > 3 else []
        summary[k] = {"len": c.length, "nulls": c.null_count, "head": head, "tail": tail}
    data_sha = hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return schema_sha, data_sha


class FeaturePipeline:
    """Ordered sequence of Arrow-native feature transformers with strict fit/transform separation.

    - `fit(train)` learns all statistics, vocabularies, and bounds strictly on `train`,
      and records an immutable `FitReceipt`.
    - `transform(data)` applies frozen learned parameters only — never mutating state.
    - `to_json()` / `FeaturePipeline.from_json()` serializes and restores the full fitted pipeline.
    """

    def __init__(self, steps: Sequence[Transformer], *, output_type: str = "pyarrow"):
        if not steps:
            raise ValueError("FeaturePipeline requires at least one Transformer step")
        for s in steps:
            if not isinstance(s, Transformer):
                raise TypeError(f"Expected Transformer instance, got {type(s).__name__!r}")
        if output_type not in ("pyarrow", "polars", "columns", "numpy"):
            raise ValueError(
                f"Unsupported output_type={output_type!r}; expected 'pyarrow', 'polars', 'columns', or 'numpy'"
            )
        self.steps: List[Transformer] = list(steps)
        self.output_type: str = output_type
        self.receipt: Optional[FitReceipt] = None

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """scikit-learn estimator protocol: return constructor parameters."""
        return {"steps": list(self.steps), "output_type": self.output_type}

    def set_params(self, **params: Any) -> "FeaturePipeline":
        """scikit-learn estimator protocol: update constructor parameters and reset fit state."""
        for key, value in params.items():
            if key == "steps":
                self.steps = list(value)
                self.receipt = None
            elif key == "output_type":
                if value not in ("pyarrow", "polars", "columns", "numpy"):
                    raise ValueError(f"Unsupported output_type={value!r}")
                self.output_type = value
            else:
                raise ValueError(f"Invalid parameter {key!r} for FeaturePipeline")
        return self

    @property
    def is_fitted(self) -> bool:
        return self.receipt is not None and all(s.is_fitted for s in self.steps)

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError("FeaturePipeline is not fitted. Call fit(train_data) before transform().")

    def fit(self, train_data: Any, y: Any = None, *, device: Optional[Device] = None) -> "FeaturePipeline":
        """Fit all steps sequentially on `train_data` only (`y` ignored, accepted for sklearn compatibility)."""
        del y
        dev = device or default_device()
        raw_cols, source_kind = ingest_table(train_data, device=dev)
        cols: Dict[str, Column] = dict(raw_cols)
        input_names = tuple(cols.keys())
        row_count = cols[input_names[0]].length if input_names else 0
        schema_sha, data_sha = _fingerprint_columns(cols)

        cur = dict(cols)
        for step in self.steps:
            step.fit_columns(cur, device=dev)
            cur = step.transform_columns(cur, device=dev)

        info = dev.info()
        self.receipt = FitReceipt(
            pahoehoe_version=_pahoe_version(),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            source_kind=source_kind,
            device=info.name,
            driver=f"{info.driver_name} {info.driver_info}".strip(),
            train_row_count=row_count,
            train_schema_fingerprint=schema_sha,
            train_data_fingerprint=data_sha,
            input_columns=input_names,
            output_columns=tuple(cur.keys()),
            output_dtypes={k: str(v.dtype) for k, v in cur.items()},
            step_names=tuple(s.kind for s in self.steps),
        )
        return self

    def validate(self, data: Any, *, device: Optional[Device] = None) -> None:
        """Dry-run input schema/metadata validation against the fitted pipeline."""
        self._require_fitted()
        dev = device or default_device()
        raw_cols, _ = ingest_table(data, device=dev)
        cols = dict(raw_cols)
        # Validate step 0 directly on raw inputs; full schema check runs during transform
        self.steps[0].validate_inputs(cols)

    def transform(
        self,
        data: Any,
        *,
        as_type: Optional[str] = None,
        device: Optional[Device] = None,
    ) -> Any:
        """Apply frozen fitted transforms to `data` (never mutates learned state).

        `as_type`: `'pyarrow'`, `'polars'`, `'columns'` (dict[str, Column]), or `'numpy'` (2D float64 matrix).
        Defaults to `self.output_type` (which defaults to `'pyarrow'`).
        """
        self._require_fitted()
        out_kind = self.output_type if as_type is None else as_type
        if out_kind not in ("pyarrow", "polars", "columns", "numpy"):
            raise ValueError(f"Unsupported as_type={out_kind!r}; expected 'pyarrow', 'polars', 'columns', or 'numpy'")

        dev = device or default_device()
        raw_cols, _ = ingest_table(data, device=dev)
        cur: Dict[str, Column] = dict(raw_cols)
        for step in self.steps:
            cur = step.transform_columns(cur, device=dev)

        if out_kind == "columns":
            return cur
        if out_kind == "pyarrow":
            import pyarrow as pa
            return pa.table({k: v for k, v in cur.items()})
        if out_kind == "polars":
            import polars as pl
            return pl.DataFrame({k: v.to_polars(k) for k, v in cur.items()})

        # out_kind == "numpy": stack all columns into a 2D float64 feature matrix
        arrays = [col.to_numpy().astype(np.float64, copy=False) for col in cur.values()]
        return np.column_stack(arrays) if arrays else np.empty((0, 0), dtype=np.float64)

    def fit_transform(
        self,
        train_data: Any,
        y: Any = None,
        *,
        as_type: Optional[str] = None,
        device: Optional[Device] = None,
    ) -> Any:
        self.fit(train_data, y, device=device)
        return self.transform(train_data, as_type=as_type, device=device)

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        assert self.receipt is not None
        return _sanitize_json({
            "output_type": self.output_type,
            "receipt": self.receipt.to_dict(),
            "steps": [s.state_dict() for s in self.steps],
        })

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.state_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "FeaturePipeline":
        steps: List[Transformer] = []
        for s_state in state["steps"]:
            kind = s_state["kind"]
            if kind not in TRANSFORMER_REGISTRY:
                raise ValueError(f"Unknown Transformer kind {kind!r}; known: {sorted(TRANSFORMER_REGISTRY)}")
            steps.append(TRANSFORMER_REGISTRY[kind].from_state_dict(s_state))
        pipe = cls(steps, output_type=state.get("output_type", "pyarrow"))
        r = state["receipt"]
        pipe.receipt = FitReceipt(
            pahoehoe_version=r["pahoehoe_version"],
            timestamp_utc=r["timestamp_utc"],
            source_kind=r["source_kind"],
            device=r["device"],
            driver=r["driver"],
            train_row_count=int(r["train_row_count"]),
            train_schema_fingerprint=r["train_schema_fingerprint"],
            train_data_fingerprint=r["train_data_fingerprint"],
            input_columns=tuple(r["input_columns"]),
            output_columns=tuple(r["output_columns"]),
            output_dtypes=dict(r["output_dtypes"]),
            step_names=tuple(r["step_names"]),
        )
        return pipe

    @classmethod
    def from_json(cls, payload: str) -> "FeaturePipeline":
        return cls.from_state_dict(json.loads(payload))

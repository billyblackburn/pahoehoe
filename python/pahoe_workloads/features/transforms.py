"""GPU-backed numeric and categorical Arrow transformers for pahoe_workloads.features."""

from __future__ import annotations

import builtins
import math
import struct
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pahoe.arrow import Column
from pahoe.arrow import ops as arrow_ops
from pahoe.arrow.schema import ArrowField, float32, float64, int32
from pahoe.cache import shader_path
from pahoe.runtime import Device

from ..eda.profiler import _profile_numeric_gpu
from .base import Transformer, _require_columns

_FEATURES_SHADER = "arrow/features.slang"

_AFFINE_ENTRY = {
    "float32": ("affine_f32", np.float32, float32),
    "float64": ("affine_f64", np.float64, float64),
    "int32": ("affine_i32_to_f64", np.float64, float64),
    "int64": ("affine_i64_to_f64", np.float64, float64),
    "uint32": ("affine_u32_to_f64", np.float64, float64),
}


def _grid1d(n: int, block: int = 256) -> Tuple[int, int, int]:
    return (builtins.max(1, (n + block - 1) // block), 1, 1)


def _require_numeric(col: Column, step_name: str) -> None:
    if col.dtype.name not in _AFFINE_ENTRY:
        raise TypeError(
            f"{step_name}: column {col.name!r} has non-numeric Arrow dtype {col.dtype}; "
            f"expected one of {tuple(_AFFINE_ENTRY)}."
        )


def _require_string(col: Column, step_name: str) -> None:
    if not col.dtype.is_varlen_bytes:
        raise TypeError(
            f"{step_name}: column {col.name!r} has dtype {col.dtype}; expected utf8/large_utf8/binary."
        )


def _gpu_affine(
    col: Column,
    *,
    offset: float,
    inv_scale: float,
    fill_val: float = 0.0,
    impute_nulls: bool = False,
    clamp_01: bool = False,
    device: Device,
) -> Column:
    entry, out_np_dt, out_arrow_dt = _AFFINE_ENTRY[col.dtype.name]
    n = col.length
    out_fld = ArrowField(name=col.name, dtype=out_arrow_dt, nullable=not impute_nulls, metadata=col.field.metadata)
    if n == 0:
        return Column(out_fld, 0, device=device, values=device.buffer((1,), out_np_dt), values_nbytes=0)

    params_buf = device.from_numpy(np.array([offset, inv_scale, fill_val, 0.0], dtype=np.float64))
    out_buf = device.buffer((n,), out_np_dt)
    kern = device.cached_kernel(shader_path(_FEATURES_SHADER), entry=entry, num_buffers=4, push_bytes=16)
    va = col.validity if col.validity is not None else col._dummy_u32()
    flags = (1 if impute_nulls else 0) | (2 if clamp_01 else 0)
    push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, flags, 0)
    assert col.values is not None
    kern.dispatch([col.values, va, params_buf, out_buf], _grid1d(n), push=push)

    out_v = None if impute_nulls else col.validity
    out_nc = 0 if impute_nulls else col._null_count
    return Column(
        out_fld,
        n,
        device=device,
        null_count=out_nc,
        validity=out_v,
        values=out_buf,
        values_nbytes=n * np.dtype(out_np_dt).itemsize,
    )


def _gpu_missing_indicator(col: Column, *, out_name: str, device: Device) -> Column:
    n = col.length
    out_fld = ArrowField(name=out_name, dtype=float32, nullable=False)
    if n == 0:
        return Column(out_fld, 0, device=device, values=device.buffer((1,), np.float32), values_nbytes=0)
    out_buf = device.buffer((n,), np.float32)
    kern = device.cached_kernel(
        shader_path(_FEATURES_SHADER), entry="missing_indicator_f32", num_buffers=2, push_bytes=16
    )
    va = col.validity if col.validity is not None else col._dummy_u32()
    push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, 0, 0)
    kern.dispatch([va, out_buf], _grid1d(n), push=push)
    return Column(out_fld, n, device=device, null_count=0, validity=None, values=out_buf, values_nbytes=n * 4)


# ---------------------------------------------------------------------------
# 1. NumericImputer
# ---------------------------------------------------------------------------

class NumericImputer(Transformer):
    """Impute nulls in numeric columns using training-set mean or a constant, with optional missing indicator."""

    kind = "numeric_imputer"

    def __init__(
        self,
        columns: Sequence[str],
        *,
        strategy: str = "mean",
        fill_value: float = 0.0,
        add_indicator: bool = False,
    ):
        super().__init__(columns)
        if strategy not in ("mean", "constant"):
            raise ValueError(f"NumericImputer strategy must be 'mean' or 'constant', got {strategy!r}")
        self.strategy = strategy
        self.fill_value = float(fill_value)
        self.add_indicator = bool(add_indicator)
        self.statistics_: Dict[str, float] = {}

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        stats: Dict[str, float] = {}
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "NumericImputer")
            if self.strategy == "constant":
                stats[name] = self.fill_value
            else:
                prof = _profile_numeric_gpu(col, num_bins=4)
                if prof.mean is None or not math.isfinite(prof.mean):
                    stats[name] = self.fill_value
                else:
                    stats[name] = float(prof.mean)
        self.statistics_ = stats
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "NumericImputer")
            if self.add_indicator:
                ind_name = f"{name}__is_null"
                out[ind_name] = _gpu_missing_indicator(col, out_name=ind_name, device=device)
            out[name] = _gpu_affine(
                col,
                offset=0.0,
                inv_scale=1.0,
                fill_val=self.statistics_[name],
                impute_nulls=True,
                device=device,
            )
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "strategy": self.strategy,
            "fill_value": self.fill_value,
            "add_indicator": self.add_indicator,
            "statistics": dict(self.statistics_),
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "NumericImputer":
        obj = cls(
            state["columns"],
            strategy=state["strategy"],
            fill_value=state["fill_value"],
            add_indicator=state["add_indicator"],
        )
        obj.statistics_ = {k: float(v) for k, v in state["statistics"].items()}
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 2. StandardScaler
# ---------------------------------------------------------------------------

class StandardScaler(Transformer):
    """Standardize numeric columns to zero mean and unit variance using frozen training stats."""

    kind = "standard_scaler"

    def __init__(self, columns: Sequence[str]):
        super().__init__(columns)
        self.mean_: Dict[str, float] = {}
        self.std_: Dict[str, float] = {}

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "StandardScaler")
            prof = _profile_numeric_gpu(col, num_bins=4)
            if prof.mean is None or not math.isfinite(prof.mean):
                raise ValueError(f"StandardScaler: training column {name!r} has no finite values")
            means[name] = float(prof.mean)
            stds[name] = float(prof.std) if (prof.std is not None and math.isfinite(prof.std)) else 0.0
        self.mean_ = means
        self.std_ = stds
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "StandardScaler")
            sd = self.std_[name]
            inv_s = (1.0 / sd) if sd > 0.0 else 0.0
            out[name] = _gpu_affine(col, offset=self.mean_[name], inv_scale=inv_s, device=device)
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "mean": dict(self.mean_),
            "std": dict(self.std_),
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "StandardScaler":
        obj = cls(state["columns"])
        obj.mean_ = {k: float(v) for k, v in state["mean"].items()}
        obj.std_ = {k: float(v) for k, v in state["std"].items()}
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 3. MinMaxScaler
# ---------------------------------------------------------------------------

class MinMaxScaler(Transformer):
    """Scale numeric columns to [0, 1] using frozen training min/max (optional out-of-range clipping)."""

    kind = "min_max_scaler"

    def __init__(self, columns: Sequence[str], *, clip: bool = False):
        super().__init__(columns)
        self.clip = bool(clip)
        self.min_: Dict[str, float] = {}
        self.max_: Dict[str, float] = {}

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        mins: Dict[str, float] = {}
        maxs: Dict[str, float] = {}
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "MinMaxScaler")
            prof = _profile_numeric_gpu(col, num_bins=4)
            if prof.min is None or prof.max is None or not (math.isfinite(prof.min) and math.isfinite(prof.max)):
                raise ValueError(f"MinMaxScaler: training column {name!r} has no finite min/max")
            mins[name] = float(prof.min)
            maxs[name] = float(prof.max)
        self.min_ = mins
        self.max_ = maxs
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            _require_numeric(col, "MinMaxScaler")
            lo = self.min_[name]
            hi = self.max_[name]
            span = hi - lo
            inv_s = (1.0 / span) if span > 0.0 else 0.0
            out[name] = _gpu_affine(col, offset=lo, inv_scale=inv_s, clamp_01=self.clip, device=device)
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "clip": self.clip,
            "min": dict(self.min_),
            "max": dict(self.max_),
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MinMaxScaler":
        obj = cls(state["columns"], clip=state["clip"])
        obj.min_ = {k: float(v) for k, v in state["min"].items()}
        obj.max_ = {k: float(v) for k, v in state["max"].items()}
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 4. Clipper
# ---------------------------------------------------------------------------

class Clipper(Transformer):
    """Clip float32/float64 columns to explicit `[lower, upper]` bounds on GPU."""

    kind = "clipper"

    def __init__(self, columns: Sequence[str], *, lower: Optional[float] = None, upper: Optional[float] = None):
        super().__init__(columns)
        if lower is None and upper is None:
            raise ValueError("Clipper requires at least one of lower or upper")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"Clipper lower ({lower}) > upper ({upper})")
        self.lower = None if lower is None else float(lower)
        self.upper = None if upper is None else float(upper)

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        for name in self.columns:
            col = cols[name]
            if col.dtype.name not in ("float32", "float64"):
                raise TypeError(f"Clipper currently requires float32/float64, got {col.dtype} for {name!r}")
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            if col.dtype.name not in ("float32", "float64"):
                raise TypeError(f"Clipper requires float32/float64, got {col.dtype} for {name!r}")
            n = col.length
            np_dt = np.float32 if col.dtype.name == "float32" else np.float64
            entry = "clip_f32" if col.dtype.name == "float32" else "clip_f64"
            if n == 0:
                out[name] = col
                continue
            lo = 0.0 if self.lower is None else self.lower
            hi = 0.0 if self.upper is None else self.upper
            params_buf = device.from_numpy(np.array([lo, hi, 0.0, 0.0], dtype=np.float64))
            out_buf = device.buffer((n,), np_dt)
            kern = device.cached_kernel(shader_path(_FEATURES_SHADER), entry=entry, num_buffers=4, push_bytes=16)
            va = col.validity if col.validity is not None else col._dummy_u32()
            flags = (1 if self.lower is not None else 0) | (2 if self.upper is not None else 0)
            push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, flags, 0)
            assert col.values is not None
            kern.dispatch([col.values, va, params_buf, out_buf], _grid1d(n), push=push)
            out[name] = Column(
                col.field,
                n,
                device=device,
                null_count=col._null_count,
                validity=col.validity,
                values=out_buf,
                values_nbytes=n * np.dtype(np_dt).itemsize,
            )
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "lower": self.lower,
            "upper": self.upper,
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "Clipper":
        obj = cls(state["columns"], lower=state["lower"], upper=state["upper"])
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 5. Log1p
# ---------------------------------------------------------------------------

class Log1p(Transformer):
    """Apply `log(1 + x)` on GPU. Raises loud ValueError on negative inputs unless `clip_zero=True`."""

    kind = "log1p"

    def __init__(self, columns: Sequence[str], *, clip_zero: bool = False):
        super().__init__(columns)
        self.clip_zero = bool(clip_zero)

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        for name in self.columns:
            col = cols[name]
            if col.dtype.name not in ("float32", "float64"):
                raise TypeError(f"Log1p requires float32/float64, got {col.dtype} for {name!r}")
            if not self.clip_zero:
                prof = _profile_numeric_gpu(col, num_bins=4)
                if prof.neg_count > 0:
                    raise ValueError(
                        f"Log1p: training column {name!r} has {prof.neg_count} negative value(s) (min={prof.min}). "
                        f"Pass clip_zero=True or clip negatives explicitly."
                    )
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            if col.dtype.name not in ("float32", "float64"):
                raise TypeError(f"Log1p requires float32/float64, got {col.dtype} for {name!r}")
            n = col.length
            if n == 0:
                out[name] = col
                continue
            if not self.clip_zero:
                prof = _profile_numeric_gpu(col, num_bins=4)
                if prof.neg_count > 0:
                    raise ValueError(
                        f"Log1p: column {name!r} contains {prof.neg_count} negative value(s) (min={prof.min}); "
                        f"set clip_zero=True to clamp negatives."
                    )
            np_dt = np.float32 if col.dtype.name == "float32" else np.float64
            entry = "log1p_f32" if col.dtype.name == "float32" else "log1p_f64"
            out_buf = device.buffer((n,), np_dt)
            kern = device.cached_kernel(shader_path(_FEATURES_SHADER), entry=entry, num_buffers=3, push_bytes=16)
            va = col.validity if col.validity is not None else col._dummy_u32()
            flags = 1 if self.clip_zero else 0
            push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, flags, 0)
            assert col.values is not None
            kern.dispatch([col.values, va, out_buf], _grid1d(n), push=push)
            out[name] = Column(
                col.field,
                n,
                device=device,
                null_count=col._null_count,
                validity=col.validity,
                values=out_buf,
                values_nbytes=n * np.dtype(np_dt).itemsize,
            )
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "clip_zero": self.clip_zero,
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "Log1p":
        obj = cls(state["columns"], clip_zero=state["clip_zero"])
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 6. MissingIndicator
# ---------------------------------------------------------------------------

class MissingIndicator(Transformer):
    """Emit non-null float32 indicator column `{col}__is_null` (1.0 where null, 0.0 where valid) on GPU."""

    kind = "missing_indicator"

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            ind_name = f"{name}__is_null"
            out[ind_name] = _gpu_missing_indicator(cols[name], out_name=ind_name, device=device)
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MissingIndicator":
        obj = cls(state["columns"])
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 7. TopKOneHot (strictly fit-only vocabulary)
# ---------------------------------------------------------------------------

class TopKOneHot(Transformer):
    """One-hot encode top-k string categories learned strictly on training data (deterministic tie-breaking)."""

    kind = "top_k_one_hot"

    def __init__(
        self,
        columns: Sequence[str],
        *,
        k: int = 10,
        include_other: bool = True,
        drop_original: bool = True,
    ):
        super().__init__(columns)
        if k <= 0:
            raise ValueError(f"TopKOneHot requires k > 0, got {k}")
        self.k = int(k)
        self.include_other = bool(include_other)
        self.drop_original = bool(drop_original)
        self.vocab_: Dict[str, List[str]] = {}

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        vocab: Dict[str, List[str]] = {}
        for name in self.columns:
            col = cols[name]
            _require_string(col, "TopKOneHot")
            vals = [v for v in col.to_list() if v is not None]
            counts = Counter(vals)
            # Deterministic ordering: (-count, value)
            top = [cat for cat, _ in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[: self.k]]
            vocab[name] = top
        self.vocab_ = vocab
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            _require_string(col, "TopKOneHot")
            raw_vals = col.to_list()
            cats = self.vocab_[name]
            cat_set = set(cats)
            for cat in cats:
                arr = np.array([1.0 if v == cat else 0.0 for v in raw_vals], dtype=np.float32)
                out_name = f"{name}__cat_{cat}"
                out[out_name] = Column.from_numpy(arr, name=out_name, device=device)
            if self.include_other:
                arr_other = np.array(
                    [1.0 if (v is not None and v not in cat_set) else 0.0 for v in raw_vals],
                    dtype=np.float32,
                )
                other_name = f"{name}__other"
                out[other_name] = Column.from_numpy(arr_other, name=other_name, device=device)
            if self.drop_original:
                out.pop(name, None)
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "k": self.k,
            "include_other": self.include_other,
            "drop_original": self.drop_original,
            "vocab": {k: list(v) for k, v in self.vocab_.items()},
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "TopKOneHot":
        obj = cls(
            state["columns"],
            k=state["k"],
            include_other=state["include_other"],
            drop_original=state["drop_original"],
        )
        obj.vocab_ = {k: list(v) for k, v in state["vocab"].items()}
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# 8. HashEncoder (GPU FNV-1a 64-bit -> int32 bucket)
# ---------------------------------------------------------------------------

class HashEncoder(Transformer):
    """Stateless GPU string hashing (`FNV-1a 64-bit % num_buckets -> int32`), preserving nulls."""

    kind = "hash_encoder"

    def __init__(self, columns: Sequence[str], *, num_buckets: int = 64, drop_original: bool = True):
        super().__init__(columns)
        if num_buckets <= 0:
            raise ValueError(f"HashEncoder requires num_buckets > 0, got {num_buckets}")
        self.num_buckets = int(num_buckets)
        self.drop_original = bool(drop_original)

    def fit_columns(self, cols: Dict[str, Column], *, device: Device) -> None:
        self._record_input_schema(cols)
        for name in self.columns:
            _require_string(cols[name], "HashEncoder")
        self._fitted = True

    def transform_columns(self, cols: Dict[str, Column], *, device: Device) -> Dict[str, Column]:
        self.validate_inputs(cols)
        out = dict(cols)
        for name in self.columns:
            col = cols[name]
            _require_string(col, "HashEncoder")
            out_name = f"{name}__hash"
            n = col.length
            out_fld = ArrowField(name=out_name, dtype=int32, nullable=col.field.nullable)
            if n == 0:
                out[out_name] = Column(out_fld, 0, device=device, values=device.buffer((1,), np.int32), values_nbytes=0)
            else:
                hashes = arrow_ops.utf8_hash(col)
                out_buf = device.buffer((n,), np.int32)
                kern = device.cached_kernel(
                    shader_path(_FEATURES_SHADER), entry="hash_bucket_i32", num_buffers=3, push_bytes=16
                )
                va = col.validity if col.validity is not None else col._dummy_u32()
                push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, 0, self.num_buckets)
                assert hashes.values is not None
                kern.dispatch([hashes.values, va, out_buf], _grid1d(n), push=push)
                out[out_name] = Column(
                    out_fld,
                    n,
                    device=device,
                    null_count=col._null_count,
                    validity=col.validity,
                    values=out_buf,
                    values_nbytes=n * 4,
                )
            if self.drop_original:
                out.pop(name, None)
        return out

    def state_dict(self) -> Dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "columns": list(self.columns),
            "num_buckets": self.num_buckets,
            "drop_original": self.drop_original,
            "input_dtypes": dict(self._input_dtypes),
            "input_metadata": dict(self._input_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "HashEncoder":
        obj = cls(
            state["columns"],
            num_buckets=state["num_buckets"],
            drop_original=state["drop_original"],
        )
        obj._input_dtypes = dict(state.get("input_dtypes", {}))
        obj._input_metadata = dict(state.get("input_metadata", {}))
        obj._fitted = True
        return obj


TRANSFORMER_REGISTRY: Dict[str, type[Transformer]] = {
    NumericImputer.kind: NumericImputer,
    StandardScaler.kind: StandardScaler,
    MinMaxScaler.kind: MinMaxScaler,
    Clipper.kind: Clipper,
    Log1p.kind: Log1p,
    MissingIndicator.kind: MissingIndicator,
    TopKOneHot.kind: TopKOneHot,
    HashEncoder.kind: HashEncoder,
}

# Re-export helper for pipeline validation
__all__ = [
    "Clipper",
    "HashEncoder",
    "Log1p",
    "MinMaxScaler",
    "MissingIndicator",
    "NumericImputer",
    "StandardScaler",
    "TRANSFORMER_REGISTRY",
    "TopKOneHot",
    "_require_columns",
]

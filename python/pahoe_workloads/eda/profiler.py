"""GPU-accelerated structured EDA profiler over Arrow-backed tables."""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import struct
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pahoe.array import default_device
from pahoe.arrow import Column
from pahoe.arrow import ops as arrow_ops
from pahoe.cache import shader_path
from pahoe.runtime import Device

from .io import ingest_table
from .models import ColumnProfile, DatasetProfile, Receipt

_PROFILE_SHADER = "arrow/profile.slang"

_GPU_NUMERIC_SUFFIX = {
    "float32": "f32",
    "float64": "f64",
    "int32": "i32",
    "int64": "i64",
    "uint32": "u32",
}

_GROUP_STATS_DTYPE = np.dtype(
    [
        ("sum", "<f8"),
        ("mean", "<f8"),
        ("m2", "<f8"),
        ("min_val", "<f8"),
        ("max_val", "<f8"),
        ("valid_count", "<u4"),
        ("finite_count", "<u4"),
        ("nan_count", "<u4"),
        ("inf_count", "<u4"),
        ("zero_count", "<u4"),
        ("neg_count", "<u4"),
    ],
    align=False,
)
assert _GROUP_STATS_DTYPE.itemsize == 64


def _pahoe_version() -> str:
    try:
        return _pkg_version("pahoehoe")
    except PackageNotFoundError:
        return "0.1.0a1"


def _merge_group_stats(arr: np.ndarray) -> Dict[str, Any]:
    """Combine workgroup partial GroupStats via Chan's parallel Welford algorithm."""
    valid_count = 0
    finite_count = 0
    nan_count = 0
    inf_count = 0
    zero_count = 0
    neg_count = 0
    total_sum = 0.0
    mean = 0.0
    m2 = 0.0
    min_val: Optional[float] = None
    max_val: Optional[float] = None

    for row in arr:
        vc = int(row["valid_count"])
        if vc == 0:
            continue
        fc = int(row["finite_count"])
        nc = int(row["nan_count"])
        ic = int(row["inf_count"])
        zc = int(row["zero_count"])
        ng = int(row["neg_count"])

        valid_count += vc
        nan_count += nc
        inf_count += ic
        zero_count += zc
        neg_count += ng

        non_nan = vc - nc
        if non_nan > 0:
            rmin = float(row["min_val"])
            rmax = float(row["max_val"])
            total_sum += float(row["sum"])
            min_val = rmin if min_val is None else builtins.min(min_val, rmin)
            max_val = rmax if max_val is None else builtins.max(max_val, rmax)

        if fc > 0:
            rmean = float(row["mean"])
            rm2 = float(row["m2"])
            if finite_count == 0:
                mean = rmean
                m2 = rm2
                finite_count = fc
            else:
                n_a = float(finite_count)
                n_b = float(fc)
                n_ab = n_a + n_b
                delta = rmean - mean
                mean = mean + delta * (n_b / n_ab)
                m2 = m2 + rm2 + delta * delta * (n_a * n_b / n_ab)
                finite_count += fc

    if nan_count > 0:
        total_sum = float("nan")

    std: Optional[float] = None
    if finite_count > 1:
        std = math.sqrt(builtins.max(0.0, m2 / float(finite_count - 1)))
    elif finite_count == 1:
        std = 0.0

    return {
        "valid_count": valid_count,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_count": zero_count,
        "neg_count": neg_count,
        "min": min_val,
        "max": max_val,
        "sum": total_sum if valid_count > 0 else None,
        "mean": (float("nan") if nan_count > 0 else (mean if finite_count > 0 else None)),
        "std": std,
    }


def _quantiles_from_histogram(edges: List[float], counts: List[int]) -> Dict[str, Optional[float]]:
    total = builtins.sum(counts)
    qs = [("p01", 0.01), ("p05", 0.05), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p95", 0.95), ("p99", 0.99)]
    if total == 0:
        return {k: None for k, _ in qs}
    out: Dict[str, Optional[float]] = {}
    for label, q in qs:
        target = q * total
        cum = 0
        val = edges[-1]
        for i, c in enumerate(counts):
            if cum + c >= target and c > 0:
                frac = (target - cum) / float(c)
                val = edges[i] + frac * (edges[i + 1] - edges[i])
                break
            cum += c
        out[label] = float(val)
    return out


def _profile_numeric_gpu(col: Column, *, num_bins: int = 16) -> ColumnProfile:
    n = col.length
    null_rate = (col.null_count / n) if n > 0 else 0.0
    warnings: List[str] = []
    if n > 0 and col.null_count == n:
        warnings.append("all_null")
        return ColumnProfile(
            name=col.name,
            dtype=str(col.dtype),
            arrow_format=col.dtype.format,
            length=n,
            null_count=col.null_count,
            null_rate=null_rate,
            backend="gpu",
            metadata=col.metadata,
            count=0,
            warnings=warnings,
        )
    if n == 0:
        return ColumnProfile(
            name=col.name,
            dtype=str(col.dtype),
            arrow_format=col.dtype.format,
            length=0,
            null_count=0,
            null_rate=0.0,
            backend="gpu",
            metadata=col.metadata,
            count=0,
            warnings=warnings,
        )

    dev = col.device
    suffix = _GPU_NUMERIC_SUFFIX[col.dtype.name]
    num_wg = (n + 255) // 256
    out_buf = dev.buffer((num_wg * 64,), np.uint8)
    kern = dev.cached_kernel(
        shader_path(_PROFILE_SHADER), entry=f"profile_stats_{suffix}", num_buffers=3, push_bytes=16
    )
    va = col.validity if col.validity is not None else col._dummy_u32()
    assert col.values is not None
    push = struct.pack("<IIII", n, 1 if col.validity is not None else 0, num_bins, 0)
    kern.dispatch([col.values, va, out_buf], (num_wg, 1, 1), push=push)

    raw_bytes = out_buf.to_bytes(num_wg * 64)
    partials = np.frombuffer(raw_bytes, dtype=_GROUP_STATS_DTYPE)
    stats = _merge_group_stats(partials)

    hist_dict: Optional[Dict[str, List[Any]]] = None
    quantiles: Optional[Dict[str, Optional[float]]] = None
    q_method: Optional[str] = None

    lo = stats["min"]
    hi = stats["max"]
    if stats["finite_count"] > 0 and lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
        nb = builtins.max(2, builtins.min(int(num_bins), 256))
        bounds_buf = dev.from_numpy(np.array([lo, hi], dtype=np.float64))
        hist_buf = dev.from_numpy(np.zeros((nb,), dtype=np.uint32))
        hkern = dev.cached_kernel(
            shader_path(_PROFILE_SHADER), entry=f"profile_hist_{suffix}", num_buffers=4, push_bytes=16
        )
        hpush = struct.pack("<IIII", n, 1 if col.validity is not None else 0, nb, 0)
        hkern.dispatch([col.values, va, bounds_buf, hist_buf], (num_wg, 1, 1), push=hpush)
        counts = [int(x) for x in hist_buf.to_numpy().tolist()]
        if hi == lo:
            edges = [float(lo)] * (nb + 1)
        else:
            step = (hi - lo) / float(nb)
            edges = [float(lo + i * step) for i in range(nb + 1)]
        hist_dict = {"edges": edges, "counts": counts}
        quantiles = _quantiles_from_histogram(edges, counts)
        q_method = "histogram"

    if null_rate > 0.5:
        warnings.append(f"high_null_rate ({null_rate * 100:.1f}%)")
    if stats["nan_count"] > 0:
        warnings.append(f"contains_nan ({stats['nan_count']})")
    if stats["inf_count"] > 0:
        warnings.append(f"contains_inf ({stats['inf_count']})")
    if stats["finite_count"] > 1 and lo is not None and hi is not None and lo == hi:
        warnings.append("constant_column")

    return ColumnProfile(
        name=col.name,
        dtype=str(col.dtype),
        arrow_format=col.dtype.format,
        length=n,
        null_count=col.null_count,
        null_rate=null_rate,
        backend="gpu",
        metadata=col.metadata,
        count=stats["valid_count"],
        nan_count=stats["nan_count"],
        inf_count=stats["inf_count"],
        zero_count=stats["zero_count"],
        neg_count=stats["neg_count"],
        min=stats["min"],
        max=stats["max"],
        sum=stats["sum"],
        mean=stats["mean"],
        std=stats["std"],
        quantiles=quantiles,
        quantiles_method=q_method,
        histogram=hist_dict,
        warnings=warnings,
    )


def _profile_column(col: Column, *, num_bins: int = 16, top_k: int = 5) -> ColumnProfile:
    n = col.length
    null_rate = (col.null_count / n) if n > 0 else 0.0
    dt = col.dtype

    # 1. GPU-accelerated numeric path
    if dt.name in _GPU_NUMERIC_SUFFIX and col.device.info().has_float64:
        return _profile_numeric_gpu(col, num_bins=num_bins)

    warnings: List[str] = []
    if n > 0 and col.null_count == n:
        warnings.append("all_null")
    elif null_rate > 0.5:
        warnings.append(f"high_null_rate ({null_rate * 100:.1f}%)")

    # 2. Boolean column
    if dt.is_boolean:
        vals = [v for v in col.to_list() if v is not None]
        tc = builtins.sum(1 for v in vals if v)
        fc = len(vals) - tc
        if len(vals) > 1 and (tc == 0 or fc == 0):
            warnings.append("constant_column")
        return ColumnProfile(
            name=col.name,
            dtype=str(dt),
            arrow_format=dt.format,
            length=n,
            null_count=col.null_count,
            null_rate=null_rate,
            backend="cpu",
            metadata=col.metadata,
            count=len(vals),
            true_count=tc,
            false_count=fc,
            true_rate=(tc / len(vals)) if vals else None,
            distinct_count=(1 if (tc > 0) ^ (fc > 0) else (2 if (tc > 0 and fc > 0) else 0)),
            distinct_method="exact",
            warnings=warnings,
        )

    # 3. UTF-8 / binary column (GPU byte_lengths + GPU FNV-1a hash when 32-bit offsets)
    if dt.is_varlen_bytes:
        lens_col = arrow_ops.byte_lengths(col)
        valid_lens = [v for v in lens_col.to_list() if v is not None]
        min_b = builtins.min(valid_lens) if valid_lens else None
        max_b = builtins.max(valid_lens) if valid_lens else None
        mean_b = (builtins.sum(valid_lens) / len(valid_lens)) if valid_lens else None
        empty_cnt = builtins.sum(1 for v in valid_lens if v == 0)

        backend = "gpu"
        if dt.is_varlen_bytes and col.device.info().has_int64:
            hashes_col = arrow_ops.utf8_hash(col)
            valid_hashes = [h for h in hashes_col.to_list() if h is not None]
            distinct = len(set(valid_hashes))
            distinct_method = "gpu_fnv1a_64"
        else:
            vals = [v for v in col.to_list() if v is not None]
            distinct = len(set(vals))
            distinct_method = "exact"
            backend = "cpu"

        vals_all = [v for v in col.to_list() if v is not None]
        counts = Counter(vals_all)
        top_items = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:top_k]
        top_values = [{"value": k if isinstance(k, str) else k.hex(), "count": int(v)} for k, v in top_items]

        if len(valid_lens) > 10 and distinct == len(valid_lens):
            warnings.append("high_cardinality_id_like")
        if len(valid_lens) > 1 and distinct == 1:
            warnings.append("constant_column")

        return ColumnProfile(
            name=col.name,
            dtype=str(dt),
            arrow_format=dt.format,
            length=n,
            null_count=col.null_count,
            null_rate=null_rate,
            backend=backend,
            metadata=col.metadata,
            count=len(valid_lens),
            distinct_count=distinct,
            distinct_method=distinct_method,
            min_bytes=min_b,
            max_bytes=max_b,
            mean_bytes=mean_b,
            empty_count=empty_cnt,
            top_values=top_values,
            warnings=warnings,
        )

    # 4. Fixed-size list (e.g. GeoArrow 2D/3D point coordinates)
    if (
        dt.kind == "fixed_size_list"
        and dt.list_size in (2, 3)
        and dt.value_field
        and dt.value_field.dtype.name in ("float32", "float64")
    ):
        coords = [v for v in col.to_list() if v is not None]
        bbox: Optional[List[float]] = None
        if coords:
            arr = np.asarray(coords, dtype=np.float64)
            xs = arr[:, 0]
            ys = arr[:, 1]
            fin = np.isfinite(xs) & np.isfinite(ys)
            if np.any(fin):
                bbox = [
                    float(np.min(xs[fin])),
                    float(np.min(ys[fin])),
                    float(np.max(xs[fin])),
                    float(np.max(ys[fin])),
                ]
        crs = col.field.extension_metadata
        if crs is None:
            warnings.append("missing_crs_metadata")
        return ColumnProfile(
            name=col.name,
            dtype=str(dt),
            arrow_format=dt.format,
            length=n,
            null_count=col.null_count,
            null_rate=null_rate,
            backend="cpu",
            metadata=col.metadata,
            count=len(coords),
            bbox=bbox,
            crs=crs,
            warnings=warnings,
        )

    # 5. Generic fallback (timestamp, dictionary, list, struct, int8/16/uint64)
    vals = [v for v in col.to_list() if v is not None]
    distinct_cnt: Optional[int] = None
    top_values = None
    try:
        counts = Counter(vals)
        distinct_cnt = len(counts)
        top_items = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:top_k]
        top_values = [{"value": k, "count": int(v)} for k, v in top_items]
    except TypeError:
        pass

    c_min = None
    c_max = None
    if vals and dt.kind in ("timestamp", "primitive"):
        c_min = builtins.min(vals)
        c_max = builtins.max(vals)

    return ColumnProfile(
        name=col.name,
        dtype=str(dt),
        arrow_format=dt.format,
        length=n,
        null_count=col.null_count,
        null_rate=null_rate,
        backend="cpu",
        metadata=col.metadata,
        count=len(vals),
        min=c_min,
        max=c_max,
        distinct_count=distinct_cnt,
        distinct_method="exact" if distinct_cnt is not None else None,
        top_values=top_values,
        warnings=warnings,
    )


def _column_to_float64_nan(col: Column) -> np.ndarray:
    """Fast vectorized conversion of a numeric GPU Column to float64 with nulls as NaN."""
    if col.length == 0 or col.values is None:
        return np.empty((0,), dtype=np.float64)
    np_dtype = col.dtype.numpy_dtype
    raw = col.values.to_numpy()[: col.length]
    vals = np.asarray(raw, dtype=np_dtype).astype(np.float64, copy=True)
    if col.validity is not None:
        from pahoe.arrow.cdata import unpack_bool_array

        n_words = (col.length + 31) // 32
        vbytes = col.validity.to_bytes(n_words * 4)
        valid_mask = unpack_bool_array(vbytes, col.length)
        vals[~valid_mask] = np.nan
    return vals


def _compute_correlations(cols: List[Tuple[str, Column]]) -> Dict[str, Dict[str, float]]:
    """Compute pairwise Pearson correlations across numeric columns (ignoring null/NaN pairs)."""
    num_vecs: List[Tuple[str, np.ndarray]] = []
    for name, col in cols:
        if col.dtype.name in _GPU_NUMERIC_SUFFIX and col.length > 1:
            num_vecs.append((name, _column_to_float64_nan(col)))
    if len(num_vecs) < 2:
        return {}

    corr: Dict[str, Dict[str, float]] = {name: {} for name, _ in num_vecs}
    for i, (ni, vi) in enumerate(num_vecs):
        corr[ni][ni] = 1.0
        fi = np.isfinite(vi)
        for j in range(i + 1, len(num_vecs)):
            nj, vj = num_vecs[j]
            mask = fi & np.isfinite(vj)
            cnt = int(mask.sum())
            if cnt < 2:
                r = float("nan")
            else:
                xi = vi[mask]
                xj = vj[mask]
                dx = xi - xi.mean()
                dy = xj - xj.mean()
                denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
                r = float(np.dot(dx, dy) / denom) if denom > 0.0 else float("nan")
            corr[ni][nj] = r
            corr[nj][ni] = r
    return corr


def profile(
    data: Any,
    *,
    seed: int = 42,
    sample_rows: int = 5,
    num_bins: int = 16,
    top_k: int = 5,
    correlations: bool = True,
    device: Optional[Device] = None,
) -> DatasetProfile:
    """Profile any Polars, PyArrow, DuckDB, or Arrow-backed table into a structured DatasetProfile."""
    dev = device or default_device()
    cols, source_kind = ingest_table(data, device=dev)
    row_count = cols[0][1].length if cols else 0
    for name, col in cols:
        if col.length != row_count:
            raise ValueError(f"Column {name!r} length {col.length} does not match table row count {row_count}")

    col_profiles: Dict[str, ColumnProfile] = {}
    all_warnings: List[str] = []
    for name, col in cols:
        cp = _profile_column(col, num_bins=num_bins, top_k=top_k)
        col_profiles[name] = cp
        for w in cp.warnings:
            all_warnings.append(f"{name}: {w}")

    corr_matrix = _compute_correlations(cols) if correlations else {}

    # Deterministic seeded sample
    sample: List[Dict[str, Any]] = []
    if row_count > 0 and sample_rows > 0:
        rng = np.random.default_rng(int(seed))
        k = builtins.min(int(sample_rows), row_count)
        indices = sorted(int(i) for i in rng.choice(row_count, size=k, replace=False))
        col_lists = {name: col.to_list() for name, col in cols}
        for idx in indices:
            sample.append({name: col_lists[name][idx] for name, _ in cols})

    schema_payload = json.dumps(
        [(name, col.dtype.format, col.metadata) for name, col in cols],
        sort_keys=True,
    ).encode("utf-8")
    schema_sha = hashlib.sha256(schema_payload).hexdigest()

    data_payload = json.dumps(
        {
            "rows": row_count,
            "cols": {k: v.to_dict() for k, v in col_profiles.items()},
            "sample": sample,
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    data_sha = hashlib.sha256(data_payload).hexdigest()

    info = dev.info()
    receipt = Receipt(
        pahoehoe_version=_pahoe_version(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        source_kind=source_kind,
        device=info.name,
        driver=f"{info.driver_name} {info.driver_info}".strip(),
        seed=int(seed),
        row_count=row_count,
        column_count=len(cols),
        schema_fingerprint=schema_sha,
        data_fingerprint=data_sha,
    )

    return DatasetProfile(
        receipt=receipt,
        columns=col_profiles,
        correlations=corr_matrix,
        sample=sample,
        warnings=all_warnings,
    )

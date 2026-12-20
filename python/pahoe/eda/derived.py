"""GPU-derived Arrow columns for EDA workflows (custom Slang kernels, zero PyArrow deps)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..array import default_device
from ..arrow import Column
from ..arrow.interop import polars_expr
from ..arrow.ops import _combine_validity
from ..arrow.schema import ArrowField, float64
from ..runtime import Device, compile_kernel

__all__ = ["capacity_factor", "capacity_factor_expr"]

_CAPACITY_FACTOR_SLANG = r"""
struct Push {
    uint n;
    uint has_v_gen;
    uint has_v_cap;
    float factor;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

[[vk::binding(0, 0)]] StructuredBuffer<double> gen_gwh;
[[vk::binding(1, 0)]] StructuredBuffer<uint> v_gen;
[[vk::binding(2, 0)]] StructuredBuffer<double> cap_mw;
[[vk::binding(3, 0)]] StructuredBuffer<uint> v_cap;
[[vk::binding(4, 0)]] RWStructuredBuffer<double> out_cf;

bool is_valid(StructuredBuffer<uint> bm, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bm[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void capacity_factor(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!is_valid(v_gen, pc.has_v_gen, i) || !is_valid(v_cap, pc.has_v_cap, i)) {
        out_cf[i] = 0.0;
        return;
    }
    double cap = cap_mw[i];
    out_cf[i] = (cap > 0.0) ? (gen_gwh[i] / (cap * double(pc.factor))) : 0.0;
}
"""


def _to_column(obj: Any, dev: Device) -> Column:
    if isinstance(obj, Column):
        if obj.device is not dev:
            raise ValueError("capacity_factor inputs must belong to the same Device")
        return obj
    if isinstance(obj, np.ndarray):
        return Column.from_numpy(obj, device=dev)
    try:
        return Column.from_arrow(obj, device=dev)
    except Exception as exc:  # noqa: BLE001 - report clear caller error
        raise TypeError(
            "capacity_factor expects pahoe.arrow.Column, numpy.ndarray, or an Arrow C Data object"
        ) from exc


def capacity_factor(
    generation: Any,
    capacity: Any,
    *,
    factor: float = 8.76,
    name: str = "capacity_factor",
    device: Optional[Device] = None,
) -> Column:
    """GPU-derived annual capacity factor column: ``generation / (capacity * factor)``.

    Inputs are Arrow-backed ``float64`` columns (``pahoe.arrow.Column``, PyArrow arrays, or
    Polars Series accepting the Arrow C Data interface). Rows where either input is null or
    ``capacity <= 0`` produce ``0.0``; validity is the intersection of both input validities.

    ``factor`` defaults to ``8.76`` (GWh/year from 1 MW running continuously: 24 * 365 / 1000).
    """
    factor = float(factor)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"factor must be positive and finite, got {factor!r}")
    if device is None:
        if isinstance(generation, Column):
            device = generation.device
        elif isinstance(capacity, Column):
            device = capacity.device
        else:
            device = default_device()
    dev = device

    gen = _to_column(generation, dev)
    cap = _to_column(capacity, dev)
    if gen.device is not cap.device or gen.device is not dev:
        raise ValueError("capacity_factor inputs must belong to the same Device")
    if gen.length != cap.length:
        raise ValueError(f"capacity_factor length mismatch: {gen.length} vs {cap.length}")
    if gen.dtype.name != "float64" or cap.dtype.name != "float64":
        raise TypeError(
            f"capacity_factor requires float64 columns, got generation={gen.dtype.name}, capacity={cap.dtype.name}"
        )
    if not dev.info().has_float64:
        raise RuntimeError(f"Device {dev.name!r} does not support Vulkan shaderFloat64")

    n = gen.length
    fld = ArrowField.make(name, float64)
    if n == 0:
        return Column(
            fld,
            0,
            device=dev,
            values=dev.buffer((1,), np.float64),
            values_nbytes=0,
        )

    out_buf = dev.buffer((n,), np.float64)
    out_validity, null_count = _combine_validity(gen, cap, entry="validity_and")
    kern = compile_kernel(_CAPACITY_FACTOR_SLANG, entry="capacity_factor", device=dev)
    kern(
        gen_gwh=gen.values,
        v_gen=gen.validity if gen.validity is not None else gen._dummy_u32(),
        cap_mw=cap.values,
        v_cap=cap.validity if cap.validity is not None else cap._dummy_u32(),
        out_cf=out_buf,
        n=n,
        has_v_gen=1 if gen.validity is not None else 0,
        has_v_cap=1 if cap.validity is not None else 0,
        factor=factor,
        grid=((n + 255) // 256, 1, 1),
    )
    return Column(
        fld,
        n,
        device=dev,
        null_count=null_count,
        validity=out_validity,
        values=out_buf,
        values_nbytes=n * 8,
    )


def capacity_factor_expr(
    generation: Any = "generation",
    capacity: Any = "capacity",
    *,
    factor: float = 8.76,
    device: Optional[Device] = None,
) -> Any:
    """Return a Polars ``Expr`` that runs :func:`capacity_factor` inline on the GPU.

    Plugs into Polars' lazy planner (``with_columns``, ``filter``, streaming batches)
    through the Arrow C Data plugin path.

    Example
    -------
    ```python
    import polars as pl
    from pahoe import eda

    audit = (
        plants.lazy()
        .with_columns(
            eda.capacity_factor_expr("estimated_generation_gwh_2017", "capacity_mw", device=dev).alias("cf")
        )
        .filter(pl.col("cf") > 1.0)
        .collect()
    )
    ```
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("capacity_factor_expr() requires optional dependency 'polars'.") from exc

    if not np.isfinite(float(factor)) or float(factor) <= 0.0:
        raise ValueError(f"factor must be positive and finite, got {factor!r}")

    def _capacity_factor_plugin(gen: Column, cap: Column) -> Column:
        return capacity_factor(gen, cap, factor=float(factor), device=gen.device)

    return polars_expr(
        _capacity_factor_plugin,
        generation,
        capacity,
        return_dtype=pl.Float64,
        device=device,
    )

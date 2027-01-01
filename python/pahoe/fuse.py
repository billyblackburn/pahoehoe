"""Explicit single-kernel fusion for elementwise chains and terminal reductions.

``@pahoe.fuse`` traces a pure Python function over lightweight symbolic variables,
prunes common subexpressions, and emits one hardened Slang compute kernel (or a
two-stage fused map-reduce pair when a full reduction is larger than one
workgroup). ``pahoe.Array`` remains eager; nothing is fused unless explicitly
decorated.
"""

from __future__ import annotations

import builtins
import functools
import hashlib
import inspect
import math
import re
import struct
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._array_core import (
    Array,
    Device,
    _alloc_out,
    _broadcast_shapes,
    _is_scalar,
    _normalize_dtype,
    _prod,
    _promote,
    _require_float64,
    asarray,
    bool_,
    default_device,
    float32,
    float64,
    int32,
)
from .cache import shader_source

__all__ = ["FuseError", "fuse"]

_SUPPORTED_DTYPES = (float32, float64, int32, bool_)
_WORKGROUP_SIZE = 256
_MAX_PUSH_BYTES = 128


class FuseError(TypeError):
    """Raised when a function or operation cannot be traced into a fused kernel."""


# ---------------------------------------------------------------------------
# Hardened helper reuse
# ---------------------------------------------------------------------------

def _between(source: str, start: str, end: str, label: str) -> str:
    i = source.find(start)
    if i < 0:
        raise RuntimeError(f"@pahoe.fuse helper extraction failed: marker {start!r} missing from {label}")
    j = source.find(end, i + len(start))
    if j < 0:
        raise RuntimeError(f"@pahoe.fuse helper extraction failed: marker {end!r} missing from {label}")
    return source[i:j]


@functools.lru_cache(maxsize=1)
def _helper_blocks() -> dict[str, str]:
    """Extract hardened math helpers from the built-in shader modules at runtime.

    The extraction keeps a single source of truth for float32 Payne-Hanek / Cody-Waite
    trig, FMA-accurate exp/log/atan/division, and float64 IEEE helpers while avoiding
    duplicate entry points or push-constant structs from the full modules.
    """
    unary = shader_source("array/unary.slang")
    binary = shader_source("array/binary.slang")
    unary64 = shader_source("array/unary_f64.slang")
    binary64 = shader_source("array/binary_f64.slang")
    f64_unary = _between(unary64, "static const double U_PI", '[shader("compute")]', "array/unary_f64.slang")
    # Rename the float64 constants that collide with float32 unary.slang's U_PI/U_LN2.
    for old, new in (
        ("U_PI_OVER_2", "F64_U_PI_OVER_2"),
        ("U_PI_OVER_4", "F64_U_PI_OVER_4"),
        ("U_PI", "F64_U_PI"),
        ("U_INV_LN2", "F64_U_INV_LN2"),
        ("U_INV_LN10", "F64_U_INV_LN10"),
        ("U_LN2", "F64_U_LN2"),
    ):
        f64_unary = re.sub(rf"\b{old}\b", new, f64_unary)
    return {
        "f32_unary": _between(unary, "interface IUnaryOp", "void run_unary", "array/unary.slang"),
        "f32_binary": _between(binary, "float f_div_ieee", "void run_binary", "array/binary.slang"),
        "f64_unary": f64_unary,
        "f64_binary": _between(binary64, "static double _qnan64()", '[shader("compute")]', "array/binary_f64.slang"),
    }


# ---------------------------------------------------------------------------
# Dtype / scalar helpers
# ---------------------------------------------------------------------------

def _supported_dtype(dt: object, *, context: str = "value") -> np.dtype:
    try:
        out = _normalize_dtype(dt)
    except (TypeError, NotImplementedError) as exc:
        raise FuseError(f"@pahoe.fuse supports float32/float64/int32/bool for {context}; got {dt!r}") from exc
    if out not in _SUPPORTED_DTYPES:
        raise FuseError(f"@pahoe.fuse supports float32/float64/int32/bool for {context}; got {out}")
    return out


def _classify_scalar(value: object) -> tuple[np.dtype, str, str]:
    """Return (semantic dtype, scalar kind, stable type key) mirroring pahoe scalar rules."""
    if isinstance(value, (builtins.bool, np.bool_)):
        raw = builtins.bool(value)
        # Semantics follow _scalar_dtype; type key differentiates exact input types.
        del raw
        return bool_, "bool", "builtins.bool" if isinstance(value, builtins.bool) else "numpy.bool_"
    if isinstance(value, np.integer):
        return int32, "int", f"numpy.{type(value).__name__}"
    if isinstance(value, builtins.int):
        return int32, "int", "builtins.int"
    if isinstance(value, np.floating):
        return float32, "float", f"numpy.{type(value).__name__}"
    if isinstance(value, builtins.float):
        return float32, "float", "builtins.float"
    raise FuseError(
        f"@pahoe.fuse supports scalar arguments of int/float/bool (Python or NumPy); got {type(value).__name__}"
    )


def _raw_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _slang_dtype(dt: np.dtype) -> str:
    if dt == float32:
        return "float"
    if dt == float64:
        return "double"
    if dt == int32:
        return "int"
    if dt == bool_:
        return "bool"
    raise FuseError(f"Unsupported fused dtype {dt}")


def _literal_float(value: float, dt: np.dtype) -> str:
    if dt == float32:
        v = np.float32(value)
        if np.isnan(v):
            return "asfloat(0x7FC00000u)"
        if np.isposinf(v):
            return "asfloat(0x7F800000u)"
        if np.isneginf(v):
            return "asfloat(0xFF800000u)"
        if v == 0.0 and math.copysign(1.0, float(v)) < 0:
            return "asfloat(0x80000000u)"
        s = format(float(v), ".9g")
        if "e" not in s and "E" not in s and "." not in s:
            s += ".0"
        return s + "f"
    if dt == float64:
        v = float(value)
        if math.isnan(v):
            return "fuse_qnan_f64()"
        if math.isinf(v):
            return f"fuse_inf_f64({str(v < 0).lower()})"
        if v == 0.0 and math.copysign(1.0, v) < 0:
            return "-0.0lf"
        s = format(v, ".17g")
        if "e" not in s and "E" not in s and "." not in s:
            s += ".0"
        return s + "lf"
    raise AssertionError(dt)


def _literal_expr(value: object, kind: str, dst: np.dtype) -> str:
    if dst == bool_:
        return "true" if builtins.bool(value) else "false"
    if dst == int32:
        return str(int(value))
    return _literal_float(float(value), dst)


def _cast_expr(expr: str, src: np.dtype, dst: np.dtype) -> str:
    if src == dst:
        return expr
    if dst == bool_:
        if src == float32:
            return f"({expr} != 0.0f)"
        if src == float64:
            return f"({expr} != 0.0lf)"
        if src == int32:
            return f"({expr} != 0)"
        return expr
    if src == bool_:
        if dst == int32:
            return f"({expr} ? 1 : 0)"
        if dst == float32:
            return f"({expr} ? 1.0f : 0.0f)"
        return f"({expr} ? 1.0lf : 0.0lf)"
    if dst == float32:
        return f"float({expr})"
    if dst == float64:
        return f"double({expr})"
    if dst == int32:
        return f"int({expr})"
    return expr


def _scalar_from_storage(field_expr: str, storage: str, dst: np.dtype) -> str:
    if storage == "double":
        if dst == float64:
            return field_expr
        if dst == float32:
            return f"float({field_expr})"
        if dst == int32:
            return f"int({field_expr})"
        return f"({field_expr} != 0.0lf)"
    if storage == "float":
        if dst == float32:
            return field_expr
        if dst == float64:
            return f"double({field_expr})"
        if dst == int32:
            return f"int({field_expr})"
        return f"({field_expr} != 0.0f)"
    # int storage
    if dst == int32:
        return field_expr
    if dst == bool_:
        return f"({field_expr} != 0)"
    if dst == float32:
        return f"float({field_expr})"
    return f"double({field_expr})"


def _broadcast_shape_check(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    out: Tuple[int, ...] = ()
    for shp in shapes:
        out = _broadcast_shapes(out, shp)
    if len(out) > 4:
        raise FuseError(f"@pahoe.fuse supports 1D-4D broadcasting; got output shape {out}")
    return out


# ---------------------------------------------------------------------------
# Symbolic graph nodes / trace builder / proxy
# ---------------------------------------------------------------------------

class _Node:
    __slots__ = ("op", "dtype", "shape", "args", "attrs")

    def __init__(
        self,
        op: str,
        dtype: np.dtype,
        shape: Tuple[int, ...],
        args: Tuple[int, ...] = (),
        attrs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.op = op
        self.dtype = dtype
        self.shape = tuple(int(d) for d in shape)
        self.args = tuple(int(a) for a in args)
        self.attrs = dict(attrs or {})

    def __repr__(self) -> str:
        return f"_Node({self.op!r}, dtype={self.dtype}, shape={self.shape}, args={self.args})"


_UNARY_ALIASES = {
    "negative": "negative",
    "neg": "negative",
    "absolute": "abs",
    "abs": "abs",
    "fabs": "abs",
    "positive": "positive",
    "square": "square",
    "reciprocal": "reciprocal",
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "arcsinh": "asinh",
    "arccosh": "acosh",
    "arctanh": "atanh",
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "rint": "round",
    "round": "round",
    "sign": "sign",
    "relu": "relu",
    "sigmoid": "sigmoid",
    "silu": "silu",
    "gelu": "gelu",
    "isnan": "isnan",
    "isinf": "isinf",
    "isfinite": "isfinite",
    "signbit": "signbit",
    "logical_not": "logical_not",
    "invert": "bitwise_invert",
    "bitwise_invert": "bitwise_invert",
}

_BINARY_ALIASES = {
    "add": "add",
    "subtract": "subtract",
    "sub": "subtract",
    "multiply": "multiply",
    "mul": "multiply",
    "divide": "divide",
    "true_divide": "divide",
    "floor_divide": "floor_divide",
    "remainder": "remainder",
    "mod": "remainder",
    "fmod": "fmod",
    "power": "pow",
    "pow": "pow",
    "maximum": "maximum",
    "minimum": "minimum",
    "fmax": "fmax",
    "fmin": "fmin",
    "arctan2": "atan2",
    "atan2": "atan2",
    "hypot": "hypot",
    "copysign": "copysign",
    "logaddexp": "logaddexp",
    "nextafter": "nextafter",
    "equal": "equal",
    "not_equal": "not_equal",
    "less": "less",
    "less_equal": "less_equal",
    "greater": "greater",
    "greater_equal": "greater_equal",
    "logical_and": "logical_and",
    "logical_or": "logical_or",
    "logical_xor": "logical_xor",
    "bitwise_and": "bitwise_and",
    "bitwise_or": "bitwise_or",
    "bitwise_xor": "bitwise_xor",
    "bitwise_left_shift": "bitwise_left_shift",
    "bitwise_right_shift": "bitwise_right_shift",
    "left_shift": "bitwise_left_shift",
    "right_shift": "bitwise_right_shift",
}

_COMPARE_OPS = {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal"}
_LOGICAL_OPS = {"logical_and", "logical_or", "logical_xor"}
_BITWISE_OPS = {
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_left_shift",
    "bitwise_right_shift",
}
_FLOAT_ONLY_BINARY = {"atan2", "hypot", "copysign", "logaddexp", "nextafter"}
_BOOL_PROMOTE_BINARY = {"add", "subtract", "multiply", "pow", "floor_divide", "remainder", "fmod"}
_REDUCTION_NAMES = {"sum", "mean", "max", "min", "prod", "any", "all"}


def _weak_scalar_promote(dt_a: np.dtype, scalar_a: bool, dt_b: np.dtype, scalar_b: bool) -> tuple[np.dtype, np.dtype]:
    float_dtypes = (float32, float64)
    if scalar_a and not scalar_b and dt_a not in float_dtypes:
        dt_a = dt_b
    elif scalar_b and not scalar_a and dt_b not in float_dtypes:
        dt_b = dt_a
    return dt_a, dt_b


def _binary_rules(op: str, na: _Node, nb: _Node) -> tuple[Optional[str], np.dtype, np.dtype]:
    """Return (redirect_op, calc_dtype, out_dtype) for a binary operation."""
    scalar_a = na.op in ("scalar", "const")
    scalar_b = nb.op in ("scalar", "const")
    dt_a, dt_b = _weak_scalar_promote(na.dtype, scalar_a, nb.dtype, scalar_b)
    if op in _BITWISE_OPS:
        if dt_a in (float32, float64) or dt_b in (float32, float64):
            raise FuseError(f"{op} is only supported for int32 and bool arrays (got {dt_a}, {dt_b})")
        if op in ("bitwise_left_shift", "bitwise_right_shift"):
            common = _promote(dt_a, dt_b)
        else:
            common = bool_ if (dt_a == bool_ and dt_b == bool_) else _promote(dt_a, dt_b)
        return None, common, common
    if op in _COMPARE_OPS or op in _LOGICAL_OPS:
        common = _promote(dt_a, dt_b)
        if common not in _SUPPORTED_DTYPES:
            raise FuseError(f"Unsupported promoted dtype {common} for {op}")
        return None, common, bool_
    common = _promote(dt_a, dt_b)
    if common not in _SUPPORTED_DTYPES:
        raise FuseError(f"Unsupported promoted dtype {common} for {op}")
    if op == "divide" or op in _FLOAT_ONLY_BINARY:
        common = float64 if common == float64 else float32
        return None, common, common
    if common == bool_ and op in _BOOL_PROMOTE_BINARY:
        if op == "subtract":
            raise FuseError(
                "numpy boolean subtract, the '-' operator, is not supported, use the bitwise_xor, "
                "the '^' operator, or the logical_xor function instead."
            )
        if op == "add":
            return "logical_or", bool_, bool_
        if op == "multiply":
            return "logical_and", bool_, bool_
        return None, int32, int32
    return None, common, common


class _TraceBuilder:
    def __init__(self, arg_specs: Sequence[Mapping[str, Any]], device: Device):
        self.arg_specs = list(arg_specs)
        self.device = device
        self.nodes: list[_Node] = []
        self._cse: dict[tuple, int] = {}
        self.proxies: list[_FuseVar] = []
        for i, spec in enumerate(self.arg_specs):
            if spec["kind"] == "array":
                nid = self._append(_Node("input", spec["dtype"], spec["shape"], attrs={"arg_index": i}))
            else:
                nid = self._append(
                    _Node(
                        "scalar",
                        spec["dtype"],
                        (),
                        attrs={
                            "arg_index": i,
                            "scalar_kind": spec["scalar_kind"],
                            "type_key": spec["type_key"],
                        },
                    )
                )
            self.proxies.append(_FuseVar(self, nid))

    def _append(self, node: _Node) -> int:
        nid = len(self.nodes)
        self.nodes.append(node)
        return nid

    def _cse_key(self, node: _Node) -> tuple:
        attrs = []
        for k in sorted(node.attrs):
            v = node.attrs[k]
            if isinstance(v, np.dtype):
                v = ("dtype", v.str)
            elif isinstance(v, float) and math.isnan(v):
                v = ("nan",)
            attrs.append((k, v))
        return (node.op, node.dtype.str, node.shape, node.args, tuple(attrs))

    def _add(self, node: _Node) -> int:
        key = self._cse_key(node)
        existing = self._cse.get(key)
        if existing is not None:
            return existing
        nid = self._append(node)
        self._cse[key] = nid
        return nid

    def _coerce(self, value: object) -> int:
        if isinstance(value, _FuseVar):
            if value._b is not self:
                raise FuseError("Cannot mix symbolic values from different @pahoe.fuse traces")
            return value._id
        if isinstance(value, Array):
            raise FuseError(
                "Cannot capture a pahoe.Array closure inside @pahoe.fuse; pass it as a function argument"
            )
        if isinstance(value, np.ndarray):
            raise FuseError(
                "Cannot capture a NumPy array closure inside @pahoe.fuse; pass it as a function argument"
            )
        if _is_scalar(value):
            dtype, kind, _type_key = _classify_scalar(value)
            raw = _raw_scalar(value)
            return self._add(
                _Node(
                    "const",
                    dtype,
                    (),
                    attrs={"value": raw, "scalar_kind": kind, "type_key": _type_key},
                )
            )
        raise FuseError(f"Unsupported operand in @pahoe.fuse: {type(value).__name__}")

    def _no_reduce(self, nid: int) -> None:
        if self.nodes[nid].op == "reduce":
            raise FuseError(
                "A reduction result must be returned directly by @pahoe.fuse; combining reductions "
                "with further elementwise operations is not fused."
            )

    def unary(self, op: str, value: object) -> "_FuseVar":
        op = _UNARY_ALIASES.get(op, op)
        if op not in _UNARY_ALIASES.values():
            raise FuseError(f"Unsupported unary operation for @pahoe.fuse: {op!r}")
        xid = self._coerce(value)
        self._no_reduce(xid)
        node_x = self.nodes[xid]
        dt = node_x.dtype
        if op in ("isnan", "isinf", "isfinite", "signbit", "logical_not"):
            calc = dt
            out = bool_
        elif op == "bitwise_invert":
            if dt in (float32, float64):
                raise FuseError(f"bitwise_invert is only supported for integer and bool arrays (got {dt})")
            calc = dt
            out = dt
        elif op == "positive":
            calc = dt
            out = dt
        elif op in ("floor", "ceil", "trunc", "round", "negative", "abs", "square", "sign", "relu"):
            if dt == int32:
                calc = out = int32
            elif dt in (float32, float64):
                calc = out = dt
            else:
                calc = out = float32
        else:
            if dt in (float32, float64):
                calc = out = dt
            else:
                calc = out = float32
        node = _Node(
            op,
            out,
            node_x.shape,
            args=(xid,),
            attrs={"calc": calc, "kind": "unary"},
        )
        return _FuseVar(self, self._add(node))

    def binary(self, op: str, a: object, b: object) -> "_FuseVar":
        op = _BINARY_ALIASES.get(op, op)
        if op not in _BINARY_ALIASES.values():
            raise FuseError(f"Unsupported binary operation for @pahoe.fuse: {op!r}")
        aid = self._coerce(a)
        bid = self._coerce(b)
        self._no_reduce(aid)
        self._no_reduce(bid)
        na, nb = self.nodes[aid], self.nodes[bid]
        redirect, calc, out = _binary_rules(op, na, nb)
        if redirect is not None:
            return self.binary(redirect, _FuseVar(self, aid), _FuseVar(self, bid))
        shape = _broadcast_shape_check(na.shape, nb.shape)
        node = _Node(
            op,
            out,
            shape,
            args=(aid, bid),
            attrs={"calc": calc, "kind": "binary"},
        )
        return _FuseVar(self, self._add(node))

    def where(self, condition: object, x: object, y: object) -> "_FuseVar":
        cid = self._coerce(condition)
        xid = self._coerce(x)
        yid = self._coerce(y)
        for nid in (cid, xid, yid):
            self._no_reduce(nid)
        nc, nx, ny = self.nodes[cid], self.nodes[xid], self.nodes[yid]
        result_dtype = _promote(nx.dtype, ny.dtype)
        if result_dtype not in _SUPPORTED_DTYPES:
            raise FuseError(f"Unsupported dtype {result_dtype} for np.where in @pahoe.fuse")
        shape = _broadcast_shape_check(nc.shape, nx.shape, ny.shape)
        node = _Node(
            "where",
            result_dtype,
            shape,
            args=(cid, xid, yid),
            attrs={"calc": result_dtype, "kind": "where"},
        )
        return _FuseVar(self, self._add(node))

    def clip(self, x: object, lo: object, hi: object) -> "_FuseVar":
        xid = self._coerce(x)
        self._no_reduce(xid)
        nx = self.nodes[xid]
        lo_id = -1 if lo is None else self._coerce(lo)
        hi_id = -1 if hi is None else self._coerce(hi)
        if lo_id >= 0:
            self._no_reduce(lo_id)
        if hi_id >= 0:
            self._no_reduce(hi_id)
        cur_dtype = nx.dtype
        cur_scalar = nx.op in ("scalar", "const")
        bound_nodes = []
        for bid in (lo_id, hi_id):
            if bid < 0:
                bound_nodes.append(None)
                continue
            nb = self.nodes[bid]
            bound_nodes.append(nb)
            redirect, calc, out = _binary_rules("maximum", _Node("dummy", cur_dtype, nx.shape), nb)
            del redirect
            # clip only uses maximum/minimum; bool-add/mul redirects cannot occur here.
            if out not in _SUPPORTED_DTYPES:
                raise FuseError(f"Unsupported dtype {out} for np.clip in @pahoe.fuse")
            cur_dtype = out
            cur_scalar = builtins.bool(cur_scalar and nb.op in ("scalar", "const"))
        del cur_scalar
        shapes = [nx.shape]
        if lo_id >= 0:
            shapes.append(self.nodes[lo_id].shape)
        if hi_id >= 0:
            shapes.append(self.nodes[hi_id].shape)
        shape = _broadcast_shape_check(*shapes)
        node = _Node(
            "clip",
            cur_dtype,
            shape,
            args=(xid, lo_id, hi_id),
            attrs={"calc": cur_dtype, "kind": "clip"},
        )
        return _FuseVar(self, self._add(node))

    def cast(self, value: object, dtype: object) -> "_FuseVar":
        xid = self._coerce(value)
        self._no_reduce(xid)
        target = _supported_dtype(dtype, context="cast")
        node = _Node("cast", target, self.nodes[xid].shape, args=(xid,), attrs={"kind": "cast"})
        return _FuseVar(self, self._add(node))

    def reduce(
        self,
        op: str,
        value: object,
        *,
        axis: Optional[int] = None,
        keepdims: bool = False,
        dtype: Optional[object] = None,
    ) -> "_FuseVar":
        if op not in _REDUCTION_NAMES:
            raise FuseError(f"Unsupported reduction {op!r} in @pahoe.fuse")
        xid = self._coerce(value)
        self._no_reduce(xid)
        node_x = self.nodes[xid]
        dt = node_x.dtype
        if dtype is not None:
            target = _supported_dtype(dtype, context=f"{op} dtype=")
            if target != dt:
                xid = self._add(_Node("cast", target, node_x.shape, args=(xid,), attrs={"kind": "cast"}))
                node_x = self.nodes[xid]
                dt = target
        ndim = len(node_x.shape)
        if axis is None:
            axis_mode = "full"
            if keepdims:
                out_shape = (1,) * ndim
            else:
                out_shape = ()
        else:
            if not isinstance(axis, (int, np.integer)):
                raise FuseError("@pahoe.fuse reductions support axis=None or a single last axis (-1)")
            ax = int(axis)
            if ax < 0:
                ax += ndim
            if ax != ndim - 1 or ndim == 0:
                raise FuseError(
                    f"@pahoe.fuse reductions support axis=None or the last axis (axis=-1); got axis={axis}"
                )
            axis_mode = "last"
            if keepdims:
                out_shape = node_x.shape[:-1] + (1,)
            else:
                out_shape = node_x.shape[:-1]
        if op == "any" or op == "all":
            out_dtype = bool_
        elif op == "mean":
            out_dtype = float64 if dt == float64 else float32
        elif op == "sum":
            if dt in (float32, float64):
                out_dtype = dt
            else:
                out_dtype = int32
        else:
            out_dtype = dt
        node = _Node(
            "reduce",
            out_dtype,
            out_shape,
            args=(xid,),
            attrs={
                "kind": "reduce",
                "reduce_op": op,
                "axis_mode": axis_mode,
                "keepdims": builtins.bool(keepdims),
                "data_dtype": dt,
            },
        )
        return _FuseVar(self, self._add(node))

    def finalize(self, root_ids: Sequence[int]) -> "_TracePlan":
        roots = [int(r) for r in root_ids]
        if not roots:
            raise FuseError("@pahoe.fuse function returned no values")
        reduce_roots = [r for r in roots if self.nodes[r].op == "reduce"]
        if reduce_roots:
            if len(roots) != 1 or self.nodes[roots[0]].op != "reduce":
                raise FuseError("@pahoe.fuse supports one terminal reduction per function")
            root = roots[0]
            rnode = self.nodes[root]
            data_id = rnode.args[0]
            order = self._reachable_order([data_id], allow_reduce=False)
            if any(self.nodes[nid].op == "reduce" for nid in order):
                raise FuseError("A reduction result cannot be nested inside another reduction in @pahoe.fuse")
            return _TracePlan(
                nodes=tuple(self.nodes),
                order=tuple(order),
                root_ids=(root,),
                reduction={
                    "root": root,
                    "data_id": data_id,
                    "op": rnode.attrs["reduce_op"],
                    "axis_mode": rnode.attrs["axis_mode"],
                    "keepdims": rnode.attrs["keepdims"],
                    "out_dtype": rnode.dtype,
                    "data_dtype": rnode.attrs["data_dtype"],
                    "out_shape": rnode.shape,
                    "data_shape": self.nodes[data_id].shape,
                },
                device=self.device,
                arg_specs=self.arg_specs,
            )
        order = self._reachable_order(roots, allow_reduce=False)
        if any(self.nodes[nid].op == "reduce" for nid in order):
            raise FuseError("A reduction result must be returned directly by @pahoe.fuse")
        shapes = [self.nodes[r].shape for r in roots]
        out_shape = shapes[0]
        for shp in shapes[1:]:
            if shp != out_shape:
                raise FuseError(
                    f"Multiple @pahoe.fuse outputs must share one shape; got {shapes}"
                )
        return _TracePlan(
            nodes=tuple(self.nodes),
            order=tuple(order),
            root_ids=tuple(roots),
            reduction=None,
            device=self.device,
            arg_specs=self.arg_specs,
            out_shape=out_shape,
        )

    def _reachable_order(self, roots: Sequence[int], *, allow_reduce: bool) -> list[int]:
        seen: set[int] = set()
        stack = list(roots)
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            node = self.nodes[nid]
            if node.op == "reduce" and not allow_reduce:
                raise FuseError("Reduction result cannot be consumed by another fused operation")
            seen.add(nid)
            stack.extend(node.args)
        return [i for i in range(len(self.nodes)) if i in seen]


class _FuseVar:
    """Symbolic array/scalar proxy passed to a @pahoe.fuse function during tracing."""

    __array_priority__ = 10000

    def __init__(self, builder: _TraceBuilder, node_id: int):
        self._b = builder
        self._id = int(node_id)

    @property
    def _node(self) -> _Node:
        return self._b.nodes[self._id]

    @property
    def dtype(self) -> np.dtype:
        return self._node.dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._node.shape

    @property
    def ndim(self) -> int:
        return len(self._node.shape)

    @property
    def size(self) -> int:
        return _prod(self._node.shape)

    @property
    def device(self) -> Device:
        return self._b.device

    def __repr__(self) -> str:
        return f"_FuseVar(dtype={self._node.dtype}, shape={self._node.shape})"

    def __bool__(self) -> builtins.bool:
        raise FuseError(
            "Data-dependent Python branching (`if`, `bool()`, `and`/`or`) is not supported inside "
            "@pahoe.fuse; use np.where instead."
        )

    def __len__(self) -> int:
        raise FuseError("len() is not supported on a @pahoe.fuse symbolic value")

    def __iter__(self):
        raise FuseError("Iteration/indexing is not supported inside @pahoe.fuse")

    def __getitem__(self, _key: Any) -> Any:
        raise FuseError("Indexing/fancy indexing is not supported inside @pahoe.fuse")

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise FuseError("Array conversion is not supported inside @pahoe.fuse")

    def __matmul__(self, other: Any) -> Any:
        raise FuseError("matmul is not supported inside @pahoe.fuse")

    def __rmatmul__(self, other: Any) -> Any:
        raise FuseError("matmul is not supported inside @pahoe.fuse")

    # Unary operators
    def __neg__(self) -> "_FuseVar":
        return self._b.unary("negative", self)

    def __pos__(self) -> "_FuseVar":
        return self._b.unary("positive", self)

    def __abs__(self) -> "_FuseVar":
        return self._b.unary("abs", self)

    def __invert__(self) -> "_FuseVar":
        return self._b.unary("bitwise_invert", self)

    # Binary operators
    def __add__(self, other: Any) -> "_FuseVar":
        return self._b.binary("add", self, other)

    def __radd__(self, other: Any) -> "_FuseVar":
        return self._b.binary("add", other, self)

    def __sub__(self, other: Any) -> "_FuseVar":
        return self._b.binary("subtract", self, other)

    def __rsub__(self, other: Any) -> "_FuseVar":
        return self._b.binary("subtract", other, self)

    def __mul__(self, other: Any) -> "_FuseVar":
        return self._b.binary("multiply", self, other)

    def __rmul__(self, other: Any) -> "_FuseVar":
        return self._b.binary("multiply", other, self)

    def __truediv__(self, other: Any) -> "_FuseVar":
        return self._b.binary("divide", self, other)

    def __rtruediv__(self, other: Any) -> "_FuseVar":
        return self._b.binary("divide", other, self)

    def __floordiv__(self, other: Any) -> "_FuseVar":
        return self._b.binary("floor_divide", self, other)

    def __rfloordiv__(self, other: Any) -> "_FuseVar":
        return self._b.binary("floor_divide", other, self)

    def __mod__(self, other: Any) -> "_FuseVar":
        return self._b.binary("remainder", self, other)

    def __rmod__(self, other: Any) -> "_FuseVar":
        return self._b.binary("remainder", other, self)

    def __pow__(self, other: Any) -> "_FuseVar":
        return self._b.binary("pow", self, other)

    def __rpow__(self, other: Any) -> "_FuseVar":
        return self._b.binary("pow", other, self)

    def __and__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_and", self, other)

    def __rand__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_and", other, self)

    def __or__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_or", self, other)

    def __ror__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_or", other, self)

    def __xor__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_xor", self, other)

    def __rxor__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_xor", other, self)

    def __lshift__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_left_shift", self, other)

    def __rlshift__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_left_shift", other, self)

    def __rshift__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_right_shift", self, other)

    def __rrshift__(self, other: Any) -> "_FuseVar":
        return self._b.binary("bitwise_right_shift", other, self)

    def __eq__(self, other: Any) -> "_FuseVar":  # type: ignore[override]
        return self._b.binary("equal", self, other)

    def __ne__(self, other: Any) -> "_FuseVar":  # type: ignore[override]
        return self._b.binary("not_equal", self, other)

    def __lt__(self, other: Any) -> "_FuseVar":
        return self._b.binary("less", self, other)

    def __le__(self, other: Any) -> "_FuseVar":
        return self._b.binary("less_equal", self, other)

    def __gt__(self, other: Any) -> "_FuseVar":
        return self._b.binary("greater", self, other)

    def __ge__(self, other: Any) -> "_FuseVar":
        return self._b.binary("greater_equal", self, other)

    def __round__(self, ndigits: Optional[int] = None) -> "_FuseVar":
        if ndigits not in (None, 0):
            raise FuseError("round(x, ndigits!=0) is not supported in @pahoe.fuse")
        return self._b.unary("round", self)

    # Array-like methods
    def astype(self, dtype: object) -> "_FuseVar":
        return self._b.cast(self, dtype)

    def copy(self) -> "_FuseVar":
        return self._b.unary("positive", self)

    def sum(self, axis: Optional[int] = None, keepdims: builtins.bool = False, dtype: Optional[object] = None) -> "_FuseVar":
        return self._b.reduce("sum", self, axis=axis, keepdims=keepdims, dtype=dtype)

    def mean(self, axis: Optional[int] = None, keepdims: builtins.bool = False, dtype: Optional[object] = None) -> "_FuseVar":
        return self._b.reduce("mean", self, axis=axis, keepdims=keepdims, dtype=dtype)

    def max(self, axis: Optional[int] = None, keepdims: builtins.bool = False) -> "_FuseVar":
        return self._b.reduce("max", self, axis=axis, keepdims=keepdims)

    def min(self, axis: Optional[int] = None, keepdims: builtins.bool = False) -> "_FuseVar":
        return self._b.reduce("min", self, axis=axis, keepdims=keepdims)

    def prod(self, axis: Optional[int] = None, keepdims: builtins.bool = False, dtype: Optional[object] = None) -> "_FuseVar":
        return self._b.reduce("prod", self, axis=axis, keepdims=keepdims, dtype=dtype)

    def any(self, axis: Optional[int] = None, keepdims: builtins.bool = False) -> "_FuseVar":
        return self._b.reduce("any", self, axis=axis, keepdims=keepdims)

    def all(self, axis: Optional[int] = None, keepdims: builtins.bool = False) -> "_FuseVar":
        return self._b.reduce("all", self, axis=axis, keepdims=keepdims)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        return self._b._dispatch_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(self, func: Any, types_: Any, args: Any, kwargs: Any) -> Any:
        return self._b._dispatch_array_function(func, types_, args, kwargs)


# ---------------------------------------------------------------------------
# NumPy ufunc / array-function dispatch on symbolic variables
# ---------------------------------------------------------------------------

def _dispatch_ufunc(self: _TraceBuilder, ufunc: Any, method: str, inputs: tuple, kwargs: dict) -> Any:
    name = getattr(ufunc, "__name__", str(ufunc))
    if method != "__call__":
        if method == "reduce":
            if len(inputs) != 1:
                raise FuseError(f"{name}.reduce requires one operand")
            kw = dict(kwargs)
            axis = kw.pop("axis", 0)
            dtype = kw.pop("dtype", None)
            keepdims = kw.pop("keepdims", False)
            out = kw.pop("out", None)
            initial = kw.pop("initial", None)
            where_arg = kw.pop("where", None)
            if kw:
                raise FuseError(f"Unsupported keyword arguments for {name}.reduce: {sorted(kw)}")
            if out is not None or initial is not None or where_arg is not None:
                raise FuseError(f"{name}.reduce out=/initial=/where= are not supported in @pahoe.fuse")
            reduction_map = {
                "add": "sum",
                "multiply": "prod",
                "maximum": "max",
                "minimum": "min",
                "logical_and": "all",
                "logical_or": "any",
            }
            rop = reduction_map.get(name)
            if rop is None:
                raise FuseError(f"Unsupported ufunc reduction {name!r} in @pahoe.fuse")
            if axis == 0 and rop in ("max", "min", "any", "all") and len(inputs[0].shape) == 1:
                axis = -1
            # np.maximum.reduce default axis=0 is equivalent to last axis for 1D; other axes unsupported.
            return self.reduce(rop, inputs[0], axis=axis, keepdims=builtins.bool(keepdims), dtype=dtype)
        raise FuseError(f"ufunc method {name}.{method} is not supported in @pahoe.fuse")

    if name in ("matmul",):
        raise FuseError("matmul is not supported inside @pahoe.fuse")
    if name in ("clip",):
        if len(inputs) < 2:
            raise FuseError("np.clip requires input and bounds")
        x = inputs[0]
        lo = inputs[1] if len(inputs) > 1 else kwargs.get("a_min", kwargs.get("min"))
        hi = inputs[2] if len(inputs) > 2 else kwargs.get("a_max", kwargs.get("max"))
        return self.clip(x, lo, hi)
    if kwargs:
        kw = dict(kwargs)
        kw.pop("out", None) if kw.get("out") is None else None
        if kw:
            raise FuseError(f"Unsupported keyword arguments for ufunc {name!r} in @pahoe.fuse: {sorted(kw)}")
    canonical = _UNARY_ALIASES.get(name)
    if canonical is not None and len(inputs) == 1:
        return self.unary(canonical, inputs[0])
    canonical = _BINARY_ALIASES.get(name)
    if canonical is not None and len(inputs) == 2:
        return self.binary(canonical, inputs[0], inputs[1])
    raise FuseError(f"Unsupported NumPy ufunc {name!r} in @pahoe.fuse")


def _parse_reduction_args(
    op: str, args: tuple, kwargs: dict
) -> tuple[Any, Optional[int], builtins.bool, Optional[object]]:
    kw = dict(kwargs)
    out = kw.pop("out", None)
    if out is not None:
        raise FuseError(f"out= is not supported for np.{op} inside @pahoe.fuse")
    if op in ("sum", "mean", "prod"):
        initial = kw.pop("initial", None)
        where_arg = kw.pop("where", None)
    else:
        initial = kw.pop("initial", None)
        where_arg = kw.pop("where", None)
    if initial is not None:
        raise FuseError(f"initial= is not supported for np.{op} inside @pahoe.fuse")
    if where_arg is not None and where_arg is not True:
        raise FuseError(f"where= is not supported for np.{op} inside @pahoe.fuse")
    if not args:
        raise FuseError(f"np.{op} requires an array argument")
    data = args[0]
    rest = list(args[1:])
    if op in ("sum", "mean", "prod"):
        # np.sum(a, axis=None, dtype=None, out=None, keepdims=<no value>)
        axis = rest.pop(0) if rest else kw.pop("axis", None)
        dtype = rest.pop(0) if rest else kw.pop("dtype", None)
        if rest:
            out_pos = rest.pop(0)
            if out_pos is not None:
                raise FuseError(f"out= is not supported for np.{op} inside @pahoe.fuse")
        keepdims = rest.pop(0) if rest else kw.pop("keepdims", False)
    elif op in ("any", "all"):
        # np.any(a, axis=None, out=None, keepdims=<no value>)
        axis = rest.pop(0) if rest else kw.pop("axis", None)
        dtype = None
        if rest:
            out_pos = rest.pop(0)
            if out_pos is not None:
                raise FuseError(f"out= is not supported for np.{op} inside @pahoe.fuse")
        keepdims = rest.pop(0) if rest else kw.pop("keepdims", False)
    else:
        # np.max(a, axis=None, out=None, keepdims=<no value>)
        axis = rest.pop(0) if rest else kw.pop("axis", None)
        dtype = None
        if rest:
            out_pos = rest.pop(0)
            if out_pos is not None:
                raise FuseError(f"out= is not supported for np.{op} inside @pahoe.fuse")
        keepdims = rest.pop(0) if rest else kw.pop("keepdims", False)
    if rest:
        raise FuseError(f"Too many positional arguments for np.{op} inside @pahoe.fuse")
    if kw:
        raise FuseError(f"Unsupported keyword arguments for np.{op} inside @pahoe.fuse: {sorted(kw)}")
    return data, axis, builtins.bool(keepdims), dtype


def _dispatch_array_function(self: _TraceBuilder, func: Any, types_: Any, args: tuple, kwargs: dict) -> Any:
    name = getattr(func, "__name__", str(func))
    if func is np.where or name == "where":
        if len(args) < 3:
            x = kwargs.get("x")
            y = kwargs.get("y")
            cond = args[0] if args else kwargs.get("condition")
            if x is None or y is None:
                raise FuseError("np.where(condition) without x/y is not supported in @pahoe.fuse")
            return self.where(cond, x, y)
        return self.where(args[0], args[1], args[2])
    if func is np.clip or name == "clip":
        if not args:
            raise FuseError("np.clip requires an input array")
        x = args[0]
        lo = args[1] if len(args) > 1 else kwargs.get("a_min", kwargs.get("min"))
        hi = args[2] if len(args) > 2 else kwargs.get("a_max", kwargs.get("max"))
        out = kwargs.get("out")
        if out is not None:
            raise FuseError("out= is not supported for np.clip inside @pahoe.fuse")
        extra = {k for k in kwargs if k not in ("a_min", "a_max", "min", "max", "out")}
        if extra:
            raise FuseError(f"Unsupported kwargs for np.clip inside @pahoe.fuse: {sorted(extra)}")
        return self.clip(x, lo, hi)
    reduction_name = {
        "sum": "sum",
        "mean": "mean",
        "max": "max",
        "amax": "max",
        "min": "min",
        "amin": "min",
        "prod": "prod",
        "any": "any",
        "all": "all",
    }.get(name)
    if reduction_name is not None:
        data, axis, keepdims, dtype = _parse_reduction_args(reduction_name, args, kwargs)
        return self.reduce(reduction_name, data, axis=axis, keepdims=keepdims, dtype=dtype)
    if name in ("round", "around"):
        if not args:
            raise FuseError(f"np.{name} requires an input array")
        decimals = args[1] if len(args) > 1 else kwargs.get("decimals", 0)
        if decimals not in (0, None):
            raise FuseError(f"np.{name} with decimals != 0 is not supported in @pahoe.fuse")
        return self.unary("round", args[0])
    if name in ("sort", "argsort", "lexsort", "matmul", "dot", "einsum", "fft", "ifft", "rfft", "irfft"):
        raise FuseError(f"np.{name} is not supported inside @pahoe.fuse; use it eagerly outside the fused function")
    raise FuseError(f"Unsupported NumPy function {name!r} inside @pahoe.fuse")


_TraceBuilder._dispatch_ufunc = _dispatch_ufunc  # type: ignore[attr-defined]
_TraceBuilder._dispatch_array_function = _dispatch_array_function  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Finalized trace plan and layout
# ---------------------------------------------------------------------------

@dataclass
class _TracePlan:
    nodes: Tuple[_Node, ...]
    order: Tuple[int, ...]
    root_ids: Tuple[int, ...]
    reduction: Optional[Dict[str, Any]]
    device: Device
    arg_specs: list[Mapping[str, Any]]
    out_shape: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.order_set = set(self.order)
        self.input_ids: list[int] = []
        self.scalar_ids: list[int] = []
        for nid in self.order:
            node = self.nodes[nid]
            if node.op == "input":
                self.input_ids.append(nid)
            elif node.op == "scalar":
                self.scalar_ids.append(nid)
        self.input_ids.sort(key=lambda nid: int(self.nodes[nid].attrs["arg_index"]))
        self.scalar_ids.sort(key=lambda nid: int(self.nodes[nid].attrs["arg_index"]))
        self.array_arg_indices = [int(self.nodes[nid].attrs["arg_index"]) for nid in self.input_ids]
        self.scalar_arg_indices = [int(self.nodes[nid].attrs["arg_index"]) for nid in self.scalar_ids]
        self.use_f64 = builtins.any(
            self.nodes[nid].dtype == float64
            or (self.nodes[nid].attrs.get("calc") == float64)
            for nid in self.order
            if self.nodes[nid].op not in ("input", "scalar", "const")
        ) or builtins.any(self.nodes[r].dtype == float64 for r in self.root_ids)
        if self.reduction is not None:
            self.out_shape = tuple(self.reduction["out_shape"])
            self.data_shape = tuple(self.reduction["data_shape"])
            self.input_masks = self._masks_for_shape(self.data_shape)
        else:
            self.out_shape = tuple(self.out_shape)
            self.data_shape = self.out_shape
            self.input_masks = self._masks_for_shape(self.out_shape)
        self.flat_mode = builtins.all(
            self.nodes[nid].shape == self.data_shape for nid in self.input_ids
        )
        if not self.flat_mode and len(self.data_shape) == 0:
            self.flat_mode = True
        self.out_dtypes = tuple(self.nodes[r].dtype for r in self.root_ids)
        self.output_shapes = [self.nodes[r].shape for r in self.root_ids]
        self.scalar_signature = tuple(
            (
                int(self.nodes[nid].attrs["arg_index"]),
                str(self.nodes[nid].attrs["scalar_kind"]),
                str(self.nodes[nid].attrs["type_key"]),
                self.nodes[nid].dtype.str,
            )
            for nid in self.scalar_ids
        )
        self.broadcast_signature = (
            self.flat_mode,
            len(self.data_shape),
            None if self.flat_mode else tuple(self.input_masks.get(nid) for nid in self.input_ids),
            tuple(self.nodes[nid].dtype.str for nid in self.input_ids),
            self.out_dtypes,
        )

    def _masks_for_shape(self, target: Tuple[int, ...]) -> dict[int, Tuple[builtins.bool, ...]]:
        d = len(target)
        out: dict[int, Tuple[builtins.bool, ...]] = {}
        for nid in self.input_ids:
            shp = self.nodes[nid].shape
            if len(shp) > d:
                raise FuseError(f"Input shape {shp} cannot broadcast to {target}")
            padded = (1,) * (d - len(shp)) + shp
            mask = []
            for pd, td in zip(padded, target):
                if pd != td and pd != 1:
                    raise FuseError(f"Input shape {shp} cannot broadcast to {target}")
                mask.append(pd == 1)
            out[nid] = tuple(mask)
        return out


# ---------------------------------------------------------------------------
# Push-constant layout
# ---------------------------------------------------------------------------

@dataclass
class _PushField:
    name: str
    kind: str  # "uint", "int", "float", "double"
    source: Tuple[Any, ...]


@dataclass
class _PushLayout:
    fields: Tuple[_PushField, ...]
    packer: struct.Struct
    scalar_fields: Dict[int, _PushField]  # scalar node id -> field
    scalar_arg_for_field: Dict[str, int]
    header_sources: Dict[str, Tuple[Any, ...]]
    max_push_bytes: int = _MAX_PUSH_BYTES

    def struct_source(self) -> str:
        lines = ["struct FusePC {"]
        for fld in self.fields:
            tname = fld.kind
            lines.append(f"    {tname} {fld.name};")
        lines.append("};")
        return "\n".join(lines)

    def field_name_by_scalar_node(self, nid: int) -> str:
        return self.scalar_fields[nid].name


def _make_push_layout(
    headers: Sequence[Tuple[str, Tuple[Any, ...]]],
    scalar_ids: Sequence[int],
    nodes: Sequence[_Node],
    *,
    use_f64: bool,
) -> _PushLayout:
    header_fields = [_PushField(name, "uint", src) for name, src in headers]
    s4: list[_PushField] = []
    s8: list[_PushField] = []
    scalar_fields: Dict[int, _PushField] = {}
    scalar_arg_for_field: Dict[str, int] = {}
    for nid in scalar_ids:
        node = nodes[nid]
        arg_idx = int(node.attrs["arg_index"])
        kind = str(node.attrs["scalar_kind"])
        name = f"s{arg_idx}"
        if kind == "float":
            if use_f64:
                fld = _PushField(name, "double", ("scalar", arg_idx))
                s8.append(fld)
            else:
                fld = _PushField(name, "float", ("scalar", arg_idx))
                s4.append(fld)
        else:
            fld = _PushField(name, "int", ("scalar", arg_idx))
            s4.append(fld)
        scalar_fields[nid] = fld
        scalar_arg_for_field[name] = arg_idx
    fields = list(header_fields) + s4
    if s8 and (len(fields) % 2) == 1:
        fields.append(_PushField("_fuse_pad", "uint", ("pad",)))
    fields.extend(s8)
    fmt_map = {"uint": "I", "int": "i", "float": "f", "double": "d"}
    fmt = "<" + "".join(fmt_map[f.kind] for f in fields)
    packer = struct.Struct(fmt)
    if packer.size > _MAX_PUSH_BYTES:
        raise FuseError(
            f"@pahoe.fuse push constants need {packer.size} bytes, exceeding the {_MAX_PUSH_BYTES}-byte "
            "limit; reduce the number of scalar arguments"
        )
    header_sources = {name: src for name, src in headers}
    return _PushLayout(
        fields=tuple(fields),
        packer=packer,
        scalar_fields=scalar_fields,
        scalar_arg_for_field=scalar_arg_for_field,
        header_sources=header_sources,
    )


# ---------------------------------------------------------------------------
# Code generation helpers
# ---------------------------------------------------------------------------

_UNARY_STRUCT_MAP = {
    "negative": "Neg",
    "abs": "Abs",
    "exp": "Exp",
    "log": "Log",
    "sqrt": "Sqrt",
    "sin": "Sin",
    "cos": "Cos",
    "tan": "Tan",
    "sinh": "Sinh",
    "cosh": "Cosh",
    "tanh": "Tanh",
    "asin": "Asin",
    "acos": "Acos",
    "atan": "Atan",
    "asinh": "Asinh",
    "acosh": "Acosh",
    "atanh": "Atanh",
    "square": "Square",
    "reciprocal": "Recip",
    "relu": "Relu",
    "sigmoid": "Sigmoid",
    "silu": "Silu",
    "gelu": "Gelu",
    "floor": "Floor",
    "ceil": "Ceil",
    "trunc": "Trunc",
    "round": "Round",
    "sign": "Sign",
    "exp2": "Exp2",
    "expm1": "Expm1",
    "log2": "Log2",
    "log10": "Log10",
    "log1p": "Log1p",
    "cbrt": "Cbrt",
}

_F32_DIRECT_UNARY = {"negative", "abs", "positive", "square"}
_F32_BINARY_STRUCT_MAP = {
    "divide": "Div",
    "pow": "Pow",
    "maximum": "Max",
    "minimum": "Min",
    "atan2": "Atan2",
    "hypot": "Hypot",
    "copysign": "Copysign",
    "fmax": "Fmax",
    "fmin": "Fmin",
    "logaddexp": "LogAddExp",
    "floor_divide": "FloorDiv",
    "remainder": "Remainder",
    "fmod": "Fmod",
    "nextafter": "NextAfter",
}
_F32_BINARY_DIRECT = {"add", "subtract", "multiply"}
_F64_UNARY_FUNCS = {
    "exp": "_f64_exp",
    "exp2": "_f64_exp2",
    "expm1": "_f64_expm1",
    "log": "_f64_log",
    "log1p": "_f64_log1p",
    "sinh": "_f64_sinh",
    "cosh": "_f64_cosh",
    "tanh": "_f64_tanh",
    "asin": "_f64_asin",
    "acos": "_f64_acos",
    "atan": "_f64_atan",
    "asinh": "_f64_asinh",
    "acosh": "_f64_acosh",
    "atanh": "_f64_atanh",
    "cbrt": "_f64_cbrt",
    "sigmoid": "_f64_sigmoid",
    "silu": "_f64_silu",
    "gelu": "_f64_gelu",
}


def _node_uses_f32_helpers(node: _Node) -> tuple[builtins.bool, builtins.bool]:
    """Return (needs_unary_block, needs_binary_block) for a node."""
    if node.op == "reduce":
        return False, False
    if node.op == "cast" or node.op in ("input", "scalar", "const"):
        return False, False
    if node.op == "where":
        return False, False
    if node.op == "clip":
        return False, False
    calc = node.attrs.get("calc", node.dtype)
    if calc != float32 and node.dtype != float32:
        return False, False
    if node.op in _UNARY_ALIASES.values():
        if node.op in _F32_DIRECT_UNARY or node.op in ("isnan", "isinf", "isfinite", "signbit", "logical_not", "bitwise_invert", "positive"):
            return False, False
        if node.op in _UNARY_STRUCT_MAP:
            return True, False
        return False, False
    if node.op in _F32_BINARY_STRUCT_MAP:
        return False, True
    return False, False


def _node_uses_f64_helpers(node: _Node) -> tuple[builtins.bool, builtins.bool]:
    if node.op == "reduce":
        return False, False
    calc = node.attrs.get("calc", node.dtype)
    if calc != float64 and node.dtype != float64:
        return False, False
    if node.op in _F64_UNARY_FUNCS or node.op in ("sin", "cos", "tan", "log2", "log10", "round"):
        return True, False
    if node.op in ("divide", "pow", "floor_divide", "remainder", "fmod", "atan2", "hypot", "copysign", "logaddexp", "nextafter"):
        return False, True
    return False, False


def _collect_helper_requirements(plan: _TracePlan) -> dict[str, builtins.bool]:
    req = {
        "f32_unary": False,
        "f32_binary": False,
        "f64_unary": False,
        "f64_binary": False,
        "f64": plan.use_f64,
        "clip_f32": False,
        "clip_f64": False,
        "clip_i32": False,
        "clip_bool": False,
        "int_math": False,
        "sum_add": False,
        "sum_pair": False,
    }
    for nid in plan.order:
        node = plan.nodes[nid]
        u32, b32 = _node_uses_f32_helpers(node)
        req["f32_unary"] |= u32
        req["f32_binary"] |= b32
        u64, b64 = _node_uses_f64_helpers(node)
        req["f64_unary"] |= u64
        req["f64_binary"] |= b64
        if node.op == "clip":
            if node.dtype == float32:
                req["clip_f32"] = True
            elif node.dtype == float64:
                req["clip_f64"] = True
            elif node.dtype == int32:
                req["clip_i32"] = True
            else:
                req["clip_bool"] = True
        if node.op in ("floor_divide", "remainder", "fmod", "pow") and node.attrs.get("calc") == int32:
            req["int_math"] = True
        if node.op in ("bitwise_left_shift", "bitwise_right_shift") and node.attrs.get("calc") in (int32, bool_):
            req["int_math"] = True
    if plan.reduction is not None:
        kind = plan.reduction["op"]
        acc_dt = _reduction_acc_dtype(plan.reduction)
        if kind in ("sum", "mean") and acc_dt == float32:
            req["sum_add"] = True
            req["sum_pair"] = True
        if kind == "max" and acc_dt == float64:
            req["f64"] = True
            req["f64_binary"] = True
        if kind == "min" and acc_dt == float64:
            req["f64"] = True
            req["f64_binary"] = True
        if plan.reduction["axis_mode"] == "full":
            data_shape = tuple(plan.reduction["data_shape"])
            n = _prod(data_shape)
            if n > _WORKGROUP_SIZE:
                req["sum_pair"] |= (kind in ("sum", "mean") and acc_dt == float32)
    return req


def _reduction_acc_dtype(reduction: Mapping[str, Any]) -> np.dtype:
    op = reduction["op"]
    out_dt = reduction["out_dtype"]
    if op == "mean":
        return float64 if out_dt == float64 else float32
    return out_dt


def _helper_prelude(req: Mapping[str, builtins.bool]) -> str:
    blocks = _helper_blocks()
    parts: list[str] = []
    if req["f32_unary"]:
        parts.append(blocks["f32_unary"])
    if req["f32_binary"]:
        parts.append(blocks["f32_binary"])
    if req["f64_unary"]:
        parts.append(blocks["f64_unary"])
    if req["f64_binary"]:
        parts.append(blocks["f64_binary"])
    if req["f64"]:
        parts.append(
            """
double fuse_qnan_f64() {
    return bit_cast<double>(uint64_t(0x7FF8000000000000ULL));
}
double fuse_inf_f64(bool neg) {
    return bit_cast<double>((neg ? 0x8000000000000000ULL : 0ULL) | 0x7FF0000000000000ULL);
}
double fuse_sqrt_f64(double x) {
    if (isnan(x) || x < 0.0lf) return fuse_qnan_f64();
    if (x == 0.0lf) return x;
    return sqrt(x);
}
double fuse_sign_f64(double x) {
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t mag = bits & 0x7FFFFFFFFFFFFFFFULL;
    uint64_t sign = bits & 0x8000000000000000ULL;
    if (mag > 0x7FF0000000000000ULL) return x;
    if (mag == 0ULL) return bit_cast<double>(uint64_t(0));
    return bit_cast<double>(sign | 0x3FF0000000000000ULL);
}
"""
        )
    if req["f64_unary"]:
        parts.append(
            """
double fuse_sin_f64(double x) {
    double s;
    double c;
    _f64_sincos(x, s, c);
    return s;
}
double fuse_cos_f64(double x) {
    double s;
    double c;
    _f64_sincos(x, s, c);
    return c;
}
double fuse_tan_f64(double x) {
    double s;
    double c;
    _f64_sincos(x, s, c);
    return s / c;
}
"""
        )
    if req["clip_f32"]:
        parts.append(
            """
float fuse_clip_f32(float x, float lo, float hi) {
    if (isnan(x)) return x;
    if (isnan(lo)) return lo;
    if (isnan(hi)) return hi;
    float y = x < lo ? lo : x;
    return y > hi ? hi : y;
}
"""
        )
    if req["clip_f64"]:
        parts.append(
            """
double fuse_clip_f64(double x, double lo, double hi) {
    if (isnan(x)) return x;
    if (isnan(lo)) return lo;
    if (isnan(hi)) return hi;
    double y = x < lo ? lo : x;
    return y > hi ? hi : y;
}
"""
        )
    if req["clip_i32"]:
        parts.append(
            """
int fuse_clip_i32(int x, int lo, int hi) {
    int y = x < lo ? lo : x;
    return y > hi ? hi : y;
}
"""
        )
    if req["clip_bool"]:
        parts.append(
            """
bool fuse_clip_bool(bool x, bool lo, bool hi) {
    bool y = x || lo;
    return y && hi;
}
"""
        )
    if req["int_math"]:
        parts.append(
            """
int fuse_i_floor_div(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return (-2147483647 - 1);
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
    return q;
}
int fuse_i_remainder(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int q = a / b;
    int r = a - q * b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
int fuse_i_fmod(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int q = a / b;
    return a - q * b;
}
int fuse_i_pow(int a, int b) {
    int p = 1;
    int base_v = a;
    uint e = (b > 0) ? uint(b) : 0u;
    while (e != 0u) {
        if ((e & 1u) != 0u) p *= base_v;
        e >>= 1u;
        if (e != 0u) base_v *= base_v;
    }
    return p;
}
int fuse_i_shl(int a, int b) {
    return (b < 0 || b >= 32) ? 0 : (a << b);
}
int fuse_i_shr(int a, int b) {
    return (b < 0 || b >= 32) ? ((a < 0) ? -1 : 0) : (a >> b);
}
"""
        )
    if req["sum_add"]:
        parts.append(
            """
void fuse_sum_add(inout float s, inout float c, float x) {
    if (!isfinite(x) || !isfinite(s)) {
        s = s + x;
        c = 0.0f;
        return;
    }
    float t = s + x;
    if (abs(s) >= abs(x)) c += (s - t) + x;
    else c += (x - t) + s;
    s = t;
}
"""
        )
    return "\n".join(parts)


def _type_name(dt: np.dtype) -> str:
    return _slang_dtype(dt)


def _binding_decls_and_io(
    input_specs: Sequence[Tuple[int, np.dtype]],
    output_specs: Sequence[Tuple[int, np.dtype]],
) -> tuple[list[str], Dict[str, str], Dict[int, str]]:
    """Generate binding declarations and load/store helper functions.

    input_specs: [(binding_index, dtype)] with names fuse_load_{binding}
    output_specs: [(binding_index, dtype)] with names fuse_store_{binding}
    """
    lines: list[str] = []
    load_names: Dict[str, str] = {}
    store_names: Dict[int, str] = {}
    for binding, dt in input_specs:
        var = f"fuse_buf_{binding}"
        lines.append(f"[[vk::binding({binding}, 0)]] ByteAddressBuffer {var};")
        fn = f"fuse_load_{binding}"
        load_names[str(binding)] = fn
        t = _type_name(dt)
        if dt == float64:
            lines.append(
                f"{t} {fn}(uint idx) {{ uint2 u = {var}.Load2(idx * 8u); "
                f"return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u)); }}"
            )
        elif dt == float32:
            lines.append(f"{t} {fn}(uint idx) {{ return asfloat({var}.Load(idx * 4u)); }}")
        elif dt == int32:
            lines.append(f"{t} {fn}(uint idx) {{ return asint({var}.Load(idx * 4u)); }}")
        else:
            lines.append(f"bool {fn}(uint idx) {{ return {var}.Load(idx * 4u) != 0u; }}")
    for binding, dt in output_specs:
        var = f"fuse_buf_{binding}"
        lines.append(f"[[vk::binding({binding}, 0)]] RWByteAddressBuffer {var};")
        fn = f"fuse_store_{binding}"
        store_names[binding] = fn
        t = _type_name(dt)
        if dt == float64:
            lines.append(
                f"void {fn}(uint idx, double v) {{ uint64_t bits = bit_cast<uint64_t>(v); "
                f"{var}.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u))); }}"
            )
        elif dt == float32:
            lines.append(f"void {fn}(uint idx, float v) {{ {var}.Store(idx * 4u, asuint(v)); }}")
        elif dt == int32:
            lines.append(f"void {fn}(uint idx, int v) {{ {var}.Store(idx * 4u, asuint(v)); }}")
        else:
            lines.append(f"void {fn}(uint idx, bool v) {{ {var}.Store(idx * 4u, v ? 1u : 0u); }}")
    return lines, load_names, store_names


def _input_index_expr(
    plan: _TracePlan,
    nid: int,
    index_expr: str,
    coords: Optional[Sequence[str]],
    *,
    prefix: str = "",
) -> str:
    if plan.flat_mode:
        return index_expr
    mask = plan.input_masks[nid]
    if builtins.all(mask):
        return "0u"
    if builtins.all(not m for m in mask):
        return index_expr
    d = len(mask)
    if coords is None or len(coords) != d:
        raise RuntimeError("Missing broadcast coordinate variables in fused kernel codegen")
    terms: list[str] = []
    for k in range(d):
        if mask[k]:
            continue
        # Stride = product of non-broadcast output dimensions after this axis.
        stride_factors = [f"pc.sh{j}" for j in range(k + 1, d) if not mask[j]]
        if not stride_factors:
            stride_expr = "1u"
        else:
            stride_expr = "(" + " * ".join(stride_factors) + ")"
        if stride_expr == "1u":
            terms.append(f"{coords[k]}")
        else:
            terms.append(f"({coords[k]} * {stride_expr})")
    if not terms:
        return "0u"
    return "(" + " + ".join(terms) + ")"


def _coords_lines(plan: _TracePlan, idx_expr: str, indent: str) -> list[str]:
    """Generate unraveled coordinates _c0.. for broadcast indexing from data shape dims."""
    d = len(plan.data_shape)
    if plan.flat_mode or d == 0:
        return []
    lines = [f"{indent}uint _fuse_rem = {idx_expr};"]
    for k in range(d - 1, 0, -1):
        lines.append(f"{indent}uint _fuse_c{k} = _fuse_rem % pc.sh{k};")
        lines.append(f"{indent}_fuse_rem /= pc.sh{k};")
    lines.append(f"{indent}uint _fuse_c0 = _fuse_rem;")
    return lines


def _coords_names(plan: _TracePlan) -> list[str]:
    d = len(plan.data_shape)
    return [f"_fuse_c{i}" for i in range(d)]


def _leaf_expr(
    plan: _TracePlan,
    nid: int,
    dst: np.dtype,
    layout: _PushLayout,
) -> str:
    node = plan.nodes[nid]
    if node.op == "scalar":
        fld = layout.scalar_fields[nid]
        return _scalar_from_storage(f"pc.{fld.name}", fld.kind, dst)
    if node.op == "const":
        return _literal_expr(node.attrs["value"], str(node.attrs["scalar_kind"]), dst)
    raise AssertionError(node.op)


def _operand_expr(
    plan: _TracePlan,
    nid: int,
    dst: np.dtype,
    layout: _PushLayout,
    var_map: Mapping[int, str],
) -> str:
    node = plan.nodes[nid]
    if node.op in ("scalar", "const"):
        return _leaf_expr(plan, nid, dst, layout)
    if node.op == "reduce":
        raise FuseError("Cannot consume reduction result in elementwise expression")
    return _cast_expr(var_map[nid], node.dtype, dst)


def _unary_expr(plan: _TracePlan, node: _Node, x: str, calc: np.dtype) -> str:
    op = node.op
    dt = node.dtype
    if op == "positive":
        return x
    if op in ("isnan", "isinf", "isfinite", "signbit", "logical_not", "bitwise_invert"):
        if op == "isnan":
            return f"isnan({x})" if calc in (float32, float64) else "false"
        if op == "isinf":
            return f"isinf({x})" if calc in (float32, float64) else "false"
        if op == "isfinite":
            return f"isfinite({x})" if calc in (float32, float64) else "true"
        if op == "signbit":
            if calc == float32:
                return f"((asuint({x}) >> 31u) != 0u)"
            if calc == float64:
                return f"((bit_cast<uint64_t>({x}) >> 63u) != 0ULL)"
            if calc == int32:
                return f"({x} < 0)"
            return "false"
        if op == "logical_not":
            if calc == float32:
                return f"({x} == 0.0f)"
            if calc == float64:
                return f"({x} == 0.0lf)"
            if calc == int32:
                return f"({x} == 0)"
            return f"(!{x})"
        # bitwise_invert
        if calc == int32:
            return f"(~{x})"
        if calc == bool_:
            return f"(!{x})"
        raise FuseError(f"bitwise_invert is not supported for dtype {calc}")
    if calc == float32:
        if op == "negative":
            return f"(-{x})"
        if op == "abs":
            return f"abs({x})"
        if op == "square":
            return f"({x} * {x})"
        struct_name = _UNARY_STRUCT_MAP.get(op)
        if struct_name is None:
            raise FuseError(f"Unsupported float32 unary operation {op!r}")
        return f"{struct_name}::apply({x}, 0u, 0.0f, 0.0f)"
    if dt == float64 or calc == float64:
        if op == "negative":
            return f"(-{x})"
        if op == "abs":
            return f"abs({x})"
        if op == "square":
            return f"({x} * {x})"
        if op == "reciprocal":
            return f"(1.0lf / {x})"
        if op == "sign":
            return f"fuse_sign_f64({x})"
        if op == "sqrt":
            return f"fuse_sqrt_f64({x})"
        if op == "sin":
            return f"fuse_sin_f64({x})"
        if op == "cos":
            return f"fuse_cos_f64({x})"
        if op == "tan":
            return f"fuse_tan_f64({x})"
        if op == "floor":
            return f"floor({x})"
        if op == "ceil":
            return f"ceil({x})"
        if op == "trunc":
            return f"trunc({x})"
        if op == "round":
            return f"_rint_even({x})"
        if op == "relu":
            return f"(isnan({x}) ? {x} : max({x}, 0.0lf))"
        if op == "log2":
            return f"(_f64_log({x}) * F64_U_INV_LN2)"
        if op == "log10":
            return f"(_f64_log({x}) * F64_U_INV_LN10)"
        fn = _F64_UNARY_FUNCS.get(op)
        if fn is None:
            raise FuseError(f"Unsupported float64 unary operation {op!r}")
        return f"{fn}({x})"
    if calc == int32 or dt == int32:
        if op == "negative":
            return f"(-{x})"
        if op == "abs":
            return f"(({x} < 0) ? -{x} : {x})"
        if op == "square":
            return f"({x} * {x})"
        if op == "relu":
            return f"max({x}, 0)"
        if op == "sign":
            return f"(({x} > 0) ? 1 : (({x} < 0) ? -1 : 0))"
        if op == "floor" or op == "ceil" or op == "trunc" or op == "round":
            return x
        raise FuseError(f"Unsupported int32 unary operation {op!r}")
    raise FuseError(f"Unsupported unary operation {op!r} for dtype {dt}")


def _binary_expr(plan: _TracePlan, node: _Node, a: str, b: str, calc: np.dtype) -> str:
    op = node.op
    out_dt = node.dtype
    if op in _COMPARE_OPS:
        sym = {
            "equal": "==",
            "not_equal": "!=",
            "less": "<",
            "less_equal": "<=",
            "greater": ">",
            "greater_equal": ">=",
        }[op]
        return f"({a} {sym} {b})"
    if op in _LOGICAL_OPS:
        if calc == float32:
            ta, tb = f"({a} != 0.0f)", f"({b} != 0.0f)"
        elif calc == float64:
            ta, tb = f"({a} != 0.0lf)", f"({b} != 0.0lf)"
        elif calc == int32:
            ta, tb = f"({a} != 0)", f"({b} != 0)"
        else:
            ta, tb = a, b
        if op == "logical_and":
            return f"({ta} && {tb})"
        if op == "logical_or":
            return f"({ta} || {tb})"
        return f"({ta} != {tb})"
    if op in _BITWISE_OPS:
        if calc == bool_:
            if op == "bitwise_and":
                return f"({a} && {b})"
            if op == "bitwise_or":
                return f"({a} || {b})"
            if op == "bitwise_xor":
                return f"({a} != {b})"
            return f"(fuse_i_shl({a} ? 1 : 0, {b} ? 1 : 0) != 0)" if op == "bitwise_left_shift" else f"(fuse_i_shr({a} ? 1 : 0, {b} ? 1 : 0) != 0)"
        if calc == int32:
            if op == "bitwise_and":
                return f"({a} & {b})"
            if op == "bitwise_or":
                return f"({a} | {b})"
            if op == "bitwise_xor":
                return f"({a} ^ {b})"
            if op == "bitwise_left_shift":
                return f"fuse_i_shl({a}, {b})"
            return f"fuse_i_shr({a}, {b})"
        raise FuseError(f"{op} is not supported for {calc}")
    if calc == float32:
        if out_dt == bool_:
            raise AssertionError(op)
        if op == "add":
            return f"({a} + {b})"
        if op == "subtract":
            return f"({a} - {b})"
        if op == "multiply":
            return f"({a} * {b})"
        struct_name = _F32_BINARY_STRUCT_MAP.get(op)
        if struct_name is None:
            raise FuseError(f"Unsupported float32 binary operation {op!r}")
        return f"{struct_name}::apply({a}, {b})"
    if calc == float64:
        if out_dt == bool_:
            raise AssertionError(op)
        if op == "add":
            return f"({a} + {b})"
        if op == "subtract":
            return f"({a} - {b})"
        if op == "multiply":
            return f"({a} * {b})"
        if op == "divide":
            return f"f64_div({a}, {b})"
        if op == "pow":
            return f"f64_pow({a}, {b})"
        if op == "maximum":
            return f"((isnan({a}) || isnan({b})) ? fuse_qnan_f64() : max({a}, {b}))"
        if op == "minimum":
            return f"((isnan({a}) || isnan({b})) ? fuse_qnan_f64() : min({a}, {b}))"
        if op == "floor_divide":
            return f"f64_floor_div({a}, {b})"
        if op == "remainder":
            return f"f64_remainder({a}, {b})"
        if op == "fmod":
            return f"f64_fmod({a}, {b})"
        if op == "atan2":
            return f"f64_atan2({a}, {b})"
        if op == "hypot":
            return f"f64_hypot({a}, {b})"
        if op == "copysign":
            return f"f64_copysign({a}, {b})"
        if op == "fmax":
            return f"(isnan({a}) ? {b} : (isnan({b}) ? {a} : max({a}, {b})))"
        if op == "fmin":
            return f"(isnan({a}) ? {b} : (isnan({b}) ? {a} : min({a}, {b})))"
        if op == "logaddexp":
            return f"f64_logaddexp({a}, {b})"
        if op == "nextafter":
            return f"f64_nextafter({a}, {b})"
        raise FuseError(f"Unsupported float64 binary operation {op!r}")
    if calc == int32:
        if out_dt == bool_:
            raise AssertionError(op)
        if op == "add":
            return f"({a} + {b})"
        if op == "subtract":
            return f"({a} - {b})"
        if op == "multiply":
            return f"({a} * {b})"
        if op == "floor_divide":
            return f"fuse_i_floor_div({a}, {b})"
        if op == "remainder":
            return f"fuse_i_remainder({a}, {b})"
        if op == "fmod":
            return f"fuse_i_fmod({a}, {b})"
        if op == "pow":
            return f"fuse_i_pow({a}, {b})"
        if op == "maximum" or op == "fmax":
            return f"max({a}, {b})"
        if op == "minimum" or op == "fmin":
            return f"min({a}, {b})"
        raise FuseError(f"Unsupported int32 binary operation {op!r}")
    if calc == bool_:
        if op == "maximum" or op == "fmax":
            return f"({a} || {b})"
        if op == "minimum" or op == "fmin":
            return f"({a} && {b})"
        raise FuseError(f"Unsupported bool binary operation {op!r}")
    raise FuseError(f"Unsupported binary operation {op!r} for calc dtype {calc}")


def _clip_expr(
    plan: _TracePlan,
    node: _Node,
    layout: _PushLayout,
    var_map: Mapping[int, str],
) -> str:
    xid, lo_id, hi_id = node.args
    calc = node.dtype
    x = _operand_expr(plan, xid, calc, layout, var_map)
    if calc == float32:
        lo = _operand_expr(plan, lo_id, calc, layout, var_map) if lo_id >= 0 else "asfloat(0xFF800000u)"
        hi = _operand_expr(plan, hi_id, calc, layout, var_map) if hi_id >= 0 else "asfloat(0x7F800000u)"
        return f"fuse_clip_f32({x}, {lo}, {hi})"
    if calc == float64:
        lo = _operand_expr(plan, lo_id, calc, layout, var_map) if lo_id >= 0 else "fuse_inf_f64(true)"
        hi = _operand_expr(plan, hi_id, calc, layout, var_map) if hi_id >= 0 else "fuse_inf_f64(false)"
        return f"fuse_clip_f64({x}, {lo}, {hi})"
    if calc == int32:
        lo = _operand_expr(plan, lo_id, calc, layout, var_map) if lo_id >= 0 else "(-2147483647 - 1)"
        hi = _operand_expr(plan, hi_id, calc, layout, var_map) if hi_id >= 0 else "2147483647"
        return f"fuse_clip_i32({x}, {lo}, {hi})"
    lo = _operand_expr(plan, lo_id, calc, layout, var_map) if lo_id >= 0 else "false"
    hi = _operand_expr(plan, hi_id, calc, layout, var_map) if hi_id >= 0 else "true"
    return f"fuse_clip_bool({x}, {lo}, {hi})"


def _emit_dag(
    plan: _TracePlan,
    deps: Iterable[int],
    layout: _PushLayout,
    input_bindings: Mapping[int, int],
    index_expr: str,
    coords: Optional[Sequence[str]],
    *,
    indent: str,
) -> tuple[list[str], Dict[int, str]]:
    dep_set = set(deps)
    var_map: Dict[int, str] = {}
    lines: list[str] = []
    for nid in plan.order:
        if nid not in dep_set:
            continue
        node = plan.nodes[nid]
        if node.op in ("scalar", "const", "reduce"):
            continue
        if node.op == "input":
            binding = input_bindings[nid]
            idx_expr = _input_index_expr(plan, nid, index_expr, coords)
            var = f"_f{nid}"
            var_map[nid] = var
            lines.append(f"{indent}{_type_name(node.dtype)} {var} = fuse_load_{binding}({idx_expr});")
            continue
        var = f"_f{nid}"
        if node.op == "cast":
            child = node.args[0]
            expr = _operand_expr(plan, child, node.dtype, layout, var_map)
        elif node.op == "where":
            cid, xid, yid = node.args
            cond = _operand_expr(plan, cid, bool_, layout, var_map)
            x = _operand_expr(plan, xid, node.dtype, layout, var_map)
            y = _operand_expr(plan, yid, node.dtype, layout, var_map)
            expr = f"({cond} ? {x} : {y})"
        elif node.op == "clip":
            expr = _clip_expr(plan, node, layout, var_map)
        elif node.attrs.get("kind") == "unary":
            calc = node.attrs["calc"]
            x = _operand_expr(plan, node.args[0], calc, layout, var_map)
            expr = _unary_expr(plan, node, x, calc)
        elif node.attrs.get("kind") == "binary":
            calc = node.attrs["calc"]
            a = _operand_expr(plan, node.args[0], calc, layout, var_map)
            b = _operand_expr(plan, node.args[1], calc, layout, var_map)
            expr = _binary_expr(plan, node, a, b, calc)
        else:
            raise FuseError(f"Unsupported IR node {node.op!r}")
        var_map[nid] = var
        lines.append(f"{indent}{_type_name(node.dtype)} {var} = {expr};")
    return lines, var_map


# ---------------------------------------------------------------------------
# Kernel plan / source generation
# ---------------------------------------------------------------------------

@dataclass
class _KernelPlan:
    role: str
    source: str
    entry: str
    num_buffers: int
    push_layout: _PushLayout
    partial_dtype: Optional[np.dtype] = None
    partial_pair: builtins.bool = False
    partials_count_expr: Optional[int] = None


def _assemble_source(parts: Sequence[str]) -> str:
    return "\n\n".join(p.strip() for p in parts if p and p.strip()) + "\n"


def _generate_elementwise_kernel(plan: _TracePlan, *, req: Mapping[str, builtins.bool], inspect: bool = False) -> _KernelPlan:
    headers: list[Tuple[str, Tuple[Any, ...]]] = [("n", ("n",))]
    if not plan.flat_mode:
        for d in range(len(plan.data_shape)):
            headers.append((f"sh{d}", ("shape", d)))
    layout = _make_push_layout(headers, plan.scalar_ids, plan.nodes, use_f64=plan.use_f64)
    n_inputs = len(plan.input_ids)
    input_specs = [(i, plan.nodes[nid].dtype) for i, nid in enumerate(plan.input_ids)]
    output_specs = [(n_inputs + j, dt) for j, dt in enumerate(plan.out_dtypes)]
    io_lines, load_names, store_names = _binding_decls_and_io(input_specs, output_specs)
    del load_names
    input_bindings = {nid: i for i, nid in enumerate(plan.input_ids)}
    deps = [nid for nid in plan.order]
    parts: list[str] = []
    parts.append(_helper_prelude(req))
    parts.extend(io_lines)
    parts.append("[[vk::push_constant]]\nConstantBuffer<FusePC> pc;")
    # Place push struct before constant buffer declaration.
    pc_struct = layout.struct_source()
    parts.insert(len(parts) - 1, pc_struct)
    body: list[str] = [
        '[shader("compute")] [numthreads(256, 1, 1)]',
        "void fuse_main(uint3 tid : SV_DispatchThreadID) {",
        "    uint _fuse_i = tid.x;",
        "    if (_fuse_i >= pc.n) return;",
    ]
    coords = _coords_names(plan) if not plan.flat_mode else None
    if not plan.flat_mode:
        body.extend(_coords_lines(plan, "_fuse_i", "    "))
    dag_lines, var_map = _emit_dag(
        plan,
        deps,
        layout,
        input_bindings,
        "_fuse_i",
        coords,
        indent="    ",
    )
    body.extend(dag_lines)
    for j, root in enumerate(plan.root_ids):
        binding = n_inputs + j
        expr = _operand_expr(plan, root, plan.out_dtypes[j], layout, var_map)
        body.append(f"    fuse_store_{binding}(_fuse_i, {expr});")
    body.append("}")
    parts.append("\n".join(body))
    source = _assemble_source(parts)
    return _KernelPlan(
        role="elementwise",
        source=source,
        entry="fuse_main",
        num_buffers=n_inputs + len(plan.root_ids),
        push_layout=layout,
    )


def _reduction_identity_expr(reduction: Mapping[str, Any], acc_dt: np.dtype) -> str:
    op = reduction["op"]
    if op in ("sum", "mean"):
        if acc_dt == float32:
            return "0.0f"
        if acc_dt == float64:
            return "0.0lf"
        return "0"
    if op == "prod":
        if acc_dt == bool_:
            return "true"
        if acc_dt == float32:
            return "1.0f"
        if acc_dt == float64:
            return "1.0lf"
        return "1"
    if op == "max":
        if acc_dt == float32:
            return "asfloat(0xFF800000u)"
        if acc_dt == float64:
            return "fuse_inf_f64(true)"
        if acc_dt == bool_:
            return "false"
        return "(-2147483647 - 1)"
    if op == "min":
        if acc_dt == float32:
            return "asfloat(0x7F800000u)"
        if acc_dt == float64:
            return "fuse_inf_f64(false)"
        if acc_dt == bool_:
            return "true"
        return "2147483647"
    if op == "any":
        return "false"
    if op == "all":
        return "true"
    raise AssertionError(op)


def _reduction_accumulate_lines(
    reduction: Mapping[str, Any],
    acc_dt: np.dtype,
    data_expr: str,
    *,
    indent: str,
    acc_name: str = "_fuse_acc",
    comp_name: str = "_fuse_comp",
) -> list[str]:
    op = reduction["op"]
    compensated = op in ("sum", "mean") and acc_dt == float32
    if compensated:
        return [f"{indent}fuse_sum_add({acc_name}, {comp_name}, {data_expr});"]
    if op in ("sum", "mean"):
        return [f"{indent}{acc_name} = {acc_name} + {data_expr};"]
    if op == "prod":
        if acc_dt == bool_:
            return [f"{indent}{acc_name} = {acc_name} && {data_expr};"]
        return [f"{indent}{acc_name} = {acc_name} * {data_expr};"]
    if op == "max":
        if acc_dt in (float32, float64):
            return [
                f"{indent}{acc_name} = (isnan({acc_name}) || isnan({data_expr})) ? "
                + ("asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()")
                + f" : max({acc_name}, {data_expr});"
            ]
        if acc_dt == bool_:
            return [f"{indent}{acc_name} = {acc_name} || {data_expr};"]
        return [f"{indent}{acc_name} = max({acc_name}, {data_expr});"]
    if op == "min":
        if acc_dt in (float32, float64):
            return [
                f"{indent}{acc_name} = (isnan({acc_name}) || isnan({data_expr})) ? "
                + ("asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()")
                + f" : min({acc_name}, {data_expr});"
            ]
        if acc_dt == bool_:
            return [f"{indent}{acc_name} = {acc_name} && {data_expr};"]
        return [f"{indent}{acc_name} = min({acc_name}, {data_expr});"]
    if op == "any":
        return [f"{indent}{acc_name} = {acc_name} || ({data_expr});"]
    if op == "all":
        return [f"{indent}{acc_name} = {acc_name} && ({data_expr});"]
    raise AssertionError(op)


def _reduction_finalize_expr(reduction: Mapping[str, Any], acc_dt: np.dtype, total_s: str, total_c: str) -> str:
    op = reduction["op"]
    compensated = op in ("sum", "mean") and acc_dt == float32
    value = f"({total_s} + {total_c})" if compensated else total_s
    if op == "mean":
        if acc_dt == float32:
            return f"({value} / float(_fuse_reduce_len))"
        return f"({value} / double(_fuse_reduce_len))"
    if op == "any" or op == "all":
        return total_s
    return value


def _groupshared_type(acc_dt: np.dtype) -> str:
    if acc_dt == float32:
        return "float"
    if acc_dt == float64:
        return "double"
    if acc_dt == int32:
        return "int"
    return "int"


def _reduce_reduce_workgroup_lines(
    reduction: Mapping[str, Any],
    acc_dt: np.dtype,
    *,
    prefix: str = "_fuse",
) -> list[str]:
    """Emit groupshared reduction of per-thread _fuse_acc/_fuse_comp into _fuse_total_s/_c."""
    op = reduction["op"]
    compensated = op in ("sum", "mean") and acc_dt == float32
    st = _groupshared_type(acc_dt)
    total_ty = "bool" if op == "any" or op == "all" else st
    lines: list[str] = []
    # Names are unique per kernel, so plain identifiers are fine.
    lines.append(f"groupshared {st} _fuse_sh_s[256];")
    if compensated:
        lines.append("groupshared float _fuse_sh_c[256];")
    lines.append("    _fuse_sh_s[_fuse_lid] = _fuse_acc;")
    if compensated:
        lines.append("    _fuse_sh_c[_fuse_lid] = _fuse_comp;")
    lines.append("    GroupMemoryBarrierWithGroupSync();")
    lines.append(f"    {total_ty} _fuse_total_s = {_reduction_identity_expr(reduction, acc_dt)};")
    if compensated:
        lines.append("    float _fuse_total_c = 0.0f;")
    lines.append("    if (_fuse_lid == 0u) {")
    for t in range(256):
        if compensated:
            lines.append(f"        fuse_sum_add(_fuse_total_s, _fuse_total_c, _fuse_sh_s[{t}]);")
            lines.append(f"        fuse_sum_add(_fuse_total_s, _fuse_total_c, _fuse_sh_c[{t}]);")
        else:
            val = f"_fuse_sh_s[{t}]"
            if op == "any":
                lines.append(f"        _fuse_total_s = _fuse_total_s || ({val} != 0);")
            elif op == "all":
                lines.append(f"        _fuse_total_s = _fuse_total_s && ({val} != 0);")
            elif op == "max":
                if acc_dt in (float32, float64):
                    qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                    lines.append(
                        f"        _fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : max(_fuse_total_s, {val});"
                    )
                elif acc_dt == bool_:
                    lines.append(f"        _fuse_total_s = _fuse_total_s || {val};")
                else:
                    lines.append(f"        _fuse_total_s = max(_fuse_total_s, {val});")
            elif op == "min":
                if acc_dt in (float32, float64):
                    qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                    lines.append(
                        f"        _fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : min(_fuse_total_s, {val});"
                    )
                elif acc_dt == bool_:
                    lines.append(f"        _fuse_total_s = _fuse_total_s && {val};")
                else:
                    lines.append(f"        _fuse_total_s = min(_fuse_total_s, {val});")
            elif op == "prod":
                if acc_dt == bool_:
                    lines.append(f"        _fuse_total_s = _fuse_total_s && {val};")
                else:
                    lines.append(f"        _fuse_total_s = _fuse_total_s * {val};")
            else:
                lines.append(f"        _fuse_total_s = _fuse_total_s + {val};")
    lines.append("    }")
    return lines


def _emit_data_value(
    plan: _TracePlan,
    layout: _PushLayout,
    input_bindings: Mapping[int, int],
    index_expr: str,
    coords: Optional[Sequence[str]],
    acc_dt: np.dtype,
    *,
    indent: str,
) -> tuple[list[str], str]:
    data_id = plan.reduction["data_id"]  # type: ignore[index]
    lines, var_map = _emit_dag(
        plan,
        plan.order,
        layout,
        input_bindings,
        index_expr,
        coords,
        indent=indent,
    )
    data_expr = _operand_expr(plan, data_id, acc_dt, layout, var_map)
    return lines, data_expr


def _generate_reduce_single_kernel(plan: _TracePlan, *, req: Mapping[str, builtins.bool]) -> _KernelPlan:
    reduction = plan.reduction
    assert reduction is not None
    headers: list[Tuple[str, Tuple[Any, ...]]] = [
        ("outer", ("outer",)),
        ("reduce_len", ("reduce_len",)),
    ]
    if not plan.flat_mode:
        for d in range(len(plan.data_shape)):
            headers.append((f"sh{d}", ("shape", d)))
    layout = _make_push_layout(headers, plan.scalar_ids, plan.nodes, use_f64=plan.use_f64)
    n_inputs = len(plan.input_ids)
    input_specs = [(i, plan.nodes[nid].dtype) for i, nid in enumerate(plan.input_ids)]
    out_dt = reduction["out_dtype"]
    output_specs = [(n_inputs, out_dt)]
    io_lines, _load_names, _store_names = _binding_decls_and_io(input_specs, output_specs)
    input_bindings = {nid: i for i, nid in enumerate(plan.input_ids)}
    acc_dt = _reduction_acc_dtype(reduction)
    compensated = reduction["op"] in ("sum", "mean") and acc_dt == float32
    st = _groupshared_type(acc_dt)
    is_bool_acc = reduction["op"] in ("any", "all")
    acc_ty = "bool" if is_bool_acc else st
    # groupshared declarations must be at module scope, not inside the function.
    shared_decl: list[str] = [f"groupshared {st} _fuse_sh_s[256];"]
    if compensated:
        shared_decl.append("groupshared float _fuse_sh_c[256];")
    coords = _coords_names(plan) if not plan.flat_mode else None
    body: list[str] = [
        '[shader("compute")] [numthreads(256, 1, 1)]',
        "void fuse_main(uint3 gid : SV_GroupID, uint3 lid3 : SV_GroupThreadID) {",
        "    uint _fuse_lid = lid3.x;",
        "    uint _fuse_outer = gid.x;",
        "    uint _fuse_reduce_len = pc.reduce_len;",
        f"    {acc_ty} _fuse_acc = {_reduction_identity_expr(reduction, acc_dt)};",
    ]
    if compensated:
        body.append("    float _fuse_comp = 0.0f;")
    body.append("    for (uint _fuse_r = _fuse_lid; _fuse_r < _fuse_reduce_len; _fuse_r += 256u) {")
    body.append("        uint _fuse_idx = _fuse_outer * _fuse_reduce_len + _fuse_r;")
    if not plan.flat_mode:
        body.extend(_coords_lines(plan, "_fuse_idx", "        "))
    dag_lines, data_expr = _emit_data_value(
        plan,
        layout,
        input_bindings,
        "_fuse_idx",
        coords,
        acc_dt,
        indent="        ",
    )
    body.extend(dag_lines)
    body.extend(_reduction_accumulate_lines(reduction, acc_dt, data_expr, indent="        "))
    body.append("    }")
    # Cross-thread reduction: use groupshared without re-declaring inside body.
    if is_bool_acc:
        body.append("    _fuse_sh_s[_fuse_lid] = _fuse_acc ? 1 : 0;")
    else:
        body.append("    _fuse_sh_s[_fuse_lid] = _fuse_acc;")
    if compensated:
        body.append("    _fuse_sh_c[_fuse_lid] = _fuse_comp;")
    body.append("    GroupMemoryBarrierWithGroupSync();")
    total_ty = "bool" if reduction["op"] in ("any", "all") else st
    body.append(f"    {total_ty} _fuse_total_s = {_reduction_identity_expr(reduction, acc_dt)};")
    if compensated:
        body.append("    float _fuse_total_c = 0.0f;")
    body.append("    if (_fuse_lid == 0u) {")
    body.extend(_reduce_workgroup_loop_lines(reduction, acc_dt, indent="        "))
    final_expr = _reduction_finalize_expr(reduction, acc_dt, "_fuse_total_s", "_fuse_total_c")
    if out_dt != acc_dt:
        final_expr = _cast_expr(final_expr, acc_dt, out_dt)
    body.append(f"        fuse_store_{n_inputs}(_fuse_outer, {final_expr});")
    body.append("    }")
    body.append("}")
    parts: list[str] = [_helper_prelude(req)]
    parts.extend(io_lines)
    parts.extend(shared_decl)
    parts.append(layout.struct_source())
    parts.append("[[vk::push_constant]]\nConstantBuffer<FusePC> pc;")
    parts.append("\n".join(body))
    return _KernelPlan(
        role="reduce_single",
        source=_assemble_source(parts),
        entry="fuse_main",
        num_buffers=n_inputs + 1,
        push_layout=layout,
    )


def _reduce_workgroup_loop_lines(
    reduction: Mapping[str, Any], acc_dt: np.dtype, *, indent: str
) -> list[str]:
    op = reduction["op"]
    compensated = op in ("sum", "mean") and acc_dt == float32
    lines: list[str] = []
    for t in range(256):
        val = f"_fuse_sh_s[{t}]"
        if compensated:
            lines.append(f"{indent}fuse_sum_add(_fuse_total_s, _fuse_total_c, {val});")
            lines.append(f"{indent}fuse_sum_add(_fuse_total_s, _fuse_total_c, _fuse_sh_c[{t}]);")
        elif op == "any":
            lines.append(f"{indent}_fuse_total_s = _fuse_total_s || ({val} != 0);")
        elif op == "all":
            lines.append(f"{indent}_fuse_total_s = _fuse_total_s && ({val} != 0);")
        elif op == "max":
            if acc_dt in (float32, float64):
                qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                lines.append(
                    f"{indent}_fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : max(_fuse_total_s, {val});"
                )
            elif acc_dt == bool_:
                lines.append(f"{indent}_fuse_total_s = _fuse_total_s || {val};")
            else:
                lines.append(f"{indent}_fuse_total_s = max(_fuse_total_s, {val});")
        elif op == "min":
            if acc_dt in (float32, float64):
                qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                lines.append(
                    f"{indent}_fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : min(_fuse_total_s, {val});"
                )
            elif acc_dt == bool_:
                lines.append(f"{indent}_fuse_total_s = _fuse_total_s && {val};")
            else:
                lines.append(f"{indent}_fuse_total_s = min(_fuse_total_s, {val});")
        elif op == "prod":
            if acc_dt == bool_:
                lines.append(f"{indent}_fuse_total_s = _fuse_total_s && {val};")
            else:
                lines.append(f"{indent}_fuse_total_s = _fuse_total_s * {val};")
        else:
            lines.append(f"{indent}_fuse_total_s = _fuse_total_s + {val};")
    return lines


def _partial_dtype_for_reduction(reduction: Mapping[str, Any]) -> tuple[np.dtype, builtins.bool]:
    acc_dt = _reduction_acc_dtype(reduction)
    if reduction["op"] in ("sum", "mean") and acc_dt == float32:
        return float32, True
    return acc_dt, False


def _generate_reduce_stage1_kernel(plan: _TracePlan, *, req: Mapping[str, builtins.bool], partials: int) -> _KernelPlan:
    reduction = plan.reduction
    assert reduction is not None
    headers: list[Tuple[str, Tuple[Any, ...]]] = [
        ("partials", ("partials",)),
        ("n", ("n",)),
    ]
    if not plan.flat_mode:
        for d in range(len(plan.data_shape)):
            headers.append((f"sh{d}", ("shape", d)))
    layout = _make_push_layout(headers, plan.scalar_ids, plan.nodes, use_f64=plan.use_f64)
    n_inputs = len(plan.input_ids)
    input_specs = [(i, plan.nodes[nid].dtype) for i, nid in enumerate(plan.input_ids)]
    partial_dt, pair = _partial_dtype_for_reduction(reduction)
    output_specs = [(n_inputs, partial_dt)]
    io_lines, _load_names, _store_names = _binding_decls_and_io(input_specs, output_specs)
    input_bindings = {nid: i for i, nid in enumerate(plan.input_ids)}
    acc_dt = _reduction_acc_dtype(reduction)
    compensated = reduction["op"] in ("sum", "mean") and acc_dt == float32
    st = _groupshared_type(acc_dt)
    is_bool_acc = reduction["op"] in ("any", "all")
    acc_ty = "bool" if is_bool_acc else st
    shared_decl: list[str] = [f"groupshared {st} _fuse_sh_s[256];"]
    if compensated:
        shared_decl.append("groupshared float _fuse_sh_c[256];")
    coords = _coords_names(plan) if not plan.flat_mode else None
    body: list[str] = [
        '[shader("compute")] [numthreads(256, 1, 1)]',
        "void fuse_main(uint3 gid : SV_GroupID, uint3 lid3 : SV_GroupThreadID) {",
        "    uint _fuse_lid = lid3.x;",
        "    uint _fuse_n = pc.n;",
        f"    {acc_ty} _fuse_acc = {_reduction_identity_expr(reduction, acc_dt)};",
    ]
    if compensated:
        body.append("    float _fuse_comp = 0.0f;")
    body.append("    for (uint _fuse_i = gid.x * 256u + _fuse_lid; _fuse_i < _fuse_n; _fuse_i += pc.partials * 256u) {")
    if not plan.flat_mode:
        body.extend(_coords_lines(plan, "_fuse_i", "        "))
    dag_lines, data_expr = _emit_data_value(
        plan,
        layout,
        input_bindings,
        "_fuse_i",
        coords,
        acc_dt,
        indent="        ",
    )
    body.extend(dag_lines)
    body.extend(_reduction_accumulate_lines(reduction, acc_dt, data_expr, indent="        "))
    body.append("    }")
    if is_bool_acc:
        body.append("    _fuse_sh_s[_fuse_lid] = _fuse_acc ? 1 : 0;")
    else:
        body.append("    _fuse_sh_s[_fuse_lid] = _fuse_acc;")
    if compensated:
        body.append("    _fuse_sh_c[_fuse_lid] = _fuse_comp;")
    body.append("    GroupMemoryBarrierWithGroupSync();")
    total_ty = "bool" if reduction["op"] in ("any", "all") else st
    body.append(f"    {total_ty} _fuse_total_s = {_reduction_identity_expr(reduction, acc_dt)};")
    if compensated:
        body.append("    float _fuse_total_c = 0.0f;")
    body.append("    if (_fuse_lid == 0u) {")
    body.extend(_reduce_workgroup_loop_lines(reduction, acc_dt, indent="        "))
    if pair:
        body.append(f"        fuse_store_{n_inputs}(gid.x * 2u, _fuse_total_s);")
        body.append(f"        fuse_store_{n_inputs}(gid.x * 2u + 1u, _fuse_total_c);")
    else:
        val = "_fuse_total_s"
        if partial_dt != acc_dt:
            val = _cast_expr(val, acc_dt, partial_dt)
        elif partial_dt == bool_:
            val = "(_fuse_total_s != 0)"
        body.append(f"        fuse_store_{n_inputs}(gid.x, {val});")
    body.append("    }")
    body.append("}")
    parts: list[str] = [_helper_prelude(req)]
    parts.extend(io_lines)
    parts.extend(shared_decl)
    parts.append(layout.struct_source())
    parts.append("[[vk::push_constant]]\nConstantBuffer<FusePC> pc;")
    parts.append("\n".join(body))
    return _KernelPlan(
        role="reduce_stage1",
        source=_assemble_source(parts),
        entry="fuse_main",
        num_buffers=n_inputs + 1,
        push_layout=layout,
        partial_dtype=partial_dt,
        partial_pair=pair,
        partials_count_expr=partials,
    )


def _generate_reduce_stage2_kernel(
    plan: _TracePlan, *, req: Mapping[str, builtins.bool], partials: int
) -> _KernelPlan:
    reduction = plan.reduction
    assert reduction is not None
    layout = _make_push_layout(
        [("partials", ("partials",)), ("reduce_len", ("reduce_len",))],
        [],
        plan.nodes,
        use_f64=plan.use_f64,
    )
    acc_dt = _reduction_acc_dtype(reduction)
    out_dt = reduction["out_dtype"]
    partial_dt, pair = _partial_dtype_for_reduction(reduction)
    input_specs = [(0, partial_dt)]
    output_specs = [(1, out_dt)]
    io_lines, _ln, _sn = _binding_decls_and_io(input_specs, output_specs)
    st = _groupshared_type(acc_dt)
    total_ty = "bool" if reduction["op"] in ("any", "all") else st
    compensated = reduction["op"] in ("sum", "mean") and acc_dt == float32
    body: list[str] = [
        '[shader("compute")] [numthreads(256, 1, 1)]',
        "void fuse_main(uint3 tid : SV_DispatchThreadID) {",
        "    if (tid.x != 0u) return;",
        "    uint _fuse_reduce_len = pc.reduce_len;",
        f"    {total_ty} _fuse_total_s = {_reduction_identity_expr(reduction, acc_dt)};",
    ]
    if compensated:
        body.append("    float _fuse_total_c = 0.0f;")
    body.append("    for (uint _fuse_t = 0u; _fuse_t < pc.partials; _fuse_t += 1u) {")
    if pair:
        body.append("        float _fuse_ps = asfloat(fuse_buf_0.Load((_fuse_t * 2u) * 4u));")
        body.append("        float _fuse_pc = asfloat(fuse_buf_0.Load((_fuse_t * 2u + 1u) * 4u));")
        body.append("        fuse_sum_add(_fuse_total_s, _fuse_total_c, _fuse_ps);")
        body.append("        fuse_sum_add(_fuse_total_s, _fuse_total_c, _fuse_pc);")
    else:
        val = "fuse_load_0(_fuse_t)"
        op = reduction["op"]
        if op in ("sum", "mean"):
            body.append(f"        _fuse_total_s = _fuse_total_s + {val};")
        elif op == "prod":
            if acc_dt == bool_:
                body.append(f"        _fuse_total_s = _fuse_total_s && {val};")
            else:
                body.append(f"        _fuse_total_s = _fuse_total_s * {val};")
        elif op == "max":
            if acc_dt in (float32, float64):
                qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                body.append(
                    f"        _fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : max(_fuse_total_s, {val});"
                )
            elif acc_dt == bool_:
                body.append(f"        _fuse_total_s = _fuse_total_s || {val};")
            else:
                body.append(f"        _fuse_total_s = max(_fuse_total_s, {val});")
        elif op == "min":
            if acc_dt in (float32, float64):
                qnan = "asfloat(0x7FC00000u)" if acc_dt == float32 else "fuse_qnan_f64()"
                body.append(
                    f"        _fuse_total_s = (isnan(_fuse_total_s) || isnan({val})) ? {qnan} : min(_fuse_total_s, {val});"
                )
            elif acc_dt == bool_:
                body.append(f"        _fuse_total_s = _fuse_total_s && {val};")
            else:
                body.append(f"        _fuse_total_s = min(_fuse_total_s, {val});")
        elif op == "any":
            body.append(f"        _fuse_total_s = _fuse_total_s || ({val} != 0);")
        elif op == "all":
            body.append(f"        _fuse_total_s = _fuse_total_s && ({val} != 0);")
    body.append("    }")
    total_s = "_fuse_total_s"
    total_c = "_fuse_total_c" if compensated else "0.0f"
    final_expr = _reduction_finalize_expr(reduction, acc_dt, total_s, total_c)
    if out_dt != acc_dt:
        final_expr = _cast_expr(final_expr, acc_dt, out_dt)
    body.append(f"    fuse_store_1(0u, {final_expr});")
    body.append("}")
    parts: list[str] = [_helper_prelude(req)]
    parts.extend(io_lines)
    parts.append(layout.struct_source())
    parts.append("[[vk::push_constant]]\nConstantBuffer<FusePC> pc;")
    parts.append("\n".join(body))
    return _KernelPlan(
        role="reduce_stage2",
        source=_assemble_source(parts),
        entry="fuse_main",
        num_buffers=2,
        push_layout=layout,
        partial_dtype=partial_dt,
        partial_pair=pair,
        partials_count_expr=partials,
    )


def _choose_partials(n: int) -> int:
    # ~1K elements per workgroup; stage2 loops at most 256 partials.
    return builtins.max(1, builtins.min(256, (n + 1023) // 1024))


def _build_kernel_plans(plan: _TracePlan) -> list[_KernelPlan]:
    req = _collect_helper_requirements(plan)
    if plan.reduction is None:
        plans = [_generate_elementwise_kernel(plan, req=req)]
    else:
        reduction = plan.reduction
        axis_mode = reduction["axis_mode"]
        data_shape = tuple(reduction["data_shape"])
        n = _prod(data_shape)
        if axis_mode == "full" and n > _WORKGROUP_SIZE:
            partials = _choose_partials(n)
            plans = [
                _generate_reduce_stage1_kernel(plan, req=req, partials=partials),
                _generate_reduce_stage2_kernel(plan, req=req, partials=partials),
            ]
        else:
            plans = [_generate_reduce_single_kernel(plan, req=req)]
    for kp in plans:
        if kp.num_buffers > 8:
            raise FuseError(
                f"@pahoe.fuse kernel needs {kp.num_buffers} storage buffers; pahoehoe supports at most 8"
            )
    return plans


# ---------------------------------------------------------------------------
# Call cache metadata and execution
# ---------------------------------------------------------------------------

@dataclass
class _PreparedArgs:
    values: list[Any]
    arg_specs: list[Mapping[str, Any]]
    key: tuple
    device: Device


@dataclass
class _CallEntry:
    trace: _TracePlan
    kernel_plans: list[_KernelPlan]
    kernels: list[Any]


def _pack_scalar_value(value: Any, kind: str) -> Any:
    if kind == "double" or kind == "float":
        return float(value)
    if kind == "int":
        if isinstance(value, (builtins.bool, np.bool_)):
            return int(builtins.bool(value))
        iv = int(value)
        # Match int32 scalar wrapping used by existing pahoe kernels.
        iv &= 0xFFFFFFFF
        if iv >= 0x80000000:
            iv -= 0x100000000
        return iv
    raise AssertionError(kind)


def _pack_push(
    layout: _PushLayout,
    *,
    headers: Mapping[str, int],
    shape: Sequence[int],
    scalar_values: Sequence[Any],
    scalar_arg_indices: Sequence[int],
) -> bytes:
    values: list[Any] = []
    for fld in layout.fields:
        src = fld.source
        tag = src[0]
        if tag == "pad":
            values.append(0)
        elif tag == "shape":
            values.append(int(shape[int(src[1])]))
        elif tag == "scalar":
            arg_idx = int(src[1])
            # arg_idx is an index into the fused argument list; map via lookup list.
            # scalar_values is keyed by arg index in the actual values list.
            values.append(_pack_scalar_value(scalar_values[arg_idx], fld.kind))
        else:
            # Header source is a tuple whose first element is a header name or alias.
            key = str(tag)
            if key in headers:
                values.append(int(headers[key]))
            else:
                # header names like "n" are stored as ('n',)
                values.append(int(headers[str(src[0])]))
    try:
        return layout.packer.pack(*values)
    except struct.error as exc:
        raise FuseError(f"Failed to pack @pahoe.fuse push constants: {exc}") from exc


# ---------------------------------------------------------------------------
# Fused function wrapper
# ---------------------------------------------------------------------------

class _FusedFunction:
    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: Optional[str] = None,
        optimize: str | int = "default",
    ) -> None:
        if not callable(fn):
            raise FuseError("@pahoe.fuse expects a callable")
        self._fn = fn
        self.__name__ = name or getattr(fn, "__name__", "fused")
        self.__qualname__ = getattr(fn, "__qualname__", self.__name__)
        self.__doc__ = getattr(fn, "__doc__", None)
        self.__wrapped__ = fn
        self._optimize = optimize
        self._sig = inspect.signature(fn)
        self._params: list[inspect.Parameter] = []
        for p in self._sig.parameters.values():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                raise FuseError("@pahoe.fuse does not support *args/**kwargs functions")
            if p.kind != inspect.Parameter.POSITIONAL_ONLY and p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD and p.kind != inspect.Parameter.KEYWORD_ONLY:
                raise FuseError(f"Unsupported parameter kind for {p.name!r} in @pahoe.fuse")
            self._params.append(p)
        self._param_names = [p.name for p in self._params]
        self._fast_positional = builtins.all(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in self._params
        )
        self._call_cache: dict[tuple, _CallEntry] = {}
        self._kernel_cache: dict[tuple, Any] = {}
        self._lock = threading.RLock()
        self.last_kernel: Any = None
        self._last_slang: Optional[str] = None

    def _bind(self, args: tuple, kwargs: dict) -> list[Any]:
        if not kwargs and len(args) == len(self._params) and self._fast_positional:
            return list(args)
        try:
            bound = self._sig.bind(*args, **kwargs)
        except TypeError as exc:
            raise FuseError(str(exc)) from exc
        bound.apply_defaults()
        return [bound.arguments[p.name] for p in self._params]

    def _prepare(self, args: tuple, kwargs: dict) -> _PreparedArgs:
        raw_vals = self._bind(args, kwargs)
        # First pass: find device and normalize array-likes.
        device: Optional[Device] = None
        for v in raw_vals:
            if isinstance(v, Array):
                device = v.device
                break
        if device is None:
            device = default_device()
        values: list[Any] = []
        arg_specs: list[Mapping[str, Any]] = []
        key_items: list[Any] = [("device", int(device._ptr))]
        for i, v in enumerate(raw_vals):
            if isinstance(v, Array):
                arr = v
                if arr.device._ptr != device._ptr:
                    raise FuseError("Mixed Vulkan devices are not supported in one @pahoe.fuse call")
                if not arr._is_exact_flat:
                    arr = arr.contiguous()
                dt = arr.dtype
                if dt not in _SUPPORTED_DTYPES:
                    raise FuseError(
                        f"@pahoe.fuse supports float32/float64/int32/bool for argument {i}; got {dt}"
                    )
                values.append(arr)
                arg_specs.append({"kind": "array", "dtype": dt, "shape": tuple(arr.shape), "arg_index": i})
                key_items.append(("array", tuple(arr.shape), dt.str))
            elif isinstance(v, np.ndarray):
                arr = asarray(v, device=device)
                dt = arr.dtype
                if dt not in _SUPPORTED_DTYPES:
                    raise FuseError(
                        f"@pahoe.fuse supports float32/float64/int32/bool for argument {i}; got {dt}"
                    )
                if not arr._is_exact_flat:
                    arr = arr.contiguous()
                values.append(arr)
                arg_specs.append({"kind": "array", "dtype": dt, "shape": tuple(arr.shape), "arg_index": i})
                key_items.append(("array", tuple(arr.shape), dt.str))
            elif _is_scalar(v):
                dt, kind, type_key = _classify_scalar(v)
                values.append(v)
                arg_specs.append(
                    {
                        "kind": "scalar",
                        "dtype": dt,
                        "shape": None,
                        "arg_index": i,
                        "scalar_kind": kind,
                        "type_key": type_key,
                    }
                )
                key_items.append(("scalar", type_key, dt.str))
            else:
                raise FuseError(
                    f"Unsupported argument type {type(v).__name__} for @pahoe.fuse; "
                    "pass pahoe.Array values or Python/NumPy scalars"
                )
        return _PreparedArgs(values=values, arg_specs=arg_specs, key=tuple(key_items), device=device)

    def _get_kernel(self, device: Device, kplan: _KernelPlan, trace_signature: Any) -> Any:
        source_hash = hashlib.sha256(kplan.source.encode("utf-8")).hexdigest()
        key = (device._ptr, kplan.entry, source_hash, trace_signature)
        kern = self._kernel_cache.get(key)
        if kern is None:
            kern = device.load_slang_source(
                kplan.source,
                entry=kplan.entry,
                module_name=f"fuse_{source_hash[:12]}",
                optimize=self._optimize,
                use_cache=True,
            )
            self._kernel_cache[key] = kern
        return kern

    def _entry(self, prepared: _PreparedArgs) -> _CallEntry:
        entry = self._call_cache.get(prepared.key)
        if entry is not None:
            return entry
        with self._lock:
            entry = self._call_cache.get(prepared.key)
            if entry is not None:
                return entry
            builder = _TraceBuilder(prepared.arg_specs, prepared.device)
            traced = self._fn(*builder.proxies)
            if isinstance(traced, _FuseVar):
                root_ids = [traced._id]
            elif isinstance(traced, (tuple, list)):
                root_ids = []
                for item in traced:
                    if not isinstance(item, _FuseVar):
                        raise FuseError("@pahoe.fuse functions must return an array value or tuple of array values")
                    if item._b is not builder:
                        raise FuseError("Returned symbolic value does not belong to this trace")
                    root_ids.append(item._id)
            else:
                raise FuseError(
                    "@pahoe.fuse functions must return a pahoe array expression (or tuple of expressions); "
                    f"got {type(traced).__name__}"
                )
            trace = builder.finalize(root_ids)
            if trace.use_f64 and not prepared.device.info().has_float64:
                _require_float64(prepared.device, "@pahoe.fuse float64")
            kernel_plans = _build_kernel_plans(trace)
            trace_signature = (trace.scalar_signature, trace.broadcast_signature)
            kernels = [self._get_kernel(prepared.device, kp, trace_signature) for kp in kernel_plans]
            entry = _CallEntry(trace=trace, kernel_plans=kernel_plans, kernels=kernels)
            self._call_cache[prepared.key] = entry
            return entry

    def _execute(
        self,
        prepared: _PreparedArgs,
        entry: _CallEntry,
        *,
        out: Optional[Array],
    ) -> Any:
        trace = entry.trace
        kplans = entry.kernel_plans
        kernels = entry.kernels
        vals = prepared.values
        dev = prepared.device
        input_bufs = [vals[arg_idx]._buffer for arg_idx in trace.array_arg_indices]
        scalar_vals = [vals[i] for i in range(len(vals))]

        def make_outputs(override_out: Optional[Array]) -> tuple[list[Any], list[Any]]:
            if override_out is not None:
                if trace.reduction is not None or len(trace.root_ids) != 1:
                    raise FuseError("out= is only supported for single-output elementwise @pahoe.fuse calls")
                if not isinstance(override_out, Array):
                    raise FuseError("out= must be a pahoe.Array")
                if override_out.device._ptr != dev._ptr:
                    raise FuseError("out= belongs to a different Device")
                if not override_out._writeable:
                    raise FuseError("out= array is not writeable")
                if override_out.shape != trace.out_shape:
                    raise FuseError(
                        f"out= shape {override_out.shape} does not match fused output shape {trace.out_shape}"
                    )
                if override_out.dtype != trace.out_dtypes[0]:
                    raise FuseError(
                        f"out= dtype {override_out.dtype} does not match fused output dtype {trace.out_dtypes[0]}"
                    )
                if not override_out._is_exact_flat:
                    raise FuseError("out= must be a contiguous exact-flat pahoe.Array")
                return [override_out], [override_out._buffer]
            arrs: list[Array] = []
            bufs: list[Any] = []
            for shape, dt in zip(trace.output_shapes, trace.out_dtypes):
                buf = _alloc_out(dev, shape, dt)
                arrs.append(Array(buf, shape, dtype=dt))
                bufs.append(buf)
            return arrs, bufs

        out_arrs, out_bufs = make_outputs(out)

        if trace.reduction is None:
            kp = kplans[0]
            kern = kernels[0]
            self.last_kernel = kern
            self._last_slang = kp.source
            n = _prod(trace.out_shape)
            if n == 0:
                arrs = out_arrs
                return arrs[0] if len(arrs) == 1 else tuple(arrs)
            layout = kp.push_layout
            push_vals: list[Any] = []
            for fld in layout.fields:
                tag = fld.source[0]
                if tag == "pad":
                    push_vals.append(0)
                elif tag == "shape":
                    push_vals.append(int(trace.out_shape[int(fld.source[1])]))
                elif tag == "scalar":
                    push_vals.append(_pack_scalar_value(scalar_vals[int(fld.source[1])], fld.kind))
                elif tag == "n":
                    push_vals.append(int(n))
                else:
                    raise RuntimeError(f"Unknown push source {fld.source!r}")
            push = layout.packer.pack(*push_vals)
            raw_bufs = input_bufs + out_bufs
            gx = (n + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE
            kern._dispatch_fast(raw_bufs, gx, 1, 1, push)
        else:
            reduction = trace.reduction
            axis_mode = reduction["axis_mode"]
            data_shape = tuple(reduction["data_shape"])
            out_shape = tuple(reduction["out_shape"])
            outer = _prod(data_shape[:-1]) if axis_mode == "last" else 1
            reduce_len = data_shape[-1] if axis_mode == "last" else _prod(data_shape)
            if _prod(out_shape) == 0:
                return out_arrs[0]
            if reduce_len == 0:
                return _finish_empty_reduction(reduction, dev, out_arrs[0])
            if len(kplans) == 2:
                kp1, kp2 = kplans
                kern1, kern2 = kernels
                self.last_kernel = kern1
                self._last_slang = kp1.source
                partials = _choose_partials(_prod(data_shape))
                partial_dt, pair = _partial_dtype_for_reduction(reduction)
                partial_len = partials * 2 if pair else partials
                partial_buf = _alloc_out(dev, (partial_len,), partial_dt)
                push1_vals: list[Any] = []
                for fld in kp1.push_layout.fields:
                    tag = fld.source[0]
                    if tag == "pad":
                        push1_vals.append(0)
                    elif tag == "shape":
                        push1_vals.append(int(data_shape[int(fld.source[1])]))
                    elif tag == "scalar":
                        push1_vals.append(_pack_scalar_value(scalar_vals[int(fld.source[1])], fld.kind))
                    elif tag == "partials":
                        push1_vals.append(int(partials))
                    elif tag == "n":
                        push1_vals.append(int(_prod(data_shape)))
                    else:
                        raise RuntimeError(f"Unknown push source {fld.source!r}")
                push1 = kp1.push_layout.packer.pack(*push1_vals)
                kern1._dispatch_fast(input_bufs + [partial_buf], partials, 1, 1, push1)
                push2_vals: list[Any] = []
                for fld in kp2.push_layout.fields:
                    tag = fld.source[0]
                    if tag == "partials":
                        push2_vals.append(int(partials))
                    elif tag == "reduce_len":
                        push2_vals.append(int(_prod(data_shape)))
                    else:
                        raise RuntimeError(f"Unknown stage-2 push source {fld.source!r}")
                push2 = kp2.push_layout.packer.pack(*push2_vals)
                kern2._dispatch_fast([partial_buf, out_bufs[0]], 1, 1, 1, push2)
            else:
                kp = kplans[0]
                kern = kernels[0]
                self.last_kernel = kern
                self._last_slang = kp.source
                layout = kp.push_layout
                push_vals = []
                for fld in layout.fields:
                    tag = fld.source[0]
                    if tag == "pad":
                        push_vals.append(0)
                    elif tag == "shape":
                        push_vals.append(int(data_shape[int(fld.source[1])]))
                    elif tag == "scalar":
                        push_vals.append(_pack_scalar_value(scalar_vals[int(fld.source[1])], fld.kind))
                    elif tag == "outer":
                        push_vals.append(int(outer))
                    elif tag == "reduce_len":
                        push_vals.append(int(reduce_len))
                    else:
                        raise RuntimeError(f"Unknown push source {fld.source!r}")
                push = layout.packer.pack(*push_vals)
                kern._dispatch_fast(input_bufs + out_bufs, outer, 1, 1, push)
        result = out_arrs[0] if len(out_arrs) == 1 else tuple(out_arrs)
        return result

    def __call__(self, *args: Any, out: Optional[Array] = None, **kwargs: Any) -> Any:
        prepared = self._prepare(args, kwargs)
        entry = self._entry(prepared)
        return self._execute(prepared, entry, out=out)

    def inspect_slang(self, *args: Any, **kwargs: Any) -> str:
        """Return the generated Slang source for a call signature without compiling it."""
        prepared = self._prepare(args, kwargs)
        entry = self._entry(prepared)
        if len(entry.kernel_plans) == 1:
            src = entry.kernel_plans[0].source
        else:
            src = (
                "// --- fused stage 1: map + partial reduce ---\n"
                + entry.kernel_plans[0].source
                + "\n// --- fused stage 2: tiny final reduce ---\n"
                + entry.kernel_plans[1].source
            )
        self._last_slang = src
        if entry.kernels:
            self.last_kernel = entry.kernels[0]
        return src


def _finish_empty_reduction(reduction: Mapping[str, Any], dev: Device, out_arr: Array) -> Array:
    op = reduction["op"]
    dt = reduction["out_dtype"]
    if op in ("max", "min"):
        raise ValueError(f"zero-size array to reduction operation {op} which has no identity")
    if op == "sum":
        fill: Any = 0
    elif op == "prod":
        fill = 1 if dt != bool_ else True
    elif op == "all":
        fill = True
    elif op == "any":
        fill = False
    else:  # mean
        fill = math.nan
    arr_np = np.full(out_arr.shape, fill, dtype=dt)
    out_arr._buffer.upload(arr_np.astype(out_arr._buffer.dtype, copy=False).reshape(out_arr._buffer.shape))
    return out_arr


def fuse(
    fn: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    optimize: str | int = "default",
) -> Any:
    """Explicitly fuse a pure elementwise chain or terminal reduction into one Slang kernel.

    Examples:
        >>> @pahoe.fuse
        ... def affine(a, b, c):
        ...     return a + b * c + np.sin(a)
        >>> @pahoe.fuse
        ... def mse(pred, target):
        ...     return np.mean((pred - target) ** 2)

    ``@pahoe.fuse`` is like ``cupy.fuse``: ``pahoe.Array`` stays eager and only the
    decorated function is captured into a single dispatch. Scalar arguments are passed
    through push constants (changing their values does not recompile).
    """
    if fn is not None:
        if not callable(fn):
            raise FuseError("@pahoe.fuse expects to decorate a callable")
        return _FusedFunction(fn, name=name, optimize=optimize)

    def decorator(func: Callable[..., Any]) -> _FusedFunction:
        return _FusedFunction(func, name=name, optimize=optimize)

    return decorator

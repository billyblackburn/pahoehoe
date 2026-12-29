"""Lazy Awkward Array 2.x GPU bridge + segmented ragged Vulkan kernels.

Bridges variable-length / ragged Awkward Arrays into GPU-resident
:class:`pahoe.arrow.Column` objects via the Arrow C Data Interface and runs
segmented per-sublist reductions, prefix scans, softmax, and broadcasting on
Vulkan via Slang compute shaders.

Lazy loading contract:
- Importing ``pahoe`` or ``pahoe.awkward`` NEVER imports ``awkward`` or
  ``pyarrow`` and never initializes Vulkan.
- All ragged operations accept either an ``ak.Array`` (auto-converted and
  returned as an ``ak.Array``) or a GPU-resident ``pahoe.arrow.Column`` (stays
  100% on GPU with zero host uploads/downloads; output validity bitmaps set
  ``null_count=-1`` to defer any host count).

Null semantics:
- ``list_counts`` / ``list_sum`` / ``list_min`` / ``list_max`` /
  ``list_argmin`` / ``list_argmax`` match ``ak.*(..., axis=-1)`` on both outer
  and inner nulls as well as empty/all-null sublists.
- ``list_mean`` / ``list_var`` / ``list_std`` emit Arrow **null** for empty,
  all-null, or ``count <= ddof`` sublists (instead of ``NaN``).
- ``list_softmax`` / ``list_cumsum`` preserve the input ragged offsets and
  both outer and inner validity bitmaps.
"""

from __future__ import annotations

import weakref
from typing import Any, Callable, Optional, Tuple

import numpy as np

_SUPPORTED_LEAF_DTYPES = ("float32", "float64", "int32", "int64")
_FLOAT_LEAF_DTYPES = ("float32", "float64")
_MAX_I32_OFFSET = 0x7FFFFFFF

_KERNEL_CACHE: "weakref.WeakKeyDictionary[Any, dict[str, Any]]" = weakref.WeakKeyDictionary()

__all__ = [
    "from_awkward",
    "to_awkward",
    "list_counts",
    "list_sum",
    "list_mean",
    "list_min",
    "list_max",
    "list_var",
    "list_std",
    "list_argmin",
    "list_argmax",
    "list_broadcast",
    "list_softmax",
    "list_cumsum",
    "map_leaves",
    "make_behavior",
]


def _import_awkward() -> Any:
    try:
        import awkward as ak
    except ImportError as exc:
        raise ImportError(
            "pahoe.awkward requires optional dependency 'awkward' (`awkward>=2.6`). "
            "Install with: pip install 'awkward>=2.6'"
        ) from exc
    return ak


def _pahoe() -> Any:
    import pahoe

    return pahoe


def _arrow() -> Any:
    from pahoe import arrow

    return arrow


def _get_kernel(dev: Any, key: str, source: str) -> Any:
    cache = _KERNEL_CACHE.get(dev)
    if cache is None:
        cache = {}
        _KERNEL_CACHE[dev] = cache
    kern = cache.get(key)
    if kern is None:
        kern = _pahoe().slang_kernel(source=source, entry="main", device=dev)
        cache[key] = kern
    return kern


def _is_arrow_column(obj: Any) -> bool:
    from pahoe.arrow.column import Column

    return isinstance(obj, Column)


def _ensure_column(x: Any, device: Optional[Any] = None) -> Tuple[Any, bool]:
    """Return ``(column, was_awkward)`` without importing awkward for Columns."""
    if _is_arrow_column(x):
        if device is not None and x.device is not device:
            raise ValueError("Column belongs to a different Vulkan device than requested.")
        return x, False
    col = from_awkward(x, device=device)
    return col, True


def _validate_list_column(col: Any, caller: str, *, allowed_dtypes: Tuple[str, ...] = _SUPPORTED_LEAF_DTYPES) -> Tuple[str, str, int]:
    """Validate list/large_list/fixed_size_list column and return ``(list_kind, leaf_dtype, list_size)``."""
    kind = col.dtype.kind
    if kind not in ("list", "large_list", "fixed_size_list"):
        raise TypeError(
            f"{caller} requires a list, large_list, or fixed_size_list Column, got {col.dtype}"
        )
    if len(col.children) != 1:
        raise ValueError(f"{caller} expected 1 child column on {col.dtype}, got {len(col.children)}")
    child = col.children[0]
    leaf_dt = child.dtype.name
    if leaf_dt not in allowed_dtypes:
        raise TypeError(
            f"{caller} requires leaf dtype in {allowed_dtypes}, got {child.dtype}"
        )
    if leaf_dt == "float64" and not col.device.info().has_float64:
        raise RuntimeError(
            f"{caller} with float64 requires Vulkan shaderFloat64, unavailable on {col.device.name}."
        )
    if leaf_dt == "int64" and not col.device.info().has_int64:
        raise RuntimeError(
            f"{caller} with int64 requires Vulkan shaderInt64, unavailable on {col.device.name}."
        )
    list_size = int(col.dtype.list_size) if kind == "fixed_size_list" else 0
    if kind == "large_list" and child.length > _MAX_I32_OFFSET:
        raise ValueError(
            f"{caller} child length {child.length} exceeds 32-bit addressable offset limit ({_MAX_I32_OFFSET})"
        )
    return kind, leaf_dt, list_size


def _make_dummy_u32(dev: Any) -> Any:
    dummy = getattr(dev, "_arrow_dummy_u32", None)
    if dummy is None or not dummy._ptr:
        dummy = dev.from_numpy(np.zeros((1,), dtype=np.uint32))
        dev._arrow_dummy_u32 = dummy
    return dummy


def _buf_from_col(buf: Any, dev: Any) -> Any:
    return buf if buf is not None else _make_dummy_u32(dev)


def _validity_word_count(length: int) -> int:
    return max(1, (int(length) + 31) // 32)


def _pack_flags_to_validity(dev: Any, flags_buf: Any, length: int) -> Any:
    """Pack uint32[length] (0/1) flags into an LSB-packed uint32 validity bitmap on GPU."""
    n_words = _validity_word_count(length)
    out_val = dev.buffer((n_words,), np.uint32)
    kern = _get_kernel(dev, "pack_flags_u32", _PACK_FLAGS_SRC)
    grid = ((n_words + 63) // 64, 1, 1)
    kern(flags=flags_buf, out_valid=out_val, n=int(length), n_words=n_words, grid=grid)
    return out_val


# ---------------------------------------------------------------------------
# Arrow C Data / layout bridge
# ---------------------------------------------------------------------------


def from_awkward(arr: Any, *, device: Optional[Any] = None) -> Any:
    """Import an ``awkward.Array`` into a GPU-resident :class:`pahoe.arrow.Column`."""
    ak = _import_awkward()
    arrow = _arrow()
    if _is_arrow_column(arr):
        return arrow.Column.from_arrow(arr, device=device)
    if not isinstance(arr, ak.Array):
        arr = ak.Array(arr)
    pa_arr = ak.to_arrow(arr, extensionarray=False)
    col = arrow.Column.from_arrow(pa_arr, device=device)
    # Warm the one-time 4-byte placeholder buffer during upload so subsequent
    # GPU-resident pipelines record strictly 0 uploads and 0 downloads.
    _make_dummy_u32(col.device)
    return col


def to_awkward(col: Any) -> Any:
    """Export a GPU-resident :class:`pahoe.arrow.Column` to an ``awkward.Array``."""
    ak = _import_awkward()
    if not _is_arrow_column(col):
        raise TypeError(f"to_awkward expects a pahoe.arrow.Column, got {type(col).__name__}")
    try:
        return ak.from_arrow(col)
    except TypeError:
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "to_awkward() requires optional dependency 'pyarrow' when awkward cannot "
                "ingest the Arrow PyCapsule directly. Install with: pip install pyarrow"
            ) from exc
        return ak.from_arrow(pa.array(col))


# ---------------------------------------------------------------------------
# Slang shader builders (supports list, large_list, fixed_size_list)
# ---------------------------------------------------------------------------

_PACK_FLAGS_SRC = r"""
[[vk::binding(0, 0)]] ByteAddressBuffer flags;
[[vk::binding(1, 0)]] RWByteAddressBuffer out_valid;
struct PC { uint n; uint n_words; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * 32u;
    uint mask = 0u;
    for (uint b = 0u; b < 32u; ++b) {
        uint i = base + b;
        if (i < pc.n && flags.Load(i * 4u) != 0u) {
            mask |= (1u << b);
        }
    }
    out_valid.Store(w * 4u, mask);
}
"""


def _offset_helpers(list_kind: str) -> str:
    if list_kind == "fixed_size_list":
        return """
static uint list_start(ByteAddressBuffer off, uint i, uint list_size) { return i * list_size; }
static uint list_end(ByteAddressBuffer off, uint i, uint list_size) { return (i + 1u) * list_size; }
"""
    if list_kind == "large_list":
        return """
static uint list_start(ByteAddressBuffer off, uint i, uint list_size) { return off.Load2(i * 8u).x; }
static uint list_end(ByteAddressBuffer off, uint i, uint list_size) { return off.Load2((i + 1u) * 8u).x; }
"""
    return """
static uint list_start(ByteAddressBuffer off, uint i, uint list_size) { return off.Load(i * 4u); }
static uint list_end(ByteAddressBuffer off, uint i, uint list_size) { return off.Load((i + 1u) * 4u); }
"""


_VALID_HELPER = """
static bool is_bit_valid(ByteAddressBuffer bm, uint has_bm, uint idx) {
    if (has_bm == 0u) return true;
    uint word = bm.Load((idx >> 5u) * 4u);
    return ((word >> (idx & 31u)) & 1u) != 0u;
}
"""


def _leaf_load_store_helpers(dtype: str) -> Tuple[str, str]:
    """Return ``(Slang type, helper functions for load/store)``."""
    if dtype == "float32":
        return "float", """
static float load_leaf(ByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4u)); }
static void store_leaf(RWByteAddressBuffer b, uint i, float v) { b.Store(i * 4u, asuint(v)); }
"""
    if dtype == "int32":
        return "int", """
static int load_leaf(ByteAddressBuffer b, uint i) { return asint(b.Load(i * 4u)); }
static void store_leaf(RWByteAddressBuffer b, uint i, int v) { b.Store(i * 4u, asuint(v)); }
"""
    if dtype == "float64":
        return "double", """
static double load_leaf(ByteAddressBuffer b, uint i) {
    uint2 u = b.Load2(i * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static void store_leaf(RWByteAddressBuffer b, uint i, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(i * 8u, uint2(uint(bits), uint(bits >> 32u)));
}
"""
    # int64
    return "int64_t", """
static int64_t load_leaf(ByteAddressBuffer b, uint i) {
    uint2 u = b.Load2(i * 8u);
    return bit_cast<int64_t>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static void store_leaf(RWByteAddressBuffer b, uint i, int64_t v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(i * 8u, uint2(uint(bits), uint(bits >> 32u)));
}
"""


# Pure IEEE-754 double exp(x) (matches shaders/array/unary_f64.slang) to avoid 64-bit SPIR-V transcendentals.
_F64_EXP_HELPER = """
static double _u64_inf(bool neg) {
    uint64_t bits = neg ? 0xFFF0000000000000ull : 0x7FF0000000000000ull;
    return bit_cast<double>(bits);
}
static double _u64_qnan() {
    return bit_cast<double>(0x7FF8000000000000ull);
}
static double _rint_even(double x) {
    if (isnan(x) || isinf(x) || x == 0.0lf) return x;
    double r = floor(x);
    double frac = x - r;
    if (frac > 0.5lf) {
        r = r + 1.0lf;
    } else if (frac == 0.5lf) {
        double half_r = r * 0.5lf;
        if (half_r != floor(half_r)) r = r + 1.0lf;
    }
    return r;
}
static double _f64_exp(double x) {
    if (isnan(x)) return _u64_qnan();
    if (x > 709.78271289338397lf) return _u64_inf(false);
    if (x < -745.13321910194122lf) return 0.0lf;
    if (x == 0.0lf) return 1.0lf;
    const double INV_LN2 = 1.44269504088896340736lf;
    const double LN2_HI = 0.69314718036912381649lf;
    const double LN2_LO = 1.90821492927058770002e-10lf;
    double kf = _rint_even(x * INV_LN2);
    int k = int(kf);
    double r = (x - kf * LN2_HI) - kf * LN2_LO;
    double p = 1.0lf / 6227020800.0lf;
    p = p * r + 1.0lf / 479001600.0lf;
    p = p * r + 1.0lf / 39916800.0lf;
    p = p * r + 1.0lf / 3628800.0lf;
    p = p * r + 1.0lf / 362880.0lf;
    p = p * r + 1.0lf / 40320.0lf;
    p = p * r + 1.0lf / 5040.0lf;
    p = p * r + 1.0lf / 720.0lf;
    p = p * r + 1.0lf / 120.0lf;
    p = p * r + 1.0lf / 24.0lf;
    p = p * r + 1.0lf / 6.0lf;
    p = p * r + 0.5lf;
    p = p * r + 1.0lf;
    p = p * r + 1.0lf;
    if (k >= -1022) {
        uint64_t pow2 = uint64_t(k + 1023) << 52u;
        return p * bit_cast<double>(pow2);
    }
    int k1 = k + 1022;
    uint64_t pow2_a = uint64_t(k1 + 1023) << 52u;
    uint64_t pow2_b = uint64_t(1) << 52u;
    return (p * bit_cast<double>(pow2_a)) * bit_cast<double>(pow2_b);
}
"""


def _build_count_src(list_kind: str) -> str:
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer offsets;
[[vk::binding(1, 0)]] ByteAddressBuffer outer_valid;
[[vk::binding(2, 0)]] ByteAddressBuffer inner_valid;
[[vk::binding(3, 0)]] RWByteAddressBuffer out_vals;
[[vk::binding(4, 0)]] RWByteAddressBuffer out_flags;
struct PC {{ uint n; uint has_outer; uint has_inner; uint list_size; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
{_offset_helpers(list_kind)}
{_VALID_HELPER}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!is_bit_valid(outer_valid, pc.has_outer, i)) {{
        out_vals.Store2(i * 8u, uint2(0u, 0u));
        out_flags.Store(i * 4u, 0u);
        return;
    }}
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    uint cnt = 0u;
    for (uint j = s; j < e; ++j) {{
        if (is_bit_valid(inner_valid, pc.has_inner, j)) cnt += 1u;
    }}
    out_vals.Store2(i * 8u, uint2(cnt, 0u));
    out_flags.Store(i * 4u, 1u);
}}
"""


def _build_reduce_src(list_kind: str, dtype: str, op: str) -> str:
    """op in ('sum', 'mean', 'min', 'max', 'var', 'std', 'argmin', 'argmax')."""
    tname, leaf_helpers = _leaf_load_store_helpers(dtype)
    is_f64_out = op in ("mean", "var", "std") and dtype != "float32"
    is_f32_out = op in ("mean", "var", "std") and dtype == "float32"
    is_idx_out = op in ("argmin", "argmax")

    if is_idx_out:
        zero_out = "out_vals.Store2(i * 8u, uint2(0u, 0u));"
        body = f"""
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    bool have = false;
    {tname} best = ({tname})0;
    uint best_idx = 0u;
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        {tname} v = load_leaf(values, j);
        if (!have || (v {'<' if op == 'argmin' else '>'} best)) {{
            have = true;
            best = v;
            best_idx = j - s;
        }}
    }}
    if (have) {{
        out_vals.Store2(i * 8u, uint2(best_idx, 0u));
        out_flags.Store(i * 4u, 1u);
    }} else {{
        out_vals.Store2(i * 8u, uint2(0u, 0u));
        out_flags.Store(i * 4u, 0u);
    }}
"""
    elif op == "sum":
        zero_out = f"store_leaf(out_vals, i, ({tname})0);"
        body = f"""
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    {tname} acc = ({tname})0;
    for (uint j = s; j < e; ++j) {{
        if (is_bit_valid(inner_valid, pc.has_inner, j)) acc += load_leaf(values, j);
    }}
    store_leaf(out_vals, i, acc);
    out_flags.Store(i * 4u, 1u);
"""
    elif op in ("min", "max"):
        zero_out = f"store_leaf(out_vals, i, ({tname})0);"
        cmp_op = "<" if op == "min" else ">"
        body = f"""
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    bool have = false;
    {tname} best = ({tname})0;
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        {tname} v = load_leaf(values, j);
        if (!have || v {cmp_op} best) {{
            have = true;
            best = v;
        }}
    }}
    store_leaf(out_vals, i, best);
    out_flags.Store(i * 4u, have ? 1u : 0u);
"""
    elif op == "mean":
        acc_t = "float" if is_f32_out else "double"
        if is_f32_out:
            zero_out = "out_vals.Store(i * 4u, 0u);"
            write_acc = "out_vals.Store(i * 4u, asuint(res));"
        else:
            zero_out = "out_vals.Store2(i * 8u, uint2(0u, 0u));"
            write_acc = (
                "uint64_t rb = bit_cast<uint64_t>(res); "
                "out_vals.Store2(i * 8u, uint2(uint(rb), uint(rb >> 32u)));"
            )
        body = f"""
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    {acc_t} acc = ({acc_t})0;
    uint cnt = 0u;
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        acc += ({acc_t})load_leaf(values, j);
        cnt += 1u;
    }}
    if (cnt > 0u) {{
        {acc_t} res = acc / ({acc_t})cnt;
        {write_acc}
        out_flags.Store(i * 4u, 1u);
    }} else {{
        {zero_out}
        out_flags.Store(i * 4u, 0u);
    }}
"""
    else:  # var / std (Welford single-pass)
        acc_t = "float" if is_f32_out else "double"
        if is_f32_out:
            zero_out = "out_vals.Store(i * 4u, 0u);"
            write_acc = "out_vals.Store(i * 4u, asuint(res));"
        else:
            zero_out = "out_vals.Store2(i * 8u, uint2(0u, 0u));"
            write_acc = (
                "uint64_t rb = bit_cast<uint64_t>(res); "
                "out_vals.Store2(i * 8u, uint2(uint(rb), uint(rb >> 32u)));"
            )
        final_expr = "sqrt(var_v)" if op == "std" else "var_v"
        body = f"""
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    bool have = false;
    {acc_t} x0 = ({acc_t})0;
    {acc_t} mean_v = ({acc_t})0;
    {acc_t} m2 = ({acc_t})0;
    uint cnt = 0u;
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        {acc_t} raw = ({acc_t})load_leaf(values, j);
        if (!have) {{ have = true; x0 = raw; }}
        {acc_t} x = raw - x0;
        cnt += 1u;
        {acc_t} d = x - mean_v;
        mean_v += d / ({acc_t})cnt;
        m2 += d * (x - mean_v);
    }}
    if (cnt > pc.ddof) {{
        {acc_t} denom = ({acc_t})(cnt - pc.ddof);
        {acc_t} var_v = (m2 < ({acc_t})0) ? ({acc_t})0 : (m2 / denom);
        {acc_t} res = {final_expr};
        {write_acc}
        out_flags.Store(i * 4u, 1u);
    }} else {{
        {zero_out}
        out_flags.Store(i * 4u, 0u);
    }}
"""
    _ = is_f64_out
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer offsets;
[[vk::binding(1, 0)]] ByteAddressBuffer outer_valid;
[[vk::binding(2, 0)]] ByteAddressBuffer inner_valid;
[[vk::binding(3, 0)]] ByteAddressBuffer values;
[[vk::binding(4, 0)]] RWByteAddressBuffer out_vals;
[[vk::binding(5, 0)]] RWByteAddressBuffer out_flags;
struct PC {{ uint n; uint has_outer; uint has_inner; uint list_size; uint ddof; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
{_offset_helpers(list_kind)}
{_VALID_HELPER}
{leaf_helpers}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!is_bit_valid(outer_valid, pc.has_outer, i)) {{
        {zero_out}
        out_flags.Store(i * 4u, 0u);
        return;
    }}
    {body}
}}
"""


def _build_broadcast_src(list_kind: str, dtype: str) -> str:
    tname, leaf_helpers = _leaf_load_store_helpers(dtype)
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer offsets;
[[vk::binding(1, 0)]] ByteAddressBuffer outer_valid;
[[vk::binding(2, 0)]] ByteAddressBuffer inner_valid;
[[vk::binding(3, 0)]] ByteAddressBuffer per_list_valid;
[[vk::binding(4, 0)]] ByteAddressBuffer per_list_vals;
[[vk::binding(5, 0)]] RWByteAddressBuffer out_vals;
[[vk::binding(6, 0)]] RWByteAddressBuffer out_flags;
struct PC {{ uint n; uint has_outer; uint has_inner; uint has_pl_valid; uint list_size; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
{_offset_helpers(list_kind)}
{_VALID_HELPER}
{leaf_helpers}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint i = tid.x;
    if (i >= pc.n) return;
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    bool outer_ok = is_bit_valid(outer_valid, pc.has_outer, i) && is_bit_valid(per_list_valid, pc.has_pl_valid, i);
    {tname} v = load_leaf(per_list_vals, i);
    for (uint j = s; j < e; ++j) {{
        bool ok = outer_ok && is_bit_valid(inner_valid, pc.has_inner, j);
        store_leaf(out_vals, j, ok ? v : ({tname})0);
        out_flags.Store(j * 4u, ok ? 1u : 0u);
    }}
}}
"""


def _build_softmax_src(list_kind: str, dtype: str) -> str:
    tname, leaf_helpers = _leaf_load_store_helpers(dtype)
    exp_helper = _F64_EXP_HELPER if dtype == "float64" else ""
    exp_fn = "_f64_exp" if dtype == "float64" else "exp"
    zero_lit = "0.0lf" if dtype == "float64" else "0.0f"
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer offsets;
[[vk::binding(1, 0)]] ByteAddressBuffer outer_valid;
[[vk::binding(2, 0)]] ByteAddressBuffer inner_valid;
[[vk::binding(3, 0)]] ByteAddressBuffer values;
[[vk::binding(4, 0)]] RWByteAddressBuffer out_vals;
struct PC {{ uint n; uint has_outer; uint has_inner; uint list_size; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
{_offset_helpers(list_kind)}
{_VALID_HELPER}
{leaf_helpers}
{exp_helper}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint i = tid.x;
    if (i >= pc.n) return;
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    if (!is_bit_valid(outer_valid, pc.has_outer, i)) {{
        for (uint j = s; j < e; ++j) store_leaf(out_vals, j, {zero_lit});
        return;
    }}
    bool have = false;
    {tname} max_v = {zero_lit};
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        {tname} x = load_leaf(values, j);
        if (!have || x > max_v) {{ have = true; max_v = x; }}
    }}
    if (!have) {{
        for (uint j = s; j < e; ++j) store_leaf(out_vals, j, {zero_lit});
        return;
    }}
    {tname} sum_exp = {zero_lit};
    for (uint j = s; j < e; ++j) {{
        if (!is_bit_valid(inner_valid, pc.has_inner, j)) continue;
        sum_exp += {exp_fn}(load_leaf(values, j) - max_v);
    }}
    for (uint j = s; j < e; ++j) {{
        if (is_bit_valid(inner_valid, pc.has_inner, j)) {{
            store_leaf(out_vals, j, {exp_fn}(load_leaf(values, j) - max_v) / sum_exp);
        }} else {{
            store_leaf(out_vals, j, {zero_lit});
        }}
    }}
}}
"""


def _build_cumsum_src(list_kind: str, dtype: str) -> str:
    tname, leaf_helpers = _leaf_load_store_helpers(dtype)
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer offsets;
[[vk::binding(1, 0)]] ByteAddressBuffer outer_valid;
[[vk::binding(2, 0)]] ByteAddressBuffer inner_valid;
[[vk::binding(3, 0)]] ByteAddressBuffer values;
[[vk::binding(4, 0)]] RWByteAddressBuffer out_vals;
struct PC {{ uint n; uint has_outer; uint has_inner; uint list_size; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
{_offset_helpers(list_kind)}
{_VALID_HELPER}
{leaf_helpers}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint i = tid.x;
    if (i >= pc.n) return;
    uint s = list_start(offsets, i, pc.list_size);
    uint e = list_end(offsets, i, pc.list_size);
    if (!is_bit_valid(outer_valid, pc.has_outer, i)) {{
        for (uint j = s; j < e; ++j) store_leaf(out_vals, j, ({tname})0);
        return;
    }}
    {tname} acc = ({tname})0;
    for (uint j = s; j < e; ++j) {{
        if (is_bit_valid(inner_valid, pc.has_inner, j)) {{
            acc += load_leaf(values, j);
            store_leaf(out_vals, j, acc);
        }} else {{
            store_leaf(out_vals, j, ({tname})0);
        }}
    }}
}}
"""


# ---------------------------------------------------------------------------
# Segmented ragged GPU operations
# ---------------------------------------------------------------------------


def _run_list_reduce(x: Any, op: str, *, ddof: int = 0, device: Optional[Any] = None) -> Any:
    if op in ("var", "std") and (isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0):
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}")
    col, was_ak = _ensure_column(x, device=device)
    list_kind, leaf_dt, list_size = _validate_list_column(col, f"list_{op}")
    dev = col.device
    child = col.children[0]
    arrow = _arrow()
    n = col.length

    if op in ("count", "argmin", "argmax"):
        out_arrow_dt = arrow.int64
        out_np_dt = np.dtype(np.int64)
    elif op in ("mean", "var", "std"):
        if leaf_dt == "float32":
            out_arrow_dt = arrow.float32
            out_np_dt = np.dtype(np.float32)
        else:
            out_arrow_dt = arrow.float64
            out_np_dt = np.dtype(np.float64)
    else:
        out_arrow_dt = child.dtype
        out_np_dt = np.dtype(leaf_dt)

    fld = arrow.ArrowField(name=col.name, dtype=out_arrow_dt, nullable=True)
    if n == 0:
        out_col = arrow.Column(fld, 0, device=dev, values=dev.buffer((1,), out_np_dt), values_nbytes=0)
        return to_awkward(out_col) if was_ak else out_col

    out_vals = dev.buffer((n,), out_np_dt)
    out_flags = dev.buffer((n,), np.uint32)
    off_buf = _buf_from_col(col.offsets, dev)
    outer_bm = _buf_from_col(col.validity, dev)
    inner_bm = _buf_from_col(child.validity, dev)
    grid = ((n + 63) // 64, 1, 1)

    if op == "count":
        kern = _get_kernel(dev, f"ak_count_{list_kind}", _build_count_src(list_kind))
        kern(
            offsets=off_buf,
            outer_valid=outer_bm,
            inner_valid=inner_bm,
            out_vals=out_vals,
            out_flags=out_flags,
            n=n,
            has_outer=1 if col.validity is not None else 0,
            has_inner=1 if child.validity is not None else 0,
            list_size=list_size,
            grid=grid,
        )
    else:
        kkey = f"ak_red_{op}_{list_kind}_{leaf_dt}"
        kern = _get_kernel(dev, kkey, _build_reduce_src(list_kind, leaf_dt, op))
        kern(
            offsets=off_buf,
            outer_valid=outer_bm,
            inner_valid=inner_bm,
            values=child.values,
            out_vals=out_vals,
            out_flags=out_flags,
            n=n,
            has_outer=1 if col.validity is not None else 0,
            has_inner=1 if child.validity is not None else 0,
            list_size=list_size,
            ddof=int(ddof),
            grid=grid,
        )

    out_validity = _pack_flags_to_validity(dev, out_flags, n)
    out_col = arrow.Column(
        fld,
        n,
        device=dev,
        null_count=-1,
        validity=out_validity,
        values=out_vals,
        values_nbytes=n * out_np_dt.itemsize,
    )
    return to_awkward(out_col) if was_ak else out_col


def list_counts(x: Any, *, device: Optional[Any] = None) -> Any:
    """Count non-null elements per sublist on Vulkan (``int64`` output; null outer lists stay null)."""
    return _run_list_reduce(x, "count", device=device)


def list_sum(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist sum on Vulkan (empty/all-null sublists return ``0``; null outer lists stay null)."""
    return _run_list_reduce(x, "sum", device=device)


def list_mean(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist mean on Vulkan (empty/all-null sublists become null)."""
    return _run_list_reduce(x, "mean", device=device)


def list_min(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist minimum on Vulkan (empty/all-null sublists become null)."""
    return _run_list_reduce(x, "min", device=device)


def list_max(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist maximum on Vulkan (empty/all-null sublists become null)."""
    return _run_list_reduce(x, "max", device=device)


def list_var(x: Any, *, ddof: int = 0, device: Optional[Any] = None) -> Any:
    """Per-sublist Welford variance on Vulkan (``count <= ddof`` sublists become null)."""
    return _run_list_reduce(x, "var", ddof=ddof, device=device)


def list_std(x: Any, *, ddof: int = 0, device: Optional[Any] = None) -> Any:
    """Per-sublist Welford standard deviation on Vulkan (``count <= ddof`` sublists become null)."""
    return _run_list_reduce(x, "std", ddof=ddof, device=device)


def list_argmin(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist index of first minimum on Vulkan (``int64``; empty/all-null become null)."""
    return _run_list_reduce(x, "argmin", device=device)


def list_argmax(x: Any, *, device: Optional[Any] = None) -> Any:
    """Per-sublist index of first maximum on Vulkan (``int64``; empty/all-null become null)."""
    return _run_list_reduce(x, "argmax", device=device)


def list_broadcast(per_list: Any, template: Any, *, device: Optional[Any] = None) -> Any:
    """Broadcast a per-list value Column (length N) to the ragged child shape of ``template`` on GPU."""
    tpl_col, tpl_was_ak = _ensure_column(template, device=device)
    list_kind, _, list_size = _validate_list_column(tpl_col, "list_broadcast")
    dev = tpl_col.device
    if _is_arrow_column(per_list):
        pl_col = per_list
        if pl_col.device is not dev:
            raise ValueError("per_list and template belong to different Vulkan devices.")
    else:
        arrow = _arrow()
        ak = _import_awkward()
        if isinstance(per_list, ak.Array):
            pl_col = arrow.Column.from_arrow(ak.to_arrow(per_list, extensionarray=False), device=dev)
        else:
            pl_col = arrow.Column.from_numpy(np.asarray(per_list), device=dev)

    pl_dt = pl_col.dtype.name
    if pl_dt not in _SUPPORTED_LEAF_DTYPES:
        raise TypeError(f"list_broadcast requires per_list dtype in {_SUPPORTED_LEAF_DTYPES}, got {pl_col.dtype}")
    if pl_dt == "float64" and not dev.info().has_float64:
        raise RuntimeError(f"list_broadcast with float64 requires shaderFloat64 on {dev.name}.")
    if pl_dt == "int64" and not dev.info().has_int64:
        raise RuntimeError(f"list_broadcast with int64 requires shaderInt64 on {dev.name}.")
    if pl_col.length != tpl_col.length:
        raise ValueError(
            f"list_broadcast length mismatch: per_list has length {pl_col.length}, template has {tpl_col.length}"
        )

    arrow = _arrow()
    tpl_child = tpl_col.children[0]
    n = tpl_col.length
    m = tpl_child.length
    out_np_dt = np.dtype(pl_dt)
    child_fld = arrow.ArrowField(name=tpl_child.name, dtype=pl_col.dtype, nullable=True)

    if n == 0 or m == 0:
        out_child = arrow.Column(
            child_fld,
            m,
            device=dev,
            null_count=0,
            values=dev.buffer((1,), out_np_dt),
            values_nbytes=m * out_np_dt.itemsize,
        )
        out_col = arrow.Column(
            tpl_col.field,
            n,
            device=dev,
            null_count=tpl_col.null_count,
            validity=tpl_col.validity,
            offsets=tpl_col.offsets,
            children=(out_child,),
        )
        return to_awkward(out_col) if tpl_was_ak else out_col

    out_vals = dev.buffer((m,), out_np_dt)
    out_flags = dev.buffer((m,), np.uint32)
    kern = _get_kernel(dev, f"ak_bcast_{list_kind}_{pl_dt}", _build_broadcast_src(list_kind, pl_dt))
    kern(
        offsets=_buf_from_col(tpl_col.offsets, dev),
        outer_valid=_buf_from_col(tpl_col.validity, dev),
        inner_valid=_buf_from_col(tpl_child.validity, dev),
        per_list_valid=_buf_from_col(pl_col.validity, dev),
        per_list_vals=pl_col.values,
        out_vals=out_vals,
        out_flags=out_flags,
        n=n,
        has_outer=1 if tpl_col.validity is not None else 0,
        has_inner=1 if tpl_child.validity is not None else 0,
        has_pl_valid=1 if pl_col.validity is not None else 0,
        list_size=list_size,
        grid=((n + 63) // 64, 1, 1),
    )
    out_validity = _pack_flags_to_validity(dev, out_flags, m)
    out_child = arrow.Column(
        child_fld,
        m,
        device=dev,
        null_count=-1,
        validity=out_validity,
        values=out_vals,
        values_nbytes=m * out_np_dt.itemsize,
    )
    out_col = arrow.Column(
        tpl_col.field,
        n,
        device=dev,
        null_count=tpl_col._null_count,
        validity=tpl_col.validity,
        offsets=tpl_col.offsets,
        children=(out_child,),
    )
    return to_awkward(out_col) if tpl_was_ak else out_col


def _run_list_transform(x: Any, op: str, *, allowed_dtypes: Tuple[str, ...], device: Optional[Any] = None) -> Any:
    col, was_ak = _ensure_column(x, device=device)
    list_kind, leaf_dt, list_size = _validate_list_column(
        col, f"list_{op}", allowed_dtypes=allowed_dtypes
    )
    dev = col.device
    arrow = _arrow()
    child = col.children[0]
    n = col.length
    m = child.length
    out_np_dt = np.dtype(leaf_dt)

    if n == 0 or m == 0:
        out_child = arrow.Column(
            child.field,
            m,
            device=dev,
            null_count=child._null_count,
            validity=child.validity,
            values=dev.buffer((1,), out_np_dt),
            values_nbytes=m * out_np_dt.itemsize,
        )
        out_col = arrow.Column(
            col.field,
            n,
            device=dev,
            null_count=col._null_count,
            validity=col.validity,
            offsets=col.offsets,
            children=(out_child,),
        )
        return to_awkward(out_col) if was_ak else out_col

    out_vals = dev.buffer((m,), out_np_dt)
    if op == "softmax":
        src = _build_softmax_src(list_kind, leaf_dt)
    else:
        src = _build_cumsum_src(list_kind, leaf_dt)
    kern = _get_kernel(dev, f"ak_{op}_{list_kind}_{leaf_dt}", src)
    kern(
        offsets=_buf_from_col(col.offsets, dev),
        outer_valid=_buf_from_col(col.validity, dev),
        inner_valid=_buf_from_col(child.validity, dev),
        values=child.values,
        out_vals=out_vals,
        n=n,
        has_outer=1 if col.validity is not None else 0,
        has_inner=1 if child.validity is not None else 0,
        list_size=list_size,
        grid=((n + 63) // 64, 1, 1),
    )
    out_child = arrow.Column(
        child.field,
        m,
        device=dev,
        null_count=child._null_count,
        validity=child.validity,
        values=out_vals,
        values_nbytes=m * out_np_dt.itemsize,
    )
    out_col = arrow.Column(
        col.field,
        n,
        device=dev,
        null_count=col._null_count,
        validity=col.validity,
        offsets=col.offsets,
        children=(out_child,),
    )
    return to_awkward(out_col) if was_ak else out_col


def list_softmax(x: Any, *, device: Optional[Any] = None) -> Any:
    """Numerically stable segmented softmax per sublist on Vulkan (``float32`` / ``float64``)."""
    return _run_list_transform(x, "softmax", allowed_dtypes=_FLOAT_LEAF_DTYPES, device=device)


def list_cumsum(x: Any, *, device: Optional[Any] = None) -> Any:
    """Segmented prefix sum per sublist on Vulkan (preserves outer/inner nulls and offsets)."""
    return _run_list_transform(x, "cumsum", allowed_dtypes=_SUPPORTED_LEAF_DTYPES, device=device)


# ---------------------------------------------------------------------------
# Arbitrary-depth leaf mapping & Awkward 2.x behavior factory
# ---------------------------------------------------------------------------


def map_leaves(
    arr: Any,
    fn: Callable[[Any], Any],
    *,
    device: Optional[Any] = None,
) -> Any:
    """Apply ``fn(leaf_pahoe_array) -> pahoe.Array`` to every numeric leaf in an ``ak.Array``.

    Uses ``ak.transform`` (no ``pyarrow`` required), preserving arbitrary nesting
    of ``ListOffsetArray``, ``RegularArray``, ``RecordArray``, option masks,
    parameters, and behaviors. Non-numeric leaves (e.g. strings) pass through.
    """
    ak = _import_awkward()
    pahoe = _pahoe()
    dev = device or pahoe.default_device()
    if not isinstance(arr, ak.Array):
        arr = ak.Array(arr)

    def _transform_fn(layout: Any, **kwargs: Any) -> Any:
        if layout.is_numpy and not layout.is_option:
            if layout.parameter("__array__") in ("char", "byte"):
                return None
            raw = np.asarray(layout.data)
            if raw.dtype.kind not in ("f", "i", "u"):
                return None
            if raw.size == 0:
                return None
            gpu_in = pahoe.asarray(raw, device=dev)
            gpu_out = fn(gpu_in)
            out_np = gpu_out.to_numpy() if hasattr(gpu_out, "to_numpy") else np.asarray(gpu_out)
            return ak.contents.NumpyArray(out_np, parameters=layout.parameters)
        return None

    return ak.transform(_transform_fn, arr, behavior=arr.behavior)


def make_behavior(name: str = "PahoeRagged") -> dict[Any, Any]:
    """Return an Awkward 2.x behavior dict attaching ``.gpu_*()`` methods to tagged arrays.

    Does NOT mutate global ``ak.behavior``; pass the returned dict via
    ``ak.with_parameter(arr, "__list__", name, behavior=behavior)`` for ragged
    list arrays or ``ak.Array(..., with_name=name, behavior=behavior)`` for
    record arrays.
    """
    ak = _import_awkward()

    class PahoeRaggedArray(ak.Array):
        def gpu_counts(self, *, device: Optional[Any] = None) -> Any:
            return list_counts(self, device=device)

        def gpu_sum(self, *, device: Optional[Any] = None) -> Any:
            return list_sum(self, device=device)

        def gpu_mean(self, *, device: Optional[Any] = None) -> Any:
            return list_mean(self, device=device)

        def gpu_min(self, *, device: Optional[Any] = None) -> Any:
            return list_min(self, device=device)

        def gpu_max(self, *, device: Optional[Any] = None) -> Any:
            return list_max(self, device=device)

        def gpu_var(self, *, ddof: int = 0, device: Optional[Any] = None) -> Any:
            return list_var(self, ddof=ddof, device=device)

        def gpu_std(self, *, ddof: int = 0, device: Optional[Any] = None) -> Any:
            return list_std(self, ddof=ddof, device=device)

        def gpu_argmin(self, *, device: Optional[Any] = None) -> Any:
            return list_argmin(self, device=device)

        def gpu_argmax(self, *, device: Optional[Any] = None) -> Any:
            return list_argmax(self, device=device)

        def gpu_softmax(self, *, device: Optional[Any] = None) -> Any:
            return list_softmax(self, device=device)

        def gpu_cumsum(self, *, device: Optional[Any] = None) -> Any:
            return list_cumsum(self, device=device)

        def gpu_map(self, fn: Callable[[Any], Any], *, device: Optional[Any] = None) -> Any:
            return map_leaves(self, fn, device=device)

    PahoeRaggedArray.__name__ = f"{name}Array"
    return {name: PahoeRaggedArray, ("*", name): PahoeRaggedArray}

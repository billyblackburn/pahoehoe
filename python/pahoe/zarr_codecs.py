"""Lazy Zarr v3 GPU codec plugin powered by pahoehoe Vulkan + Slang kernels.

Registers four Zarr v3 codecs under the ``zarr.codecs`` entry-point group:

- ``pahoe.bitround`` (:class:`BitroundCodec`) — ``ArrayArrayCodec`` performing
  bit-exact IEEE-754 round-to-nearest-even mantissa truncation on ``float32``
  (``uint``) and ``float64`` (``uint2``, requiring no ``shaderFloat64`` /
  ``shaderInt64``).
- ``pahoe.fixed_scale_offset`` (:class:`FixedScaleOffsetCodec`) —
  ``ArrayArrayCodec`` quantizing ``float32`` / ``float64`` chunks to
  ``int8`` / ``uint8`` / ``int16`` / ``uint16`` / ``int32`` / ``uint32`` via
  ``clamp(rint((x - offset) * scale), lo, hi)`` (packed directly into aligned
  32-bit words; zero 8/16-bit storage extensions required).
- ``pahoe.delta`` (:class:`DeltaCodec`) — ``ArrayArrayCodec`` computing exact
  modular 1st-order integer differences along any axis on encode and restoring
  via GPU-native ``np.cumsum`` prefix scan on decode (lossless even under full
  two's-complement wrap-around).
- ``pahoe.byte_shuffle`` (:class:`ByteShuffleCodec`) — ``BytesBytesCodec``
  transposing byte planes of fixed-width elements (aligned 32-bit word writes)
  to improve downstream compression ratios (e.g. with ``ZstdCodec``).

Lazy loading contract:
- Importing ``pahoe`` or ``pahoe.zarr_codecs`` NEVER imports ``zarr`` and
  never initializes Vulkan.
- Importing ``zarr`` NEVER imports ``pahoe`` until a ``pahoe.*`` codec is
  actually resolved or instantiated.
"""

from __future__ import annotations

import math
import struct
import weakref
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

import numpy as np

CODEC_NAMES: tuple[str, ...] = (
    "pahoe.bitround",
    "pahoe.fixed_scale_offset",
    "pahoe.delta",
    "pahoe.byte_shuffle",
)

_FLOAT_DTYPES = ("float32", "float64")
_INT_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32")
_INT_SPECS: dict[str, tuple[int, bool, int, int]] = {
    # name: (itemsize, is_signed, min_val, max_val)
    "int8": (1, True, -128, 127),
    "uint8": (1, False, 0, 255),
    "int16": (2, True, -32768, 32767),
    "uint16": (2, False, 0, 65535),
    "int32": (4, True, -2147483648, 2147483647),
    "uint32": (4, False, 0, 4294967295),
}

_KERNEL_CACHE: "weakref.WeakKeyDictionary[Any, dict[str, Any]]" = weakref.WeakKeyDictionary()
_BUILT_CLASSES: dict[str, type] = {}

__all__ = [
    "CODEC_NAMES",
    "BitroundCodec",  # noqa: F822 (lazy PEP 562 export)
    "ByteShuffleCodec",  # noqa: F822 (lazy PEP 562 export)
    "DeltaCodec",  # noqa: F822 (lazy PEP 562 export)
    "FixedScaleOffsetCodec",  # noqa: F822 (lazy PEP 562 export)
    "register_codecs",
]


def _import_zarr() -> Any:
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "pahoe.zarr_codecs requires Zarr v3 (`zarr>=3.0`). Install with: pip install 'zarr>=3.0'"
        ) from exc
    major_str = str(getattr(zarr, "__version__", "0")).split(".", 1)[0]
    try:
        major = int(major_str)
    except ValueError:
        major = 0
    if major < 3:
        raise ImportError(
            f"pahoe.zarr_codecs requires Zarr v3 (`zarr>=3.0`), got zarr=={getattr(zarr, '__version__', '?')}. "
            "Install with: pip install 'zarr>=3.0'"
        )
    return zarr


def _pahoe() -> Any:
    import pahoe

    return pahoe


def _get_device() -> Any:
    return _pahoe().default_device()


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


def _as_native_contiguous(arr: Any) -> np.ndarray:
    np_arr = np.asarray(arr)
    dt = np_arr.dtype
    if dt.byteorder not in ("=", "|"):
        np_arr = np_arr.astype(dt.newbyteorder("="), copy=True)
    return np.ascontiguousarray(np_arr)


def _pad_bytes_u32(raw_bytes: np.ndarray) -> tuple[np.ndarray, int]:
    """Pad a 1D uint8 array to a multiple of 4 bytes and view as uint32."""
    flat = np.ascontiguousarray(raw_bytes.reshape(-1).view(np.uint8))
    nbytes = int(flat.size)
    nwords = (nbytes + 3) // 4
    padded_len = nwords * 4
    if padded_len == nbytes:
        u32 = np.ascontiguousarray(flat.view(np.uint32))
    else:
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[:nbytes] = flat
        u32 = padded.view(np.uint32)
    return u32, nbytes


def _unpack_u32_bytes(gpu_u32: Any, nbytes: int) -> np.ndarray:
    raw = gpu_u32.to_numpy().view(np.uint8)
    return np.ascontiguousarray(raw[:nbytes])


def _dtype_name_from_zdtype(zdtype: Any) -> str:
    return str(np.dtype(zdtype.to_native_dtype()).name)


def _validate_int_dtype(name: Any, param: str = "dtype") -> str:
    if not isinstance(name, str) or name not in _INT_SPECS:
        raise ValueError(f"{param} must be one of {_INT_DTYPES}, got {name!r}")
    return name


def _validate_float_dtype(name: Any, param: str = "dtype") -> str:
    if not isinstance(name, str) or name not in _FLOAT_DTYPES:
        raise ValueError(f"{param} must be one of {_FLOAT_DTYPES}, got {name!r}")
    return name


def _require_f64(dev: Any, caller: str) -> None:
    if not dev.info().has_float64:
        raise RuntimeError(
            f"{caller} with float64 requires Vulkan shaderFloat64, which is unavailable on {dev.name}."
        )


def _pack_f64_bits(val: float) -> tuple[int, int]:
    lo, hi = struct.unpack("<II", struct.pack("<d", float(val)))
    return int(lo), int(hi)


def _pack_f32_bits(val: float) -> int:
    (bits,) = struct.unpack("<I", struct.pack("<f", np.float32(val)))
    return int(bits)


# ---------------------------------------------------------------------------
# Slang compute shaders (pure integer packing; zero 8/16-bit storage needed)
# ---------------------------------------------------------------------------

_BITROUND_F32_SRC = r"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC { uint n; uint shift; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint bits = src.Load(i * 4u);
    uint shift = pc.shift;
    uint exp = (bits >> 23u) & 0xFFu;
    if (shift == 0u || exp == 0xFFu || (bits & 0x7FFFFFFFu) == 0u) {
        dst.Store(i * 4u, bits);
        return;
    }
    uint half_val = 1u << (shift - 1u);
    uint lsb = (bits >> shift) & 1u;
    uint rounded = bits + (half_val - 1u) + lsb;
    uint mask = ~((1u << shift) - 1u);
    dst.Store(i * 4u, rounded & mask);
}
"""

_BITROUND_F64_SRC = r"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC { uint n; uint shift; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint2 v = src.Load2(i * 8u);
    uint lo = v.x;
    uint hi = v.y;
    uint shift = pc.shift;
    uint exp = (hi >> 20u) & 0x7FFu;
    if (shift == 0u || exp == 0x7FFu || (((hi & 0x7FFFFFFFu) | lo) == 0u)) {
        dst.Store2(i * 8u, v);
        return;
    }
    uint new_lo = lo;
    uint new_hi = hi;
    if (shift < 32u) {
        uint half_lo = 1u << (shift - 1u);
        uint lsb = (lo >> shift) & 1u;
        uint add_lo = (half_lo - 1u) + lsb;
        new_lo = lo + add_lo;
        uint carry = (new_lo < lo) ? 1u : 0u;
        new_hi = hi + carry;
        new_lo &= ~((1u << shift) - 1u);
    } else if (shift == 32u) {
        uint lsb = hi & 1u;
        uint add_lo = 0x7FFFFFFFu + lsb;
        new_lo = lo + add_lo;
        uint carry = (new_lo < lo) ? 1u : 0u;
        new_hi = hi + carry;
        new_lo = 0u;
    } else {
        uint hs = shift - 32u;
        uint lsb = (hi >> hs) & 1u;
        uint add_lo = (lsb != 0u) ? 0u : 0xFFFFFFFFu;
        uint add_hi = ((1u << (hs - 1u)) - 1u) + lsb;
        new_lo = lo + add_lo;
        uint carry = (new_lo < lo) ? 1u : 0u;
        new_hi = hi + add_hi + carry;
        new_lo = 0u;
        new_hi &= ~((1u << hs) - 1u);
    }
    dst.Store2(i * 8u, uint2(new_lo, new_hi));
}
"""


def _build_fso_encode_src(src_dtype: str, dst_dtype: str) -> str:
    itemsize, is_signed, lo_val, hi_val = _INT_SPECS[dst_dtype]
    elems_per_word = 4 // itemsize
    bits = itemsize * 8
    elem_mask = (1 << bits) - 1

    if src_dtype == "float32":
        load_val = "float x = asfloat(src.Load(idx * 4u));"
        offset_expr = "float offset = asfloat(pc.offset_lo);"
        scale_expr = "float scale = asfloat(pc.scale_lo);"
        calc_val = "float v = round((x - offset) * scale);"
        if dst_dtype == "int32":
            clamp_expr = (
                "if (isnan(v)) return 0u;\n"
                "    if (v >= 2147483648.0f) return 0x7FFFFFFFu;\n"
                "    if (v <= -2147483648.0f) return 0x80000000u;\n"
                "    return asuint(int(v));"
            )
        elif dst_dtype == "uint32":
            clamp_expr = (
                "if (isnan(v) || v <= 0.0f) return 0u;\n"
                "    if (v >= 4294967296.0f) return 0xFFFFFFFFu;\n"
                "    return uint(v);"
            )
        elif is_signed:
            clamp_expr = (
                "if (isnan(v)) return 0u;\n"
                f"    v = clamp(v, {float(lo_val):.1f}f, {float(hi_val):.1f}f);\n"
                f"    return asuint(int(v)) & 0x{elem_mask:X}u;"
            )
        else:
            clamp_expr = (
                "if (isnan(v) || v <= 0.0f) return 0u;\n"
                f"    v = min(v, {float(hi_val):.1f}f);\n"
                f"    return uint(v) & 0x{elem_mask:X}u;"
            )
    else:
        load_val = (
            "uint2 xu = src.Load2(idx * 8u);\n"
            "    double x = bit_cast<double>(uint64_t(xu.x) | (uint64_t(xu.y) << 32u));"
        )
        offset_expr = (
            "double offset = bit_cast<double>(uint64_t(pc.offset_lo) | (uint64_t(pc.offset_hi) << 32u));"
        )
        scale_expr = (
            "double scale = bit_cast<double>(uint64_t(pc.scale_lo) | (uint64_t(pc.scale_hi) << 32u));"
        )
        # Matches shaders/array/unary_f64.slang::_rint_even: portable across
        # RADV, Lavapipe, NVIDIA, and Intel ANV (avoids round(double) tie bugs).
        calc_val = (
            "double raw_v = (x - offset) * scale;\n"
            "    double v = raw_v;\n"
            "    if (!isnan(raw_v) && !isinf(raw_v) && raw_v != 0.0lf) {\n"
            "        double r = floor(raw_v);\n"
            "        double frac = raw_v - r;\n"
            "        if (frac > 0.5lf) {\n"
            "            r = r + 1.0lf;\n"
            "        } else if (frac == 0.5lf) {\n"
            "            double half_r = r * 0.5lf;\n"
            "            if (half_r != floor(half_r)) r = r + 1.0lf;\n"
            "        }\n"
            "        v = r;\n"
            "    }"
        )
        if is_signed:
            clamp_expr = (
                "if (isnan(v)) return 0u;\n"
                f"    v = clamp(v, {float(lo_val):.1f}lf, {float(hi_val):.1f}lf);\n"
                f"    return asuint(int(v)) & 0x{elem_mask:X}u;"
            )
        else:
            clamp_expr = (
                "if (isnan(v) || v <= 0.0lf) return 0u;\n"
                f"    v = min(v, {float(hi_val):.1f}lf);\n"
                f"    return uint(v) & 0x{elem_mask:X}u;"
            )

    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC {{
    uint n;
    uint n_words;
    uint offset_lo;
    uint offset_hi;
    uint scale_lo;
    uint scale_hi;
}};
[[vk::push_constant]] ConstantBuffer<PC> pc;

static uint quant_one(uint idx) {{
    {load_val}
    {offset_expr}
    {scale_expr}
    {calc_val}
    {clamp_expr}
}}

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * {elems_per_word}u;
    uint packed = 0u;
    for (uint k = 0u; k < {elems_per_word}u; ++k) {{
        uint idx = base + k;
        if (idx < pc.n) {{
            packed |= (quant_one(idx) << (k * {bits}u));
        }}
    }}
    dst.Store(w * 4u, packed);
}}
"""


def _build_fso_decode_src(src_dtype: str, dst_dtype: str) -> str:
    itemsize, is_signed, _, _ = _INT_SPECS[src_dtype]
    elems_per_word = 4 // itemsize
    bits = itemsize * 8
    elem_mask = (1 << bits) - 1
    shift_ext = 32 - bits

    if is_signed:
        if itemsize == 4:
            unpack_expr = "int sv = asint(raw);"
        else:
            unpack_expr = f"int sv = (asint(raw) << {shift_ext}u) >> {shift_ext}u;"
        val_f32 = "float(sv)"
        val_f64 = "double(sv)"
    else:
        val_f32 = "float(raw)"
        val_f64 = "double(raw)"

    if dst_dtype == "float32":
        if is_signed:
            out_expr = f"{unpack_expr}\n    float outv = ({val_f32} / asfloat(pc.scale_lo)) + asfloat(pc.offset_lo);"
        else:
            out_expr = f"float outv = ({val_f32} / asfloat(pc.scale_lo)) + asfloat(pc.offset_lo);"
        store_expr = "dst.Store(idx * 4u, asuint(outv));"
    else:
        offset_expr = (
            "double offset = bit_cast<double>(uint64_t(pc.offset_lo) | (uint64_t(pc.offset_hi) << 32u));"
        )
        scale_expr = (
            "double scale = bit_cast<double>(uint64_t(pc.scale_lo) | (uint64_t(pc.scale_hi) << 32u));"
        )
        if is_signed:
            out_expr = f"{unpack_expr}\n    {offset_expr}\n    {scale_expr}\n    double outv = ({val_f64} / scale) + offset;"
        else:
            out_expr = f"{offset_expr}\n    {scale_expr}\n    double outv = ({val_f64} / scale) + offset;"
        store_expr = (
            "uint64_t obits = bit_cast<uint64_t>(outv);\n"
            "    dst.Store2(idx * 8u, uint2(uint(obits), uint(obits >> 32u)));"
        )

    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC {{
    uint n;
    uint offset_lo;
    uint offset_hi;
    uint scale_lo;
    uint scale_hi;
}};
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint idx = tid.x;
    if (idx >= pc.n) return;
    uint w = idx / {elems_per_word}u;
    uint lane = idx % {elems_per_word}u;
    uint word = src.Load(w * 4u);
    uint raw = (word >> (lane * {bits}u)) & 0x{elem_mask:X}u;
    {out_expr}
    {store_expr}
}}
"""


def _build_delta_encode_src(dtype: str) -> str:
    itemsize, _, _, _ = _INT_SPECS[dtype]
    elems_per_word = 4 // itemsize
    bits = itemsize * 8
    elem_mask = (1 << bits) - 1
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC {{ uint n; uint n_words; uint row_len; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;

static uint read_elem(uint idx) {{
    uint w = idx / {elems_per_word}u;
    uint lane = idx % {elems_per_word}u;
    return (src.Load(w * 4u) >> (lane * {bits}u)) & 0x{elem_mask:X}u;
}}

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * {elems_per_word}u;
    uint packed = 0u;
    for (uint k = 0u; k < {elems_per_word}u; ++k) {{
        uint idx = base + k;
        if (idx < pc.n) {{
            uint col = idx % pc.row_len;
            uint cur = read_elem(idx);
            uint val = (col == 0u) ? cur : ((cur - read_elem(idx - 1u)) & 0x{elem_mask:X}u);
            packed |= (val << (k * {bits}u));
        }}
    }}
    dst.Store(w * 4u, packed);
}}
"""


def _build_unpack_to_i32_src(dtype: str) -> str:
    itemsize, _, _, _ = _INT_SPECS[dtype]
    elems_per_word = 4 // itemsize
    bits = itemsize * 8
    elem_mask = (1 << bits) - 1
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC {{ uint n; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint idx = tid.x;
    if (idx >= pc.n) return;
    uint w = idx / {elems_per_word}u;
    uint lane = idx % {elems_per_word}u;
    uint raw = (src.Load(w * 4u) >> (lane * {bits}u)) & 0x{elem_mask:X}u;
    dst.Store(idx * 4u, raw);
}}
"""


def _build_pack_from_i32_src(dtype: str) -> str:
    itemsize, _, _, _ = _INT_SPECS[dtype]
    elems_per_word = 4 // itemsize
    bits = itemsize * 8
    elem_mask = (1 << bits) - 1
    return f"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC {{ uint n; uint n_words; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * {elems_per_word}u;
    uint packed = 0u;
    for (uint k = 0u; k < {elems_per_word}u; ++k) {{
        uint idx = base + k;
        if (idx < pc.n) {{
            uint raw = src.Load(idx * 4u) & 0x{elem_mask:X}u;
            packed |= (raw << (k * {bits}u));
        }}
    }}
    dst.Store(w * 4u, packed);
}}
"""


_BYTE_SHUFFLE_ENCODE_SRC = r"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC { uint nbytes; uint n_words; uint n_elems; uint elem_size; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

static uint read_byte(uint pos) {
    uint w = pos >> 2u;
    uint lane = pos & 3u;
    return (src.Load(w * 4u) >> (lane * 8u)) & 0xFFu;
}

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * 4u;
    uint word = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        uint o = base + k;
        if (o < pc.nbytes) {
            uint plane = o / pc.n_elems;
            uint elem = o % pc.n_elems;
            uint src_pos = elem * pc.elem_size + plane;
            word |= (read_byte(src_pos) << (k * 8u));
        }
    }
    dst.Store(w * 4u, word);
}
"""

_BYTE_SHUFFLE_DECODE_SRC = r"""
[[vk::binding(0, 0)]] ByteAddressBuffer src;
[[vk::binding(1, 0)]] RWByteAddressBuffer dst;
struct PC { uint nbytes; uint n_words; uint n_elems; uint elem_size; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

static uint read_byte(uint pos) {
    uint w = pos >> 2u;
    uint lane = pos & 3u;
    return (src.Load(w * 4u) >> (lane * 8u)) & 0xFFu;
}

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.n_words) return;
    uint base = w * 4u;
    uint word = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        uint o = base + k;
        if (o < pc.nbytes) {
            uint elem = o / pc.elem_size;
            uint plane = o % pc.elem_size;
            uint src_pos = plane * pc.n_elems + elem;
            word |= (read_byte(src_pos) << (k * 8u));
        }
    }
    dst.Store(w * 4u, word);
}
"""


# ---------------------------------------------------------------------------
# GPU execution helpers
# ---------------------------------------------------------------------------


def _run_bitround(arr: np.ndarray, keepbits: int) -> np.ndarray:
    arr = _as_native_contiguous(arr)
    dt_name = arr.dtype.name
    if dt_name == "float32":
        mantissa = 23
        src = _BITROUND_F32_SRC
        kkey = "bitround_f32"
        view_dtype = np.uint32
    elif dt_name == "float64":
        mantissa = 52
        src = _BITROUND_F64_SRC
        kkey = "bitround_f64"
        view_dtype = np.uint32
    else:
        raise ValueError(f"pahoe.bitround only supports float32 and float64, got {dt_name}")
    shift = mantissa - int(keepbits)
    if arr.size == 0 or shift == 0:
        return arr.copy()

    pahoe = _pahoe()
    dev = _get_device()
    kern = _get_kernel(dev, kkey, src)
    n = int(arr.size)
    flat_u32 = np.ascontiguousarray(arr.reshape(-1).view(view_dtype))
    gpu_src = pahoe.asarray(flat_u32, device=dev)
    gpu_dst = pahoe.zeros(flat_u32.shape, dtype=pahoe.uint32, device=dev)
    grid = ((n + 63) // 64, 1, 1)
    kern(src=gpu_src, dst=gpu_dst, n=n, shift=shift, grid=grid)
    out = gpu_dst.to_numpy().view(arr.dtype).reshape(arr.shape)
    return np.ascontiguousarray(out)


def _run_fso_encode(arr: np.ndarray, offset: float, scale: float, src_dtype: str, dst_dtype: str) -> np.ndarray:
    arr = _as_native_contiguous(arr)
    if arr.dtype.name != src_dtype:
        arr = arr.astype(np.dtype(src_dtype), copy=False)
    dst_np_dt = np.dtype(dst_dtype)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=dst_np_dt)

    pahoe = _pahoe()
    dev = _get_device()
    if src_dtype == "float64":
        _require_f64(dev, "FixedScaleOffsetCodec")
        offset_lo, offset_hi = _pack_f64_bits(offset)
        scale_lo, scale_hi = _pack_f64_bits(scale)
    else:
        offset_lo, offset_hi = _pack_f32_bits(offset), 0
        scale_lo, scale_hi = _pack_f32_bits(scale), 0

    itemsize = _INT_SPECS[dst_dtype][0]
    n = int(arr.size)
    nbytes = n * itemsize
    n_words = (nbytes + 3) // 4
    kkey = f"fso_enc_{src_dtype}_{dst_dtype}"
    kern = _get_kernel(dev, kkey, _build_fso_encode_src(src_dtype, dst_dtype))
    flat_u32 = np.ascontiguousarray(arr.reshape(-1).view(np.uint32))
    gpu_src = pahoe.asarray(flat_u32, device=dev)
    gpu_dst = pahoe.zeros((n_words,), dtype=pahoe.uint32, device=dev)
    grid = ((n_words + 63) // 64, 1, 1)
    kern(
        src=gpu_src,
        dst=gpu_dst,
        n=n,
        n_words=n_words,
        offset_lo=offset_lo,
        offset_hi=offset_hi,
        scale_lo=scale_lo,
        scale_hi=scale_hi,
        grid=grid,
    )
    return _unpack_u32_bytes(gpu_dst, nbytes).view(dst_np_dt).reshape(arr.shape).copy()


def _run_fso_decode(arr: np.ndarray, offset: float, scale: float, src_dtype: str, dst_dtype: str) -> np.ndarray:
    arr = _as_native_contiguous(arr)
    dst_np_dt = np.dtype(dst_dtype)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=dst_np_dt)

    pahoe = _pahoe()
    dev = _get_device()
    if dst_dtype == "float64":
        _require_f64(dev, "FixedScaleOffsetCodec")
        offset_lo, offset_hi = _pack_f64_bits(offset)
        scale_lo, scale_hi = _pack_f64_bits(scale)
        out_words = int(arr.size) * 2
    else:
        offset_lo, offset_hi = _pack_f32_bits(offset), 0
        scale_lo, scale_hi = _pack_f32_bits(scale), 0
        out_words = int(arr.size)

    src_u32, _ = _pad_bytes_u32(arr)
    kkey = f"fso_dec_{src_dtype}_{dst_dtype}"
    kern = _get_kernel(dev, kkey, _build_fso_decode_src(src_dtype, dst_dtype))
    gpu_src = pahoe.asarray(src_u32, device=dev)
    gpu_dst = pahoe.zeros((out_words,), dtype=pahoe.uint32, device=dev)
    n = int(arr.size)
    grid = ((n + 63) // 64, 1, 1)
    kern(
        src=gpu_src,
        dst=gpu_dst,
        n=n,
        offset_lo=offset_lo,
        offset_hi=offset_hi,
        scale_lo=scale_lo,
        scale_hi=scale_hi,
        grid=grid,
    )
    return np.ascontiguousarray(gpu_dst.to_numpy().view(dst_np_dt).reshape(arr.shape))


def _encode_fso_scalar(val: Any, offset: float, scale: float, dst_dtype: str) -> Any:
    dst_np_dt = np.dtype(dst_dtype)
    _, _, lo_val, hi_val = _INT_SPECS[dst_dtype]
    fv = float(val)
    if not math.isfinite(fv):
        return dst_np_dt.type(0)
    q = float(np.rint((fv - float(offset)) * float(scale)))
    if not math.isfinite(q):
        return dst_np_dt.type(0)
    if q < lo_val:
        q = float(lo_val)
    elif q > hi_val:
        q = float(hi_val)
    return dst_np_dt.type(int(q))


def _run_delta_encode(arr: np.ndarray, dtype: str, axis: int) -> np.ndarray:
    arr = _as_native_contiguous(arr)
    np_dt = np.dtype(dtype)
    if arr.dtype.name != dtype:
        arr = arr.astype(np_dt, copy=False)
    if arr.size == 0:
        return arr.copy()
    if arr.ndim == 0:
        return arr.copy()

    norm_axis = axis if axis >= 0 else axis + arr.ndim
    moved = np.ascontiguousarray(np.moveaxis(arr, norm_axis, -1))
    moved_shape = moved.shape
    row_len = int(moved_shape[-1])
    n = int(moved.size)
    itemsize = _INT_SPECS[dtype][0]
    nbytes = n * itemsize
    n_words = (nbytes + 3) // 4

    pahoe = _pahoe()
    dev = _get_device()
    src_u32, _ = _pad_bytes_u32(moved)
    kern = _get_kernel(dev, f"delta_enc_{dtype}", _build_delta_encode_src(dtype))
    gpu_src = pahoe.asarray(src_u32, device=dev)
    gpu_dst = pahoe.zeros((n_words,), dtype=pahoe.uint32, device=dev)
    grid = ((n_words + 63) // 64, 1, 1)
    kern(src=gpu_src, dst=gpu_dst, n=n, n_words=n_words, row_len=row_len, grid=grid)
    out_moved = _unpack_u32_bytes(gpu_dst, nbytes).view(np_dt).reshape(moved_shape)
    return np.ascontiguousarray(np.moveaxis(out_moved, -1, norm_axis))


def _run_delta_decode(arr: np.ndarray, dtype: str, axis: int) -> np.ndarray:
    arr = _as_native_contiguous(arr)
    np_dt = np.dtype(dtype)
    if arr.size == 0 or arr.ndim == 0:
        return arr.astype(np_dt, copy=True)

    norm_axis = axis if axis >= 0 else axis + arr.ndim
    moved = np.ascontiguousarray(np.moveaxis(arr, norm_axis, -1))
    moved_shape = moved.shape
    row_len = int(moved_shape[-1])
    n = int(moved.size)
    rows = n // row_len
    itemsize = _INT_SPECS[dtype][0]
    nbytes = n * itemsize
    n_words = (nbytes + 3) // 4

    pahoe = _pahoe()
    dev = _get_device()
    if itemsize == 4:
        gpu_i32 = pahoe.asarray(moved.reshape(rows, row_len).view(np.int32), dtype=pahoe.int32, device=dev)
        gpu_sum = np.cumsum(gpu_i32, axis=-1)
        out_moved = np.ascontiguousarray(gpu_sum.to_numpy().view(np_dt).reshape(moved_shape))
    else:
        src_u32, _ = _pad_bytes_u32(moved)
        unpack_k = _get_kernel(dev, f"delta_unpack_{dtype}", _build_unpack_to_i32_src(dtype))
        pack_k = _get_kernel(dev, f"delta_pack_{dtype}", _build_pack_from_i32_src(dtype))
        gpu_src = pahoe.asarray(src_u32, device=dev)
        gpu_i32 = pahoe.zeros((rows, row_len), dtype=pahoe.int32, device=dev)
        unpack_k(src=gpu_src, dst=gpu_i32, n=n, grid=((n + 63) // 64, 1, 1))
        gpu_sum = np.cumsum(gpu_i32, axis=-1)
        gpu_dst = pahoe.zeros((n_words,), dtype=pahoe.uint32, device=dev)
        pack_k(src=gpu_sum, dst=gpu_dst, n=n, n_words=n_words, grid=((n_words + 63) // 64, 1, 1))
        out_moved = _unpack_u32_bytes(gpu_dst, nbytes).view(np_dt).reshape(moved_shape)

    return np.ascontiguousarray(np.moveaxis(out_moved, -1, norm_axis))


def _run_byte_shuffle(raw: np.ndarray, elementsize: int, *, decode: bool) -> np.ndarray:
    flat = np.ascontiguousarray(np.asarray(raw).reshape(-1).view(np.uint8))
    nbytes = int(flat.size)
    if elementsize < 1:
        raise ValueError(f"elementsize must be >= 1, got {elementsize}")
    if nbytes % elementsize != 0:
        raise ValueError(
            f"ByteShuffleCodec input length {nbytes} is not divisible by elementsize {elementsize}"
        )
    if nbytes == 0 or elementsize == 1:
        return flat.copy()

    n_elems = nbytes // elementsize
    src_u32, _ = _pad_bytes_u32(flat)
    n_words = int(src_u32.size)
    pahoe = _pahoe()
    dev = _get_device()
    kkey = "byte_shuffle_dec" if decode else "byte_shuffle_enc"
    src = _BYTE_SHUFFLE_DECODE_SRC if decode else _BYTE_SHUFFLE_ENCODE_SRC
    kern = _get_kernel(dev, kkey, src)
    gpu_src = pahoe.asarray(src_u32, device=dev)
    gpu_dst = pahoe.zeros((n_words,), dtype=pahoe.uint32, device=dev)
    kern(
        src=gpu_src,
        dst=gpu_dst,
        nbytes=nbytes,
        n_words=n_words,
        n_elems=n_elems,
        elem_size=int(elementsize),
        grid=((n_words + 63) // 64, 1, 1),
    )
    return _unpack_u32_bytes(gpu_dst, nbytes)


# ---------------------------------------------------------------------------
# Lazy Zarr v3 codec class construction (PEP 562)
# ---------------------------------------------------------------------------


def _build_codec_classes() -> dict[str, type]:
    if _BUILT_CLASSES:
        return _BUILT_CLASSES

    _import_zarr()
    from zarr.abc.codec import ArrayArrayCodec, BytesBytesCodec
    from zarr.core.common import parse_named_configuration
    from zarr.core.dtype import parse_data_type

    @dataclass(frozen=True)
    class BitroundCodec(ArrayArrayCodec):
        """IEEE-754 mantissa bitrounding codec on Vulkan (``pahoe.bitround``)."""

        is_fixed_size = True
        keepbits: int

        def __init__(self, keepbits: int) -> None:
            if isinstance(keepbits, bool) or not isinstance(keepbits, int):
                raise ValueError(f"keepbits must be an integer, got {keepbits!r}")
            if keepbits < 0 or keepbits > 52:
                raise ValueError(f"keepbits must be in 0..52 (0..23 for float32), got {keepbits}")
            object.__setattr__(self, "keepbits", int(keepbits))

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> Any:
            _, cfg = parse_named_configuration(dict(data), "pahoe.bitround", require_configuration=True)
            if not isinstance(cfg, dict) or set(cfg.keys()) != {"keepbits"}:
                raise ValueError(f"pahoe.bitround configuration must contain only 'keepbits', got {cfg!r}")
            return cls(keepbits=cfg["keepbits"])

        def to_dict(self) -> dict[str, Any]:
            return {"name": "pahoe.bitround", "configuration": {"keepbits": self.keepbits}}

        def validate(self, *, shape: tuple[int, ...], dtype: Any, chunk_grid: Any) -> None:
            dt_name = _dtype_name_from_zdtype(dtype)
            if dt_name not in _FLOAT_DTYPES:
                raise ValueError(
                    f"pahoe.bitround only supports float32 and float64 arrays, got {dt_name}"
                )
            max_bits = 23 if dt_name == "float32" else 52
            if self.keepbits > max_bits:
                raise ValueError(
                    f"pahoe.bitround keepbits={self.keepbits} exceeds {dt_name} mantissa width ({max_bits})"
                )

        def _encode_sync(self, chunk_array: Any, _chunk_spec: Any) -> Any:
            out = _run_bitround(chunk_array.as_numpy_array(), self.keepbits)
            return chunk_array.__class__.from_numpy_array(out)

        def _decode_sync(self, chunk_array: Any, _chunk_spec: Any) -> Any:
            return chunk_array

        async def _encode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._encode_sync(chunk_data, chunk_spec)

        async def _decode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._decode_sync(chunk_data, chunk_spec)

        def compute_encoded_size(self, input_byte_length: int, _chunk_spec: Any) -> int:
            return input_byte_length

    @dataclass(frozen=True)
    class FixedScaleOffsetCodec(ArrayArrayCodec):
        """Quantizing fixed-scale-offset codec on Vulkan (``pahoe.fixed_scale_offset``)."""

        is_fixed_size = True
        offset: float
        scale: float
        dtype: str
        astype: str

        def __init__(
            self,
            offset: float,
            scale: float,
            dtype: str = "float32",
            astype: str = "int16",
        ) -> None:
            if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(float(offset)):
                raise ValueError(f"offset must be a finite number, got {offset!r}")
            if (
                isinstance(scale, bool)
                or not isinstance(scale, (int, float))
                or not math.isfinite(float(scale))
                or float(scale) == 0.0
            ):
                raise ValueError(f"scale must be a finite non-zero number, got {scale!r}")
            src_dt = _validate_float_dtype(dtype, "dtype")
            dst_dt = _validate_int_dtype(astype, "astype")
            object.__setattr__(self, "offset", float(offset))
            object.__setattr__(self, "scale", float(scale))
            object.__setattr__(self, "dtype", src_dt)
            object.__setattr__(self, "astype", dst_dt)

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> Any:
            _, cfg = parse_named_configuration(
                dict(data), "pahoe.fixed_scale_offset", require_configuration=True
            )
            if not isinstance(cfg, dict):
                raise ValueError(f"pahoe.fixed_scale_offset configuration must be a dict, got {cfg!r}")
            allowed = {"offset", "scale", "dtype", "astype"}
            extra = set(cfg.keys()) - allowed
            if extra:
                raise ValueError(f"Unexpected pahoe.fixed_scale_offset config keys: {sorted(extra)}")
            if "offset" not in cfg or "scale" not in cfg:
                raise ValueError("pahoe.fixed_scale_offset requires 'offset' and 'scale'")
            return cls(
                offset=cfg["offset"],
                scale=cfg["scale"],
                dtype=cfg.get("dtype", "float32"),
                astype=cfg.get("astype", "int16"),
            )

        def to_dict(self) -> dict[str, Any]:
            return {
                "name": "pahoe.fixed_scale_offset",
                "configuration": {
                    "offset": self.offset,
                    "scale": self.scale,
                    "dtype": self.dtype,
                    "astype": self.astype,
                },
            }

        def validate(self, *, shape: tuple[int, ...], dtype: Any, chunk_grid: Any) -> None:
            dt_name = _dtype_name_from_zdtype(dtype)
            if dt_name != self.dtype:
                raise ValueError(
                    f"pahoe.fixed_scale_offset configured for dtype={self.dtype!r}, "
                    f"but array has dtype={dt_name!r}"
                )

        def resolve_metadata(self, chunk_spec: Any) -> Any:
            target_zdtype = parse_data_type(np.dtype(self.astype), zarr_format=3)
            new_fill = _encode_fso_scalar(chunk_spec.fill_value, self.offset, self.scale, self.astype)
            return replace(chunk_spec, dtype=target_zdtype, fill_value=new_fill)

        def _encode_sync(self, chunk_array: Any, _chunk_spec: Any) -> Any:
            out = _run_fso_encode(
                chunk_array.as_numpy_array(), self.offset, self.scale, self.dtype, self.astype
            )
            return chunk_array.__class__.from_numpy_array(out)

        def _decode_sync(self, chunk_array: Any, _chunk_spec: Any) -> Any:
            out = _run_fso_decode(
                chunk_array.as_numpy_array(), self.offset, self.scale, self.astype, self.dtype
            )
            return chunk_array.__class__.from_numpy_array(out)

        async def _encode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._encode_sync(chunk_data, chunk_spec)

        async def _decode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._decode_sync(chunk_data, chunk_spec)

        def compute_encoded_size(self, input_byte_length: int, _chunk_spec: Any) -> int:
            src_itemsize = np.dtype(self.dtype).itemsize
            dst_itemsize = _INT_SPECS[self.astype][0]
            if input_byte_length % src_itemsize != 0:
                raise ValueError(
                    f"Input byte length {input_byte_length} not divisible by {self.dtype} itemsize {src_itemsize}"
                )
            return (input_byte_length // src_itemsize) * dst_itemsize

    @dataclass(frozen=True)
    class DeltaCodec(ArrayArrayCodec):
        """Lossless modular 1st-order integer delta codec on Vulkan (``pahoe.delta``)."""

        is_fixed_size = True
        dtype: Optional[str]
        axis: int

        def __init__(self, dtype: Optional[str] = None, axis: int = -1) -> None:
            if dtype is not None:
                dtype = _validate_int_dtype(dtype, "dtype")
            if isinstance(axis, bool) or not isinstance(axis, int):
                raise ValueError(f"axis must be an integer, got {axis!r}")
            object.__setattr__(self, "dtype", dtype)
            object.__setattr__(self, "axis", int(axis))

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> Any:
            _, cfg = parse_named_configuration(dict(data), "pahoe.delta", require_configuration=False)
            cfg = cfg or {}
            if not isinstance(cfg, dict):
                raise ValueError(f"pahoe.delta configuration must be a dict, got {cfg!r}")
            extra = set(cfg.keys()) - {"dtype", "axis"}
            if extra:
                raise ValueError(f"Unexpected pahoe.delta config keys: {sorted(extra)}")
            return cls(dtype=cfg.get("dtype"), axis=cfg.get("axis", -1))

        def to_dict(self) -> dict[str, Any]:
            cfg: dict[str, Any] = {"axis": self.axis}
            if self.dtype is not None:
                cfg["dtype"] = self.dtype
            return {"name": "pahoe.delta", "configuration": cfg}

        def evolve_from_array_spec(self, array_spec: Any) -> Any:
            dt_name = _dtype_name_from_zdtype(array_spec.dtype)
            _validate_int_dtype(dt_name, "array dtype")
            if self.dtype is not None and self.dtype != dt_name:
                raise ValueError(
                    f"pahoe.delta configured for dtype={self.dtype!r}, but upstream dtype is {dt_name!r}"
                )
            ndim = array_spec.ndim
            if ndim > 0 and not (-ndim <= self.axis < ndim):
                raise ValueError(f"pahoe.delta axis={self.axis} is out of bounds for ndim={ndim}")
            norm_axis = self.axis if (ndim == 0 or self.axis >= 0) else self.axis + ndim
            new_dt = self.dtype if self.dtype is not None else dt_name
            if new_dt != self.dtype or norm_axis != self.axis:
                return replace(self, dtype=new_dt, axis=norm_axis)
            return self

        def validate(self, *, shape: tuple[int, ...], dtype: Any, chunk_grid: Any) -> None:
            # Zarr 3.5's ArrayV3Metadata._validate_metadata() re-passes the root array's
            # dtype (e.g. float32 before FixedScaleOffsetCodec) after evolve_from_array_spec()
            # already validated the actual upstream dtype and locked self.dtype.
            if self.dtype is None:
                dt_name = _dtype_name_from_zdtype(dtype)
                if dt_name not in _INT_SPECS:
                    raise ValueError(f"pahoe.delta only supports integer dtypes {_INT_DTYPES}, got {dt_name!r}")
            ndim = len(shape)
            if ndim > 0 and not (-ndim <= self.axis < ndim):
                raise ValueError(f"pahoe.delta axis={self.axis} is out of bounds for shape {shape}")

        def _encode_sync(self, chunk_array: Any, chunk_spec: Any) -> Any:
            dt_name = self.dtype or _dtype_name_from_zdtype(chunk_spec.dtype)
            out = _run_delta_encode(chunk_array.as_numpy_array(), dt_name, self.axis)
            return chunk_array.__class__.from_numpy_array(out)

        def _decode_sync(self, chunk_array: Any, chunk_spec: Any) -> Any:
            dt_name = self.dtype or _dtype_name_from_zdtype(chunk_spec.dtype)
            out = _run_delta_decode(chunk_array.as_numpy_array(), dt_name, self.axis)
            return chunk_array.__class__.from_numpy_array(out)

        async def _encode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._encode_sync(chunk_data, chunk_spec)

        async def _decode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._decode_sync(chunk_data, chunk_spec)

        def compute_encoded_size(self, input_byte_length: int, _chunk_spec: Any) -> int:
            return input_byte_length

    @dataclass(frozen=True)
    class ByteShuffleCodec(BytesBytesCodec):
        """Byte-plane shuffle codec on Vulkan (``pahoe.byte_shuffle``)."""

        is_fixed_size = True
        elementsize: Optional[int]

        def __init__(self, elementsize: Optional[int] = None) -> None:
            if elementsize is not None:
                if isinstance(elementsize, bool) or not isinstance(elementsize, int) or elementsize < 1:
                    raise ValueError(f"elementsize must be a positive integer, got {elementsize!r}")
                elementsize = int(elementsize)
            object.__setattr__(self, "elementsize", elementsize)

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> Any:
            _, cfg = parse_named_configuration(
                dict(data), "pahoe.byte_shuffle", require_configuration=False
            )
            cfg = cfg or {}
            if not isinstance(cfg, dict):
                raise ValueError(f"pahoe.byte_shuffle configuration must be a dict, got {cfg!r}")
            extra = set(cfg.keys()) - {"elementsize"}
            if extra:
                raise ValueError(f"Unexpected pahoe.byte_shuffle config keys: {sorted(extra)}")
            return cls(elementsize=cfg.get("elementsize"))

        def to_dict(self) -> dict[str, Any]:
            if self.elementsize is None:
                return {"name": "pahoe.byte_shuffle"}
            return {"name": "pahoe.byte_shuffle", "configuration": {"elementsize": self.elementsize}}

        def evolve_from_array_spec(self, array_spec: Any) -> Any:
            if self.elementsize is None:
                itemsize = int(np.dtype(array_spec.dtype.to_native_dtype()).itemsize)
                if itemsize < 1:
                    raise ValueError(
                        f"pahoe.byte_shuffle requires a fixed-width dtype (itemsize >= 1), got {array_spec.dtype}"
                    )
                return replace(self, elementsize=itemsize)
            return self

        def validate(self, *, shape: tuple[int, ...], dtype: Any, chunk_grid: Any) -> None:
            if self.elementsize is not None and self.elementsize < 1:
                raise ValueError(f"elementsize must be >= 1, got {self.elementsize}")

        def _resolve_elem_size(self, chunk_spec: Any) -> int:
            if self.elementsize is not None:
                return self.elementsize
            itemsize = int(np.dtype(chunk_spec.dtype.to_native_dtype()).itemsize)
            if itemsize < 1:
                raise ValueError(
                    f"pahoe.byte_shuffle requires a positive elementsize, got {chunk_spec.dtype}"
                )
            return itemsize

        def _encode_sync(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
            out = _run_byte_shuffle(
                chunk_bytes.as_numpy_array(), self._resolve_elem_size(chunk_spec), decode=False
            )
            return chunk_spec.prototype.buffer.from_array_like(out)

        def _decode_sync(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
            out = _run_byte_shuffle(
                chunk_bytes.as_numpy_array(), self._resolve_elem_size(chunk_spec), decode=True
            )
            return chunk_spec.prototype.buffer.from_array_like(out)

        async def _encode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._encode_sync(chunk_data, chunk_spec)

        async def _decode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
            return self._decode_sync(chunk_data, chunk_spec)

        def compute_encoded_size(self, input_byte_length: int, _chunk_spec: Any) -> int:
            return input_byte_length

    for cls in (BitroundCodec, FixedScaleOffsetCodec, DeltaCodec, ByteShuffleCodec):
        cls.__module__ = __name__
        cls.__qualname__ = cls.__name__
        _BUILT_CLASSES[cls.__name__] = cls

    globals().update(_BUILT_CLASSES)
    return _BUILT_CLASSES


def register_codecs() -> dict[str, type]:
    """Explicitly register all four ``pahoe.*`` codecs in Zarr v3's runtime registry."""
    _import_zarr()
    from zarr.registry import register_codec

    classes = _build_codec_classes()
    mapping = {
        "pahoe.bitround": classes["BitroundCodec"],
        "pahoe.fixed_scale_offset": classes["FixedScaleOffsetCodec"],
        "pahoe.delta": classes["DeltaCodec"],
        "pahoe.byte_shuffle": classes["ByteShuffleCodec"],
    }
    for name, cls in mapping.items():
        register_codec(name, cls)
    return mapping


def __getattr__(name: str) -> Any:
    if name in ("BitroundCodec", "FixedScaleOffsetCodec", "DeltaCodec", "ByteShuffleCodec"):
        return _build_codec_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

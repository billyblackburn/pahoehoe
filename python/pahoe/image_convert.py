"""M2 GPU image conversion kernels (NV12↔RGBA, format conversion, resize/blit).

Conversions run entirely on Vulkan: source images are sampled through the M1
image/sampler ABI (``Texture2D`` + ``SamplerState``), converted in Slang, and
written into tightly packed GPU buffers that are copied into the destination
image via zero-host-transfer ``pahoe.Image`` plane copies. No intermediate
``to_numpy()`` calls occur; ``Device.stats()`` upload/download counters stay at
zero for every conversion path.

Color conversion defaults to full-range BT.601 and can be switched with
``matrix="bt601" | "bt709"`` and ``range="full" | "limited"`` for NV12 ↔ RGB.
Values are normalized floats in ``[0, 1]``; ``rgba8_srgb`` sources are hardware
decoded to linear on sample and ``rgba8_srgb`` targets are sRGB-encoded on write.
"""

from __future__ import annotations

import builtins
from typing import Any, Optional

import numpy as np

_CHANNELS = {
    "rgba8": 4,
    "rgba8_srgb": 4,
    "bgra8": 4,
    "r8": 1,
    "rg8": 2,
    "rgba16f": 4,
    "r32f": 1,
    "rgba32f": 4,
    "nv12": 0,  # special multi-plane format
}
_SINGLE_PLANE = frozenset(f for f in _CHANNELS if f != "nv12")

_MATRICES = {
    "bt601": (0.299, 0.587, 0.114),
    "bt709": (0.2126, 0.7152, 0.0722),
}
_RANGES = ("full", "limited")
_FILTERS = ("nearest", "linear")


def _normalize_format(fmt: Any) -> str:
    name = str(fmt).strip().lower()
    if name not in _CHANNELS:
        raise ValueError(
            f"Unsupported image format {fmt!r}; expected one of {', '.join(sorted(_CHANNELS))}"
        )
    return name


def _normalize_filter(filter_name: Any) -> str:
    name = str(filter_name).strip().lower()
    if name not in _FILTERS:
        raise ValueError(f"Unsupported resize filter {filter_name!r}; expected 'nearest' or 'linear'")
    return name


def _normalize_color(matrix: Any, range_mode: Any) -> tuple[str, str]:
    m = str(matrix).strip().lower()
    if m not in _MATRICES:
        raise ValueError(f"Unsupported YUV matrix {matrix!r}; expected 'bt601' or 'bt709'")
    r = str(range_mode).strip().lower()
    if r not in _RANGES:
        raise ValueError(f"Unsupported YUV range {range_mode!r}; expected 'full' or 'limited'")
    return m, r


def format_natural_shape_dtype(fmt: str, width: int, height: int) -> tuple[tuple[int, ...], np.dtype]:
    fmt = _normalize_format(fmt)
    if fmt == "nv12":
        if width % 2 or height % 2:
            raise ValueError(f"NV12 requires even width/height, got {width}x{height}")
        raise ValueError("NV12 has two planes; use plane_geometry()")
    ch = _CHANNELS[fmt]
    shape = (height, width) if ch == 1 else (height, width, ch)
    if fmt in ("rgba8", "rgba8_srgb", "bgra8", "r8", "rg8"):
        dtype = np.dtype(np.uint8)
    elif fmt == "rgba16f":
        dtype = np.dtype(np.uint16)
    else:
        dtype = np.dtype(np.float32)
    return shape, dtype


def plane_geometry(fmt: str, width: int, height: int, plane: int = 0) -> tuple[tuple[int, ...], np.dtype, int]:
    fmt = _normalize_format(fmt)
    if fmt == "nv12":
        if width % 2 or height % 2:
            raise ValueError(f"NV12 requires even width/height, got {width}x{height}")
        if plane == 0:
            return (height, width), np.dtype(np.uint8), width * height
        if plane == 1:
            pw, ph = width // 2, height // 2
            return (ph, pw, 2), np.dtype(np.uint8), pw * ph * 2
        raise ValueError(f"NV12 has 2 planes (0=Y, 1=UV), got plane {plane}")
    if plane != 0:
        raise ValueError(f"format {fmt!r} is single-plane, got plane {plane}")
    shape, dtype = format_natural_shape_dtype(fmt, width, height)
    return shape, dtype, int(np.prod(shape)) * dtype.itemsize


# ---------------------------------------------------------------------------
# Slang source generation
# ---------------------------------------------------------------------------

_F32_TO_F16_SLANG = r"""
uint pack_half(float value) {
    uint f = asuint(value);
    uint sign = (f >> 16u) & 0x8000u;
    uint exponent = (f >> 23u) & 0xFFu;
    uint mantissa = f & 0x7FFFFFu;
    if (exponent == 0xFFu) {
        if (mantissa == 0u) return sign | 0x7C00u;
        return sign | 0x7C00u | 0x0200u | (mantissa >> 13u);
    }
    int new_exp = int(exponent) - 127 + 15;
    if (new_exp >= 31) return sign | 0x7C00u;
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        mantissa |= 0x800000u;
        uint shift = uint(14 - new_exp);
        uint half_mant = mantissa >> shift;
        uint round_bit = 1u << (shift - 1u);
        if ((mantissa & (round_bit - 1u)) > 0u || ((mantissa & round_bit) != 0u && (half_mant & 1u) != 0u)) {
            half_mant += 1u;
        }
        if (half_mant >= 0x400u) return sign | 0x0400u;
        return sign | half_mant;
    }
    uint half_mant = mantissa >> 13u;
    uint rem = mantissa & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        half_mant += 1u;
        if (half_mant >= 0x400u) {
            half_mant = 0u;
            new_exp += 1;
            if (new_exp >= 31) return sign | 0x7C00u;
        }
    }
    return sign | (uint(new_exp) << 10u) | half_mant;
}
"""


def _color_funcs(matrix: str, range_mode: str) -> str:
    kr, kg, kb = _MATRICES[matrix]
    if range_mode == "full":
        y_to = "clamp(yr, 0.0, 1.0)"
        u_to = "clamp((128.0 / 255.0) + cb, 0.0, 1.0)"
        v_to = "clamp((128.0 / 255.0) + cr, 0.0, 1.0)"
        y_from = "yuv.x"
        cb_from = "(yuv.y - (128.0 / 255.0))"
        cr_from = "(yuv.z - (128.0 / 255.0))"
    else:
        y_to = "clamp((16.0 + 219.0 * yr) / 255.0, 0.0, 1.0)"
        u_to = "clamp((128.0 / 255.0) + (224.0 / 255.0) * cb, 0.0, 1.0)"
        v_to = "clamp((128.0 / 255.0) + (224.0 / 255.0) * cr, 0.0, 1.0)"
        y_from = "((yuv.x * 255.0 - 16.0) / 219.0)"
        cb_from = "((yuv.y * 255.0 - 128.0) / 224.0)"
        cr_from = "((yuv.z * 255.0 - 128.0) / 224.0)"
    return f"""
float3 rgb_to_yuv(float3 c) {{
    float yr = {kr:.9f} * c.x + {kg:.9f} * c.y + {kb:.9f} * c.z;
    float cb = (c.z - yr) / (2.0 * (1.0 - {kb:.9f}));
    float cr = (c.x - yr) / (2.0 * (1.0 - {kr:.9f}));
    return float3({y_to}, {u_to}, {v_to});
}}
float3 yuv_to_rgb(float3 yuv) {{
    float y = {y_from};
    float cb = {cb_from};
    float cr = {cr_from};
    float r = y + 2.0 * (1.0 - {kr:.9f}) * cr;
    float b = y + 2.0 * (1.0 - {kb:.9f}) * cb;
    float g = (y - {kr:.9f} * r - {kb:.9f} * b) / {kg:.9f};
    return clamp(float3(r, g, b), 0.0, 1.0);
}}
"""


def _common_byte_helpers(target_fmt: str) -> str:
    parts = [
        "uint pack_byte(float v) { return uint(clamp(v, 0.0, 1.0) * 255.0 + 0.5); }",
    ]
    if target_fmt == "rgba8_srgb":
        parts.append(
            """
float srgb_enc_ch(float v) {
    v = clamp(v, 0.0, 1.0);
    return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}
"""
        )
    if target_fmt == "rgba16f":
        parts.append(_F32_TO_F16_SLANG)
    return "\n".join(parts)


def _source_bindings_and_sampler(
    src_kind: str,
    src_channels: int,
    target_fmt: str,
    matrix: str,
    range_mode: str,
    *,
    luma_only: bool = False,
) -> tuple[list[str], int, str]:
    """Return (binding declarations, next free binding index, sample_src function)."""
    lines: list[str] = []
    b = 0
    if src_kind == "nv12":
        lines.append(f"[[vk::binding({b},0)]] Texture2D<float> yTex;")
        b += 1
        lines.append(f"[[vk::binding({b},0)]] Texture2D<float2> uvTex;")
        b += 1
        lines.append(f"[[vk::binding({b},0)]] SamplerState samp;")
        b += 1
        lines.append(_color_funcs(matrix, range_mode))
        if luma_only:
            sample_fn = """
float4 sample_src(float2 uv) {
    float y = yTex.SampleLevel(samp, uv, 0);
    return float4(y, y, y, 1.0);
}
"""
        else:
            sample_fn = """
float4 sample_src(float2 uv) {
    float y = yTex.SampleLevel(samp, uv, 0);
    float2 uv2 = uvTex.SampleLevel(samp, uv, 0);
    float3 rgb = yuv_to_rgb(float3(y, uv2.x, uv2.y));
    return float4(rgb, 1.0);
}
"""
    else:
        tex_type = {1: "float", 2: "float2", 4: "float4"}[src_channels]
        lines.append(f"[[vk::binding({b},0)]] Texture2D<{tex_type}> srcTex;")
        b += 1
        lines.append(f"[[vk::binding({b},0)]] SamplerState samp;")
        b += 1
        if src_channels == 1:
            sample_fn = """
float4 sample_src(float2 uv) {
    float v = srcTex.SampleLevel(samp, uv, 0);
    return float4(v, v, v, 1.0);
}
"""
        elif src_channels == 2:
            sample_fn = """
float4 sample_src(float2 uv) {
    float2 v = srcTex.SampleLevel(samp, uv, 0);
    return float4(v.x, v.y, 0.0, 1.0);
}
"""
        else:
            sample_fn = """
float4 sample_src(float2 uv) {
    return srcTex.SampleLevel(samp, uv, 0);
}
"""
    return lines, b, sample_fn


def _output_decl(target_fmt: str, binding: int) -> tuple[str, bool]:
    """Return output buffer declaration and whether it is word-packed bytes."""
    if target_fmt == "rgba16f":
        return f"[[vk::binding({binding},0)]] RWStructuredBuffer<uint> outBuf;", True
    if target_fmt == "r32f":
        return f"[[vk::binding({binding},0)]] RWStructuredBuffer<float> outBuf;", False
    if target_fmt == "rgba32f":
        return f"[[vk::binding({binding},0)]] RWStructuredBuffer<float4> outBuf;", False
    return f"[[vk::binding({binding},0)]] RWStructuredBuffer<uint> outBuf;", True


def _build_single_target_kernel(
    *,
    src_kind: str,
    src_channels: int,
    target_fmt: str,
    matrix: str,
    range_mode: str,
) -> tuple[str, int]:
    """Build a conversion kernel writing one single-plane target buffer.

    Returns ``(slang_source, thread_count_expr)`` where thread count is computed
    from destination size and target packing.
    """
    luma_only = src_kind == "nv12" and target_fmt == "r8"
    decls, b, sample_fn = _source_bindings_and_sampler(
        src_kind,
        src_channels,
        target_fmt,
        matrix,
        range_mode,
        luma_only=luma_only,
    )
    out_decl, packed = _output_decl(target_fmt, b)
    decls.append(out_decl)
    decls.append(
        "struct PC { uint dstW; uint dstH; float uvOffsetX; float uvOffsetY; };\n"
        "[[vk::push_constant]] ConstantBuffer<PC> pc;"
    )
    helpers = _common_byte_helpers(target_fmt)

    if target_fmt in ("rgba8", "bgra8", "rgba8_srgb"):
        if target_fmt == "rgba8_srgb":
            color = (
                "c = float4(srgb_enc_ch(c.x), srgb_enc_ch(c.y), srgb_enc_ch(c.z), c.w);\n"
            )
        else:
            color = ""
        if target_fmt == "bgra8":
            pack = "pack_byte(c.z) | (pack_byte(c.y) << 8u) | (pack_byte(c.x) << 16u) | (pack_byte(c.w) << 24u)"
        else:
            pack = "pack_byte(c.x) | (pack_byte(c.y) << 8u) | (pack_byte(c.z) << 16u) | (pack_byte(c.w) << 24u)"
        main = f"""
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint word = tid.x;
    uint total = pc.dstW * pc.dstH;
    if (word >= total) return;
    uint x = word % pc.dstW;
    uint y = word / pc.dstW;
    float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
    float4 c = sample_src(uv);
    {color}
    outBuf[word] = {pack};
}}
"""
        threads = "((pc.dstW * pc.dstH + 63u) / 64u) * 64u"
    elif target_fmt == "r8":
        main = """
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint word = tid.x;
    uint total = pc.dstW * pc.dstH;
    uint words = (total + 3u) / 4u;
    if (word >= words) return;
    uint packed = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        uint p = word * 4u + j;
        uint byte_val = 0u;
        if (p < total) {
            uint x = p % pc.dstW;
            uint y = p / pc.dstW;
            float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
            float4 c = sample_src(uv);
            byte_val = pack_byte(c.x);
        }
        packed |= byte_val << (j * 8u);
    }
    outBuf[word] = packed;
}
"""
        threads = "(((pc.dstW * pc.dstH + 3u) / 4u + 63u) / 64u) * 64u"
    elif target_fmt == "rg8":
        main = """
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint word = tid.x;
    uint total = pc.dstW * pc.dstH;
    uint words = (total + 1u) / 2u;
    if (word >= words) return;
    uint packed = 0u;
    for (uint j = 0u; j < 2u; ++j) {
        uint p = word * 2u + j;
        if (p < total) {
            uint x = p % pc.dstW;
            uint y = p / pc.dstW;
            float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
            float4 c = sample_src(uv);
            packed |= pack_byte(c.x) << (j * 16u);
            packed |= pack_byte(c.y) << (j * 16u + 8u);
        }
    }
    outBuf[word] = packed;
}
"""
        threads = "(((pc.dstW * pc.dstH + 1u) / 2u + 63u) / 64u) * 64u"
    elif target_fmt == "r32f":
        main = """
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.dstW * pc.dstH) return;
    uint x = i % pc.dstW;
    uint y = i / pc.dstW;
    float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
    float4 c = sample_src(uv);
    outBuf[i] = c.x;
}
"""
        threads = "((pc.dstW * pc.dstH + 63u) / 64u) * 64u"
    elif target_fmt == "rgba32f":
        main = """
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.dstW * pc.dstH) return;
    uint x = i % pc.dstW;
    uint y = i / pc.dstW;
    float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
    float4 c = sample_src(uv);
    outBuf[i] = c;
}
"""
        threads = "((pc.dstW * pc.dstH + 63u) / 64u) * 64u"
    elif target_fmt == "rgba16f":
        main = """
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.dstW * pc.dstH) return;
    uint x = i % pc.dstW;
    uint y = i / pc.dstW;
    float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
    float4 c = sample_src(uv);
    outBuf[2u * i] = pack_half(c.x) | (pack_half(c.y) << 16u);
    outBuf[2u * i + 1u] = pack_half(c.z) | (pack_half(c.w) << 16u);
}
"""
        threads = "((pc.dstW * pc.dstH + 63u) / 64u) * 64u"
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"Unsupported single-plane conversion target {target_fmt!r}")
    _ = packed
    full = "\n".join(decls) + "\n" + helpers + "\n" + sample_fn + "\n" + main
    return full, threads


def _build_nv12_target_kernels(
    *,
    src_kind: str,
    src_channels: int,
    matrix: str,
    range_mode: str,
) -> tuple[tuple[str, int], tuple[str, int]]:
    """Build (Y kernel, UV kernel) sources and thread-count expressions for NV12 output."""
    # Y kernel: 4 Y bytes packed per word.
    decls, b, sample_fn = _source_bindings_and_sampler(
        src_kind, src_channels, "r8", matrix, range_mode, luma_only=(src_kind == "nv12")
    )
    out_decl, _ = _output_decl("r8", b)
    decls.append(out_decl)
    decls.append(
        "struct PC { uint dstW; uint dstH; float uvOffsetX; float uvOffsetY; };\n"
        "[[vk::push_constant]] ConstantBuffer<PC> pc;"
    )
    helpers = _common_byte_helpers("r8")
    if src_kind == "nv12":
        y_expr = "c.x"
    else:
        y_expr = "rgb_to_yuv(c.rgb).x"
    y_main = f"""
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint word = tid.x;
    uint total = pc.dstW * pc.dstH;
    uint words = (total + 3u) / 4u;
    if (word >= words) return;
    uint packed = 0u;
    for (uint j = 0u; j < 4u; ++j) {{
        uint p = word * 4u + j;
        uint byte_val = 0u;
        if (p < total) {{
            uint x = p % pc.dstW;
            uint y = p / pc.dstW;
            float2 uv = (float2(float(x), float(y)) + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(pc.dstW), float(pc.dstH));
            float4 c = sample_src(uv);
            byte_val = pack_byte({y_expr});
        }}
        packed |= byte_val << (j * 8u);
    }}
    outBuf[word] = packed;
}}
"""
    y_threads = "(((pc.dstW * pc.dstH + 3u) / 4u + 63u) / 64u) * 64u"
    color_code = _color_funcs(matrix, range_mode) if src_kind != "nv12" else ""
    y_src = "\n".join(decls) + "\n" + color_code + helpers + "\n" + sample_fn + "\n" + y_main

    # UV kernel: 2 interleaved UV pairs packed per word ([U0,V0,U1,V1]).
    decls_u, bu, sample_u = _source_bindings_and_sampler(
        src_kind,
        src_channels,
        "rg8",
        matrix,
        range_mode,
        luma_only=False,
    )
    out_decl_u, _ = _output_decl("rg8", bu)
    decls_u.append(out_decl_u)
    decls_u.append(
        "struct PC { uint dstW; uint dstH; float uvOffsetX; float uvOffsetY; };\n"
        "[[vk::push_constant]] ConstantBuffer<PC> pc;"
    )
    helpers_u = _common_byte_helpers("rg8")
    if src_kind == "nv12":
        uv_body = """
            float2 cuv = float2(float(cx), float(cy));
            float2 cuv_uv = (cuv + float2(pc.uvOffsetX, pc.uvOffsetY)) / float2(float(cw), float(ch));
            float2 uv2 = uvTex.SampleLevel(samp, cuv_uv, 0);
            ub = pack_byte(uv2.x);
            vb = pack_byte(uv2.y);
"""
    else:
        uv_body = """
            float3 acc = float3(0.0, 0.0, 0.0);
            for (uint dy = 0u; dy < 2u; ++dy) {
                for (uint dx = 0u; dx < 2u; ++dx) {
                    float2 uv = (float2(float(2u * cx + dx), float(2u * cy + dy)) + float2(pc.uvOffsetX, pc.uvOffsetY))
                                / float2(float(pc.dstW), float(pc.dstH));
                    acc += sample_src(uv).rgb;
                }
            }
            float3 yuv = rgb_to_yuv(acc * 0.25);
            ub = pack_byte(yuv.y);
            vb = pack_byte(yuv.z);
"""
    uv_main = f"""
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint word = tid.x;
    uint cw = pc.dstW / 2u;
    uint ch = pc.dstH / 2u;
    uint total_c = cw * ch;
    uint words = (total_c + 1u) / 2u;
    if (word >= words) return;
    uint packed = 0u;
    for (uint j = 0u; j < 2u; ++j) {{
        uint ci = word * 2u + j;
        uint ub = 128u;
        uint vb = 128u;
        if (ci < total_c) {{
            uint cx = ci % cw;
            uint cy = ci / cw;
{uv_body}
        }}
        packed |= ub << (j * 16u);
        packed |= vb << (j * 16u + 8u);
    }}
    outBuf[word] = packed;
}}
"""
    uv_threads = "((((pc.dstW / 2u) * (pc.dstH / 2u) + 1u) / 2u + 63u) / 64u) * 64u"
    uv_src = "\n".join(decls_u) + "\n" + color_code + helpers_u + "\n" + sample_u + "\n" + uv_main
    return (y_src, y_threads), (uv_src, uv_threads)


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------


def _sampler_for(device: Any, filter_name: str) -> Any:
    cache = getattr(device, "_image_convert_samplers", None)
    if cache is None:
        cache = {}
        device._image_convert_samplers = cache
    sampler = cache.get(filter_name)
    if sampler is None or not getattr(sampler, "_ptr", 0):
        sampler = device.create_sampler(
            mag_filter=filter_name,
            min_filter=filter_name,
            mipmap_mode="nearest",
            address_u="clamp_to_edge",
            address_v="clamp_to_edge",
            address_w="clamp_to_edge",
            min_lod=0.0,
            max_lod=0.0,
        )
        cache[filter_name] = sampler
    return sampler


def _sampled_source(image: Any) -> tuple[Any, Optional[Any]]:
    """Return (sampled image, temporary image to close) ensuring SAMPLED usage."""
    if "sampled" in image.usage:
        return image, None
    dev = image._device
    temp = None
    last_exc: Optional[Exception] = None
    for tiling, handle_type in (("linear", "opaque_fd"), ("auto", "auto")):
        try:
            temp = dev.create_image(
                image.width,
                image.height,
                format=image.format,
                usage=("transfer_src", "transfer_dst", "sampled"),
                tiling=tiling,
                handle_type=handle_type,
            )
            break
        except RuntimeError as exc:
            last_exc = exc
            temp = None
    if temp is None:
        raise RuntimeError(
            f"Could not allocate an internal sampled image for conversion: {last_exc}"
        ) from last_exc
    try:
        for plane in range(image.plane_count):
            buf = image.to_buffer(plane=plane)
            try:
                temp.from_buffer(buf, plane=plane)
            finally:
                buf.close()
    except Exception:
        temp.close()
        raise
    return temp, temp


def _dispatch_conversion(
    dev: Any,
    *,
    source: Any,
    src_kind: str,
    src_channels: int,
    target_fmt: str,
    width: int,
    height: int,
    filter_name: str,
    matrix: str,
    range_mode: str,
) -> list[Any]:
    """Run conversion kernel(s); return output Buffer list (natural shapes)."""
    import pahoe

    from .array import _alloc_out

    out_buffers: list[Any] = []
    if target_fmt == "nv12":
        y_shape, y_dtype, _ = plane_geometry("nv12", width, height, 0)
        uv_shape, uv_dtype, _ = plane_geometry("nv12", width, height, 1)
        y_buf = _alloc_out(dev, y_shape, y_dtype)
        uv_buf = _alloc_out(dev, uv_shape, uv_dtype)
        out_buffers = [y_buf, uv_buf]
    else:
        shape, dtype = format_natural_shape_dtype(target_fmt, width, height)
        out_buffers = [_alloc_out(dev, shape, dtype)]

    sampled_img, temp_img = _sampled_source(source)
    try:
        sampler = _sampler_for(dev, filter_name)
        src_w = float(source.width)
        src_h = float(source.height)
        if filter_name == "nearest":
            # Add a tiny positive texel bias so exact integer boundaries use floor(x*src/dst).
            eps = 1.0e-3
            uv_offset_x = eps * float(width) / src_w
            uv_offset_y = eps * float(height) / src_h
        else:
            uv_offset_x = 0.5
            uv_offset_y = 0.5
        if target_fmt == "nv12":
            (y_src, _), (uv_src, _) = _build_nv12_target_kernels(
                src_kind=src_kind,
                src_channels=src_channels,
                matrix=matrix,
                range_mode=range_mode,
            )
            y_kernel = pahoe.slang_kernel(source=y_src, entry="main", device=dev)
            uv_kernel = pahoe.slang_kernel(source=uv_src, entry="main", device=dev)
            y_blocks = ((width * height + 3) // 4 + 63) // 64
            uv_blocks = (((width // 2) * (height // 2) + 1) // 2 + 63) // 64
            kwargs = _image_kwargs(src_kind, sampled_img, sampler)
            y_kernel(
                grid=(max(y_blocks, 1), 1, 1),
                dstW=width,
                dstH=height,
                uvOffsetX=uv_offset_x,
                uvOffsetY=uv_offset_y,
                outBuf=y_buf,
                **kwargs,
            )
            uv_kernel(
                grid=(max(uv_blocks, 1), 1, 1),
                dstW=width,
                dstH=height,
                uvOffsetX=uv_offset_x,
                uvOffsetY=uv_offset_y,
                outBuf=uv_buf,
                **kwargs,
            )
        else:
            src, _ = _build_single_target_kernel(
                src_kind=src_kind,
                src_channels=src_channels,
                target_fmt=target_fmt,
                matrix=matrix,
                range_mode=range_mode,
            )
            kernel = pahoe.slang_kernel(source=src, entry="main", device=dev)
            if target_fmt in ("rgba8", "bgra8", "rgba8_srgb"):
                total = width * height
            elif target_fmt == "r8":
                total = (width * height + 3) // 4
            elif target_fmt == "rg8":
                total = (width * height + 1) // 2
            else:
                total = width * height
            blocks = (total + 63) // 64
            kernel(
                grid=(max(blocks, 1), 1, 1),
                dstW=width,
                dstH=height,
                uvOffsetX=uv_offset_x,
                uvOffsetY=uv_offset_y,
                outBuf=out_buffers[0],
                **_image_kwargs(src_kind, sampled_img, sampler),
            )
    except Exception:
        for b in out_buffers:
            b.close()
        raise
    finally:
        if temp_img is not None:
            temp_img.close()
    return out_buffers


def _image_kwargs(src_kind: str, image: Any, sampler: Any) -> dict[str, Any]:
    if src_kind == "nv12":
        return {"yTex": image, "uvTex": image.plane(1), "samp": sampler}
    return {"srcTex": image, "samp": sampler}


def _target_usage(usage: Any) -> Any:
    if usage is None:
        return ("transfer_src", "transfer_dst", "sampled")
    return usage


def convert_image(
    image: Any,
    *,
    format: Any = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    filter: str = "nearest",
    matrix: str = "bt601",
    range: str = "full",
    usage: Any = None,
    tiling: Any = "auto",
    handle_type: Any = "auto",
    drm_modifier: Optional[int] = None,
    modifier: Optional[int] = None,
) -> Any:
    """GPU-convert ``image`` to a new ``pahoe.Image`` (format and/or resize)."""
    image._check_open()
    src_fmt = image.format
    target_fmt = _normalize_format(src_fmt if format is None else format)
    w = int(image.width if width is None else width)
    h = int(image.height if height is None else height)
    if w <= 0 or h <= 0:
        raise ValueError(f"target dimensions must be positive, got {w}x{h}")
    if target_fmt == "nv12" and (w % 2 or h % 2):
        raise ValueError(f"NV12 target dimensions must be even, got {w}x{h}")
    filter_name = _normalize_filter(filter)
    matrix_name, range_name = _normalize_color(matrix, range)
    dev = image._device
    target = dev.create_image(
        w,
        h,
        format=target_fmt,
        usage=_target_usage(usage),
        tiling=tiling,
        handle_type=handle_type,
        drm_modifier=drm_modifier,
        modifier=modifier,
    )
    try:
        if target_fmt == src_fmt and w == image.width and h == image.height:
            # Same format & extent: exact GPU plane-copy (preserves raw encoding bytes).
            for plane in builtins.range(image.plane_count):
                buf = image.to_buffer(plane=plane)
                try:
                    target.from_buffer(buf, plane=plane)
                finally:
                    buf.close()
            return target
        buffers = _convert_to_buffers(
            image,
            target_fmt=target_fmt,
            width=w,
            height=h,
            filter_name=filter_name,
            matrix=matrix_name,
            range_name=range_name,
        )
        try:
            for plane, buf in enumerate(buffers):
                target.from_buffer(buf, plane=plane)
        finally:
            for buf in buffers:
                buf.close()
    except Exception:
        target.close()
        raise
    return target


def _convert_to_buffers(
    image: Any,
    *,
    target_fmt: str,
    width: int,
    height: int,
    filter_name: str,
    matrix: str,
    range_name: str,
) -> list[Any]:
    src_fmt = image.format
    dev = image._device
    if src_fmt == "nv12":
        src_kind = "nv12"
        src_channels = 0
    else:
        src_kind = "single"
        src_channels = _CHANNELS[src_fmt]
    return _dispatch_conversion(
        dev,
        source=image,
        src_kind=src_kind,
        src_channels=src_channels,
        target_fmt=target_fmt,
        width=width,
        height=height,
        filter_name=filter_name,
        matrix=matrix,
        range_mode=range_name,
    )


def to_array_converted(
    image: Any,
    *,
    plane: int = 0,
    dtype: Any = None,
    format: Any = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    filter: str = "nearest",
    matrix: str = "bt601",
    range: str = "full",
) -> Any:
    """GPU-convert one image into a natural-layout ``pahoe.Array`` (no host transfer)."""
    image._check_open()
    if plane != 0:
        raise ValueError(
            "to_array conversion only produces a single-plane result; raw plane selection is "
            "available when no dtype/format/resize conversion arguments are passed"
        )
    from .array import Array, _normalize_dtype

    src_fmt = image.format
    w = int(image.width if width is None else width)
    h = int(image.height if height is None else height)
    if w <= 0 or h <= 0:
        raise ValueError(f"target dimensions must be positive, got {w}x{h}")
    filter_name = _normalize_filter(filter)
    matrix_name, range_name = _normalize_color(matrix, range)

    target_fmt: str
    if format is not None:
        target_fmt = _normalize_format(format)
    elif dtype is not None:
        dt = np.dtype(_normalize_dtype(dtype))
        if src_fmt == "nv12":
            if dt == np.dtype(np.uint8):
                target_fmt = "rgba8"
            elif dt == np.dtype(np.float32):
                target_fmt = "rgba32f"
            elif dt == np.dtype(np.uint16):
                target_fmt = "rgba16f"
            else:
                raise ValueError(
                    f"Unsupported conversion dtype {dt} for NV12; pass format= explicitly "
                    "(rgba8/rgba16f/rgba32f/r32f/r8/rg8/bgra8/rgba8_srgb)"
                )
        else:
            src_ch = _CHANNELS[src_fmt]
            src_shape, src_dtype = format_natural_shape_dtype(src_fmt, image.width, image.height)
            del src_shape
            if dt == src_dtype and width is None and height is None:
                target_fmt = src_fmt
            elif dt == np.dtype(np.uint8):
                target_fmt = {4: "rgba8", 2: "rg8", 1: "r8"}[src_ch]
            elif dt == np.dtype(np.float32):
                if src_ch == 4:
                    target_fmt = "rgba32f"
                elif src_ch == 1:
                    target_fmt = "r32f"
                else:
                    raise ValueError(
                        "No 2-channel float32 image format exists; pass format= explicitly "
                        "(e.g. format='rgba32f' or format='rg32f' is not supported)"
                    )
            elif dt == np.dtype(np.uint16):
                if src_ch == 4:
                    target_fmt = "rgba16f"
                else:
                    raise ValueError("uint16 conversion is only supported for 4-channel rgba16f")
            else:
                raise ValueError(f"Unsupported conversion dtype {dt}")
    else:
        if src_fmt == "nv12":
            target_fmt = "rgba8"
        else:
            target_fmt = src_fmt
    if target_fmt == "nv12":
        raise ValueError(
            "to_array() cannot return an NV12 target as a single Array; use "
            "Image.convert(format='nv12') or Image.to_arrays()"
        )
    shape, dtype = format_natural_shape_dtype(target_fmt, w, h)
    if target_fmt == src_fmt and w == image.width and h == image.height:
        # Same format & extent: exact raw plane copy.
        return image.to_array(plane=0)
    buffers = _convert_to_buffers(
        image,
        target_fmt=target_fmt,
        width=w,
        height=h,
        filter_name=filter_name,
        matrix=matrix_name,
        range_name=range_name,
    )
    buf = buffers[0]
    return Array(buf, shape=shape, dtype=dtype)


def resize_image(image: Any, width: int, height: int, *, filter: str = "linear") -> Any:
    """GPU resize/blit an image to ``(width, height)`` preserving its format."""
    return convert_image(image, format=image.format, width=width, height=height, filter=filter)


__all__ = [
    "convert_image",
    "format_natural_shape_dtype",
    "plane_geometry",
    "resize_image",
    "to_array_converted",
]

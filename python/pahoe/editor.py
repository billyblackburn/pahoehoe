"""Jupyter-native live Slang shader editor (inspired by nvpro-samples/vk_slang_editor).

Uses in-process ``libslang-compiler.so`` compilation + Slang's reflection API to:
  1. Hot-reload Slang compute shaders right inside a notebook cell.
  2. Auto-generate interactive sliders for every reflected ``float32`` push-constant uniform.
  3. Display live Vulkan-rendered output, compile/dispatch timings, and compiler diagnostics.
"""

from __future__ import annotations

import io
import time
from typing import Any, Optional
import numpy as np

from .runtime import Device

DEFAULT_LIVE_SHADER = """// Live-editable Slang 2D shader (Vulkan compute -> packed RGBA8 image)
// Edit any formula or add a float field to Params and click Compile & Run!

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_rgba;

struct Params {
    uint width;
    uint height;
    float time;
    float freq;
    float swirl;
    float contrast;
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

uint pack_rgba(float3 rgb) {
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

float3 magma_palette(float t) {
    float3 a = float3(0.05f, 0.02f, 0.18f);
    float3 b = float3(0.78f, 0.22f, 0.42f);
    float3 c = float3(0.99f, 0.85f, 0.45f);
    return t < 0.5f ? lerp(a, b, t * 2.0f) : lerp(b, c, (t - 0.5f) * 2.0f);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void render_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float2 uv = (float2(tid.xy) / float2(pc.width, pc.height)) * 2.0f - 1.0f;
    float r = length(uv);
    float ang = atan2(uv.y, uv.x) + pc.swirl * exp(-r * 1.6f);
    float wave = sin(r * pc.freq * 3.14159f - pc.time * 2.0f) * cos(ang * 3.0f + pc.time);
    float v = clamp(0.5f + 0.5f * tanh(wave * pc.contrast), 0.0f, 1.0f);
    out_rgba[tid.y * pc.width + tid.x] = pack_rgba(magma_palette(v));
}
"""


def render_shader_rgba(
    dev: Device,
    source_code: str,
    width: int = 384,
    height: int = 288,
    *,
    entry: str = "render_main",
    uniforms: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compile a 2D Slang shader in-process, dispatch on Vulkan, and return ``(rgba_u8, info)``."""
    kern = dev.load_slang_source(source_code, entry=entry, module_name="live_editor")
    refl = kern.reflection
    assert refl is not None

    out_buf = dev.buffer((height, width), np.uint32)
    if not refl.buffers:
        raise RuntimeError("Shader must declare at least one RWStructuredBuffer<uint> output binding.")
    out_name = refl.buffers[0].name

    vals: dict[str, Any] = {"width": int(width), "height": int(height)}
    if uniforms:
        vals.update(uniforms)
    # Default any unset reflected float uniforms cleanly so live edits never crash
    for fld in refl.push_fields:
        if fld.name not in vals:
            vals[fld.name] = 1.0 if fld.dtype == "float32" else 0

    gx = (width + refl.threadgroup[0] - 1) // max(refl.threadgroup[0], 1)
    gy = (height + refl.threadgroup[1] - 1) // max(refl.threadgroup[1], 1)

    t0 = time.perf_counter()
    kern(grid=(gx, gy, 1), **{out_name: out_buf, **vals})
    dispatch_ms = (time.perf_counter() - t0) * 1e3

    packed = out_buf.to_numpy()
    rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(height, width, 4))
    out_buf.close()
    kern.close()

    info = {
        "compile_ms": kern.runtime_compile_info.compile_ms if kern.runtime_compile_info else 0.0,
        "dispatch_ms": dispatch_ms,
        "threadgroup": refl.threadgroup,
        "buffers": [b.name for b in refl.buffers],
        "push_fields": [(f.name, f.dtype, f.offset) for f in refl.push_fields],
    }
    return rgba, info


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def live_editor(
    source_code: str = DEFAULT_LIVE_SHADER,
    *,
    entry: str = "render_main",
    width: int = 384,
    height: int = 288,
    defaults: Optional[dict[str, float]] = None,
    device: Optional[Device] = None,
):
    """Build an inline Jupyter live Slang editor widget with auto-reflected uniform sliders."""
    import ipywidgets as widgets

    dev = device or Device(0)
    init_vals = {"time": 0.6, "freq": 4.0, "swirl": 2.4, "contrast": 1.6}
    if defaults:
        init_vals.update(defaults)

    code_box = widgets.Textarea(
        value=source_code,
        layout=widgets.Layout(width="520px", height="340px"),
    )
    run_btn = widgets.Button(description="Compile & Run", button_style="success", icon="play")
    status = widgets.HTML(value="<i>Ready</i>")
    diag_box = widgets.HTML(value="")
    img_widget = widgets.Image(format="png", width=width, height=height)
    sliders_box = widgets.VBox([])

    state: dict[str, Any] = {"kern": None, "out_buf": dev.buffer((height, width), np.uint32), "sliders": {}}

    def _dispatch_current(*_):
        kern = state["kern"]
        if kern is None or kern.reflection is None:
            return
        refl = kern.reflection
        out_name = refl.buffers[0].name
        vals: dict[str, Any] = {"width": int(width), "height": int(height)}
        for name, sl in state["sliders"].items():
            vals[name] = float(sl.value)
        gx = (width + refl.threadgroup[0] - 1) // max(refl.threadgroup[0], 1)
        gy = (height + refl.threadgroup[1] - 1) // max(refl.threadgroup[1], 1)
        t0 = time.perf_counter()
        kern(grid=(gx, gy, 1), **{out_name: state["out_buf"], **vals})
        d_ms = (time.perf_counter() - t0) * 1e3
        rgba = np.ascontiguousarray(state["out_buf"].to_numpy().view(np.uint8).reshape(height, width, 4))
        img_widget.value = _rgba_to_png_bytes(rgba)
        c_ms = kern.runtime_compile_info.compile_ms if kern.runtime_compile_info else 0.0
        status.value = (
            f"<b>{dev.name}</b> | compile <code>{c_ms:.1f} ms</code> | "
            f"dispatch <code>{d_ms:.2f} ms</code> | tg={refl.threadgroup}"
        )

    def _compile_and_rebuild(*_):
        try:
            new_kern = dev.load_slang_source(code_box.value, entry=entry, module_name="live_editor")
        except Exception as exc:
            diag_box.value = f"<pre style='color:#ff6b6b;white-space:pre-wrap'>{exc}</pre>"
            return

        if state["kern"] is not None:
            state["kern"].close()
        state["kern"] = new_kern
        diag_box.value = ""

        refl = new_kern.reflection
        new_sliders: dict[str, Any] = {}
        for fld in (refl.push_fields if refl else ()):
            if fld.name in ("width", "height") or fld.dtype != "float32" or fld.count != 1:
                continue
            prev = state["sliders"][fld.name].value if fld.name in state["sliders"] else init_vals.get(fld.name, 1.0)
            sl = widgets.FloatSlider(
                value=float(prev),
                min=-6.0 if fld.name == "swirl" else 0.0,
                max=12.0,
                step=0.05,
                description=fld.name,
                continuous_update=True,
                layout=widgets.Layout(width="360px"),
            )
            sl.observe(_dispatch_current, names="value")
            new_sliders[fld.name] = sl
        state["sliders"] = new_sliders
        sliders_box.children = list(new_sliders.values())
        _dispatch_current()

    run_btn.on_click(_compile_and_rebuild)
    _compile_and_rebuild()

    left = widgets.VBox([widgets.HTML("<b>Slang Shader (live)</b>"), code_box, run_btn, sliders_box])
    right = widgets.VBox([status, img_widget, diag_box])
    return widgets.HBox([left, right])

"""Jupyter-native live Slang shader editor (inspired by nvpro-samples/vk_slang_editor).

Uses in-process ``libslang-compiler.so`` compilation + Slang's reflection API to:
  1. Hot-reload Slang compute shaders right inside a notebook cell.
  2. Switch between built-in shader presets (Magma Swirl, Raymarched 3D SDF
     Torus, Julia Fractal, and a Live ``[Differentiable]`` ``bwd_diff``
     Gradient Visualizer).
  3. Auto-generate interactive sliders for every reflected ``float32``
     push-constant uniform, honoring ``// @slider(min, max, default)`` hints.
  4. Animate ``time`` live with a Play/Pause toggle and inspect live Slang
     reflection metadata (bindings, push offsets, threadgroup, SPIR-V size).
"""

from __future__ import annotations

import io
import re
import threading
import time
from typing import Any, Optional

import numpy as np

from .runtime import Device
from .slang_rt import Reflection

_SLIDER_HINT_RE = re.compile(
    r"\b(?:float|half)\s+([A-Za-z_]\w*)\s*;\s*//\s*@slider\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*(?:,\s*([-+0-9.eE]+)\s*)?\)"
)

DEFAULT_LIVE_SHADER = """// Preset: Magma Swirl — Live-editable 2D Slang compute shader
// Edit any formula or add a float field to Params (with // @slider(min, max, default))!

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_rgba;

struct Params {
    uint width;
    uint height;
    float time;     // @slider(0.0, 12.0, 0.8)
    float freq;     // @slider(0.5, 10.0, 4.0)
    float swirl;    // @slider(-6.0, 6.0, 2.4)
    float contrast; // @slider(0.3, 4.0, 1.6)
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

RAYMARCH_TORUS_SHADER = """// Preset: Raymarched 3D SDF Torus — Pure Slang sphere-tracing on Vulkan compute

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_rgba;

struct Params {
    uint width;
    uint height;
    float time;      // @slider(0.0, 12.0, 0.6)
    float major_r;   // @slider(0.4, 1.2, 0.78)
    float minor_r;   // @slider(0.1, 0.5, 0.28)
    float twist;     // @slider(-4.0, 4.0, 1.2)
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

uint pack_rgba(float3 rgb) {
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

float2 rot2(float2 p, float a) {
    float c = cos(a);
    float s = sin(a);
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}

float sd_scene(float3 p) {
    p.xz = rot2(p.xz, pc.time * 0.7f);
    p.yz = rot2(p.yz, pc.time * 0.45f + 0.55f);
    // Twist around X (warps the torus ring into a 3D twisted ribbon)
    p.yz = rot2(p.yz, pc.twist * p.x * 1.15f);
    float2 q = float2(length(p.xz) - pc.major_r, p.y);
    return length(q) - pc.minor_r;
}

float3 calc_normal(float3 p) {
    const float e = 0.002f;
    float dx = sd_scene(p + float3(e, 0, 0)) - sd_scene(p - float3(e, 0, 0));
    float dy = sd_scene(p + float3(0, e, 0)) - sd_scene(p - float3(0, e, 0));
    float dz = sd_scene(p + float3(0, 0, e)) - sd_scene(p - float3(0, 0, e));
    return normalize(float3(dx, dy, dz));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void render_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float aspect = float(pc.width) / float(pc.height);
    float2 uv = (float2(tid.xy) / float2(pc.width, pc.height)) * 2.0f - 1.0f;
    uv.x *= aspect;
    uv.y = -uv.y;

    float3 ro = float3(0.0f, 0.0f, 2.5f);
    float3 rd = normalize(float3(uv, -1.6f));

    float t = 0.0f;
    bool hit = false;
    for (int i = 0; i < 80; ++i) {
        float d = sd_scene(ro + rd * t);
        if (d < 0.002f) { hit = true; break; }
        t += d * 0.65f;
        if (t > 8.0f) break;
    }

    float3 col = lerp(float3(0.03f, 0.04f, 0.09f), float3(0.10f, 0.06f, 0.18f), 0.5f + 0.5f * uv.y);
    if (hit) {
        float3 p = ro + rd * t;
        float3 n = calc_normal(p);
        float3 l1 = normalize(float3(0.7f, 0.8f, 0.6f));
        float3 l2 = normalize(float3(-0.7f, -0.3f, 0.5f));
        float diff1 = max(dot(n, l1), 0.0f);
        float diff2 = max(dot(n, l2), 0.0f);
        float3 h1 = normalize(l1 - rd);
        float spec = pow(max(dot(n, h1), 0.0f), 32.0f);
        float fres = pow(1.0f - max(dot(n, -rd), 0.0f), 3.0f);
        float3 base_c = lerp(float3(0.95f, 0.35f, 0.18f), float3(0.25f, 0.72f, 0.95f), 0.5f + 0.5f * n.y);
        col = base_c * (0.18f + 0.85f * diff1 + 0.30f * diff2) + float3(1.0f, 0.92f, 0.80f) * (0.45f * spec + 0.25f * fres);
    }
    out_rgba[tid.y * pc.width + tid.x] = pack_rgba(col);
}
"""

JULIA_FRACTAL_SHADER = """// Preset: Julia Fractal — Animated complex dynamics on Vulkan compute

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_rgba;

struct Params {
    uint width;
    uint height;
    float time;    // @slider(0.0, 12.0, 0.5)
    float zoom;    // @slider(0.5, 4.0, 1.15)
    float c_real;  // @slider(-1.2, 0.5, -0.745)
    float c_imag;  // @slider(-0.8, 0.8, 0.186)
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

uint pack_rgba(float3 rgb) {
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void render_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float aspect = float(pc.width) / float(pc.height);
    float2 z = ((float2(tid.xy) / float2(pc.width, pc.height)) * 2.0f - 1.0f) / max(pc.zoom, 0.1f);
    z.x *= aspect;

    float2 c = float2(pc.c_real + 0.04f * cos(pc.time * 0.7f), pc.c_imag + 0.04f * sin(pc.time * 0.7f));
    int iter = 0;
    const int MAX_ITER = 80;
    for (int i = 0; i < MAX_ITER; ++i) {
        if (dot(z, z) > 4.0f) break;
        z = float2(z.x * z.x - z.y * z.y + c.x, 2.0f * z.x * z.y + c.y);
        iter = i;
    }

    float3 col = float3(0.02f, 0.02f, 0.05f);
    if (dot(z, z) > 4.0f) {
        float smooth_i = float(iter) - log2(max(log2(dot(z, z)), 1.0f)) + 4.0f;
        float t = smooth_i / float(MAX_ITER);
        col = 0.5f + 0.5f * cos(6.28318f * (t * 2.2f + float3(0.00f, 0.18f, 0.35f)));
    }
    out_rgba[tid.y * pc.width + tid.x] = pack_rgba(col);
}
"""

AUTODIFF_GRAD_SHADER = """// Preset: Live [Differentiable] bwd_diff Gradient Visualizer
// Left half: scalar field f(x, y). Right half: exact analytical |grad f| + direction
// computed natively by Slang's bwd_diff() with zero hand-written derivatives!

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_rgba;

struct Params {
    uint width;
    uint height;
    float time;   // @slider(0.0, 12.0, 0.5)
    float freq;   // @slider(1.0, 8.0, 3.2)
    float warp;   // @slider(0.0, 2.5, 0.85)
    float gain;   // @slider(0.1, 2.0, 0.45)
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

uint pack_rgba(float3 rgb) {
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

[Differentiable]
float field_fn(float x, float y, no_diff float t, no_diff float freq, no_diff float warp) {
    float wx = x + warp * 0.25f * sin(y * freq + t);
    float wy = y + warp * 0.25f * cos(x * freq - t);
    float r2 = wx * wx + wy * wy;
    return sin(wx * freq) * cos(wy * freq) + 0.6f * exp(-r2 * 2.2f);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void render_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint half_w = pc.width / 2u;
    bool right = tid.x >= half_w;
    float lx = float(right ? (tid.x - half_w) : tid.x) / float(max(half_w, 1u));
    float ly = float(tid.y) / float(pc.height);
    float x = lx * 2.0f - 1.0f;
    float y = ly * 2.0f - 1.0f;

    if (tid.x == half_w || tid.x == half_w + 1u) {
        out_rgba[tid.y * pc.width + tid.x] = pack_rgba(float3(0.95f, 0.95f, 1.0f));
        return;
    }

    if (!right) {
        // Left half: f(x, y)
        float v = clamp(0.5f + 0.38f * field_fn(x, y, pc.time, pc.freq, pc.warp), 0.0f, 1.0f);
        float3 col = lerp(float3(0.08f, 0.14f, 0.36f), float3(0.99f, 0.86f, 0.38f), v);
        out_rgba[tid.y * pc.width + tid.x] = pack_rgba(col);
    } else {
        // Right half: exact gradient (df/dx, df/dy) via Slang bwd_diff()!
        DifferentialPair<float> dx = diffPair(x);
        DifferentialPair<float> dy = diffPair(y);
        bwd_diff(field_fn)(dx, dy, pc.time, pc.freq, pc.warp, 1.0f);
        float gx = dx.d;
        float gy = dy.d;
        float mag = clamp(sqrt(gx * gx + gy * gy) * pc.gain, 0.0f, 1.0f);
        float3 dir_col = float3(0.5f + 0.5f * tanh(gx * 0.5f), 0.5f + 0.5f * tanh(gy * 0.5f), 0.85f);
        out_rgba[tid.y * pc.width + tid.x] = pack_rgba(dir_col * (0.18f + 0.82f * mag));
    }
}
"""

SHADER_PRESETS: dict[str, str] = {
    "Magma Swirl": DEFAULT_LIVE_SHADER,
    "Raymarched 3D SDF Torus": RAYMARCH_TORUS_SHADER,
    "Julia Fractal": JULIA_FRACTAL_SHADER,
    "Live [Differentiable] bwd_diff": AUTODIFF_GRAD_SHADER,
}


def parse_slider_hints(
    source_code: str,
    reflection: Optional[Reflection] = None,
) -> dict[str, tuple[float, float, float]]:
    """Parse ``// @slider(min, max, default)`` comments and reflected ``[Slider(...)]`` attributes."""
    hints: dict[str, tuple[float, float, float]] = {}
    for m in _SLIDER_HINT_RE.finditer(source_code):
        name = m.group(1)
        lo = float(m.group(2))
        hi = float(m.group(3))
        default = float(m.group(4)) if m.group(4) is not None else 0.5 * (lo + hi)
        hints[name] = (lo, hi, default)
    if reflection is not None:
        for fld in reflection.push_fields:
            attr = fld.find_attribute("Slider") or fld.find_attribute("slider")
            if attr is not None and len(attr.args) >= 2:
                lo = float(attr.args[0])
                hi = float(attr.args[1])
                default = float(attr.args[2]) if len(attr.args) >= 3 else 0.5 * (lo + hi)
                hints[fld.name] = (lo, hi, default)
    return hints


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
    kern = dev.load_slang_source(source_code, entry=entry, module_name="live_editor", optimize="none")
    refl = kern.reflection
    assert refl is not None

    out_buf = dev.buffer((height, width), np.uint32)
    if not refl.buffers:
        raise RuntimeError("Shader must declare at least one RWStructuredBuffer<uint> output binding.")
    out_name = refl.buffers[0].name

    hints = parse_slider_hints(source_code, reflection=refl)
    vals: dict[str, Any] = {"width": int(width), "height": int(height)}
    for fld in refl.push_fields:
        if fld.name in vals:
            continue
        if fld.name in hints:
            vals[fld.name] = hints[fld.name][2]
        else:
            vals[fld.name] = 1.0 if fld.dtype == "float32" else 0
    if uniforms:
        vals.update(uniforms)

    gx = (width + refl.threadgroup[0] - 1) // max(refl.threadgroup[0], 1)
    gy = (height + refl.threadgroup[1] - 1) // max(refl.threadgroup[1], 1)

    t0 = time.perf_counter()
    kern(grid=(gx, gy, 1), **{out_name: out_buf, **vals})
    dispatch_ms = (time.perf_counter() - t0) * 1e3

    packed = out_buf.to_numpy()
    rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(height, width, 4))
    spv_len = len(kern.runtime_compile_info.spv) if kern.runtime_compile_info else 0
    compile_ms = kern.runtime_compile_info.compile_ms if kern.runtime_compile_info else 0.0
    out_buf.close()
    kern.close()

    info = {
        "compile_ms": compile_ms,
        "dispatch_ms": dispatch_ms,
        "spv_bytes": spv_len,
        "threadgroup": refl.threadgroup,
        "buffers": [(b.name, b.binding, b.writable) for b in refl.buffers],
        "push_bytes": refl.push_bytes,
        "push_fields": [(f.name, f.dtype, f.offset, f.size) for f in refl.push_fields],
    }
    return rgba, info


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def live_editor(
    source_code: Optional[str] = None,
    *,
    preset: str = "Magma Swirl",
    entry: str = "render_main",
    width: int = 400,
    height: int = 300,
    defaults: Optional[dict[str, float]] = None,
    device: Optional[Device] = None,
):
    """Build an inline Jupyter live Slang editor with presets, Play/Pause, @slider hints, and Reflection Inspector."""
    import ipywidgets as widgets

    dev = device or Device(0)
    initial_src = source_code if source_code is not None else SHADER_PRESETS.get(preset, DEFAULT_LIVE_SHADER)

    preset_dd = widgets.Dropdown(
        options=list(SHADER_PRESETS.keys()),
        value=preset if preset in SHADER_PRESETS else "Magma Swirl",
        description="Preset:",
        layout=widgets.Layout(width="320px"),
    )
    code_box = widgets.Textarea(
        value=initial_src,
        layout=widgets.Layout(width="540px", height="340px"),
    )
    run_btn = widgets.Button(description="Compile & Run", button_style="success", icon="play")
    play_btn = widgets.ToggleButton(value=False, description="Animate", button_style="info", icon="refresh")
    status = widgets.HTML(value="<i>Ready</i>")
    diag_box = widgets.HTML(value="")
    refl_html = widgets.HTML(value="")
    refl_acc = widgets.Accordion(children=[refl_html], selected_index=None)
    refl_acc.set_title(0, "Slang Reflection Inspector")

    img_widget = widgets.Image(format="png", width=width, height=height)
    sliders_box = widgets.VBox([])

    state: dict[str, Any] = {
        "kern": None,
        "out_buf": dev.buffer((height, width), np.uint32),
        "sliders": {},
        "lock": threading.Lock(),
        "anim_thread": None,
    }

    def _dispatch_current(*_):
        with state["lock"]:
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
            spv_len = len(kern.runtime_compile_info.spv) if kern.runtime_compile_info else 0
            status.value = (
                f"<b>{dev.name}</b> | compile <code>{c_ms:.1f} ms</code> | "
                f"dispatch <code>{d_ms:.2f} ms</code> | SPIR-V <code>{spv_len:,} B</code>"
            )

    def _compile_and_rebuild(*_, reset_sliders: bool = False):
        play_btn.value = False
        src = code_box.value
        try:
            new_kern = dev.load_slang_source(src, entry=entry, module_name="live_editor")
        except Exception as exc:
            diag_box.value = f"<pre style='color:#ff6b6b;white-space:pre-wrap;font-size:12px'>{exc}</pre>"
            return

        with state["lock"]:
            if state["kern"] is not None:
                state["kern"].close()
            state["kern"] = new_kern
        diag_box.value = ""

        refl = new_kern.reflection
        hints = parse_slider_hints(src)
        new_sliders: dict[str, Any] = {}
        for fld in (refl.push_fields if refl else ()):
            if fld.name in ("width", "height") or fld.dtype != "float32" or fld.count != 1:
                continue
            lo, hi, default_val = hints.get(fld.name, (0.0, 10.0, 1.0))
            if defaults and fld.name in defaults:
                default_val = float(defaults[fld.name])
            if not reset_sliders and fld.name in state["sliders"]:
                val = float(np.clip(state["sliders"][fld.name].value, lo, hi))
            else:
                val = float(np.clip(default_val, lo, hi))
            step = max((hi - lo) / 200.0, 0.005)
            sl = widgets.FloatSlider(
                value=val,
                min=lo,
                max=hi,
                step=step,
                description=fld.name,
                continuous_update=True,
                layout=widgets.Layout(width="380px"),
            )
            sl.observe(_dispatch_current, names="value")
            new_sliders[fld.name] = sl
        state["sliders"] = new_sliders
        sliders_box.children = list(new_sliders.values())

        if refl is not None:
            buf_rows = "".join(
                f"<li><code>{b.name}</code>: set={b.set}, binding={b.binding} ({'rw' if b.writable else 'ro'})</li>"
                for b in refl.buffers
            )
            pf_rows = "".join(
                f"<li><code>{f.name}</code>: {f.dtype}"
                + (f"[{f.count}]" if f.count > 1 else "")
                + f" @ offset {f.offset}B ({f.size}B)</li>"
                for f in refl.push_fields
            )
            refl_html.value = (
                f"<div style='font-size:12px'>"
                f"<b>Entry:</b> <code>{refl.entry}</code> | <b>Threadgroup:</b> <code>{refl.threadgroup}</code><br>"
                f"<b>Buffers:</b><ul>{buf_rows}</ul>"
                f"<b>Push Constants ({refl.push_bytes} B):</b><ul>{pf_rows}</ul>"
                f"</div>"
            )
        _dispatch_current()

    def _on_preset(change):
        name = change["new"]
        if name in SHADER_PRESETS:
            code_box.value = SHADER_PRESETS[name]
            _compile_and_rebuild(reset_sliders=True)

    def _anim_loop():
        while play_btn.value:
            sl_t = state["sliders"].get("time")
            if sl_t is not None:
                nxt = sl_t.value + 0.06
                if nxt > sl_t.max:
                    nxt = sl_t.min
                sl_t.value = nxt
            time.sleep(0.045)

    def _on_play(change):
        if change["new"]:
            t = threading.Thread(target=_anim_loop, daemon=True)
            state["anim_thread"] = t
            t.start()

    preset_dd.observe(_on_preset, names="value")
    run_btn.on_click(lambda _: _compile_and_rebuild(reset_sliders=False))
    play_btn.observe(_on_play, names="value")
    _compile_and_rebuild(reset_sliders=True)

    controls_row = widgets.HBox([run_btn, play_btn])
    left = widgets.VBox([preset_dd, code_box, controls_row, sliders_box])
    right = widgets.VBox([status, img_widget, refl_acc, diag_box])
    return widgets.HBox([left, right])

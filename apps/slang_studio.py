import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="pahoehoe — Live Slang Shader Studio",
)


@app.cell
def _():
    import base64
    import io
    import time

    import marimo as mo
    import numpy as np
    import pahoe
    from pahoe.editor import SHADER_PRESETS, parse_slider_hints
    from PIL import Image

    return Image, SHADER_PRESETS, base64, io, mo, np, pahoe, parse_slider_hints, time


@app.cell
def _(SHADER_PRESETS, mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    preset_picker = mo.ui.dropdown(
        options=list(SHADER_PRESETS.keys()),
        value=list(SHADER_PRESETS.keys())[0],
        label="Shader Preset",
    )
    resolution = mo.ui.dropdown(
        options={"256×256": 256, "384×384": 384, "512×512": 512},
        value="384×384",
        label="Resolution",
    )
    mo.vstack(
        [
            mo.md(
                f"# pahoehoe — Live Slang Shader Studio\n"
                f"**Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`) · "
                f"In-process `libslang-compiler.so` + reflection auto-sliders"
            ),
            mo.hstack([preset_picker, resolution]),
        ]
    )
    return dev, preset_picker, resolution


@app.cell
def _(SHADER_PRESETS, mo, preset_picker):
    code_editor = mo.ui.code_editor(
        value=SHADER_PRESETS[preset_picker.value],
        language="cpp",
        min_height=320,
        debounce=True,
        label="Live Slang Compute Shader (edit any formula or // @slider(min, max, default) uniform)",
    )
    return (code_editor,)


@app.cell
def _(dev, np, resolution):
    # Persistent GPU output buffer stays resident in VRAM across slider drags
    buf_size = int(resolution.value)
    persistent_out_buf = dev.buffer((buf_size, buf_size), np.uint32)
    return buf_size, persistent_out_buf


@app.cell
def _(code_editor, dev):
    # Compile Slang -> SPIR-V ONCE when source changes (never on slider drag!)
    try:
        compiled_kernel = dev.load_slang_source(code_editor.value, entry="render_main", module_name="live_editor")
        compile_err = None
    except Exception as exc:
        compiled_kernel = None
        compile_err = str(exc)
    return compile_err, compiled_kernel


@app.cell
def _(code_editor, mo, parse_slider_hints):
    # Own cell with fixed 2-column rows so sliders NEVER reflow/jump when numeric labels change width
    hints = parse_slider_hints(code_editor.value)
    slider_dict = {}
    for name, (lo, hi, default) in hints.items():
        raw_step = (hi - lo) / 100.0
        step = round(raw_step, 2) if raw_step >= 0.01 else round(raw_step, 4)
        step = max(step, 1e-4)
        slider_dict[name] = mo.ui.slider(
            start=lo,
            stop=hi,
            value=default,
            step=step,
            show_value=True,
            full_width=True,
            label=name,
        )
    uniform_sliders = mo.ui.dictionary(slider_dict)
    items = list(uniform_sliders.elements.values())
    rows = [mo.hstack(items[i : i + 2], widths="equal", gap=2) for i in range(0, len(items), 2)]
    mo.vstack(rows, gap=0.5) if rows else mo.md("")
    return hints, uniform_sliders


@app.cell
def _(
    Image,
    base64,
    buf_size,
    compile_err,
    compiled_kernel,
    hints,
    io,
    mo,
    np,
    persistent_out_buf,
    time,
    uniform_sliders,
):
    if compile_err is not None or compiled_kernel is None:
        output = mo.callout(mo.md(f"### Slang Compile Error\n```\n{compile_err}\n```"), kind="danger")
    else:
        size = buf_size
        refl = compiled_kernel.reflection
        out_name = refl.buffers[0].name
        vals = {"width": size, "height": size}
        for fld in refl.push_fields:
            if fld.name in vals:
                continue
            if fld.name in hints:
                vals[fld.name] = hints[fld.name][2]
            else:
                vals[fld.name] = 1.0 if fld.dtype == "float32" else 0
        vals.update({k: float(v) for k, v in uniform_sliders.value.items()})

        gx = (size + refl.threadgroup[0] - 1) // max(refl.threadgroup[0], 1)
        gy = (size + refl.threadgroup[1] - 1) // max(refl.threadgroup[1], 1)

        t0 = time.perf_counter()
        compiled_kernel(grid=(gx, gy, 1), **{out_name: persistent_out_buf, **vals})
        packed = persistent_out_buf.to_numpy()
        dispatch_ms = (time.perf_counter() - t0) * 1e3

        rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(size, size, 4))
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        # Inline base64 data URI avoids marimo virtual-file 404 races on fast slider drags
        img_html = mo.Html(
            f'<div style="width:{size}px;height:{size}px;background:#0b0b12;border-radius:8px;overflow:hidden;">'
            f'<img src="data:image/png;base64,{b64}" width="{size}" height="{size}" '
            f'style="display:block;width:{size}px;height:{size}px;" /></div>'
        )
        compile_ms = compiled_kernel.runtime_compile_info.compile_ms if compiled_kernel.runtime_compile_info else 0.0
        spv_bytes = len(compiled_kernel.runtime_compile_info.spv) if compiled_kernel.runtime_compile_info else 0
        status_md = mo.md(
            f"**Compile (cached):** `{compile_ms:.1f} ms` | "
            f"**Dispatch:** `{dispatch_ms:.2f} ms` | "
            f"**SPIR-V:** `{spv_bytes} B` | "
            f"**Threadgroup:** `{refl.threadgroup}` | "
            f"**Push:** `{refl.push_bytes} B`"
        )
        output = mo.vstack([img_html, status_md])
        if not mo.running_in_notebook():
            print(
                f"slang_studio.py OK ({size}x{size}) | compile={compile_ms:.1f}ms, "
                f"dispatch={dispatch_ms:.2f}ms, spv={spv_bytes}B"
            )
            print("Launch interactive app: pixi run app-slang  (or: marimo run apps/slang_studio.py)")
    output
    return


@app.cell
def _(code_editor, mo):
    mo.accordion({"Live Slang Compute Shader (click to edit)": code_editor})
    return


if __name__ == "__main__":
    app.run()

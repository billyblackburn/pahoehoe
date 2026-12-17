import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="pahoehoe — Live Slang Shader Studio",
)


@app.cell
def _():
    import io

    import marimo as mo
    import pahoe
    from pahoe.editor import SHADER_PRESETS, parse_slider_hints, render_shader_rgba
    from PIL import Image

    return (
        Image,
        SHADER_PRESETS,
        io,
        mo,
        pahoe,
        parse_slider_hints,
        render_shader_rgba,
    )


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
        label="Live Slang Compute Shader (edit any formula or // @slider(min, max, default) uniform)",
    )
    code_editor
    return (code_editor,)


@app.cell
def _(code_editor, mo, parse_slider_hints):
    hints = parse_slider_hints(code_editor.value)
    slider_dict = {}
    for name, (lo, hi, default) in hints.items():
        step = max((hi - lo) / 200.0, 1e-4)
        slider_dict[name] = mo.ui.slider(
            start=lo,
            stop=hi,
            value=default,
            step=step,
            show_value=True,
            label=name,
        )
    uniform_sliders = mo.ui.dictionary(slider_dict)
    return slider_dict, uniform_sliders


@app.cell
def _(
    Image,
    code_editor,
    dev,
    io,
    mo,
    render_shader_rgba,
    resolution,
    slider_dict,
    uniform_sliders,
):
    size = int(resolution.value)
    uniforms = {k: float(v) for k, v in uniform_sliders.value.items()}
    try:
        rgba, stats = render_shader_rgba(
            dev,
            code_editor.value,
            width=size,
            height=size,
            uniforms=uniforms,
        )
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        status_md = mo.md(
            f"**Compile:** `{stats['compile_ms']:.1f} ms` | "
            f"**Dispatch:** `{stats['dispatch_ms']:.2f} ms` | "
            f"**SPIR-V:** `{stats['spv_bytes']} B` | "
            f"**Threadgroup:** `{stats['threadgroup']}` | "
            f"**Push:** `{stats['push_bytes']} B`"
        )
        img_panel = mo.vstack([mo.image(buf.getvalue(), width=size), status_md])
        if slider_dict:
            sliders_panel = mo.vstack([mo.md("### Reflected Push-Constant Uniforms"), uniform_sliders.vstack()])
            output = mo.hstack([img_panel, sliders_panel], align="start", gap=2, wrap=True)
        else:
            output = img_panel
    except Exception as exc:
        output = mo.callout(mo.md(f"### Slang Compile / Dispatch Error\n```\n{exc}\n```"), kind="danger")
    output
    return


if __name__ == "__main__":
    app.run()

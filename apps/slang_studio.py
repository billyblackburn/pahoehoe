import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="pahoehoe — Live Slang Shader Studio",
)


@app.cell
def _():
    import io
    import time

    import marimo as mo
    import numpy as np
    import pahoe
    from pahoe.editor import SHADER_PRESETS, parse_slider_hints
    from PIL import Image

    return Image, SHADER_PRESETS, io, mo, np, pahoe, parse_slider_hints, time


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
    # Own cell so dragging a slider NEVER re-mounts the slider DOM or drops focus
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
    uniform_sliders.hstack(wrap=True, gap=1.5) if slider_dict else mo.md("")
    return hints, uniform_sliders


@app.cell
def _(
    Image,
    compile_err,
    compiled_kernel,
    dev,
    hints,
    io,
    mo,
    np,
    resolution,
    time,
    uniform_sliders,
):
    if compile_err is not None or compiled_kernel is None:
        output = mo.callout(mo.md(f"### Slang Compile Error\n```\n{compile_err}\n```"), kind="danger")
    else:
        size = int(resolution.value)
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

        out_buf = dev.buffer((size, size), np.uint32)
        try:
            t0 = time.perf_counter()
            compiled_kernel(grid=(gx, gy, 1), **{out_name: out_buf, **vals})
            packed = out_buf.to_numpy()
            dispatch_ms = (time.perf_counter() - t0) * 1e3
        finally:
            out_buf.close()

        rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(size, size, 4))
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        compile_ms = compiled_kernel.runtime_compile_info.compile_ms if compiled_kernel.runtime_compile_info else 0.0
        spv_bytes = len(compiled_kernel.runtime_compile_info.spv) if compiled_kernel.runtime_compile_info else 0
        status_md = mo.md(
            f"**Compile (cached):** `{compile_ms:.1f} ms` | "
            f"**Dispatch:** `{dispatch_ms:.2f} ms` | "
            f"**SPIR-V:** `{spv_bytes} B` | "
            f"**Threadgroup:** `{refl.threadgroup}` | "
            f"**Push:** `{refl.push_bytes} B`"
        )
        output = mo.vstack([mo.image(buf.getvalue(), width=size), status_md])
    output
    return


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="pahoehoe — 60 FPS Live Slang Shader Studio",
)


@app.cell
def _():
    import io
    import socket
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import marimo as mo
    import numpy as np
    import pahoe
    from pahoe.editor import SHADER_PRESETS, parse_slider_hints
    from PIL import Image, ImageDraw

    return (
        BaseHTTPRequestHandler,
        Image,
        ImageDraw,
        SHADER_PRESETS,
        ThreadingHTTPServer,
        io,
        mo,
        np,
        pahoe,
        parse_slider_hints,
        socket,
        threading,
        time,
    )


@app.cell
def _(
    BaseHTTPRequestHandler,
    Image,
    ImageDraw,
    ThreadingHTTPServer,
    io,
    mo,
    np,
    pahoe,
    socket,
    threading,
    time,
):
    dev = pahoe.default_device()
    info = dev.info()

    # Shared live shader engine mutated by code edits / sliders, rendered at 60 FPS on Vulkan
    studio = {
        "lock": threading.Lock(),
        "kernel": None,
        "compile_err": None,
        "size": 384,
        "out_buf": dev.buffer((384, 384), np.uint32),
        "uniforms": {},
        "hints": {},
        "playing": True,
        "target_fps": 60,
        "t_elapsed": 0.0,
        "fps_ema": 60.0,
        "dispatch_ms": 0.0,
    }

    def render_shader_frame(dt_step: float = 0.0) -> bytes:
        with studio["lock"]:
            kern = studio["kernel"]
            size = studio["size"]
            out_buf = studio["out_buf"]
            playing = studio["playing"]
            if playing:
                studio["t_elapsed"] += dt_step

            if kern is None:
                img = Image.new("RGB", (size, size), (18, 12, 18))
                draw = ImageDraw.Draw(img)
                draw.text((16, 20), "Slang Compile Error — see panel below", fill=(252, 165, 165))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                return buf.getvalue()

            refl = kern.reflection
            out_name = refl.buffers[0].name
            vals = {"width": size, "height": size}
            for fld in refl.push_fields:
                if fld.name in vals:
                    continue
                if fld.name in studio["uniforms"]:
                    vals[fld.name] = float(studio["uniforms"][fld.name])
                elif fld.name in studio["hints"]:
                    vals[fld.name] = float(studio["hints"][fld.name][2])
                else:
                    vals[fld.name] = 1.0 if fld.dtype == "float32" else 0
            if playing and "time" in vals:
                vals["time"] = float(studio["t_elapsed"])

            gx = (size + refl.threadgroup[0] - 1) // max(refl.threadgroup[0], 1)
            gy = (size + refl.threadgroup[1] - 1) // max(refl.threadgroup[1], 1)

            t0 = time.perf_counter()
            kern(grid=(gx, gy, 1), **{out_name: out_buf, **vals})
            packed = out_buf.to_numpy()
            dispatch_ms = (time.perf_counter() - t0) * 1e3
            studio["dispatch_ms"] = dispatch_ms
            fps_val = studio["fps_ema"]

        rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(size, size, 4))
        img = Image.fromarray(rgba[:, :, :3], mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, size - 24, size, size], fill=(10, 12, 22))
        status = f"{fps_val:.1f} FPS" if playing else "PAUSED"
        draw.text(
            (10, size - 18),
            f"{status}  |  {size}x{size}  |  GPU {dispatch_ms:.2f} ms",
            fill=(226, 232, 240),
        )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    stream_port = 0
    if mo.running_in_notebook():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.bind(("127.0.0.1", 0))
            stream_port = int(_s.getsockname()[1])

        class _StudioMJPEGHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_t = time.perf_counter()
                try:
                    while True:
                        frame_start = time.perf_counter()
                        dt_s = min(max(frame_start - last_t, 0.0), 0.1)
                        last_t = frame_start

                        jpg = render_shader_frame(dt_step=dt_s)
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()

                        now = time.perf_counter()
                        elapsed = max(now - frame_start, 1e-4)
                        target_dt = 1.0 / max(int(studio["target_fps"]), 1)
                        sleep_s = target_dt - elapsed
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)
                        total_dt = max(time.perf_counter() - frame_start, 1e-4)
                        studio["fps_ema"] = 0.85 * studio["fps_ema"] + 0.15 * (1.0 / total_dt)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        _httpd = ThreadingHTTPServer(("127.0.0.1", stream_port), _StudioMJPEGHandler)
        _httpd.daemon_threads = True
        threading.Thread(target=_httpd.serve_forever, daemon=True).start()

    return dev, info, render_shader_frame, stream_port, studio


@app.cell
def _(SHADER_PRESETS, info, mo):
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
    play_toggle = mo.ui.switch(value=True, label="Animate time")
    target_fps = mo.ui.dropdown(
        options={"60 FPS": 60, "30 FPS": 30, "15 FPS": 15},
        value="60 FPS",
        label="Target FPS",
    )
    mo.md(
        f"# pahoehoe — 60 FPS Live Slang Shader Studio\n"
        f"**Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`) · "
        f"In-process `libslang-compiler.so` hot-reload + reflected sliders + live Vulkan stream"
    )
    return play_toggle, preset_picker, resolution, target_fps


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
def _(code_editor, dev, np, resolution, studio):
    # Hot-compile Slang -> SPIR-V and swap into the live 60 FPS engine (never restarts stream!)
    _size = int(resolution.value)
    try:
        compiled_kernel = dev.load_slang_source(
            code_editor.value, entry="render_main", module_name="live_editor"
        )
        compile_err = None
    except Exception as exc:
        compiled_kernel = None
        compile_err = str(exc)

    with studio["lock"]:
        if _size != studio["size"]:
            studio["size"] = _size
            studio["out_buf"] = dev.buffer((_size, _size), np.uint32)
        studio["kernel"] = compiled_kernel
        studio["compile_err"] = compile_err
    return compile_err, compiled_kernel


@app.cell
def _(code_editor, mo, parse_slider_hints):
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
    return hints, uniform_sliders


@app.cell
def _(hints, play_toggle, studio, target_fps, uniform_sliders):
    # Push slider updates directly into the 60 FPS GPU render loop (zero stream reload!)
    with studio["lock"]:
        studio["hints"] = dict(hints)
        studio["uniforms"] = {k: float(v) for k, v in uniform_sliders.value.items()}
        studio["playing"] = bool(play_toggle.value)
        studio["target_fps"] = int(target_fps.value)
    return


@app.cell
def _(
    compile_err,
    compiled_kernel,
    mo,
    play_toggle,
    preset_picker,
    render_shader_frame,
    resolution,
    stream_port,
    studio,
    target_fps,
    uniform_sliders,
):
    if not mo.running_in_notebook() and compiled_kernel is not None:
        _jpg = render_shader_frame(dt_step=0.016)
        _refl = compiled_kernel.reflection
        _cms = compiled_kernel.runtime_compile_info.compile_ms if compiled_kernel.runtime_compile_info else 0.0
        _spv = len(compiled_kernel.runtime_compile_info.spv) if compiled_kernel.runtime_compile_info else 0
        print(
            f"slang_studio.py OK ({studio['size']}x{studio['size']}) | "
            f"compile={_cms:.1f}ms, dispatch={studio['dispatch_ms']:.2f}ms, "
            f"spv={_spv}B, jpeg={len(_jpg)}B, tg={_refl.threadgroup}"
        )
        print("Launch interactive app: pixi run app-slang  (or: marimo run apps/slang_studio.py)")

    _view_px = 420
    if compile_err is not None:
        left_pane = mo.callout(mo.md(f"### Slang Compile Error\n```\n{compile_err}\n```"), kind="danger")
    else:
        left_pane = mo.Html(
            f'<div style="width:{_view_px}px;height:{_view_px}px;border-radius:10px;overflow:hidden;'
            f'border:1px solid #334155;background:#0b0b12;flex-shrink:0;">'
            f'<img src="http://127.0.0.1:{stream_port}/stream.mjpg" width="{_view_px}" height="{_view_px}" '
            f'style="display:block;width:{_view_px}px;height:{_view_px}px;" /></div>'
        )

    slider_items = list(uniform_sliders.elements.values())
    right_pane = mo.vstack(
        [
            mo.hstack([play_toggle, target_fps], justify="start", align="center", gap=1.0),
            mo.hstack([preset_picker, resolution], justify="start", align="center", gap=1.0),
            *slider_items,
        ],
        gap=0.5,
    )

    mo.hstack([left_pane, right_pane], align="start", gap=1.5)
    return


@app.cell
def _(code_editor, mo):
    mo.accordion({"Live Slang Compute Shader (click to edit)": code_editor})
    return


if __name__ == "__main__":
    app.run()

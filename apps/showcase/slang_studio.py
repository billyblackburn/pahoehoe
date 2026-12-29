"""Live Slang Shader Studio — plain-Python showcase app (no marimo).

Compile a Slang compute shader in-process through ``dev.load_slang_source``
(hot-reloadable via ``--code-file``), reflect its ``// @slider(min, max, default)``
uniforms, and stream the rendered frame from Vulkan through a stdlib localhost
HTML + MJPEG viewer (optional Pillow for JPEG streaming).

Run:
    python apps/showcase/slang_studio.py                               # 1 headless frame + summary
    python apps/showcase/slang_studio.py --preset "Julia Fractal" --size 256 --out julia.png
    python apps/showcase/slang_studio.py --code-file my_shader.slang --serve
    python apps/showcase/slang_studio.py --set time=1.5 --set swirl=4.0 --frames 3
"""

from __future__ import annotations

import argparse
import html
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pahoe
from pahoe import editor as pahoe_editor

_APPS_DIR = Path(__file__).resolve().parent.parent
if str(_APPS_DIR) not in sys.path:
    sys.path.insert(0, str(_APPS_DIR))

from _stream import add_common_args, run_app  # noqa: E402


def build_engine(dev: pahoe.Device, code: str, size: int, *, playing: bool, overrides: dict[str, float]):
    try:
        kernel = dev.load_slang_source(code, entry="render_main", module_name="live_editor")
    except Exception as exc:  # loud failure with compiler diagnostics
        raise SystemExit(f"FAIL: Slang compile error: {exc}") from exc

    hints = pahoe_editor.parse_slider_hints(code)
    studio = {
        "lock": threading.Lock(),
        "kernel": kernel,
        "compile_err": None,
        "size": int(size),
        "out_buf": dev.buffer((int(size), int(size)), np.uint32),
        "uniforms": dict(overrides),
        "hints": dict(hints),
        "playing": bool(playing),
        "target_fps": 60,
        "t_elapsed": 0.0,
        "fps_ema": 60.0,
        "dispatch_ms": 0.0,
    }

    def render_rgba(dt_step: float = 1.0 / 60.0) -> tuple[np.ndarray, str]:
        with studio["lock"]:
            kern = studio["kernel"]
            cur_size = studio["size"]
            out_buf = studio["out_buf"]
            is_playing = studio["playing"]
            if is_playing:
                studio["t_elapsed"] += float(dt_step)

            refl_local = kern.reflection
            out_name = refl_local.buffers[0].name
            vals = {"width": cur_size, "height": cur_size}
            for fld in refl_local.push_fields:
                if fld.name in vals:
                    continue
                if fld.name in studio["uniforms"]:
                    vals[fld.name] = float(studio["uniforms"][fld.name])
                elif fld.name in studio["hints"]:
                    vals[fld.name] = float(studio["hints"][fld.name][2])
                else:
                    vals[fld.name] = 1.0 if fld.dtype == "float32" else 0
            if "time" in vals and "time" not in studio["uniforms"]:
                vals["time"] = float(studio["t_elapsed"])

            gx = (cur_size + refl_local.threadgroup[0] - 1) // max(refl_local.threadgroup[0], 1)
            gy = (cur_size + refl_local.threadgroup[1] - 1) // max(refl_local.threadgroup[1], 1)

            t0 = time.perf_counter()
            kern(grid=(gx, gy, 1), **{out_name: out_buf, **vals})
            packed = out_buf.to_numpy()
            dispatch_ms = (time.perf_counter() - t0) * 1e3
            studio["dispatch_ms"] = dispatch_ms
            fps_val = studio["fps_ema"]

        rgba = np.ascontiguousarray(packed.view(np.uint8).reshape(cur_size, cur_size, 4)).copy()
        status = f"{fps_val:.1f} FPS" if is_playing else "PAUSED"
        hud = f"{status}  |  {cur_size}x{cur_size}  |  GPU {dispatch_ms:.2f} ms"
        return rgba, hud

    studio["_kernel"] = kernel
    return studio, render_rgba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — Live Slang Shader Studio (plain-Python showcase app)")
    add_common_args(parser)
    preset_names = list(pahoe_editor.SHADER_PRESETS.keys())
    parser.add_argument("--preset", choices=preset_names, default=preset_names[0], help="Built-in shader preset.")
    parser.add_argument("--code-file", type=Path, default=None, help="Load a custom Slang shader source file.")
    parser.add_argument("--size", type=int, default=384, help="Square output size (default: 384).")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a reflected uniform (repeatable), e.g. --set swirl=4.0.",
    )
    parser.add_argument("--paused", action="store_true", help="Do not advance the time uniform between frames.")
    args = parser.parse_args(argv)
    if args.size < 16:
        parser.error("--size must be >= 16")

    code = args.code_file.read_text(encoding="utf-8") if args.code_file is not None else pahoe_editor.SHADER_PRESETS[args.preset]
    overrides: dict[str, float] = {}
    for item in args.set:
        if "=" not in item:
            parser.error(f"--set expects NAME=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        overrides[key.strip()] = float(raw)

    with pahoe.Device(0) as dev:
        info = dev.info()
        studio, render_rgba = build_engine(
            dev, code, int(args.size), playing=not bool(args.paused), overrides=overrides
        )
        kernel = studio["kernel"]
        refl = kernel.reflection
        rt = kernel.runtime_compile_info
        compile_ms = rt.compile_ms if rt is not None else 0.0
        spv_bytes = len(rt.spv) if rt is not None else 0
        source_label = str(args.code_file) if args.code_file is not None else args.preset
        description = (
            f"<p>In-process <code>libslang-compiler.so</code> compile + reflection + live Vulkan render on "
            f"<code>{info.name}</code> ({info.driver_name}).</p>"
            f"<p>Source <code>{html.escape(source_label)}</code> · compile <code>{compile_ms:.1f} ms</code> · "
            f"SPIR-V <code>{spv_bytes} B</code> · threadgroup <code>{refl.threadgroup}</code></p>"
            f"<details><summary>Shader source</summary><pre>{html.escape(code)}</pre></details>"
        )
        hints_txt = ", ".join(f"{name} (default {default})" for name, (_lo, _hi, default) in studio["hints"].items())
        controls = (
            f"<p>Reflected slider uniforms: <code>{html.escape(hints_txt or 'none')}</code>. "
            "Override with <code>--set NAME=VALUE</code>; switch shaders with <code>--preset</code> or "
            "<code>--code-file</code>.</p>"
        )
        rgba, _hud = run_app(
            render_rgba,
            studio,
            args,
            title="pahoehoe — 60 FPS Live Slang Shader Studio",
            width=studio["size"],
            height=studio["size"],
            description_html=description,
            controls_html=controls,
            background="#0b0b12",
        )
        if args.serve:
            return 0
        print(
            f"slang_studio.py OK ({studio['size']}x{studio['size']}) | "
            f"compile={compile_ms:.1f}ms, dispatch={studio['dispatch_ms']:.2f}ms, "
            f"spv={spv_bytes}B, tg={refl.threadgroup}"
            + (f", out={args.out}" if args.out else "")
        )
        if rgba is None:  # pragma: no cover
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

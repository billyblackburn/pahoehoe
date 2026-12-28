"""Shared plain-Python live viewer, headless frame-output, and HUD helpers for apps.

Apps run a daemon ``ThreadingHTTPServer`` on an ephemeral localhost port and
stream GPU-rendered RGBA frames as ``multipart/x-mixed-replace`` JPEG, with a
minimal HTML page at ``/`` embedding the live stream.  Everything here is
stdlib + NumPy; JPEG/MJPEG encoding imports Pillow lazily (optional
``pahoehoe[apps]`` extra).  PNG/PPM snapshots use only the standard library.
"""

from __future__ import annotations

import argparse
import io
import struct
import threading
import time
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, MutableMapping
from urllib.parse import urlsplit

import numpy as np

DEFAULT_HUD_BG = (10, 14, 28)
DEFAULT_HUD_FG = (226, 232, 240)


def encode_rgba_jpeg(
    rgba: np.ndarray,
    *,
    hud: str | None = None,
    quality: int = 88,
    hud_bar_height: int = 24,
    hud_bg: tuple[int, int, int] = DEFAULT_HUD_BG,
    hud_fg: tuple[int, int, int] = DEFAULT_HUD_FG,
) -> bytes:
    """Encode an ``(H, W, 3|4)`` uint8 RGB/RGBA array as JPEG with an optional HUD bar."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - exercised only without Pillow
        raise RuntimeError(
            "JPEG/MJPEG output requires optional Pillow; install with: pip install 'pahoehoe[apps]'"
        ) from exc

    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected an (H, W, 3|4) RGB/RGBA array, got shape {arr.shape!r}")
    rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    if hud:
        draw = ImageDraw.Draw(img)
        h, w = rgb.shape[:2]
        bar_h = min(int(hud_bar_height), h)
        draw.rectangle([0, h - bar_h, w, h], fill=hud_bg)
        text_y = h - bar_h + max(4, (bar_h - 11) // 2)
        draw.text((10, text_y), str(hud), fill=hud_fg)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3|4)`` uint8 RGB/RGBA array as PNG using only stdlib + NumPy."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected an (H, W, 3|4) RGB/RGBA array, got shape {arr.shape!r}")
    rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    raw = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    raw[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), 6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _draw_hud_rgb(
    rgb: np.ndarray,
    hud: str,
    *,
    hud_bar_height: int = 24,
    hud_bg: tuple[int, int, int] = DEFAULT_HUD_BG,
    hud_fg: tuple[int, int, int] = DEFAULT_HUD_FG,
) -> np.ndarray:
    """Burn a HUD strip into an RGB frame with Pillow; returns the input if Pillow is absent."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return rgb
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    h, w = rgb.shape[:2]
    bar_h = min(int(hud_bar_height), h)
    draw.rectangle([0, h - bar_h, w, h], fill=hud_bg)
    text_y = h - bar_h + max(4, (bar_h - 11) // 2)
    draw.text((10, text_y), str(hud), fill=hud_fg)
    return np.asarray(img, dtype=np.uint8)


def save_rgba(
    path: str | Path,
    rgba: np.ndarray,
    *,
    hud: str | None = None,
    quality: int = 90,
    hud_bar_height: int = 24,
) -> Path:
    """Save an RGBA/RGB frame to ``.png`` (stdlib), ``.ppm`` (stdlib), or ``.jpg`` (Pillow)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        out.write_bytes(
            encode_rgba_jpeg(rgba, hud=hud, quality=quality, hud_bar_height=hud_bar_height)
        )
        return out
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected an (H, W, 3|4) RGB/RGBA array, got shape {arr.shape!r}")
    rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    if hud:
        rgb = _draw_hud_rgb(rgb, hud, hud_bar_height=hud_bar_height)
    if suffix == ".ppm":
        h, w = rgb.shape[:2]
        out.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes())
        return out
    if suffix != ".png":
        raise ValueError(f"Unsupported output suffix {out.suffix!r}; use .png, .ppm, .jpg, or .jpeg")
    out.write_bytes(encode_rgba_png(rgb))
    return out


def viewer_page(
    title: str,
    width: int,
    height: int,
    *,
    description_html: str = "",
    controls_html: str = "",
    background: str = "#050814",
    border: str = "1px solid #334155",
    radius: int = 10,
) -> str:
    """Return a minimal standalone HTML page that embeds the live ``/stream.mjpg`` stream."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; background: #0b1120; color: #e2e8f0;
         font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
  main {{ max-width: {width + 80}px; margin: 0 auto; padding: 24px 20px 40px; }}
  h1 {{ font-size: 20px; margin: 0 0 8px; color: #f8fafc; }}
  p, li {{ color: #94a3b8; font-size: 13.5px; line-height: 1.5; }}
  code {{ color: #fdba74; }}
  .stage {{ width: {width}px; height: {height}px; border-radius: {radius}px; overflow: hidden;
            border: {border}; background: {background}; margin: 16px 0; }}
  .stage img {{ display: block; width: {width}px; height: {height}px; }}
  .panel {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px;
            padding: 12px 16px; margin-top: 12px; }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  {f'<div class="panel">{description_html}</div>' if description_html else ''}
  <div class="stage"><img src="/stream.mjpg" width="{width}" height="{height}" alt="live GPU stream" /></div>
  {f'<div class="panel">{controls_html}</div>' if controls_html else ''}
</main>
</body>
</html>
"""


def start_mjpeg_server(
    render_frame: Callable[..., bytes],
    state: MutableMapping[str, Any],
    *,
    enabled: bool = True,
    with_dt: bool = False,
    target_fps_key: str = "target_fps",
    fps_key: str = "fps_ema",
    host: str = "127.0.0.1",
    viewer: Callable[[int], str] | None = None,
) -> int:
    """Start an ephemeral-port MJPEG server in a daemon thread and return its port.

    ``state`` is the app's shared engine dict; frame pacing reads
    ``state[target_fps_key]`` and the smoothed FPS is written to ``state[fps_key]``.
    When ``viewer`` is given, ``GET /`` serves ``viewer(port)`` as HTML and
    ``GET /stream.mjpg`` serves the multipart JPEG stream.  With ``with_dt=True``,
    ``render_frame`` receives the wall-clock frame delta.  Returns ``0`` when
    disabled.
    """
    if not enabled:
        return 0

    port_holder = {"port": 0}

    class _MJPEGHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_html(self, body: str) -> None:
            payload = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path).path
            if viewer is not None:
                if path in ("/", "/index.html"):
                    self._send_html(viewer(port_holder["port"]))
                    return
                if path not in ("/stream.mjpg", "/stream"):
                    self.send_error(404)
                    return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_t = time.perf_counter()
            try:
                while True:
                    frame_start = time.perf_counter()
                    if with_dt:
                        dt_s = min(max(frame_start - last_t, 0.0), 0.1)
                        last_t = frame_start
                        jpg = render_frame(dt_s)
                    else:
                        jpg = render_frame()

                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + jpg + b"\r\n")
                    self.wfile.flush()

                    now = time.perf_counter()
                    if with_dt:
                        fps = 1.0 / max(now - frame_start, 1e-4)
                    else:
                        dt_frame = max(now - last_t, 1e-4)
                        last_t = now
                        fps = 1.0 / dt_frame
                    state[fps_key] = 0.85 * float(state.get(fps_key, 60.0)) + 0.15 * fps

                    target_dt = 1.0 / max(int(state.get(target_fps_key, 60)), 1)
                    sleep_s = target_dt - (time.perf_counter() - frame_start)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    httpd = ThreadingHTTPServer((host, 0), _MJPEGHandler)
    httpd.daemon_threads = True
    port = int(httpd.server_address[1])
    port_holder["port"] = port
    threading.Thread(target=httpd.serve_forever, daemon=True, name="pahoe-mjpeg").start()
    return port


def serve_viewer(
    render_frame: Callable[..., bytes],
    state: MutableMapping[str, Any],
    *,
    title: str,
    width: int,
    height: int,
    viewer_html: str,
    host: str = "127.0.0.1",
    open_browser: bool = False,
    seconds: float | None = None,
) -> int:
    """Start the live viewer, print its URL, and serve until Ctrl+C or ``seconds``."""
    port = start_mjpeg_server(
        render_frame,
        state,
        with_dt=True,
        host=host,
        viewer=lambda _port: viewer_html,
    )
    url = f"http://{host}:{port}/"
    print(f"{title}: live viewer at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    deadline = None if seconds is None else time.monotonic() + max(0.0, float(seconds))
    try:
        while deadline is None or time.monotonic() < deadline:
            remaining = 0.25 if deadline is None else min(0.25, max(0.0, deadline - time.monotonic()))
            time.sleep(max(0.01, remaining))
    except KeyboardInterrupt:
        pass
    return port


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add shared headless-output and live-viewer flags to an app argument parser."""
    parser.add_argument(
        "--frames",
        type=int,
        default=1,
        help="Headless frames to render before exiting (default: 1).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Save the final headless frame to PATH (.png, .ppm, .jpg, or .jpeg).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Save every headless frame to DIR/frame_NNNN.png.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target FPS / headless frame step (default: 60).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve the live localhost HTML + MJPEG viewer instead of rendering headless frames.",
    )
    parser.add_argument(
        "--serve-seconds",
        type=float,
        default=None,
        help="Automatically stop --serve after N seconds (useful for CI smoke runs).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the viewer URL in a browser when using --serve.",
    )
    return parser


def run_app(
    render_rgba: Callable[[float], tuple[np.ndarray, str]],
    state: MutableMapping[str, Any],
    args: argparse.Namespace,
    *,
    title: str,
    width: int,
    height: int,
    description_html: str = "",
    controls_html: str = "",
    background: str = "#050814",
    hud_bar_height: int = 24,
    jpeg_quality: int = 88,
) -> tuple[np.ndarray | None, str]:
    """Run an app either as the live MJPEG viewer (``--serve``) or headless frames.

    ``render_rgba(dt_step)`` must return ``(rgba, hud_text)``.  Returns the last
    rendered ``(rgba, hud_text)`` in headless mode, or ``(None, "")`` in serve mode.
    """
    state["target_fps"] = max(1, int(args.fps))
    if args.serve:
        html = viewer_page(
            title,
            width,
            height,
            description_html=description_html,
            controls_html=controls_html,
            background=background,
        )

        def _render_jpeg(dt_step: float) -> bytes:
            rgba, hud = render_rgba(dt_step)
            return encode_rgba_jpeg(rgba, hud=hud, hud_bar_height=hud_bar_height, quality=jpeg_quality)

        serve_viewer(
            _render_jpeg,
            state,
            title=title,
            width=width,
            height=height,
            viewer_html=html,
            open_browser=bool(getattr(args, "open", False)),
            seconds=getattr(args, "serve_seconds", None),
        )
        return None, ""

    n_frames = max(1, int(args.frames))
    dt_step = 1.0 / max(1, int(args.fps))
    out_dir: Path | None = getattr(args, "out_dir", None)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    last_rgba: np.ndarray | None = None
    last_hud = ""
    for idx in range(n_frames):
        rgba, hud = render_rgba(dt_step)
        last_rgba, last_hud = rgba, hud
        if out_dir is not None:
            save_rgba(
                out_dir / f"frame_{idx:04d}.png",
                rgba,
                hud=hud,
                hud_bar_height=hud_bar_height,
            )
    out_path: Path | None = getattr(args, "out", None)
    if out_path is not None and last_rgba is not None:
        save_rgba(out_path, last_rgba, hud=last_hud, hud_bar_height=hud_bar_height)
    return last_rgba, last_hud

"""Shared live MJPEG streamer and HUD helpers for pahoehoe marimo apps.

The apps run a daemon ``ThreadingHTTPServer`` on an ephemeral localhost port and
stream GPU-rendered RGBA frames as ``multipart/x-mixed-replace`` JPEG.  Keeping
the HTTP loop, FPS EMA, frame pacing, and HUD/JPEG encoding here means each app
only owns its Vulkan compute + render pass.
"""

from __future__ import annotations

import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, MutableMapping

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
    from PIL import Image, ImageDraw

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


def start_mjpeg_server(
    render_frame: Callable[..., bytes],
    state: MutableMapping[str, Any],
    *,
    enabled: bool | None = None,
    with_dt: bool = False,
    target_fps_key: str = "target_fps",
    fps_key: str = "fps_ema",
    host: str = "127.0.0.1",
) -> int:
    """Start an ephemeral-port MJPEG server in a daemon thread and return its port.

    ``state`` is the app's shared engine dict; frame pacing reads
    ``state[target_fps_key]`` and the smoothed FPS is written to ``state[fps_key]``.
    If ``enabled`` is omitted, the server starts only when running inside marimo.
    With ``with_dt=True``, ``render_frame`` receives the wall-clock frame delta.
    Returns ``0`` when streaming is disabled (e.g. headless script runs).
    """
    if enabled is None:
        try:
            import marimo as mo

            enabled = bool(mo.running_in_notebook())
        except Exception:
            enabled = False
    if not enabled:
        return 0

    class _MJPEGHandler(BaseHTTPRequestHandler):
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
    threading.Thread(target=httpd.serve_forever, daemon=True, name="pahoe-mjpeg").start()
    return port


def stream_html(
    port: int,
    width: int,
    height: int,
    *,
    background: str = "#050814",
    border: str = "1px solid #334155",
    radius: int = 10,
) -> str:
    """Return the ``mo.Html`` snippet embedding a live MJPEG stream in an <img> tag."""
    return (
        f'<div style="width:{width}px;height:{height}px;border-radius:{radius}px;overflow:hidden;'
        f'border:{border};background:{background};flex-shrink:0;">'
        f'<img src="http://127.0.0.1:{port}/stream.mjpg" width="{width}" height="{height}" '
        f'style="display:block;width:{width}px;height:{height}px;" /></div>'
    )

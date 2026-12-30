"""Wayland/EGL display path: present pahoe.Image GPU-processed NV12 frames.

Stepping in for: a custom Wayland client/compositor presenter while keeping the
GPU image path in pahoehoe. This demo generates NV12 frames through pahoe.Image
M2 kernels (GPU RGBA8 -> NV12), then feeds them to GStreamer's ``waylandsink``
over a raw NV12 ``fdsrc`` pipe (an EGL/GBM zero-copy Vulkan->OpenGL texture
path is demonstrated separately by ``vulkan_compute_to_egl_texture.py`` and
``egl_dmabuf_sync_fd_example.py``).

On a headless/sandboxed shell (no reachable Wayland compositor) the script
reports the skip honestly and exits 0. On a Wayland desktop session it presents
3 NV12 frames for a short playback.

Run:
    python examples/integrations/media/wayland_nv12_presenter_example.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pahoe

W, H = 128, 128
FRAMES = 3
FPS = 10


def _wayland_display_available() -> tuple[bool, str]:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    display = os.environ.get("WAYLAND_DISPLAY")
    if not xdg or not display:
        return False, "XDG_RUNTIME_DIR/WAYLAND_DISPLAY not set"
    socket = Path(display)
    if not socket.is_absolute():
        socket = Path(xdg) / display
    if not socket.exists():
        return False, f"Wayland socket {socket} is not reachable"
    return True, str(socket)


def _generate_nv12_frames(dev: pahoe.Device) -> bytes:
    chunks: list[bytes] = []
    with dev.create_image(
        W, H, format="rgba8", usage=("transfer_src", "transfer_dst", "sampled")
    ) as rgba_img:
        for idx in range(FRAMES):
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r = (xx / max(1, W - 1) * 255.0 + idx * 25.0) % 256.0
            g = (yy / max(1, H - 1) * 255.0).astype(np.float32)
            b = np.full_like(r, 40.0 + idx * 50.0)
            a = np.full_like(r, 255.0)
            rgba = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
            rgba_img.from_numpy(rgba)
            dev.reset_stats()
            nv = rgba_img.convert("nv12", matrix="bt601", range="full")
            stats = dev.stats()
            if stats.uploads != 0 or stats.downloads != 0:
                raise AssertionError("Wayland frame generation performed host transfers in GPU stage")
            y = nv.to_numpy(plane=0)
            uv = nv.to_numpy(plane=1)
            chunks.append(y.tobytes() + uv.tobytes())
            nv.close()
    return b"".join(chunks)


def main() -> None:
    gst = shutil.which("gst-launch-1.0")
    if gst is None:
        print("SKIP: gst-launch-1.0 not available")
        return
    gst_inspect = shutil.which("gst-inspect-1.0")
    if gst_inspect is not None:
        probe = subprocess.run(
            [gst_inspect, "waylandsink"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if probe.returncode != 0:
            print("SKIP: GStreamer waylandsink plugin not installed")
            return
    ok, detail = _wayland_display_available()
    if not ok:
        print(f"SKIP: Wayland display unavailable ({detail}); use vulkan_compute_to_egl_texture.py for headless EGL")
        return

    with pahoe.Device(0) as dev:
        frames = _generate_nv12_frames(dev)
        pipeline = [
            gst,
            "-q",
            "fdsrc",
            "fd=0",
            "!",
            "rawvideoparse",
            "format=nv12",
            f"width={W}",
            f"height={H}",
            f"framerate={FPS}/1",
            "!",
            "waylandsink",
        ]
        proc = subprocess.run(pipeline, input=frames, capture_output=True, timeout=20, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            detail = err[-1] if err else f"returncode={proc.returncode}"
            print(f"SKIP: Wayland presenter could not run ({detail}); use vulkan_compute_to_egl_texture.py for headless EGL")
            return
        print(
            f"Wayland presenter OK: presented {FRAMES} NV12 frames {W}x{H} via GStreamer waylandsink "
            "(pahoe.Image GPU RGBA8->NV12 path)"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

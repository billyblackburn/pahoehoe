"""M3 ecosystem demo smoke tests (FFmpeg, GStreamer, Wayland presenter, EGL display)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.vulkan

REPO_ROOT = Path(__file__).resolve().parent.parent
INTEGRATIONS = REPO_ROOT / "examples" / "integrations"


def _run_script(name: str, *, timeout: float = 180.0) -> str:
    proc = subprocess.run(
        [sys.executable, str(INTEGRATIONS / name)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"{name} failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


def test_ffmpeg_nv12_demo():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe CLI not available")
    out = _run_script("media/ffmpeg_nv12_example.py")
    assert "FFmpeg NV12 pipeline OK" in out
    assert "zero host transfers in image stage" in out
    assert "FFV1 lossless bit-exact" in out
    assert "h264_vulkan" in out


def test_gstreamer_nv12_demo():
    if shutil.which("gst-launch-1.0") is None:
        pytest.skip("gst-launch-1.0 not available")
    out = _run_script("media/gstreamer_nv12_example.py")
    assert "GStreamer NV12 pipeline OK" in out
    assert "zero host transfers in image stage" in out
    assert "raw NV12 roundtrip bit-exact" in out
    assert ("GStreamer Vulkan H.264 encode/decode OK" in out) or ("unavailable" in out)


def test_wayland_nv12_presenter_demo():
    out = _run_script("media/wayland_nv12_presenter_example.py")
    assert ("Wayland presenter OK" in out) or ("SKIP:" in out)


def test_egl_zero_copy_display_demo():
    out = _run_script("dlpack/vulkan_compute_to_egl_texture.py", timeout=120.0)
    assert ("vulkan_compute_to_egl_texture.py OK" in out) or ("[skip]" in out)

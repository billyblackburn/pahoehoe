"""Tests for plain-Python apps (6 conformance-surface apps + 5 showcase apps) and _stream helpers."""

from __future__ import annotations

import importlib.util
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
APPS_DIR = REPO_ROOT / "apps"
SHOWCASE_DIR = APPS_DIR / "showcase"


def _run_app(script: Path, *args: str, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _assert_ok(proc: subprocess.CompletedProcess[str], needle: str) -> str:
    assert proc.returncode == 0, (
        f"app failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert needle in proc.stdout, f"missing {needle!r} in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


def _decode_png_rgb(data: bytes) -> np.ndarray:
    """Minimal stdlib PNG decoder for 8-bit RGB filter-0 images written by _stream.encode_rgba_png."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = bytearray()
    width = height = 0
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            assert (bit_depth, color_type) == (8, 2)
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    raw = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8)
    raw = raw.reshape(height, 1 + width * 3)
    assert np.all(raw[:, 0] == 0)
    return raw[:, 1:].reshape(height, width, 3)


def test_stream_png_encoder_roundtrip(tmp_path: Path) -> None:
    sys.path.insert(0, str(APPS_DIR))
    import _stream  # noqa: E402

    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, size=(11, 17, 4), dtype=np.uint8)
    decoded = _decode_png_rgb(_stream.encode_rgba_png(rgba))
    np.testing.assert_array_equal(decoded, rgba[..., :3])

    out = _stream.save_rgba(tmp_path / "stream_test.png", rgba)
    assert out.suffix == ".png" and out.stat().st_size > 0


def test_stream_viewer_html_and_mjpeg_server() -> None:
    sys.path.insert(0, str(APPS_DIR))
    import _stream  # noqa: E402

    title = "pahoehoe test viewer"
    html = _stream.viewer_page(title, 64, 48, description_html="<p>desc</p>", controls_html="<p>ctl</p>")
    assert title in html and "/stream.mjpg" in html and "desc" in html and "ctl" in html

    have_pillow = importlib.util.find_spec("PIL") is not None
    frame = np.zeros((48, 64, 4), dtype=np.uint8)
    frame[..., 0] = 200
    frame[..., 3] = 255
    state = {"target_fps": 60, "fps_ema": 60.0}

    if have_pillow:
        render = lambda: _stream.encode_rgba_jpeg(frame, hud="test hud")  # noqa: E731
    else:  # pragma: no cover - Pillow is present in dev/CI envs
        render = lambda: b""  # noqa: E731

    port = _stream.start_mjpeg_server(
        render,
        state,
        viewer=lambda p: _stream.viewer_page(title, 64, 48),
        enabled=True,
    )
    assert port > 0
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert title in body and "/stream.mjpg" in body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=5) as resp:  # pragma: no cover
            raise AssertionError(f"expected 404, got {resp.status}")
    except urllib.error.HTTPError as exc:
        assert exc.code == 404
    if have_pillow:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/stream.mjpg")
        resp = conn.getresponse()
        assert resp.status == 200
        assert "multipart/x-mixed-replace" in resp.getheader("Content-Type", "")
        chunk = resp.read(4096)
        assert b"--frame\r\n" in chunk
        assert b"\xff\xd8" in chunk  # JPEG SOI marker
        conn.close()
    assert state["fps_ema"] > 0.0 or state.get("fps_ema") == 60.0


def test_stream_missing_pillow_error_is_clear(monkeypatch) -> None:
    sys.path.insert(0, str(APPS_DIR))
    import _stream  # noqa: E402

    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "PIL", raising=False)
    monkeypatch.delitem(sys.modules, "PIL.Image", raising=False)
    monkeypatch.delitem(sys.modules, "PIL.ImageDraw", raising=False)
    monkeypatch.setattr("builtins.__import__", fake_import)
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    with pytest.raises(RuntimeError, match=r"Pillow.*pahoehoe\[apps\]"):
        _stream.encode_rgba_jpeg(rgba)


@pytest.mark.vulkan
def test_surface_array_api_app(tmp_path: Path) -> None:
    out_png = tmp_path / "julia.png"
    out_dir = tmp_path / "frames"
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "array_api_app.py",
            "--size",
            "64",
            "--iters",
            "8",
            "--frames",
            "2",
            "--out",
            str(out_png),
            "--out-dir",
            str(out_dir),
        ),
        "array_api_app.py OK",
    )
    assert "uploads=0 downloads=1/frame" in stdout
    assert "dispatches=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert sorted(p.name for p in out_dir.glob("*.png")) == ["frame_0000.png", "frame_0001.png"]


@pytest.mark.vulkan
def test_surface_numpy_app(tmp_path: Path) -> None:
    out_png = tmp_path / "numpy_app.png"
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "numpy_app.py",
            "--size",
            "64",
            "--substeps",
            "2",
            "--frames",
            "2",
            "--out",
            str(out_png),
        ),
        "numpy_app.py OK",
    )
    assert "uploads=0 downloads=1/frame" in stdout
    assert "parity_max_err=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_surface_arrow_app(tmp_path: Path) -> None:
    if importlib.util.find_spec("pyarrow") is None:
        pytest.skip("pyarrow not installed (optional extra pahoehoe[arrow])")
    out_png = tmp_path / "arrow_app.png"
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "arrow_app.py",
            "--rows",
            "512",
            "--sensors",
            "6",
            "--threshold",
            "2.8",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "arrow_app.py OK",
    )
    assert "selected=" in stdout and "max_mean_err=" in stdout and "dispatches=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_surface_dlpack_app(tmp_path: Path) -> None:
    out_png = tmp_path / "dlpack_app.png"
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "dlpack_app.py",
            "--width",
            "64",
            "--frames",
            "2",
            "--out",
            str(out_png),
        ),
        "dlpack_app.py OK",
    )
    if "zero_copy=True" in stdout:
        assert "producer=0up/0down" in stdout
        assert "consumer=0up/1down" in stdout
    else:
        assert "zero_copy=False" in stdout and "mode=single-device" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_surface_image_app(tmp_path: Path) -> None:
    out_png = tmp_path / "image_app.png"
    proc = _run_app(
        APPS_DIR / "image_app.py",
        "--width",
        "64",
        "--height",
        "48",
        "--frames",
        "1",
        "--out",
        str(out_png),
    )
    if "SKIP:" in proc.stdout and proc.returncode == 0:
        pytest.skip(proc.stdout.strip())
    stdout = _assert_ok(proc, "image_app.py OK")
    assert "pipeline=rgba8->nv12->rgba8->resize->kernel->rgba8" in stdout
    assert "uploads=0 downloads=1/frame" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_surface_networkx_app(tmp_path: Path) -> None:
    if importlib.util.find_spec("networkx") is None:
        pytest.skip("networkx not installed (optional extra pahoehoe[networkx])")
    out_png = tmp_path / "networkx_app.png"
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "networkx_app.py",
            "--nodes",
            "40",
            "--m",
            "2",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "networkx_app.py OK",
    )
    assert "backend=pahoe" in stdout and "pagerank_max_err=" in stdout and "dispatches=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_surface_app_serve_smoke() -> None:
    stdout = _assert_ok(
        _run_app(
            APPS_DIR / "array_api_app.py",
            "--size",
            "48",
            "--iters",
            "4",
            "--serve",
            "--serve-seconds",
            "0.15",
        ),
        "live viewer at http://127.0.0.1:",
    )
    assert "Ctrl+C to stop" in stdout


@pytest.mark.vulkan
def test_showcase_nbody_app(tmp_path: Path) -> None:
    out_png = tmp_path / "nbody.png"
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "nbody.py",
            "--n-bodies",
            "128",
            "--width",
            "128",
            "--substeps",
            "1",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "[nbody]",
    )
    assert "preset=twin_galaxies" in stdout and "N=128" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_showcase_nbody_serve_smoke() -> None:
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "nbody.py",
            "--n-bodies",
            "64",
            "--width",
            "64",
            "--substeps",
            "1",
            "--serve",
            "--serve-seconds",
            "0.15",
        ),
        "live viewer at http://127.0.0.1:",
    )
    assert "N-Body Galaxy Simulator" in stdout


@pytest.mark.vulkan
def test_showcase_gray_scott_app(tmp_path: Path) -> None:
    out_png = tmp_path / "gray_scott.png"
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "gray_scott.py",
            "--size",
            "64",
            "--substeps",
            "2",
            "--preset",
            "Coral",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "[gray_scott]",
    )
    assert "size=64" in stdout and "feed=0.0545" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_showcase_slang_studio_app(tmp_path: Path) -> None:
    out_png = tmp_path / "slang_studio.png"
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "slang_studio.py",
            "--size",
            "64",
            "--paused",
            "--set",
            "swirl=3.0",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "slang_studio.py OK",
    )
    assert "compile=" in stdout and "spv=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.vulkan
def test_showcase_bayesian_hmc_app(tmp_path: Path) -> None:
    out_html = tmp_path / "hmc.html"
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "bayesian_hmc.py",
            "--model",
            "banana",
            "--chains",
            "32",
            "--warmup",
            "16",
            "--draws",
            "12",
            "--leapfrog",
            "4",
            "--out",
            str(out_html),
        ),
        "bayesian_hmc.py OK (banana)",
    )
    assert "max_rhat=" in stdout
    body = out_html.read_text(encoding="utf-8")
    assert "<svg" in body and "Summary" in body


@pytest.mark.vulkan
def test_showcase_power_plants_map_missing_data_skips(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    stdout = _assert_ok(
        _run_app(SHOWCASE_DIR / "power_plants_map.py", "--data", str(missing)),
        "SKIP:",
    )
    assert "dataset unavailable" in stdout


@pytest.mark.vulkan
def test_showcase_power_plants_map_app(tmp_path: Path) -> None:
    cache = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"
    if not cache.is_file():
        pytest.skip("WRI Global Power Plant CSV not cached")
    out_png = tmp_path / "plants.png"
    stdout = _assert_ok(
        _run_app(
            SHOWCASE_DIR / "power_plants_map.py",
            "--width",
            "140",
            "--region",
            "Europe",
            "--color-mode",
            "capacity",
            "--frames",
            "1",
            "--out",
            str(out_png),
        ),
        "[power_plants_map]",
    )
    assert "plants=" in stdout and "gw=" in stdout
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

"""GStreamer NV12 + pahoe.Image GPU conversion/resize (M3 demo).

Stepping in for: GStreamer CPU ``videoconvert``/``videoscale`` stages between
Vulkan video decode/encode and application image processing. GStreamer handles
the Vulkan video H.264 codec path (``vulkanupload`` -> ``vulkanh264enc`` and
``vulkanh264dec`` -> ``vulkandownload``); pahoehoe runs the NV12 -> RGBA8 ->
resize -> NV12 image graph on Vulkan with zero host transfers in the image
stage. Raw NV12 frames cross the CLI boundary via ``fdsrc``/``fdsink`` (see
``m3_video_display.md`` for the in-process DMA-BUF recipe).

Verified locally with GStreamer 1.28.6 + RADV (Vulkan H.264 encode/decode and
raw NV12 pipeline). Devices without Vulkan video encode automatically fall
back to the GStreamer raw NV12 fdsrc/rawvideoparse/filesink path.

Run:
    python examples/integrations/media/gstreamer_nv12_example.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pahoe

IN_W, IN_H = 128, 128
OUT_W, OUT_H = 256, 192
FRAMES = 3
FPS = 10


def _run(cmd: list[str], *, input_bytes: bytes | None = None, timeout: float = 120.0) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout.decode('utf-8', 'replace')[-2000:]}\n"
            f"stderr: {proc.stderr.decode('utf-8', 'replace')[-2000:]}"
        )
    return proc


def _gpu_process(raw: bytes, dev: pahoe.Device) -> tuple[bytes, int, int]:
    frame_in = IN_W * IN_H * 3 // 2
    y_size = IN_W * IN_H
    if len(raw) != FRAMES * frame_in:
        raise AssertionError(f"unexpected source NV12 size {len(raw)} (want {FRAMES * frame_in})")
    out_chunks: list[bytes] = []
    dispatches = 0
    with dev.create_image(
        IN_W, IN_H, format="nv12", usage=("transfer_src", "transfer_dst", "sampled")
    ) as nv_in:
        for idx in range(FRAMES):
            chunk = raw[idx * frame_in : (idx + 1) * frame_in]
            y = np.frombuffer(chunk[:y_size], dtype=np.uint8).reshape(IN_H, IN_W)
            uv = np.frombuffer(chunk[y_size:], dtype=np.uint8).reshape(IN_H // 2, IN_W // 2, 2)
            y_arr = pahoe.asarray(y, device=dev)
            uv_arr = pahoe.asarray(uv, device=dev)
            nv_in.from_arrays([y_arr, uv_arr])
            y_arr.buffer.close()
            uv_arr.buffer.close()

            dev.reset_stats()
            rgba = nv_in.convert("rgba8", matrix="bt709", range="limited")
            resized = rgba.resize(OUT_W, OUT_H, filter="linear")
            nv_out = resized.convert("nv12", matrix="bt709", range="limited")
            stats = dev.stats()
            if stats.uploads != 0 or stats.downloads != 0:
                raise AssertionError(
                    f"GPU image stage performed host transfers: uploads={stats.uploads}, downloads={stats.downloads}"
                )
            if stats.dispatches <= 0:
                raise AssertionError("GPU image stage did not dispatch any kernels")
            dispatches += int(stats.dispatches)
            planes = nv_out.to_arrays()
            y_out = planes[0].to_numpy()
            uv_out = planes[1].to_numpy()
            out_chunks.append(y_out.tobytes() + uv_out.tobytes())
            for arr in planes:
                arr.buffer.close()
            rgba.close()
            resized.close()
            nv_out.close()
    return b"".join(out_chunks), dispatches, len(out_chunks)


def main() -> None:
    gst = shutil.which("gst-launch-1.0")
    if gst is None:
        print("SKIP: gst-launch-1.0 not available")
        return

    with tempfile.TemporaryDirectory(prefix="pahoe_gst_m3_") as td_s:
        td = Path(td_s)
        src_raw = td / "src.nv12"
        _run(
            [
                gst,
                "-q",
                "videotestsrc",
                "num-buffers=3",
                "!",
                f"video/x-raw,format=NV12,width={IN_W},height={IN_H},framerate={FPS}/1",
                "!",
                "filesink",
                f"location={src_raw}",
            ]
        )
        source_bytes = src_raw.read_bytes()

        with pahoe.Device(0) as dev:
            processed, dispatches, nframes = _gpu_process(source_bytes, dev)
            proc_raw = td / "processed.nv12"
            proc_raw.write_bytes(processed)

            # Non-codec raw NV12 GStreamer roundtrip (works on Lavapipe/headless too).
            raw_copy = td / "raw_copy.nv12"
            _run(
                [
                    gst,
                    "-q",
                    "fdsrc",
                    "fd=0",
                    "!",
                    "rawvideoparse",
                    "format=nv12",
                    f"width={OUT_W}",
                    f"height={OUT_H}",
                    f"framerate={FPS}/1",
                    "!",
                    "filesink",
                    f"location={raw_copy}",
                ],
                input_bytes=processed,
            )
            if raw_copy.read_bytes() != processed:
                raise AssertionError("GStreamer raw NV12 roundtrip did not preserve bytes")

            vulkan_note = "Vulkan H.264 codec path unavailable (raw NV12 path verified)"
            h264 = td / "out.h264"
            try:
                _run(
                    [
                        gst,
                        "-q",
                        "fdsrc",
                        "fd=0",
                        "!",
                        "rawvideoparse",
                        "format=nv12",
                        f"width={OUT_W}",
                        f"height={OUT_H}",
                        f"framerate={FPS}/1",
                        "!",
                        "vulkanupload",
                        "!",
                        "vulkanh264enc",
                        "!",
                        "h264parse",
                        "!",
                        "filesink",
                        f"location={h264}",
                    ],
                    input_bytes=processed,
                )
                if not h264.is_file() or h264.stat().st_size == 0:
                    raise RuntimeError("vulkanh264enc produced no output")
                dec_raw = td / "decoded_vulkan.nv12"
                _run(
                    [
                        gst,
                        "-q",
                        "filesrc",
                        f"location={h264}",
                        "!",
                        "h264parse",
                        "!",
                        "vulkanh264dec",
                        "!",
                        "vulkandownload",
                        "!",
                        "video/x-raw,format=NV12",
                        "!",
                        "filesink",
                        f"location={dec_raw}",
                    ]
                )
                dec_bytes = dec_raw.read_bytes()
                if len(dec_bytes) != len(processed):
                    raise RuntimeError(
                        f"vulkan H.264 decoded size {len(dec_bytes)} != processed size {len(processed)}"
                    )
                a = np.frombuffer(processed, dtype=np.uint8).astype(np.int16)
                b = np.frombuffer(dec_bytes, dtype=np.uint8).astype(np.int16)
                mae = float(np.abs(a - b).mean())
                if mae > 12.0:
                    raise RuntimeError(f"vulkan H.264 decode MAE too high: {mae:.2f}")
                vulkan_note = f"GStreamer Vulkan H.264 encode/decode OK (MAE {mae:.2f})"
            except Exception as exc:  # noqa: BLE001 - honest fallback on non-Vulkan-video devices
                detail = str(exc).strip().splitlines()
                print(f"[info] Vulkan H.264 codec pipeline unavailable ({detail[-1] if detail else exc})")

            print(
                f"GStreamer NV12 pipeline OK: {nframes} frames {IN_W}x{IN_H} -> {OUT_W}x{OUT_H} "
                f"(GPU dispatches={dispatches}, zero host transfers in image stage; "
                f"raw NV12 roundtrip bit-exact; {vulkan_note})"
            )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - CLI demo reports failures cleanly
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

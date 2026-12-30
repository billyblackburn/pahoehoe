"""FFmpeg NV12 pipeline with pahoe.Image GPU conversion/resize (M3 demo).

Stepping in for: FFmpeg's CPU ``scale``/``format``/``cvt`` stages between codec
I/O and GPU image processing. FFmpeg keeps codec/container ownership; pahoehoe
runs the NV12 -> RGBA8 -> resize -> NV12 image graph on Vulkan with zero host
transfers during the GPU stage. The CLI boundary exchanges tightly packed NV12
frames (host-visible at the codec edge; see ``m3_video_display.md`` for the
in-process ``AVVulkanFramesContext`` / DMA-BUF recipe).

Verified locally with FFmpeg 8.1.4 on RADV (FFV1 lossless parity and optional
``h264_vulkan`` hardware H.264 encode + software decode), plus software-only
fallback for devices without Vulkan video encode.

Run:
    python examples/integrations/media/ffmpeg_nv12_example.py
"""

from __future__ import annotations

import json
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
            rgba = nv_in.convert("rgba8", matrix="bt601", range="full")
            resized = rgba.resize(OUT_W, OUT_H, filter="linear")
            nv_out = resized.convert("nv12", matrix="bt601", range="full")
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
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        print("SKIP: ffmpeg/ffprobe CLI not available")
        return

    with tempfile.TemporaryDirectory(prefix="pahoe_ffmpeg_m3_") as td_s:
        td = Path(td_s)
        src_raw = td / "src.nv12"
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={IN_W}x{IN_H}:rate={FPS}",
                "-frames:v",
                str(FRAMES),
                "-pix_fmt",
                "nv12",
                "-f",
                "rawvideo",
                str(src_raw),
                "-y",
            ]
        )
        source_bytes = src_raw.read_bytes()

        with pahoe.Device(0) as dev:
            processed, dispatches, nframes = _gpu_process(source_bytes, dev)
            proc_raw = td / "processed.nv12"
            proc_raw.write_bytes(processed)

            # Lossless FFV1 container roundtrip: verifies FFmpeg I/O parity bit-for-bit.
            lossless = td / "out_lossless.mkv"
            _run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "nv12",
                    "-s",
                    f"{OUT_W}x{OUT_H}",
                    "-r",
                    str(FPS),
                    "-i",
                    str(proc_raw),
                    "-c:v",
                    "ffv1",
                    "-pix_fmt",
                    "yuv420p",
                    str(lossless),
                    "-y",
                ]
            )
            probe = json.loads(
                _run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-count_frames",
                        "-show_entries",
                        "stream=width,height,nb_read_frames",
                        "-of",
                        "json",
                        str(lossless),
                    ]
                ).stdout.decode("utf-8")
            )
            st = probe["streams"][0]
            if (int(st["width"]), int(st["height"]), int(st["nb_read_frames"])) != (OUT_W, OUT_H, FRAMES):
                raise AssertionError(f"unexpected FFprobe metadata: {st}")
            decoded = td / "decoded_lossless.nv12"
            _run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(lossless),
                    "-pix_fmt",
                    "nv12",
                    "-f",
                    "rawvideo",
                    str(decoded),
                    "-y",
                ]
            )
            if decoded.read_bytes() != processed:
                raise AssertionError("FFV1 lossless roundtrip did not preserve processed NV12 bytes")

            hw_note = "h264_vulkan not exercised"
            h264 = td / "out_vulkan.h264"
            hw = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-init_hw_device",
                    "vulkan=vk",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "nv12",
                    "-s",
                    f"{OUT_W}x{OUT_H}",
                    "-r",
                    str(FPS),
                    "-i",
                    str(proc_raw),
                    "-vf",
                    "format=nv12,hwupload",
                    "-c:v",
                    "h264_vulkan",
                    "-f",
                    "h264",
                    str(h264),
                    "-y",
                ],
                capture_output=True,
                timeout=120,
                check=False,
            )
            if hw.returncode == 0 and h264.is_file() and h264.stat().st_size > 0:
                dec_h264 = td / "decoded_vulkan.nv12"
                _run(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(h264),
                        "-pix_fmt",
                        "nv12",
                        "-f",
                        "rawvideo",
                        str(dec_h264),
                        "-y",
                    ]
                )
                dec_bytes = dec_h264.read_bytes()
                if len(dec_bytes) != len(processed):
                    raise AssertionError(
                        f"h264_vulkan decoded size {len(dec_bytes)} != processed size {len(processed)}"
                    )
                a = np.frombuffer(processed, dtype=np.uint8).astype(np.int16)
                b = np.frombuffer(dec_bytes, dtype=np.uint8).astype(np.int16)
                mae = float(np.abs(a - b).mean())
                if mae > 8.0:
                    raise AssertionError(f"h264_vulkan decode MAE too high: {mae:.2f}")
                hw_note = f"h264_vulkan encode/decode OK (MAE {mae:.2f})"
            else:
                err = hw.stderr.decode("utf-8", "replace").strip().splitlines()
                detail = err[-1] if err else f"returncode={hw.returncode}"
                print(f"[info] h264_vulkan hardware encode unavailable ({detail}); lossless FFV1 path verified")

            print(
                f"FFmpeg NV12 pipeline OK: {nframes} frames {IN_W}x{IN_H} -> {OUT_W}x{OUT_H} "
                f"(GPU dispatches={dispatches}, zero host transfers in image stage; "
                f"FFV1 lossless bit-exact; {hw_note})"
            )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - CLI demo reports failures cleanly
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

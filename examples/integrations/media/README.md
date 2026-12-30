# 2D images, video & display (`pahoe.Image` M3)

[Back to integrations](../README.md) · [Design doc (`pahoe.Image`)](../../../docs/design/pahoe-image.md) · [Full M3 recipe guide](m3_video_display.md)

`pahoe.Image` is the sibling core primitive to `pahoe.Array`, owning tiled 2D / multi-plane `NV12` `VkImage`s, DRM format modifiers, `DMA_BUF` / `OPAQUE_FD` sharing, samplers, and GPU color/resize conversions.

## Companion sister repos (zero-copy in-process plugins)

- **[`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe)** — standalone C++20 GStreamer 1.24+ plugin (`pahoefilter`) over `<pahoe/pahoe.hpp>`: SystemMemory `RGBA`/`BGRA`/`NV12`, zero-copy `memory:DMABuf` (`DMA_DRM`), and live custom `.slang` shaders.
- **[`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop)** — OBS Studio zero-copy DMA-BUF source plugin over `vkinterop`.

## Runnable demos & guide

| File | What it shows | Requirements |
| --- | --- | --- |
| [`ffmpeg_nv12_example.py`](ffmpeg_nv12_example.py) | FFmpeg NV12 → GPU `NV12→RGBA8→resize→NV12` → FFV1 lossless + optional `h264_vulkan` | `ffmpeg` / `ffprobe` CLI |
| [`gstreamer_nv12_example.py`](gstreamer_nv12_example.py) | GStreamer raw NV12 + `vulkanupload ! vulkanh264enc/dec ! vulkandownload` (raw fallback) | `gst-launch-1.0` |
| [`wayland_nv12_presenter_example.py`](wayland_nv12_presenter_example.py) | GPU NV12 frames presented via GStreamer `waylandsink` (skips honestly on headless) | `gst-launch-1.0` + Wayland |
| [`m3_video_display.md`](m3_video_display.md) | Full in-process FFmpeg/GStreamer DMA-BUF, PyAV, OpenCV, PipeWire, ROS 2, and EGL/OBS guide | — |

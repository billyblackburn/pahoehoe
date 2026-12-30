# Video, camera, and display integration (`pahoe.Image` M3)

[Back to pahoehoe README](../../../README.md) · [Integration guide](../README.md) ·
[Broader ecosystem guide](../ecosystem_guide.md) ·
[Image design & milestones](../../../docs/design/pahoe-image.md)

M3 connects `pahoe.Image` to real video/capture/display stacks without adding
dependencies to pahoehoe core. Every runnable demo keeps codecs/windowing in
the ecosystem tool and uses pahoehoe for GPU image processing:

- **M0–M2** provide external `DMA_BUF`/`OPAQUE_FD` images (NV12 multi-plane),
  `SYNC_FD`/timeline semaphores, `Texture2D`/`RWTexture2D`/`SamplerState`
  kernel bindings, and zero-host-transfer NV12 ↔ RGBA / format / resize
  conversion kernels (`Image.convert()`, `Image.resize()`, `to_array(dtype=...)`).
- **Codec/display ownership stays upstream** (non-goal in
  [`docs/design/pahoe-image.md`](../../../docs/design/pahoe-image.md)): FFmpeg owns
  codecs/containers, GStreamer owns pipelines, Wayland/EGL/OBS own presentation.

## Verified runnable demos

| Demo | What is verified | Requirements |
| --- | --- | --- |
| [`ffmpeg_nv12_example.py`](ffmpeg_nv12_example.py) | FFmpeg generates NV12 frames → pahoe.Image GPU `NV12 → RGBA8 → linear resize → NV12` (zero host transfers in image stage) → FFmpeg FFV1 **lossless bit-exact** container roundtrip; plus optional FFmpeg `h264_vulkan` hardware H.264 encode + decode check | `ffmpeg`/`ffprobe` CLI; verified locally with FFmpeg 8.1.4 on RADV (`h264_vulkan` MAE ≈ 0.45) |
| [`gstreamer_nv12_example.py`](gstreamer_nv12_example.py) | GStreamer raw NV12 source → pahoe.Image GPU `NV12 → RGBA8 → linear resize → NV12` → GStreamer `vulkanupload ! vulkanh264enc` → `vulkanh264dec ! vulkandownload` roundtrip (MAE ≈ 0.71 on RADV), plus raw `fdsrc ! rawvideoparse ! filesink` bit-exact fallback for devices without Vulkan video codecs | `gst-launch-1.0`; verified locally with GStreamer 1.28.6 + RADV. On Lavapipe/headless the raw NV12 path runs while the Vulkan H.264 codec step prints an honest fallback note |
| [`wayland_nv12_presenter_example.py`](wayland_nv12_presenter_example.py) | GPU RGBA8 → NV12 frames generated via pahoe.Image M2 kernels, presented through GStreamer `waylandsink` over raw NV12 `fdsrc` | `gst-launch-1.0` + `waylandsink` + reachable Wayland display; skips cleanly on headless shells |
| [`vulkan_compute_to_egl_texture.py`](../dlpack/vulkan_compute_to_egl_texture.py) | Headless EGL/OpenGL 4.5 zero-copy Vulkan compute → EGL texture render via `OPAQUE_FD` + `SYNC_FD` (verified locally on RADV/radeonsi: 3 pipelined frames, `uploads=0`, `downloads=0`, FBO readback verified) | `libEGL.so.1`, `libGL.so.1` (ctypes, no headers/SDK) |
| [`egl_dmabuf_sync_fd_example.py`](../dlpack/egl_dmabuf_sync_fd_example.py) | Bidirectional zero-copy `pahoe.Array` ↔ EGL/OpenGL buffer interop with matched device UUID and `SYNC_FD` fences; probes `DMA_BUF` buffer export as well | `libEGL.so.1`, `libGL.so.1` |

Run the verified CLI demos directly:

```bash
python examples/integrations/media/ffmpeg_nv12_example.py
python examples/integrations/media/gstreamer_nv12_example.py
python examples/integrations/dlpack/vulkan_compute_to_egl_texture.py
python examples/integrations/media/wayland_nv12_presenter_example.py
```

### Boundary honesty: CLI rawvideo vs in-process DMA-BUF

The FFmpeg/GStreamer **CLI** demos exchange tightly packed NV12 bytes through
pipes/files at the codec boundary because `ffmpeg`/`gst-launch-1.0` command-line
tools do not export a `DMA_BUF` fd to another process. That host boundary is
outside the pahoe image graph: the demos assert `Device.stats()` recorded zero
uploads/downloads and at least one GPU dispatch during the
`NV12 → RGBA8 → resize → NV12` stage. The stage still runs on Vulkan for any
imported/created `pahoe.Image`; only the codec boundary is host-staged.

For **zero-copy** video frames, use the in-process APIs in the ecosystem app
(not a CLI):

- **FFmpeg C/C++ (`libavutil`/`libavcodec` + `hwcontext_vulkan`):** keep the
  decoded/encoded frames in `AVVulkanFramesContext` Vulkan images, export/map
  the shared allocation as a DMA-BUF fd (or share the `VkImage`/memory through
  `VkExternalMemoryImageCreateInfo`), then call:

  ```c
  PahoeExternalImageDesc desc = {0};
  desc.fd = dmabuf_fd;
  desc.width = 1920; desc.height = 1080;
  desc.format = PAHOE_IMAGE_FORMAT_NV12;
  desc.tiling = PAHOE_IMAGE_TILING_DRM_MODIFIER;
  desc.handle_type = PAHOE_EXT_HANDLE_DMA_BUF;
  desc.drm_modifier = producer_modifier;
  desc.plane_count = producer_plane_count;
  memcpy(desc.plane_layouts, producer_plane_layouts, sizeof(desc.plane_layouts));
  PahoeImage *frame = pahoe_image_import(ctx, &desc);
  ```

  From Python, the same metadata goes to
  `dev.import_image(fd, width=..., height=..., format="nv12", usage=...,
  tiling="drm_modifier", handle_type="dma_buf", drm_modifier=modifier,
  plane_layouts=layouts)`. Forward producer plane `offset`/`row_pitch` for
  DRM multi-plane NV12 (see [`tests/test_image.py`](../../../tests/test_image.py)
  and [`tests/test_image_kernels.py`](../../../tests/test_image_kernels.py) for
  verified import/export and `SYNC_FD` handoff patterns). FFmpeg's
  `hwcontext_vulkan` also offers `av_hwframe_map()` for DRM/VAAPI/EGL/Vulkan
  mappings depending on the build/driver; if the map exposes an fd/layout,
  feed it to `import_image`. Synchronization is explicit via
  `ExternalSemaphore`/`Device.flush_sync(wait_sem=..., signal_sem=...)`.
- **GStreamer in-process plugin ([`gst-pahoe`](https://github.com/billyblackburn/gst-pahoe)):**
  standalone C++20 GStreamer 1.24+ sister repo shipping `pahoefilter`
  (`GstBaseTransform`) built on `<pahoe/pahoe.hpp>`. Supports SystemMemory
  `RGBA`/`BGRA`/`NV12`, **zero-copy Linux `memory:DMABuf` (`DMA_DRM` + DRM
  format modifiers)** chaining, built-in GPU effects (`passthrough`, `invert`,
  `grayscale`, `sobel`, `grade`), and live custom `.slang` shaders (`shader=` /
  `shader-file=`). Verified on Steam Deck RADV + VVL (including bit-exact RGBA
  and multi-plane NV12 DMA-BUF chains) and GitHub Actions Ubuntu 24.04 Lavapipe
  CI.
- **GStreamer C/Python (`GstVulkanImageMemory`):** `vulkanupload` /
  `vulkanh264dec` / `vulkanh264enc` / `vulkandownload` are verified in the
  GStreamer demo. For custom plugins/apps beyond `gst-pahoe`, access the
  `VkImage`/DRM fd from `GstVulkanImageMemory` (or use `vulkandownload` when a
  host copy is acceptable) and hand the fd/layout to `pahoe_image_import` /
  `Device.import_image`. Attach timeline/`SYNC_FD` semaphores at the pipeline
  boundary if producers and consumers are on different queues/processes.
- **PipeWire (`pipewiresrc` / SPA `SPA_META_Header` + dmabuf):** in a
  GStreamer pipeline, insert `pipewiresrc ! video/x-raw,format=NV12 !
  <your pahoe bridge>`; in a native PipeWire app, map the `SPA_DATA_DmaBuf`
  fd and forward producer modifier/plane offsets to `Device.import_image`
  exactly like FFmpeg. No PipeWire daemon is available in the headless test
  sandbox, so this path is documented rather than live-tested here.

## PyAV and OpenCV recipes (optional Python deps)

Both libraries stay optional; import lazily and hand frames across an explicit
boundary (or export a DMA-BUF fd through their lower-level APIs if available in
the installed build).

### PyAV (`av`)

```python
import av, numpy as np, pahoe

with pahoe.Device(0) as dev:
    container = av.open("input.mp4")
    stream = container.streams.video[0]
    w, h = stream.codec_context.width, stream.codec_context.height
    nv12_img = dev.create_image(w, h, format="nv12",
                                usage=["transfer_src", "transfer_dst", "sampled"])
    rgba_out = dev.create_image(w, h, format="rgba8",
                                usage=["transfer_src", "transfer_dst", "sampled"])
    for frame in container.decode(stream):
        raw = frame.to_ndarray(format="nv12")        # (H*3/2, W) uint8
        y = np.ascontiguousarray(raw[:h])
        uv = np.ascontiguousarray(raw[h:]).reshape(h // 2, w // 2, 2)
        y_gpu, uv_gpu = pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)
        nv12_img.from_arrays([y_gpu, uv_gpu])        # GPU copy (host boundary at decoder)
        dev.reset_stats()
        rgba = nv12_img.convert("rgba8", matrix="bt709", range="limited")
        resized = rgba.resize(w // 2, h // 2, filter="linear")
        # ... run Slang kernels on resized / rgba ...
        out = resized.convert("nv12", matrix="bt709", range="limited")
        y_np, uv_np = out.to_arrays()
        # hand planes to av.VideoFrame / encoder, or export DMA-BUF via vkinterop
```

For zero-copy PyAV builds that expose the decoder's hardware frames/DMA-BUF
fd (e.g., VAAPI/Vulkan/libav device frames), pass that fd + modifier/plane
layouts to `dev.import_image(...)` instead of `to_ndarray`. PyAV is not
installed in the default test environment; the snippet is a recipe.

### OpenCV (`cv2`)

```python
import cv2, numpy as np, pahoe

with pahoe.Device(0) as dev:
    bgr = cv2.imread("input.png")                       # (H, W, 3) uint8
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    img = dev.create_image(rgba.shape[1], rgba.shape[0], format="rgba8",
                           usage=["transfer_src", "transfer_dst", "sampled"])
    img.from_numpy(rgba)
    dev.reset_stats()
    f32 = img.convert("rgba32f")                        # GPU format conversion
    # ... Slang/Array API work on f32 or rgba ...
    out_rgba = f32.convert("rgba8")
    cv2.imshow("pahoe", cv2.cvtColor(out_rgba.to_numpy(), cv2.COLOR_RGBA2BGR))
    cv2.waitKey(0)
```

For camera/video capture (`cv2.VideoCapture`) each decoded BGR frame can be
uploaded as above or converted to NV12 on GPU with `img.convert("nv12")`; the
OpenCV window/codec boundary is deliberately left to OpenCV.

## Wayland / EGL / OBS display path

- **Headless EGL zero-copy (verified locally):**
  [`vulkan_compute_to_egl_texture.py`](../dlpack/vulkan_compute_to_egl_texture.py)
  renders pahoe Vulkan compute output directly into an OpenGL/EGL texture using
  `OPAQUE_FD` + `SYNC_FD`; [`egl_dmabuf_sync_fd_example.py`](../dlpack/egl_dmabuf_sync_fd_example.py)
  verifies bidirectional buffer sharing and device-UUID matching. These are the
  no-display-needed reference for a compositor's EGL/GL texture upload path.
- **Wayland:** [`wayland_nv12_presenter_example.py`](wayland_nv12_presenter_example.py)
  generates GPU NV12 frames with pahoe M2 kernels and presents via GStreamer
  `waylandsink`; on a real Wayland desktop it opens a window, while in a
  headless shell it reports the skip honestly. A native compositor client can
  instead export `pahoe.Image` `DMA_BUF` / `OPAQUE_FD` handles and import them
  as `EGLImage` (`EGL_EXT_image_dma_buf_import`) or `wl_buffer`
  (`linux-dmabuf-unstable-v1`) — the same image handle API is demonstrated in
  [`tests/test_image.py`](../../../tests/test_image.py). The vendored
  [`vkinterop`](https://github.com/billyblackburn/vkinterop) repo contains
  verified `vkinterop_gbm_demo.c`, `vkinterop_wayland_demo.c`, and
  `vkinterop_gl_demo.c` C references for GBM/Wayland/EGL presentation.
- **OBS / `obs-vkinterop`:** [`obs-vkinterop`](https://github.com/billyblackburn/obs-vkinterop)
  receives shared 2D `DMA_BUF`/`OPAQUE_FD` images over its Unix-socket protocol
  (one-frame sender library + OBS compositor plugin) rather than adding an OBS
  dependency to pahoehoe. A pahoe pipeline exports an RGBA8 or NV12 frame with
  `Image.export_image()` and hands the fd + plane layouts to the
  `obs-vkinterop` sender (matched by device UUID); OBS then imports the frame
  through `vkinterop` with its own explicit DRM syncobj synchronization. The
  pinned `vkinterop 0.3.0` (`view_formats` support included) is the same C
  layer used by `pahoe.Image` M1/M2. A runnable zero-copy demo
  (`examples/integrations/numpy_gpu_demo.py --obs-channel numpy`) evaluates
  ordinary NumPy expressions on `pahoe.Array`, colorizes the wave field into
  `pahoe.Image` RGBA8 storage slots with a Slang kernel, and exports those
  DMA-BUF slots directly through `obs-vkinterop`'s `ExternalSender` (no host
  downloads; 60 FPS 1080p on Steam Deck RADV, `uploads=0 downloads=0`,
  explicit DRM timeline sync, NumPy parity max diff `5.36e-06`).

## ROS 2 recipe

For ROS 2 camera/depth pipelines on Linux (Steam Deck, Jetson, Ryzen AI, ARM
SBCs), keep `rclpy`/`sensor_msgs`/`image_transport` lazy in the app and bridge
`Image` messages to pahoehoe Images:

```python
from sensor_msgs.msg import Image as RosImage
import numpy as np, pahoe

# Given a ROS Image (encoding "nv12" or "rgb8"):
if msg.encoding == "nv12":
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    y = raw[: msg.height * msg.width].reshape(msg.height, msg.width)
    uv = raw[msg.height * msg.width :].reshape(msg.height // 2, msg.width // 2, 2)
    y_gpu, uv_gpu = pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)
    frame.from_arrays([y_gpu, uv_gpu])
    rgba = frame.convert("rgba8", matrix="bt601", range="full")
    # ... Slang filter / model / resize / convert back to nv12 ...
    out_msg = RosImage()
    out_msg.height, out_msg.width, out_msg.encoding = rgba.height, rgba.width, "rgb8"
    out_msg.step = rgba.width * 3
    out_msg.data = rgba.to_numpy()[..., :3].tobytes()
```

For zero-copy with `image_transport` / `rosbag2` hardware-accelerated
pipelines, use the same `Device.import_image` DMA-BUF recipe above when the
camera driver exposes DRM modifiers and plane layouts; otherwise the
message-buffer boundary is explicit host I/O. ROS 2 is not installed in the
default test environment, so this is a documented recipe rather than a live
demo.

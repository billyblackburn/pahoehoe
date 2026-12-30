# `pahoe.Image` — external 2D images, kernels, conversions, and ecosystem demos (M0–M3 shipped)

[Back to README](../../README.md) · [Ecosystem guide](../../examples/integrations/ecosystem_guide.md) ·
[DLPack / `vkinterop` contract](../standards/dlpack.md) ·
[Native runtime](../../csrc/README.md)

**Status:** **M0, M1, M2, and M3 implemented.**
- **M0** (`python/pahoe/image.py`, `csrc/pahoe_runtime.{c,h}`, `tests/test_image.py`, C SDK
  `PahoeImage` API): external image handles (`DMA_BUF` + DRM format modifier / `OPAQUE_FD`,
  multi-plane NV12), GPU copies to/from `pahoe.Buffer`/`pahoe.Array`, capability probing,
  loud validation, and explicit `SYNC_FD`/timeline sync hooks.
- **M1** (`python/pahoe/sampler.py`, `python/pahoe/runtime.py`, `csrc/pahoe_runtime.{c,h}`,
  `csrc/pahoe_slang.cpp`, `tests/test_image_kernels.py`, C SDK `PahoeKernelResourceDesc` +
  `pahoe_kernel_create_ex`/`pahoe_dispatch_resources` + `examples/c/smoke.c`): versioned
  Slang image/sampler kernel ABI (`Texture2D`, `RWTexture2D`, `SamplerState`, `pahoe.Sampler`,
  `Image.plane()` / `ImagePlane` for NV12 Y/UV plane views), reflection, validation, and
  keyword dispatch, while legacy SSBO-only kernels remain unchanged.
- **M2** (`python/pahoe/image_convert.py`, `python/pahoe/image.py`, `tests/test_image_convert.py`):
  GPU conversion kernels for NV12 ↔ RGBA8/RGBA32F/... (BT.601/BT.709, full/limited range),
  common single-plane format converts (`rgba8`, `rgba8_srgb`, `bgra8`, `r8`, `rg8`,
  `rgba16f`, `r32f`, `rgba32f`), and nearest/linear resize/blit via `Image.convert()`,
  `Image.resize()`, and conversion arguments on `Image.to_array()`/`to_numpy()`; zero host
  transfers through every path.
- **M3** (`examples/integrations/media/ffmpeg_nv12_example.py`,
  `gstreamer_nv12_example.py`, `wayland_nv12_presenter_example.py`,
  `m3_video_display.md`, `tests/test_m3_demos.py`): verified FFmpeg 8.1.4 NV12
  → GPU convert/resize → NV12 pipeline (FFV1 lossless bit-exact + optional
  `h264_vulkan` hardware encode/decode), verified GStreamer 1.28.6 Vulkan H.264
  encode/decode + raw NV12 fallback pipeline, runnable GPU→NV12 Wayland
  presenter (`waylandsink`, headless skip), documented EGL/OpenGL zero-copy
  display path, DMA-BUF in-process FFmpeg/GStreamer recipes, PyAV/OpenCV/
  PipeWire/ROS 2 recipes, and `obs-vkinterop` handoff notes.

## Why a second native surface

`pahoe.Array` is a flat contiguous `VkBuffer` tensor (SSBO) model. That is ideal for
Array API/NumPy/DLPack compute, but video, cameras, display, and creative apps think in
**2D images/textures and DMABUF planes**. The native foundation already exists:

- vendored [`vkinterop`](https://github.com/billyblackburn/vkinterop) `0.3.0` exposes
  `vkinterop_export_image` / `vkinterop_import_image` for 2D images across `LINEAR`,
  `OPTIMAL`, and DRM format-modifier tiling, including **multi-plane NV12**
  (`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`, one `VkDeviceMemory`/DMA-BUF FD with per-plane
  `offset`, `size`, `row_pitch`, up to `VKINTEROP_MAX_IMAGE_PLANES = 4`);
- `pahoe.dlpack` already surfaces external **buffer** FDs and timeline/`SYNC_FD` semaphores,
  and `capabilities(dev)` probes `image_drm_format_modifier`;
- `obs-vkinterop` and the `vkinterop` GBM/Wayland/GL/CUDA demos validate the C path.

What is missing is a first-class Python/native object and a compute ABI that lets Slang
kernels consume/produce images without universal host copies.

## Goals

1. Type-safe, device-owned 2D image handles in C and Python with explicit formats, DRM
   modifiers, plane layouts, and sync tokens.
2. Zero-copy import/export of Linux external images (`DMA_BUF` + modifier, `OPAQUE_FD`
   same-GPU) mirroring the existing buffer/semaphore hooks.
3. GPU-side copy between images and `pahoe.Buffer`/`pahoe.Array` (e.g., RGBA8 ↔ f32 planes,
   NV12 ↔ planar buffers) before/without shader image bindings.
4. A versioned extension of the strict Slang kernel ABI for image/sampler bindings, keeping
   existing SSBO-only kernels unchanged.
5. Honest capability probing and loud failures: unsupported formats/modifiers, disjoint
   multi-plane flags, missing extensions, mismatched device UUIDs, and unsynced cross-device
   use must fail explicitly.

## Non-goals (v0)

- Image/video codecs and file I/O (FFmpeg/PyAV/OpenCV/PNG own codecs; they hand frames across
  external memory or explicit host boundaries).
- Display server/compositor surfaces (Wayland/GBM/X11/EGL app presentation stays in the app).
- Full color management, ICC profiles, HDR tone mapping, or colorspace conversion policy.
- Framework-specific viewers/wrappers; ecosystem packages stay lazy recipe/demo consumers.
- Image support on platforms without Linux DMA-BUF/OPAQUE_FD (pahoehoe targets Linux only).

## Python surface (M0 implemented)

```python
import numpy as np
import pahoe

with pahoe.Device(0) as dev:
    # Honest capability probe: resolves handle type, tiling, modifier, memory-plane count.
    caps = dev.image_capabilities(width=1920, height=1080, format="rgba8")
    if not caps:
        raise RuntimeError("no external image configuration on this device")

    # Create an external 2D image. tiling="auto" prefers DMA_BUF + DRM modifier, then
    # linear/optimal external memory (OPAQUE_FD where DMA_BUF is unavailable).
    img = dev.create_image(1920, 1080, format="rgba8")
    print(img.tiling, img.handle_type, hex(img.modifier), img.plane_layouts)

    # Export duplicates an owned FD_CLOEXEC handle; consumer owns handle.close().
    with img.export_image() as handle:          # ExternalImageHandle
        print(handle.fd, handle.plane_layouts, handle.modifier, handle.device_uuid)
        imported = dev.import_image(handle)     # runtime duplicates the FD internally

    # Import an NV12 DMA-BUF frame from FFmpeg/GStreamer/PipeWire (producer layouts forwarded).
    frame = dev.import_image(
        dmabuf_fd,
        width=1920,
        height=1080,
        format="nv12",
        usage="default",
        tiling="drm_modifier",                  # raw FD import requires explicit tiling
        handle_type="dma_buf",
        drm_modifier=producer_modifier,         # alias: modifier=
        plane_layouts=producer_plane_layouts,   # list[ImagePlaneLayout]
    )

    # M0 GPU copies (no shader image ABI needed yet; zero host transfers):
    y = frame.to_array(plane=0)                 # pahoe.Array
    uv = frame.to_array(plane=1)
    frame.from_arrays([y, uv])                  # GPU copy arrays back into image planes
    y_np = frame.to_numpy(plane=0)              # explicit, counted host download
    frame.close()
```

### M1 image/sampler kernel ABI (implemented)

```python
import numpy as np
import pahoe

with pahoe.Device(0) as dev:
    usage = ["transfer_src", "transfer_dst", "sampled", "storage"]
    src = dev.create_image(8, 8, format="rgba8", usage=usage)
    dst = dev.create_image(8, 8, format="rgba32f", usage=usage)
    sampler = dev.create_sampler(mag_filter="nearest", min_filter="nearest")

    kernel = pahoe.slang_kernel(
        source="""
[[vk::binding(0,0)]] Texture2D<float4> tex;
[[vk::binding(1,0)]] SamplerState samp;
[[vk::binding(2,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float2 uv = (float2(tid.xy) + 0.5) / 8.0;
    outTex[tid.xy] = tex.SampleLevel(samp, uv, 0);
}
""",
        entry="main",
        device=dev,
    )
    kernel(tex=src, samp=sampler, outTex=dst)  # grid inferred from dst image
    dev.sync()

    # NV12 plane views: plane 0 is R8 (Y), plane 1 is R8G8 (interleaved UV).
    nv12 = dev.create_image(16, 12, format="nv12", usage=["transfer_src", "transfer_dst", "sampled"])
    yuv_kernel(yTex=nv12, uvTex=nv12.plane(1), outTex=dst)
```

- **Supported descriptors:** `StructuredBuffer`/`ByteAddressBuffer`/`RWStructuredBuffer`/
  `RWByteAddressBuffer`, non-array 2D `Texture2D<T>` (read-only sampled image),
  `RWTexture2D<T>` (storage image), and `SamplerState` (separate sampler descriptor).
  Combined Slang `Sampler2D` bindings are rejected loudly in Python M1 (declare
  `Texture2D` + `SamplerState` separately); 3D/array/multisample/shadow textures and other
  descriptor kinds are rejected at kernel load with actionable errors. All descriptors live
  on set 0 with unique bindings (up to 16 total resources, at most 8 SSBOs).
- **Usage checks:** sampled/sampled-sampler bindings require the image to be created with
  `"sampled"` usage; storage bindings require `"storage"` usage and reject multi-planar NV12
  (`Image.plane()` plane views are sampled images).
- **Plane views:** `Image.plane(plane=0|1)` returns a lightweight `ImagePlane` selector used
  as a keyword value (`uvTex=nv12.plane(1)`), letting one NV12 image feed multiple plane
  bindings. `Image` itself means plane 0 for single-plane formats (and Y for NV12).
- **Samplers:** `Device.create_sampler(*, mag_filter="nearest", min_filter=None,
  mipmap_mode="nearest", address_u="clamp_to_edge", address_v=None, address_w=None,
  min_lod=0.0, max_lod=0.0, anisotropy=False, max_anisotropy=1.0) -> Sampler`. Filters:
  `"nearest"`/`"linear"`; address modes: `"repeat"`, `"mirrored_repeat"`,
  `"clamp_to_edge"`, `"clamp_to_border"`. Samplers are immutable, owned by one Device, and
  closed with `close()`/context manager or `Device.close()`.
- **Dispatch:** keywords match reflected Slang names (`kernel(bias=buf, tex=image,
  samp=sampler, outTex=out_image, gain=2.0)`). If `grid` is omitted it is inferred from the
  first writable buffer or storage image; push fields `n`, `width`, `height` are auto-filled
  from that target when not supplied. Unused reflected resources may be omitted. Legacy
  `Kernel.dispatch(buffers, grid, push)` remains for SSBO-only kernels and loudly rejects
  M1 resource-manifest kernels.
- **Layouts/order:** before dispatch, bound image planes are transitioned/ordered to
  `VK_IMAGE_LAYOUT_GENERAL` (valid for sampled and storage descriptors) with compute
  barriers; batched dispatches share compute-to-compute barriers. NV12 images are created
  with `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` and explicit R8/R8G8 view formats in
  `VkImageFormatListCreateInfo` (via `vkinterop`'s `view_formats`), keeping plane views VVL
  clean with linear, optimal, and DRM-modifier tiling.

### M2 conversion, format, and resize kernels (implemented)

```python
with pahoe.Device(0) as dev:
    rgba = nv12.to_array(dtype=pahoe.uint8)                # M2: NV12 -> RGBA8 pahoe.Array
    rgba_img = nv12.convert("rgba8", matrix="bt709", range="limited")
    nv12_back = rgba_img.convert("nv12", matrix="bt709", range="limited")
    f32 = nv12.to_array(dtype=pahoe.float32)               # normalized float32 RGBA
    half = rgba_img.convert("rgba16f")                     # raw uint16 half storage image
    r8 = rgba_img.convert("r8")
    bgra = rgba_img.convert("bgra8")
    srgb = rgba_img.convert("rgba8_srgb")
    small = rgba_img.resize(640, 360, filter="linear")    # GPU bilinear resize/blit
    tiny = nv12.convert("nv12", width=320, height=180, filter="nearest")  # direct NV12 resize
```

- **`Image.convert(format=None, *, width=None, height=None, filter="nearest",
  matrix="bt601", range="full", usage=None, tiling="auto", handle_type="auto",
  drm_modifier=None, modifier=None) -> Image`** — allocates a target image (default usage
  `transfer_src | transfer_dst | sampled` so it can be chained into kernels/conversions),
  runs the conversion kernel, and GPU-copies packed planes into the target. Same-format,
  same-size conversion is an exact GPU plane copy. `Image.resize(width, height, *,
  filter="linear")` is a convenience wrapper preserving the source format.
- **`Image.to_array(plane=0, *, dtype=None, format=None, width=None, height=None,
  filter="nearest", matrix="bt601", range="full")`** — unchanged raw plane copy when no
  conversion argument is passed; with `dtype`/`format`/resize it returns a converted
  natural-layout `pahoe.Array` (e.g. `nv12.to_array(dtype=pahoe.uint8)` → `(H, W, 4)` uint8).
  `to_numpy(...)` forwards the same conversion kwargs.
- **NV12 ↔ RGB:** default full-range BT.601; `matrix="bt601"|"bt709"` and
  `range="full"|"limited"` select the matrix/range. `nv12 -> rgba8` expands 4:2:0 chroma over
  2×2 blocks; `rgba8 -> nv12` averages each 2×2 RGB block into one U/V sample and writes
  packed Y/UV plane buffers. NV12 targets require even width/height.
- **Single-plane format rules:** normalized `[0,1]` values; byte formats quantize with
  round-to-nearest; `rgba8_srgb` sources are hardware sRGB-decoded on sample and
  `rgba8_srgb` targets are sRGB-encoded (alpha linear); `bgra8` swaps R/B; `rgba16f` reads
  and writes raw IEEE-754 half storage (`uint16` on `pahoe.Array`); 1-channel sources expand
  to grayscale `(v, v, v, 1)` for RGB targets and 4/2-channel targets take the first
  channel(s) for `r8`/`rg8`; NV12 → `r8` takes luma Y. `to_array(dtype=...)` without
  `format=` infers `rgba8`/`rg8`/`r8` for uint8, `rgba32f`/`r32f` for float32, and
  `rgba16f` for uint16 where a matching channel layout exists.
- **Resize/blit:** `filter="nearest"` uses top-left source indexing
  (`floor(dst * src / dst_size)`) with exact integer coordinate mapping; `filter="linear"`
  uses center-aligned hardware bilinear sampling with clamp-to-edge. Resizing NV12 → NV12 is
  done directly on Y and UV plane views without an RGB roundtrip.
- **Zero host transfer:** kernels sample source images through the M1 image/sampler ABI
  (transparently GPU-copying to an internal sampled image when the source lacks `sampled`
  usage), pack target pixels into GPU SSBOs, and use M0 plane copies into target images.
  `Device.stats()` upload/download counters remain zero for all conversion and resize paths.
- Conversion kernels use only `numpy` + cached Slang kernels; no optional dependencies.

### M0 API summary

- `Device.image_capabilities(*, width=64, height=64, format="rgba8", usage=None, tiling="auto",
  handle_type="auto", drm_modifier=None, modifier=None) -> ImageCapabilities` — returns
  `supported`, `exportable`, `importable`, and resolved `handle_type`, `tiling`,
  `drm_modifier`, `plane_count`.
- `Device.create_image(width, height, *, format="rgba8", usage=None, tiling="auto",
  handle_type="auto", drm_modifier=None, modifier=None) -> Image` — always backed by an
  exportable Linux external-memory FD (same-device `opaque_fd` or `dma_buf`).
- `Device.import_image(handle_or_fd, *, width=None, height=None, format=None, usage=None,
  tiling=None, handle_type=None, drm_modifier=None, modifier=None, plane_layouts=None)` —
  imports an `ExternalImageHandle` (metadata inherited, device UUID checked) or a raw FD
  (caller supplies width/height/format/explicit tiling and, for DRM modifiers, an explicit
  non-`AUTO` modifier plus producer plane layouts for multi-plane formats; linear/optimal
  imports derive layouts via `vkinterop`, so exported descriptors roundtrip through
  `import_image` directly).
- `Image` attributes: `width`, `height`, `format`, `usage`, `tiling`, `handle_type`,
  `drm_modifier`/`modifier`, `allocation_size`, `plane_count` (logical planes: 1 or 2 for
  NV12), `plane_layouts` (memory-plane layouts from `vkinterop`; empty for optimal tiling),
  `nbytes`, `plane_nbytes(plane=0)`, `summary()`. Methods: `export_image(handle_type="auto")`,
  GPU copies `to_array(plane=0)`, `from_array(array, plane=0)`, `to_arrays()`,
  `from_arrays(arrays)`, `to_buffer(plane=0, buffer=None, buffer_offset=0)`,
  `from_buffer(buffer, plane=0, buffer_offset=0)`, `to_buffers()`, `from_buffers(buffers)`,
  explicit host helpers `to_numpy(plane=0)` / `from_numpy(array, plane=0)`, and
  `close()`/context-manager support.
- `ExternalImageHandle` value object: `fd` (owned `FD_CLOEXEC` or `-1` after `close()`),
  `width`, `height`, `format`, `usage`, `handle_type`, `tiling`, `drm_modifier`/`modifier`,
  `allocation_size`, `plane_count` (memory planes; 0 for optimal tiling), `plane_layouts`,
  `device_uuid` (16 bytes). `ImagePlaneLayout(offset, size, row_pitch)`.
- Formats: `rgba8`, `rgba8_srgb`, `bgra8` → `(H, W, 4)` `uint8`; `r8` → `(H, W)` `uint8`;
  `rg8` → `(H, W, 2)` `uint8`; `rgba16f` → `(H, W, 4)` `uint16` raw IEEE-754 half bits (M0
  exposes raw half storage because `pahoe.Array` has no float16 dtype); `r32f` → `(H, W)`
  `float32`; `rgba32f` → `(H, W, 4)` `float32`; `nv12` → plane 0 `(H, W)` `uint8` (Y), plane 1
  `(H/2, W/2, 2)` `uint8` (interleaved UV), even width/height required.
- Usage names: `"transfer_src"`, `"transfer_dst"`, `"sampled"`, `"storage"`, `"default"`
  (`transfer_src | transfer_dst`). Tiling: `"auto"`, `"linear"`, `"optimal"`,
  `"drm_modifier"`. Handle types: `"auto"`, `"dma_buf"`, `"opaque_fd"`.

Design constraints and M0 semantics:

- `Image` is owned by exactly one `Device`, like `Buffer`/`Kernel`; closed handles raise
  `RuntimeError`; cross-device array/buffer use raises `ValueError`. `Device.close()` closes
  live images.
- Unknown formats/usages/tilings/handle types, mismatched shapes/dtypes, odd NV12 dimensions,
  non-DRM tiling with a non-zero modifier, conflicting `drm_modifier`/`modifier`, and
  unsupported configurations fail loudly before submission.
- `ExternalImageHandle` is a plain value object analogous to `ExternalBufferHandle`. Exported
  and imported FDs are duplicated `FD_CLOEXEC`; the caller always retains ownership of an FD
  passed to `import_image`. Importing an `ExternalImageHandle` from a different physical
  device UUID is rejected.
- No implicit cross-process sync: GPU copies run synchronously on the Device queue after
  flushing pending work, and producers/consumers hand off with existing
  `ExternalSemaphore`s (`SYNC_FD` or timeline) via `Device.flush_sync(wait_sem=...,
  signal_sem=...)` (see `tests/test_image.py::test_external_semaphore_sync_handoff`).
- Layout transitions are owned by the runtime per logical plane: created images start
  `UNDEFINED`; imported images start in `GENERAL` so producer contents are never discarded,
  with a first-use acquire barrier before `TRANSFER`. Copies use `GENERAL` layout, explicit
  image/buffer memory barriers, and NV12 plane aspects `PLANE_0`/`PLANE_1` with extents
  `(W, H)` and `(W/2, H/2)`. An explicit caller-managed initial/final layout API is deferred
  to M1 if ecosystem interop needs it.
- `Image` is not a DLPack tensor (DLPack has no image/format/plane fields). Interop with
  array/tensor libraries goes through the explicit GPU copy helpers.
- `to_numpy`/`from_numpy` are the only host-staged image helpers; `Device.stats()` records
  their upload/download bytes, while `to_array`/`from_array`/`to_buffer`/`from_buffer` and
  `to_buffers`/`from_buffers` perform zero-host-transfer GPU copies. Non-zero
  `buffer_offset` values must be a multiple of the plane's texel block size (`4` for
  `rgba8`, `8` for `rgba16f`, `16` for `rgba32f`, `2` for NV12 UV, …).

## Native architecture

### Runtime (`csrc/pahoe_runtime.{c,h}`) — M0–M1 implemented

- `PahoeImage` sits alongside `PahoeBuffer`/`PahoeKernel` with public C structs/enums in
  `pahoe_runtime.h` (re-exported by `<pahoe/pahoe.h>`):
  - `PahoeImageFormat` (`RGBA8_UNORM`, `RGBA8_SRGB`, `BGRA8_UNORM`, `R8_UNORM`, `RG8_UNORM`,
    `RGBA16_SFLOAT`, `R32_SFLOAT`, `RGBA32_SFLOAT`, `NV12`), `PahoeImageTiling`
    (`AUTO`/`LINEAR`/`OPTIMAL`/`DRM_MODIFIER`), `PAHOE_IMAGE_USAGE_*`,
    `PahoeImagePlaneLayout`, `PahoeImageDesc`, `PahoeExternalImageDesc`, `PahoeImageCaps`;
  - `pahoe_image_query_support(ctx, desc, caps)`, `pahoe_image_create(ctx, desc)`,
    `pahoe_image_destroy(ctx, image)`, `pahoe_image_export(ctx, image, handle_type, out_desc)`,
    `pahoe_image_import(ctx, desc)`;
  - GPU copy helpers `pahoe_image_copy_to_buffer` / `pahoe_image_copy_from_buffer` (per logical
    plane, with buffer byte offsets);
  - metadata getters: `plane_count`, `plane_nbytes`, `plane_layout`, `allocation_size`,
    `width`, `height`, `format`, `tiling`, `handle_type`, `usage`, `drm_modifier`.
- Wraps vendored `vkinterop` `vkinterop_query_image_support`, `vkinterop_find_drm_modifier`,
  `vkinterop_query_drm_modifier_planes`, `vkinterop_export_image`, `vkinterop_import_image`,
  `vkinterop_image_destroy`; pahoehoe does not duplicate Vulkan external-memory logic.
- Device creation conditionally enables `VK_EXT_image_drm_format_modifier` when advertised
  alongside external memory FD/DMA_BUF extensions; capability probing stays dynamic.
  `vkinterop` rejects disjoint images and mismatched DRM plane layouts with actionable errors.
- Copies flush pending/in-flight work, track per-plane layouts, and submit
  `vkCmdCopyImageToBuffer`/`vkCmdCopyBufferToImage` in `GENERAL` layout with aspect
  `COLOR`/`PLANE_0`/`PLANE_1` and image/buffer memory barriers; they run synchronously and do
  not touch host-staging counters. Copies remain synchronous; dispatch kernels use the
  normal lazy batch.
- **M1 runtime additions:**
  - `PahoeSamplerDesc` / `PahoeSampler` (`pahoe_sampler_create` / `pahoe_sampler_destroy`)
    wrap immutable `VkSampler` objects.
  - `PahoeKernelResourceKind` (`STORAGE_BUFFER`, `SAMPLED_IMAGE`, `STORAGE_IMAGE`, `SAMPLER`,
    `COMBINED_IMAGE_SAMPLER`), `PahoeKernelResourceDesc` (binding/set/kind/`UNUSED` flag),
    `PahoeKernelArg` (resource pointer, logical `image_plane`, optional combined sampler) and
    `pahoe_kernel_create_ex` / `pahoe_dispatch_resources`. The legacy `pahoe_kernel_create` /
    `pahoe_dispatch` path is untouched and rejects versioned kernels loudly in `pahoe_dispatch`.
  - Image views are cached lazily per logical plane (`VkImageView` with `COLOR_BIT` or
    NV12 `PLANE_0_BIT`/`PLANE_1_BIT` views, plane formats `R8_UNORM`/`R8G8_UNORM`) and
    destroyed with the image. NV12 image creation/import sets
    `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` and passes `view_formats` through `vkinterop`
    (`VkImageFormatListCreateInfo`) so plane views pass validation on DRM-modifier tiling.
  - Descriptor pools allocate all five descriptor classes; `shaderStorageImageWriteWithoutFormat`,
    `shaderStorageImageReadWithoutFormat`, and `shaderStorageImageExtendedFormats` are enabled
    when advertised so Slang's format-less float storage images work on RADV and Lavapipe.
  - M1 dispatch validates resource kinds, usage flags, planes, devices, and combined-sampler
    arguments before mutating the batch; emits per-image `GENERAL` layout/acquire barriers;
    binds mixed SSBO/sampled-image/storage-image/sampler descriptors and push constants.
  - **M2 conversion kernels (Python-generated Slang):** `python/pahoe/image_convert.py`
    generates small cached Slang kernels specialized by source channels/NV12 and target
    format (and embedded BT.601/BT.709 + full/limited constants), sampling via M1
    `Texture2D`/`SamplerState` and writing packed GPU output buffers (`RWStructuredBuffer`
    words for byte/half outputs, `float`/`float4` for float targets, software float→half
    packing without requiring `shaderFloat16` device features). Output buffers are copied into
    target images through M0 `from_buffer` plane copies, so no C runtime ABI changes were
    required for M2.

### Slang kernel ABI (M1 implemented)

The legacy strict ABI (`pahoe_bindings.h`) is unchanged: `pahoe_kernel_create` still
accepts set 0 contiguous SSBO bindings `0..N-1` (`1..8`) and push constants `<= 128 B`.
M1 adds a versioned manifest path rather than loosening that contract:

- `pahoe_kernel_create_ex(ctx, spv, spv_bytes, entry, resources, num_resources, push_bytes)`
  creates a `VkDescriptorSetLayout` from an explicit manifest on set 0 (unique bindings,
  1..`PAHOE_MAX_KERNEL_RESOURCES = 16`). Each entry names a descriptor class among storage
  buffer, sampled image, storage image, sampler, or combined image sampler, and may be marked
  unused.
- `pahoe_dispatch_resources(ctx, kernel, args, num_args, push_data, push_bytes, gx, gy, gz)`
  resolves each manifest entry against a `PahoeKernelArg` (`PahoeBuffer*`, `PahoeImage*`,
  `PahoeSampler*`, plane index, optional combined sampler), checks image usage and planes,
  emits image barriers, writes descriptors, and records the dispatch in the existing batch.
- Python `load_slang_source`/`compile_kernel`/`slang_kernel` automatically select the
  versioned path when reflection contains images/samplers; `Kernel.__call__` dispatches
  versioned kernels by Slang parameter name and infers grid/push values from the target.
- Python M1 intentionally rejects combined `Sampler2D` (use separate `Texture2D` +
  `SamplerState`); the C manifest supports combined image samplers for future bindings.
  Explicit caller-managed initial/final image layouts and image arrays are future work if
  ecosystem interop requires them.

### Reflection (`csrc/pahoe_slang.cpp`, `python/pahoe/slang_rt.py`)

The in-process reflection JSON now reports `"buffers"` (SSBOs only), `"images"`
(`name`, `binding`, `set`, `writable`, `used`, `shape`, `combined`, `is_array`,
`multisample`, `shadow`, `result_type`, `scalar`, `channels`, `attributes`), `"samplers"`
(`name`, `binding`, `set`, `used`, `attributes`), and `"unsupported"` entries for
descriptor parameters outside the M1 set. `slang_rt.py` parses/serializes
`ImageBinding`, `SamplerBinding`, and `UnsupportedBinding` on `Reflection` (including the
source SPIR-V cache sidecar JSON). If a fallback compiler produces SPIR-V that uses image or
sampler types without reporting them in reflection, kernel loading fails loudly and asks for
the in-process Slang compiler instead of misbinding them as SSBOs.

## Ecosystem surface unlocked

- **Video/capture:** FFmpeg (`hwcontext_vulkan`/VA-API), GStreamer `dmabuf`, PipeWire
  webcam/Wayland capture, PyAV, OpenCV — NV12 DMA-BUF → Slang filter/SR/ML → RGBA8/NV12
  DMA-BUF + `SYNC_FD` → encoder/compositor.
- **Display/viewers/creative:** OBS (`obs-vkinterop`), GTK4, Qt `QRhi`, SDL3, GLFW, Dear ImGui,
  Blender, Krita, Godot, pygfx/vispy/napari/rerun, GBM/Wayland via `vkinterop`.
- **Robotics:** ROS 2 camera/depth pipelines on embedded Linux (Steam Deck, Jetson, Ryzen AI,
  ARM SBCs) using DMA-BUF + `SYNC_FD`.

Representative end-to-end target pipeline:

```text
FFmpeg/GStreamer NV12 DMA-BUF (DRM modifier, 2 plane layouts) + SYNC_FD
  → pahoe Image import (T0)
  → Slang compute filter / color conversion / AI model using image bindings (M1/M2)
  → pahoe Image export RGBA8 or NV12 DMA-BUF + SYNC_FD
  → Wayland compositor / obs-vkinterop / FFmpeg encoder (T1)
```

## Milestones

| Milestone | Scope | Exit criteria |
| --- | --- | --- |
| **M0 — external image handle + GPU copy (implemented)** | C `PahoeImage` create/import/export wrapping `vkinterop`; Python `pahoe.Image` / `ExternalImageHandle`; `to_array()`/`from_array()`/`to_buffers()` GPU copies; sync via existing semaphores/`flush_sync`; C SDK headers + `smoke.c` image roundtrip | RADV + VVL: RGBA8/NV12 linear/optimal/DRM roundtrips, zero-copy cross-device handoff, `SYNC_FD` ping-pong, and zero host-transfer GPU copies pass; Lavapipe + VVL: linear/optimal OPAQUE_FD roundtrips pass and DRM probes skip honestly |
| **M1 — Slang image ABI (implemented)** | Versioned kernel descriptor manifest (`pahoe_kernel_create_ex`/`pahoe_dispatch_resources`) + Slang `Texture2D`/`RWTexture2D`/`SamplerState` reflection + `pahoe.Sampler`/`ImagePlane` + Python keyword dispatch; validation/usage gates; C SDK smoke example (`examples/c/smoke.c`) | Slang compute kernels read `Texture2D` and NV12 plane views and write `RWTexture2D`; parity tests pass on RADV+VVL and Lavapipe+VVL (`tests/test_image_kernels.py`); existing SSBO-only ABI tests unchanged |
| **M2 — conversion + format kernels (implemented)** | GPU RGBA8↔NV12/YUV (BT.601/BT.709, full/limited), common single-plane format converts (`rgba8`/`rgba8_srgb`/`bgra8`/`r8`/`rg8`/`rgba16f`/`r32f`/`rgba32f`), nearest/linear resize/blit, `Image.convert`/`Image.resize`/conversion `to_array`/`to_numpy`, transparent GPU staging for images without `sampled` usage | NV12↔RGBA8 parity tests vs NumPy reference, bit-exact flat-color roundtrip, GPU-only chained conversions with zero upload/download stats, RADV+VVL and Lavapipe+VVL clean (`tests/test_image_convert.py`) |
| **M3 — ecosystem demos (implemented)** | FFmpeg NV12 GPU conversion/resize demo (FFV1 lossless + `h264_vulkan`), GStreamer Vulkan H.264 + raw NV12 demo/fallback, Wayland presenter + EGL zero-copy display path, PyAV/OpenCV/PipeWire/ROS 2 recipes, `obs-vkinterop` handoff guide (`examples/integrations/media/m3_video_display.md`) | Verified on RADV: FFmpeg 8.1.4 (FFV1 bit-exact; `h264_vulkan` encode/decode MAE ~0.45), GStreamer 1.28.6 (`vulkanh264enc`/`vulkanh264dec` MAE ~0.71; raw NV12 fallback), EGL `vulkan_compute_to_egl_texture.py` zero-host-transfer display path; codec boundary host-vs-DMABUF documented honestly; non-DRM raw paths verified on Lavapipe |

## Test & CI strategy

- **Unit/protocol tests (`tests/test_image.py`):** format table, handle value object/fd
  ownership, duplicate `FD_CLOEXEC` export, raw-FD import validation, closed-handle errors,
  cross-device UUID mismatch rejection, modifier/plane layout validation, zero-host-transfer
  `Device.stats()` assertions, multi-plane NV12 layouts, cross logical-device zero-copy
  handoff, and `SYNC_FD` producer/consumer ping-pong.
- **M2 conversion tests (`tests/test_image_convert.py`):** NV12→RGBA8 parity for BT.601/709
  × full/limited ranges, RGBA8→NV12 Y/UV block-average parity, roundtrip and flat-color
  bit-exactness, single-plane format matrix (`r8`/`rg8`/`bgra8`/`rgba8_srgb`/`rgba16f`/
  `r32f`/`rgba32f`), linear/nearest resize parity, NV12 direct resize, default-usage source
  GPU staging, zero host-transfer chained pipelines, and validation errors.
- **M1 kernel tests (`tests/test_image_kernels.py`):** sampled RGBA8 + sampler → storage
  RGBA32F parity, NV12 Y/UV plane views, storage `r32f` with auto-grid inference, mixed
  SSBO + image + sampler + push auto-fill, unused resources, chained image dispatches in one
  batch, imported shared-image compute on a second logical device, usage/device/plane/type
  validation, unsupported shader rejection, sampler lifecycle, and `slang_kernel` caching.
- **RADV/Steam Deck (local, verified):** RGBA8 + NV12 linear/optimal/DRM roundtrips,
  multi-plane DRM layout forwarding, M1 NV12 plane views with DRM modifiers, sampler and
  mixed-resource kernels, GPU copy parity, `SYNC_FD` ping-pong, and VVL clean with
  `PAHOE_VALIDATION=1`; `vkinterop_test --multi-plane` remains the C reference.
- **Lavapipe (verified):** dynamic probe; linear/optimal `OPAQUE_FD` roundtrips, M1 sampler
  and NV12 plane-view kernels, and `SYNC_FD` handoff run when supported; DRM/DMA_BUF
  configurations report unsupported and skip honestly.
- **M3 ecosystem demos (`tests/test_m3_demos.py`):** runs FFmpeg NV12 GPU
  conversion/resize + FFV1 lossless/`h264_vulkan` checks, GStreamer Vulkan H.264
  + raw NV12 fallback, Wayland presenter skip/run path, and EGL zero-copy display
  demo; skips cleanly when CLI tools or a display/fence path are unavailable.
- **C SDK:** `tests/test_c_sdk.py` builds/installs the standalone SDK and runs
  `examples/c/smoke.c`, which exercises `pahoe_image_create` / GPU copy / export / import /
  metadata plus a versioned `Texture2D` + `SamplerState` → `RWTexture2D` kernel via
  `pahoe_kernel_create_ex` / `pahoe_dispatch_resources` through `<pahoe/pahoe.h>`.
- **CI:** keep full four-surface conformance green; image tests probe capabilities so the
  Lavapipe job never requires a physical DRM node.

## Risks & open questions

1. **ABI complexity:** adding image/sampler bindings is the biggest design step; prefer a
   versioned create API with a descriptor manifest over silently loosening the SSBO ABI.
2. **Layout/ownership protocol:** M0 keeps imports in `GENERAL` (preserving producer
   contents) and copes with `TRANSFER` barriers internally. If FFmpeg/Wayland producers need
   different initial/final states, expose explicit layout parameters or a handle state token
   in M1 rather than adding hidden transitions.
3. **Format coverage:** start with `RGBA8`/`RGBA8_SRGB`/`R8`/`RGBA16F` and NV12; defer
   compressed formats/DCC/P010 until needed.
4. **Multi-plane views:** decide whether planes are exposed as pahoe `Buffer` views only via
   copy or whether explicit plane descriptors/offsets are supported in image bindings.
5. **Zero-copy vs conversion:** many ML kernels want float32/float16 tensors, not packed
   images; provide GPU conversion kernels rather than pretending `Image` is a tensor.
6. **Platform:** Linux only, matching `vkinterop`; document unsupported Android/Windows.

## Implementation order

1. ~~M0 C runtime wrappers + `pahoe.Image` Python/ctypes surface and tests, plus C SDK
   header/smoke updates~~ — **done**.
2. ~~M1 descriptor-manifest/image binding extension + Slang reflection/validation and
   tests + C SDK example~~ — **done**.
3. ~~M2 conversion kernels and format/resize surface~~ — **done**.
4. ~~M3 FFmpeg/GStreamer/Wayland ecosystem demos + recipes~~ — **done**.

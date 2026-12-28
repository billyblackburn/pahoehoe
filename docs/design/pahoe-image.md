# `pahoe.Image` — external 2D images (M0 shipped; M1–M3 scoped)

[Back to README](../../README.md) · [Ecosystem guide](../../examples/integrations/ecosystem_guide.md) ·
[DLPack / `vkinterop` contract](../standards/dlpack.md) ·
[Native runtime](../../csrc/README.md)

**Status:** **M0 implemented** (`python/pahoe/image.py`, `csrc/pahoe_runtime.{c,h}`,
`tests/test_image.py`, C SDK `PahoeImage` API + `examples/c/smoke.c`). External image
handles (`DMA_BUF` + DRM format modifier / `OPAQUE_FD`, multi-plane NV12), GPU copies
to/from `pahoe.Buffer`/`pahoe.Array`, capability probing, loud validation, and explicit
`SYNC_FD`/timeline sync hooks are available now. **M1** (versioned Slang image/sampler ABI),
**M2** (format-conversion kernels), and **M3** (FFmpeg/GStreamer/Wayland demos) remain scoped
below.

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

### Runtime (`csrc/pahoe_runtime.{c,h}`) — M0 implemented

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
  not touch host-staging counters. M0 copies are not queued into the lazy dispatch batch yet;
  shader image bindings and sampler descriptors arrive in M1.

### Slang kernel ABI (M1, versioned extension)

Current strict ABI (`pahoe_bindings.h`): set 0, contiguous SSBO bindings `0..N-1` (`1..8`),
push constants `<= 128 B`. Options to evaluate in the M1 RFC:

1. **Versioned kernel create:** keep `pahoe_kernel_create` for SSBO-only kernels and add a
   descriptor-manifest extension (`pahoe_kernel_create_ex`) that binds mixed
   buffers/images/samplers; extend reflection JSON with resource kind, `VkFormat`, access
   (`sampled`/`storage`), and binding entries.
2. **Slang support:** allow `Texture2D<T>`/`RWTexture2D<T>`/`Texture2D`+`SamplerState` (or
   Slang's Vulkan image parameter forms), verify Slang reflection categories, validate
   descriptor types/layout, and generate descriptor set layouts/pool bindings in the C
   runtime. Keep buffer bindings contiguous per descriptor class and reject unsupported
   combinations loudly.
3. **ABI invariants:** existing kernels and `Kernel.__call__` reflection dispatch remain
   backward compatible; image kernels get a `pahoe.ImageKernel` or extended `Kernel` with
   explicit `image=` keywords and strict validation. No silent image→buffer reinterpretation.
4. **Compatibility gates:** image storage formats depend on Vulkan feature bits
   (`shaderStorageImageWriteWithoutFormat`, format support); probe at kernel load and raise.

### Reflection (`csrc/pahoe_slang.cpp`, `python/pahoe/slang_rt.py`)

Extend `Reflection`/JSON with optional image bindings (name, set, binding, access, format,
Slang type) while preserving existing JSON fields and `pahoe_slang_compile_source_ex`
signature compatibility. Python `Kernel` dispatch resolves buffer vs image keywords
explicitly; missing/duplicate bindings remain hard errors.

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
| **M1 — Slang image ABI** | Versioned kernel descriptor manifest + Slang image/sampler reflection + Python keyword dispatch (`image=`), validation/format gates; C SDK consumer example | A Slang compute kernel reads `Texture2D`/writes `RWTexture2D` or NV12 planes; parity tests + VVL on RADV; existing SSBO-only ABI tests unchanged |
| **M2 — conversion + format kernels** | GPU RGBA8↔NV12/YUV, common format converts, resize/blit; Python arrays from/to image views/copies; zero-copy external-plane sharing where feasible | NV12→RGBA→NV12 pipeline bit-exact/parity tests; no host roundtrip in graph |
| **M3 — ecosystem demos** | FFmpeg + GStreamer/PipeWire C/Python demos, Wayland/EGL display example, optional PyAV/OpenCV recipe, ROS 2 recipe; link obs-vkinterop | At least FFmpeg/GStreamer NV12 DMA-BUF demo verified on RADV and one viewer/display path documented; CI/Lavapipe coverage for non-DRM paths |

## Test & CI strategy

- **Unit/protocol tests (`tests/test_image.py`):** format table, handle value object/fd
  ownership, duplicate `FD_CLOEXEC` export, raw-FD import validation, closed-handle errors,
  cross-device UUID mismatch rejection, modifier/plane layout validation, zero-host-transfer
  `Device.stats()` assertions, multi-plane NV12 layouts, cross logical-device zero-copy
  handoff, and `SYNC_FD` producer/consumer ping-pong.
- **RADV/Steam Deck (local, verified):** RGBA8 + NV12 linear/optimal/DRM roundtrips,
  multi-plane DRM layout forwarding, GPU copy parity, `SYNC_FD` ping-pong, and VVL clean with
  `PAHOE_VALIDATION=1`; `vkinterop_test --multi-plane` remains the C reference.
- **Lavapipe (verified):** dynamic probe; linear/optimal `OPAQUE_FD` roundtrips and `SYNC_FD`
  handoff run when supported; DRM/DMA_BUF configurations report unsupported and skip honestly.
- **C SDK:** `tests/test_c_sdk.py` builds/installs the standalone SDK and runs
  `examples/c/smoke.c`, which now also exercises `pahoe_image_create` / GPU copy / export /
  import / metadata through `<pahoe/pahoe.h>`.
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
2. M1 descriptor-manifest/image binding extension + Slang reflection/validation and tests.
3. M2 conversion kernels and M3 FFmpeg/GStreamer + viewer demos once the handle and
   compute path are stable.

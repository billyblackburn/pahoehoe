# `pahoe.Image` — scoping the next big surface

[Back to README](../../README.md) · [Ecosystem guide](../../examples/integrations/ecosystem_guide.md) ·
[DLPack / `vkinterop` contract](../standards/dlpack.md) ·
[Native runtime](../../csrc/README.md)

**Status:** proposed / scoped, not implemented. This document defines the target surface,
native/Python architecture, milestones, tests, and open questions for review before coding.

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

## Proposed Python surface (sketch)

```python
import pahoe
from pahoe import Image, ExternalImageHandle

with pahoe.Device(0) as dev:
    # Shareable RGBA8 image + external handle (OPAQUE_FD same-GPU or DMA_BUF).
    img = dev.create_image(1920, 1080, format="rgba8", shareable=True)
    handle: ExternalImageHandle = img.export_image(handle_type="dma_buf")
    # handle.fd / handle.plane_layouts / handle.modifier / handle.device_uuid

    # Import an NV12 DMA-BUF frame from FFmpeg/GStreamer/PipeWire (producer layouts forwarded).
    frame = dev.import_image(
        fd=dmabuf_fd,
        width=1920,
        height=1080,
        format="nv12",
        handle_type="dma_buf",
        modifier=producer_modifier,
        plane_layouts=producer_plane_layouts,
        # sync handled explicitly via ExternalSemaphore / Device.flush_sync
    )

    # M0 GPU-side conversion/copy helpers (no shader image ABI needed yet):
    yuv_arrays = frame.to_buffers()            # per-plane pahoe.Array / Buffer views or copies
    rgba = frame.to_array(dtype=pahoe.uint8)   # GPU NV12→RGBA8 conversion kernel
    frame.close()
```

Design constraints:

- `Image` is owned by exactly one `Device`, like `Buffer`/`Kernel`; closed handles raise
  `RuntimeError`; cross-device use raises `ValueError`.
- Formats use explicit pahoe names (`"rgba8"`, `"rgba8_srgb"`, `"bgra8"`, `"r8"`, `"rg8"`,
  `"r32f"`, `"rgba16f"`, `"nv12"`, …) mapped to `VkFormat`; unknown formats fail loudly.
- `ExternalImageHandle` is a plain value object (fd, handle type, allocation size, modifier,
  plane count/layouts, 16-byte device UUID), analogous to `ExternalBufferHandle`.
- Exported/imported FDs are duplicated `FD_CLOEXEC`; consumers own their copies; no implicit
  cross-process sync (caller passes timeline/`SYNC_FD` semaphores via existing
  `export_semaphore`/`Device.flush_sync`).
- Layout transitions are owned by the runtime (tracked per image), with an explicit
  `with image.layout(...)`/command API only if ecosystem interop needs caller-managed states;
  never silently transition in a way that breaks external producers/consumers.
- `Image` is not a DLPack tensor (DLPack has no image/format/plane fields). Interop with
  array/tensor libraries goes through explicit GPU copy/conversion helpers or buffer views.

## Native architecture

### Runtime (`csrc/pahoe_runtime.{c,h}`)

- Add `PahoeImage` alongside `PahoeBuffer`/`PahoeKernel`, with C API similar in shape to
  existing external buffer hooks:
  - `pahoe_image_create(ctx, width, height, format, usage_flags, handle_type)`
  - `pahoe_image_destroy(ctx, image)`
  - `pahoe_image_export(ctx, image, handle_type, PahoeExternalImageDesc *out)`
  - `pahoe_image_import(ctx, PahoeExternalImageDesc *desc, PahoeImage **out)`
  - `pahoe_image_caps(ctx, ...)` / `pahoe_image_supports(ctx, desc)`
  - GPU copy helpers: `pahoe_image_copy_to_buffer` / `from_buffer` / `image_to_image`
- Wrap vendored `vkinterop` `vkinterop_query_image_support`,
  `vkinterop_find_drm_modifier`, `vkinterop_query_drm_modifier_planes`,
  `vkinterop_export_image`, `vkinterop_import_image`; do not duplicate Vulkan
  external-memory logic in pahoehoe.
- Device creation must conditionally enable `VK_EXT_image_drm_format_modifier` (and required
  feature bits) when advertised; capability probing stays dynamic. Reject
  `VK_IMAGE_CREATE_DISJOINT_BIT` and mismatched plane layouts with actionable errors.
- Image ownership/barriers/semaphores stay inside the Device's submission ring; image
  operations integrate with lazy batching / `flush_sync` / `PAHOE_VALIDATION`.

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
| **M0 — external image handle + GPU copy** | C `PahoeImage` create/import/export wrapping `vkinterop`; Python `pahoe.Image` / `ExternalImageHandle`; `image.to_array()` / `to_buffers()` GPU copies; sync via existing semaphores/`flush_sync`; C SDK headers updated | RADV: RGBA8 + NV12 linear/DRM roundtrips and external FD handoff pass with VVL; Lavapipe probes/skips honestly; `Device.stats()` shows zero host transfers for GPU copies |
| **M1 — Slang image ABI** | Versioned kernel descriptor manifest + Slang image/sampler reflection + Python keyword dispatch (`image=`), validation/format gates; C SDK consumer example | A Slang compute kernel reads `Texture2D`/writes `RWTexture2D` or NV12 planes; parity tests + VVL on RADV; existing SSBO-only ABI tests unchanged |
| **M2 — conversion + format kernels** | GPU RGBA8↔NV12/YUV, common format converts, resize/blit; Python arrays from/to image views/copies; zero-copy external-plane sharing where feasible | NV12→RGBA→NV12 pipeline bit-exact/parity tests; no host roundtrip in graph |
| **M3 — ecosystem demos** | FFmpeg + GStreamer/PipeWire C/Python demos, Wayland/EGL display example, optional PyAV/OpenCV recipe, ROS 2 recipe; link obs-vkinterop | At least FFmpeg/GStreamer NV12 DMA-BUF demo verified on RADV and one viewer/display path documented; CI/Lavapipe coverage for non-DRM paths |

## Test & CI strategy

- **Unit/protocol tests:** format table, handle value object/capsule/fd ownership, duplicate
  fd `FD_CLOEXEC`, closed handle errors, cross-device UUID mismatch rejection, modifier/plane
  layout validation, disjoint rejection.
- **RADV/Steam Deck (local):** NV12 + RGBA8 linear and tiled DRM modifier import/export,
  sync_fd/timeline ping-pong, GPU copy/conversion parity, `vkinterop_test --multi-plane`
  remains the C reference.
- **Lavapipe:** dynamic probe; run linear/OPAQUE_FD or `SYNC_FD` paths where available and
  skip DRM/GBM with clear reasons (as `vkinterop` does).
- **CI:** keep full four-surface conformance green; add image tests under a new optional
  adapted suite; never make image tests require a physical DRM node in the default Lavapipe
  job without skip/probe.

## Risks & open questions

1. **ABI complexity:** adding image/sampler bindings is the biggest design step; prefer a
   versioned create API with a descriptor manifest over silently loosening the SSBO ABI.
2. **Layout/ownership protocol:** who transitions external images when sharing with
   FFmpeg/Wayland? Likely expose explicit initial/final layout parameters or a handle state
   token; avoid hidden barriers that invalidate external ownership.
3. **Format coverage:** start with `RGBA8`/`RGBA8_SRGB`/`R8`/`RGBA16F` and NV12; defer
   compressed formats/DCC/P010 until needed.
4. **Multi-plane views:** decide whether planes are exposed as pahoe `Buffer` views only via
   copy or whether explicit plane descriptors/offsets are supported in image bindings.
5. **Zero-copy vs conversion:** many ML kernels want float32/float16 tensors, not packed
   images; provide GPU conversion kernels rather than pretending `Image` is a tensor.
6. **Platform:** Linux only, matching `vkinterop`; document unsupported Android/Windows.

## Implementation order when green-lit

1. Add M0 C runtime wrappers + `pahoe.Image` Python/ctypes surface and tests (no Slang ABI
   changes yet), plus C SDK header/install updates.
2. Add M1 descriptor-manifest/image binding extension + Slang reflection/validation and tests.
3. Add M2 conversion kernels and M3 FFmpeg/GStreamer + viewer demos once the handle and
   compute path are stable.

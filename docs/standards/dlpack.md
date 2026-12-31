# DLPack conformance surface

**Status:** Both layers are implemented, tested, and VVL-clean on RADV and Mesa Lavapipe:

1. **CPU-staged default** (`__dlpack_device__()` → `(1, 0)`) so NumPy, SciPy, and Array API 2025.12 consumers keep working out of the box.
2. **Zero-copy Vulkan GPU sharing** (`kDLVulkan = 7`) powered by vendored [`vkinterop`](../../csrc/third_party/vkinterop/) (upstream: [`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop)) compiled directly into `libpahoe.so` (zero extra Python or shared-library dependencies; `libpahoe.so` links only `libvulkan.so.1` and `libc.so.6`).

## Why DLPack alone isn't cross-API GPU zero-copy

DLPack standardizes tensor metadata (`shape`, `strides`, `dtype`, `deleter`), which gives GPU zero-copy only when both sides share the **same GPU backend** (for example `kDLVulkan` ↔ `kDLVulkan` or `kDLCUDA` ↔ `kDLCUDA`). Because `DLTensor` has no standard Linux external-memory FD (`OPAQUE_FD` / `DMA_BUF`) or external-semaphore fields, mismatched backends (such as Vulkan `pahoehoe` ↔ CUDA PyTorch) stage through host memory (`kDLCPU = 1`) via standard DLPack.

Cross-API zero-copy interop examples live in the standalone [`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop) repo — verified demos for Vulkan ↔ CUDA (`examples/vkinterop_cuda_demo.c`), OpenGL/EGL (`examples/vkinterop_gl_demo.c`, verified on AMD RADV and NVIDIA RTX 4060), GBM (`examples/vkinterop_gbm_demo.c`), and Wayland (`examples/vkinterop_wayland_demo.c`), plus SDK-gated scaffolds for AMD ROCm/HIP (`examples/vkinterop_hip_demo.c`) and Intel Level Zero `DMA_BUF` (`examples/vkinterop_l0_demo.c`); see [`docs/vendors.md`](https://github.com/billyblackburn/vkinterop/blob/main/docs/vendors.md) for the handle-type matrix. `pahoehoe` exposes the raw FD/semaphore hooks (`export_external_buffer`, `export_semaphore`) cleanly without maintaining framework-specific wrappers.

## Default CPU-staged contract

- `Array.__dlpack_device__()` → `(1, 0)` (`kDLCPU`, device 0). Default `__dlpack__()` stays honest so NumPy (`np.from_dlpack(x)`) and the Array API 2025.12 suite (`1496 passed / 0 failed / 5 skipped`) work seamlessly.
- `Array.__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)`:
  - `dl_device=None` or `(1, 0)`: returns a standard CPU DLPack capsule from a contiguous host copy.
  - `dl_device=(7, dev_idx)`: routes to `pahoe.dlpack.export_vulkan_dlpack()` when `dev_idx == array.device.index` and external memory is supported; otherwise raises `BufferError`.
  - Any other `dl_device`: raises `BufferError`.
- `pahoe.from_dlpack(x, *, device=None, copy=None)`:
  - Imports raw `kDLVulkan` PyCapsules directly on the GPU.
  - Transfers `pahoe.Array` across two `Device` handles sharing the same Vulkan `deviceUUID` via `kDLVulkan` with **zero host transfers**.
  - Falls back to host-staged import for CPU providers (NumPy, CPU PyTorch tensors, `bool_`).

## Zero-copy Vulkan DLPack (`kDLVulkan = 7`)

Implemented in `csrc/pahoe_runtime.{h,c}` (with vendored `vkinterop 0.3.0`, commit `06c0ad3`, including optional `SYNC_FD` binary semaphore support and multi-plane DRM/DMA-BUF `NV12` plane-layout support) and `python/pahoe/dlpack.py`:

- **Extensions enabled when advertised:** `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf` (paired with external memory FD), `VK_KHR_external_semaphore_fd`, and `VkPhysicalDeviceTimelineSemaphoreFeatures`.
- **Honest probing (`pahoe.dlpack.capabilities(device)`):** probes `vkinterop_device_caps` and `vkinterop_query_buffer_support` with `STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST` usage, plus native hook symbols (`pahoe_buf_export_vulkan_dlpack`, `pahoe_buf_import_vulkan_dlpack`).
  - Reports `vulkan_device_export=True` and `vulkan_external_memory=True` only when `vkinterop`, both native hooks, and at least one export+import handle type are available.
  - Exposes granular booleans (`opaque_fd_buffer_export`/`import`, `dma_buf_buffer_export`/`import`, `semaphore_opaque_fd`/`_export`/`_import`, `semaphore_sync_fd`/`_export`/`_import`, `image_drm_format_modifier`) plus `supported_buffer_handles` and `supported_semaphore_handles` tuples.
  - Prefers `OPAQUE_FD` (supported on RADV, NVIDIA, and Lavapipe); also supports `DMA_BUF` where advertised (e.g. RADV, NVIDIA).
- **Capsule ABI, dtype matrix & flags:**
  - Supports **12 dtype codes** across both CPU-staged and zero-copy `kDLVulkan` paths: `kDLInt` (`int8`/`16`/`32`/`64`), `kDLUInt` (`uint8`/`16`/`32`/`64`), `kDLFloat` (`float32`/`64`), and `kDLComplex` (`complex64`/`128`). `bool_` (`kDLBool`) is CPU-staged only; `float16` is rejected loudly (`NotImplementedError`).
  - `export_vulkan_dlpack(..., stream=...)` accepts `stream=None` or `stream=-1` and raises `BufferError` for custom stream handles (use `export_semaphore()` for async GPU sync). CPU-staged `__dlpack__(stream=...)` accepts `stream=None` only (NumPy CPU contract).
  - Respects `DLPACK_FLAG_BITMASK_READ_ONLY` (`flags & 1`): importing a read-only `kDLVulkan` capsule with `copy=False` raises `BufferError`; `copy=None`/`True` returns a writable GPU copy so the producer's buffer cannot be mutated.
  - Supports both DLPack v1.0 (`"dltensor_versioned"`, `DLManagedTensorVersioned`) and legacy v0.8 (`"dltensor"`, `DLManagedTensor`).
  - `DLTensor.data` points to `PahoeVulkanDLPackHandle` (`magic`, `version`, `struct_size`, `FD_CLOEXEC` `fd`, `handle_type`, `dedicated_allocation`, `size`, `allocation_size`, `semaphore_fd`, `device_uuid[16]`).
  - Uses a pure-C11 `PyCapsule` destructor (via `pahoe_dlpack_set_capsule_api`) so unconsumed capsules close their FDs and free metadata deterministically with zero leaks and no Python refcount cycles.
  - On successful import, the capsule is renamed to `"used_dltensor_versioned"` / `"used_dltensor"` and released; double consumption raises `BufferError`.
- **Allocation & copy policy:**
  - `pahoe.dlpack.empty_shareable(shape, dtype, *, device=None, handle_type="auto")` allocates an exportable external buffer (never returned to the internal freelist pool).
  - `export_vulkan_dlpack(arr, copy=False)` shares the exact backing memory FD with zero copy (true GPU aliasing across `Device` instances); rejects non-shareable pooled buffers with `BufferError`.
  - `export_vulkan_dlpack(arr, copy=None)` (default) shares shareable buffers directly and performs a GPU-side device-to-device `vkCmdCopyBuffer` for regular pooled buffers (`copy=True` always copies).
- **Direct `vkinterop` primitives** (for cross-process Vulkan and Vulkan ↔ CUDA/ROCm interop):
  - `export_external_buffer(array, *, handle_type="auto", copy=None) -> ExternalBufferHandle`
  - `import_external_buffer(handle_or_fd, shape=None, dtype=None, *, device=None, handle_type=None) -> Array`
  - `export_semaphore(device=None, *, timeline=None, initial_value=0, handle_type="opaque_fd") -> ExternalSemaphore`
  - `import_semaphore(fd, device=None, *, timeline=None, handle_type="opaque_fd") -> ExternalSemaphore`
  - `ExternalSemaphore.export_sync_fd() -> int` (returns an owned `FD_CLOEXEC` `sync_file` fd, or `-1` if already signaled; binary `handle_type="sync_fd"` only, call after `flush_sync(signal_sem=...)`)
  - `ExternalSemaphore.import_sync_fd(fd: int) -> None` (temporary `SYNC_FD` import for reusing an existing binary semaphore; accepts `fd == -1` for already signaled)
  - `Device.flush_sync(*, wait_sem=None, wait_value=0, signal_sem=None, signal_value=0, wait=True)`
    - Pass `wait=False` to submit asynchronously into the 4-slot in-flight submission ring and return immediately without blocking on `vkWaitForFences` (enabling real GPU overlap across devices, processes, CUDA, and EGL). Subsequent host transfers (`upload` / `download` / `to_numpy`), `sync()`, `export_external_buffer`, and closing devices/semaphores automatically wait for all in-flight submits. Per Vulkan VUID `01142`, use distinct `SYNC_FD` semaphores per in-flight pass (or call `device.sync()` before `import_sync_fd()`).
- **Cross-process zero-copy IPC example:** [`examples/cross_process_ipc.py`](../../examples/cross_process_ipc.py) spawns a child Python process (no `fork()` after Vulkan init), passes a shareable buffer FD + `SYNC_FD` (or `OPAQUE_FD` timeline fallback) over `AF_UNIX` `SOCK_SEQPACKET` + `SCM_RIGHTS`, executes compute in the worker with zero host uploads/downloads, and verifies exact output.
- **Optional cross-API `ctypes` integration demos** (no vendor SDKs in `pahoehoe` core):
  - [`examples/integrations/dlpack/cuda_opaque_fd_example.py`](../../examples/integrations/dlpack/cuda_opaque_fd_example.py) — lazy `libcuda.so.1` `OPAQUE_FD` buffer + timeline semaphore handoff (`CUdeviceptr` + `__cuda_array_interface__` view for CuPy/PyTorch); cleanly skips when CUDA / matching UUID is unavailable. Verified live on an NVIDIA RTX 3070 (driver 615.71.09, Ubuntu 24.04) with 16,384 `uint32` verified bit-for-bit in both directions over timeline semaphores; uses `cuMemcpy*Async_v2`/`cuMemFree_v2`/`cuStreamDestroy_v2` for the 64-bit `CUdeviceptr` ABI.
  - [`examples/integrations/dlpack/egl_dmabuf_sync_fd_example.py`](../../examples/integrations/dlpack/egl_dmabuf_sync_fd_example.py) — lazy `libEGL.so.1`/`libGL.so.1` headless OpenGL 4.5 interop using `OPAQUE_FD` SSBO + `SYNC_FD` (`EGL_ANDROID_native_fence_sync` / `poll()` fallback) + `DMA_BUF` export probe; verified live on Steam Deck RADV ↔ `radeonsi` and NVIDIA RTX 3060 (`615.71.09`) (`sync_fd+egl_native_fence`, 16,384 `uint32` bit-for-bit both ways).
  - [`examples/integrations/dlpack/vulkan_compute_to_egl_texture.py`](../../examples/integrations/dlpack/vulkan_compute_to_egl_texture.py) — 3-frame Vulkan compute (FFT blur + Sobel edges) → `OPAQUE_FD` PBO + `SYNC_FD` → OpenGL 4.5 `RGBA8` texture render into an offscreen FBO, asserting `Device.stats()` zero host transfers before verification readback; verified live on Steam Deck RADV ↔ `radeonsi` and NVIDIA RTX 3060 (`615.71.09`) (`99` dispatches, `0 B` uploads/downloads, `max_abs_err=1 / 255 LSB`).
  - [`examples/integrations/dlpack/zero_copy_pipeline_cuda_egl.py`](../../examples/integrations/dlpack/zero_copy_pipeline_cuda_egl.py) — 4-stage zero-copy Vulkan compute → CUDA/PyTorch/CuPy (`__cuda_array_interface__` v3 + timeline semaphores) → optional EGL/OpenGL 4.5 `RGBA8` texture render; verified live on NVIDIA RTX 3060 (`615.71.09`, PyTorch `2.6.0+cu124`) in both `pytorch_zero_copy` (`33` dispatches, `0 B` uploads/downloads, `max_abs_err=1 / 255 LSB`) and `cuda_driver_d2d` fallback (`34` dispatches, `0 B` uploads/downloads, `max_abs_err=1 / 255 LSB`).
  - [`examples/cross_process_ipc.py`](../../examples/cross_process_ipc.py) — also verified live on NVIDIA RTX 3060 (`615.71.09`, `sem=sync_fd`, `worker uploads=0 downloads=0`).

## Known limitations

- **`bool_` is rejected on the Vulkan zero-copy path:** `pahoe` stores `bool_` as 32-bit `int32` in Vulkan SSBOs, whereas DLPack `kDLBool` is 8-bit. Export/import raises `NotImplementedError` loudly; cast to `uint8`/`int32` or use CPU-staged `__dlpack__()`.
  - *Why:* Zero-copy aliasing cannot bridge 4-byte and 1-byte element layouts, and rewriting every boolean Slang shader to 8-bit SSBO storage isn't worth the portability/complexity trade-off while explicit `uint8`/`int32` casts work zero-copy.
- **Non-contiguous strides / non-zero `byte_offset`:** rejected loudly on Vulkan import.
  - *Why:* `pahoe.Array` is intentionally a contiguous, zero-offset `VkBuffer` model so every Slang kernel stays simple without strided-view dispatch, and Vulkan SSBO offsets have hardware alignment constraints (`minStorageBufferOffsetAlignment`).
- **External semaphore availability:** Mesa Lavapipe supports `OPAQUE_FD` buffers (`buf_opaque=1`) and one-shot binary **`SYNC_FD` semaphores** (`supported_semaphore_handles=("sync_fd",)`), while not advertising `OPAQUE_FD` semaphores (`sem_opaque=0`) or `DMA_BUF` buffers (`dma_buf=0`). Tests gate `OPAQUE_FD` timeline tests on `caps.semaphore_opaque_fd and caps.timeline_semaphore`, and `SYNC_FD` + cross-process IPC tests run on RADV, NVIDIA, and Lavapipe.
  - *Why:* Upstream limitation in Mesa's CPU software renderer — hardware drivers (AMD RADV, NVIDIA) advertise and pass both. `capabilities(dev)` probes dynamically, so Lavapipe support activates automatically if Mesa adds those extensions.
- **PyTorch / ExecuTorch scope:** PyTorch has an optional lazy autograd bridge, `pahoe.torch_slang_op(forward_fn, backward_fn)` (module `pahoe.torch_bridge`, facade `pahoe.torch`), which wraps a Vulkan forward + Slang `bwd_diff()` backward pair as a `torch.autograd.Function` for custom ops/training loops. Milestone 1 transfers tensors through CPU-staged DLPack (`torch.from_dlpack(x)` / `pahoe.from_dlpack(t)`); the zero-copy CUDA/ROCm `vkinterop` transfer path is the next milestone and builds on the existing external-buffer/semaphore examples. Framework-wide `nn.Module`/functional wrapper suites and ExecuTorch stay out of scope. Cross-API zero-copy interop examples (Vulkan ↔ CUDA, OpenGL/EGL, GBM, Wayland, plus ROCm/HIP and Level Zero scaffolds; see [`docs/vendors.md`](https://github.com/billyblackburn/vkinterop/blob/main/docs/vendors.md)) live in [`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop), and `pahoehoe` exposes `export_external_buffer` / `export_semaphore` FDs for external consumers.
  - *Why:* Deliberate scope boundary — keeping `pahoehoe` framework-agnostic with `numpy` as its sole dependency while letting cross-API zero-copy bridges evolve independently in `vkinterop`.

## Verification

Conformance suite: `tests/conformance/dlpack/test_dlpack_protocol.py` (`pytest -v tests/conformance/`).

- **Steam Deck RADV + VVL (`pixi run test-vvl`):** `315 passed, 1 skipped` (including `opaque_fd`, `dma_buf`, zero-copy aliasing, 0 FD leaks across 50 dropped capsules, closed-source-device import, and cross-device timeline semaphore ping-pong).
- **Mesa Lavapipe + VVL (`pixi run test-lavapipe`):** `314 passed, 2 skipped` (`OPAQUE_FD` + `kDLVulkan` v1.0 & legacy pass; semaphore ping-pong skipped cleanly due to `sem_opaque=0`).
- **Shared library linkage (`readelf -d build/libpahoe.so`):** `libvulkan.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` only.

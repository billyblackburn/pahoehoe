# DLPack conformance surface

**Status:** CPU-staged exchange is implemented and tested. Zero-copy Vulkan GPU
(`kDLVulkan`, device type `7`) exchange is scaffolded only — `pahoe.dlpack` exposes the API
and native hook names, but it raises loudly until the runtime external-memory path lands.

## What works today

`pahoe.Array` implements the Python DLPack protocol on the host staging path:

- `Array.__dlpack_device__()` → `(1, 0)` (`kDLCPU`, device 0). This is honest: the capsule
  contains CPU memory, not a Vulkan device pointer.
- `Array.__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)` → a
  standard DLPack capsule from a contiguous host copy; `dl_device` other than `(1, 0)`
  raises `BufferError`.
- `pahoe.from_dlpack(x, *, device=None, copy=None)` imports NumPy/PyTorch/JAX host objects
  and `pahoe.Array`s; explicitly rejects unsupported `dl_device`.
- `pahoe.torch_bridge` uses this path (host-staged) to wrap Slang `bwd_diff` ops as
  `torch.autograd.Function`s.

Conformance tests: `tests/conformance/dlpack/test_dlpack_protocol.py`.

## GPU scaffold (`pahoe.dlpack`)

The new module owns the DLPack protocol surface so `array.py` stays focused on array math:

- Constants: `DLPACK_DEVICE_CPU = 1`, `DLPACK_DEVICE_VULKAN = 7`.
- `capabilities(device=None) -> DLPackCapabilities` reports the truth:
  `cpu_staged_export=True`, `vulkan_device_export=False`, `vulkan_external_memory=False`.
- `vulkan_dlpack_supported(device=None) -> bool` (currently `False`).
- `export_vulkan_dlpack(array)` / `import_vulkan_dlpack(capsule, *, device=None)` raise
  `NotImplementedError` with an actionable message while unsupported.
- Reserved native runtime hook names checked by `capabilities()`:
  `pahoe_buf_export_vulkan_dlpack` and `pahoe_buf_import_vulkan_dlpack`.

Do not advertise `kDLVulkan` until the native path is real and tested.

## Roadmap: zero-copy Vulkan DLPack

1. **Native runtime (C11 / `csrc/pahoe_runtime.c`)**
   - Export/import `VkBuffer` backing memory with `VK_KHR_external_memory_fd` +
     `VK_EXT_external_memory_dma_buf` (`DMA_BUF`) or `OPAQUE_FD`, with dedicated
     allocations where drivers require them.
   - External semaphore synchronization (`VK_KHR_external_semaphore_fd`) or explicit
     ownership protocol; document who signals/waits.
   - Add `pahoe_buf_export_vulkan_dlpack` / `pahoe_buf_import_vulkan_dlpack` (or an
     equivalent descriptor API) and expose capability bits per device/driver.
   - **First consumer for `vkshare`:** reuse the standalone `vkshare` bridge for the
     external-memory/semaphore plumbing instead of writing a second path inside
     pahoehoe. vkshare attaches to caller-owned Vulkan handles and never creates a
     `VkDevice`/queue, so pahoehoe keeps device ownership while vkshare handles
     external memory export/import and semaphore FDs.
2. **Python capsule layer (`pahoe/dlpack.py`)**
   - Export a `DLManagedTensorVersioned` capsule reporting `kDLVulkan = 7`, with exact
     shape/strides/dtype, buffer size/offset, lifetime deleter, and stream semantics.
   - Import a `kDLVulkan` capsule into a `pahoe.Array` without host staging; validate
     dtype/device/version and fail loudly on unsupported combinations.
   - Keep the CPU-staged `__dlpack__` fallback for host consumers.
3. **Conformance tests**
   - Device tuple is `(7, 0)` only when external memory is actually exported.
   - Lifetime/refcount: capsule stays valid after source array is dropped until deleter.
   - Sync: producer/consumer ordering via stream/semaphore; no hidden `to_numpy()` copy.
   - Cross-process/device smoke test where a Vulkan-capable consumer exists; otherwise
     round-trip through our own importer plus negative tests for unsupported drivers.
4. **Documentation/claims**
   - Update `capabilities()`, this page, README, and the Array API `dlpack` tests together.

This is the same standards gap described in the r/vulkan post *“Is there a missing
standard contract for Vulkan external memory/semaphores on Linux?”* — Python has DLPack
and Arrow C Data for data handoff; Vulkan external memory/semaphore glue still needs a
portable contract before GPU DLPack can be a clean cross-vendor guarantee.

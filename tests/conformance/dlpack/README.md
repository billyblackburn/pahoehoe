# DLPack conformance

Focused DLPack protocol tests live here:

- [`test_dlpack_protocol.py`](test_dlpack_protocol.py) — CPU-staged default `(1, 0)` capsules,
  zero-copy `kDLVulkan = 7` export/import when supported, v1.0 + legacy capsule lifetimes,
  cross-`Device` round-trips, external buffer/semaphore helpers, exhaustive 12-dtype
  (`kDLInt`/`kDLUInt`/`kDLFloat`/`kDLComplex`) manifest, `stream=` validation,
  `DLPACK_FLAG_BITMASK_READ_ONLY` enforcement, and honest capability/negative gating (`bool_` and
  `float16` rejection, non-contiguous strides, unsupported device types).

## Run

```bash
pytest -v tests/conformance/dlpack/
```

Native GPU paths are capability-gated per device/driver (for example, Lavapipe skips external
semaphore ping-pong when `sem_opaque=0`). See
[`docs/standards/dlpack.md`](../../../docs/standards/dlpack.md) for the full contract, current
limitations, and verification matrix. Standalone cross-API external-memory/semaphore demos
(Vulkan ↔ CUDA, OpenGL/EGL, GBM, Wayland, plus ROCm/HIP and Level Zero scaffolds) live in
[`billyblackburn/vkinterop`](https://github.com/billyblackburn/vkinterop); see
[`docs/vendors.md`](https://github.com/billyblackburn/vkinterop/blob/main/docs/vendors.md) for
handle-type details.

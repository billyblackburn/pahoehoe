# DLPack & zero-copy interop (`pahoe.dlpack` + `vkinterop`)

[Back to integrations](../README.md) · [Standard doc](../../../docs/standards/dlpack.md) · [Conformance tests](../../../tests/conformance/dlpack/)

Share tensors across devices, frameworks, and processes via standard CPU DLPack `(1, 0)`, zero-copy `kDLVulkan` (`vkinterop v0.3.0`), `OPAQUE_FD` / `DMA_BUF`, and `SYNC_FD` fences.

## Quick start (`kDLVulkan` & PyTorch/Slang autograd)

```python
import pahoe
from pahoe import dlpack

dev_a, dev_b = pahoe.Device(0), pahoe.Device(0)
x = pahoe.asarray([1.0, 2.0, 3.0], device=dev_a)

# Zero-copy same-GPU tensor sharing via kDLVulkan capsule
cap = dlpack.export_vulkan_dlpack(x)
y = dlpack.from_vulkan_dlpack(cap, device=dev_b)
```

## Runnable scripts

| Script | What it shows | Notes / optional dep |
| --- | --- | --- |
| [`all_in_one_interop_showcase.py`](all_in_one_interop_showcase.py) | 5-stage Linux showcase: `Array` → `SCM_RIGHTS` IPC → `kDLVulkan` → multi-plane `NV12` `DMA_BUF` → EGL/OpenGL (`uploads=0, downloads=0`) | NumPy only; EGL stage needs `libEGL`/`libGL` |
| [`dlpack_example.py`](dlpack_example.py) | CPU DLPack `(1, 0)` + zero-copy `kDLVulkan` sharing | NumPy only |
| [`torch_slang_autograd_example.py`](torch_slang_autograd_example.py) | `torch.library.custom_op` + `torch.compile(fullgraph=True)` wrapping Slang `[Differentiable]` / `bwd_diff()` | `torch` |
| [`vulkan_compute_to_egl_texture.py`](vulkan_compute_to_egl_texture.py) | Zero-copy Vulkan compute → EGL/OpenGL RGBA8 texture render (`OPAQUE_FD` PBO + `SYNC_FD`) | `libEGL`, `libGL` |
| [`egl_dmabuf_sync_fd_example.py`](egl_dmabuf_sync_fd_example.py) | Bidirectional `pahoe.Array` ↔ EGL/OpenGL SSBO + `SYNC_FD` + `DMA_BUF` export probe | `libEGL`, `libGL` |
| [`cuda_opaque_fd_example.py`](cuda_opaque_fd_example.py) | Zero-copy `pahoe.Array` ↔ CUDA (`CUdeviceptr` / CuPy / PyTorch) via `OPAQUE_FD` + timeline semaphore | NVIDIA driver / optional CUDA |
| [`zero_copy_pipeline_cuda_egl.py`](zero_copy_pipeline_cuda_egl.py) | 4-stage Vulkan compute → CUDA / PyTorch / CuPy → EGL/OpenGL RGBA8 render | NVIDIA driver + `libEGL`/`libGL` |

"""DLPack plugin: standard CPU DLPack + zero-copy kDLVulkan (vkinterop) buffer sharing.

Stepping in for: framework-specific tensor wrappers. Any DLPack consumer (NumPy, CPU
PyTorch tensors, JAX, etc.) interoperates directly through ``__dlpack__`` /
``pahoe.from_dlpack``, while Vulkan-aware processes share GPU buffers directly via
``kDLVulkan`` (``device_type = 7``) and Linux ``OPAQUE_FD`` / ``DMA_BUF`` handles
backed by vendored ``vkinterop``.

Requires no optional dependencies beyond ``numpy`` and a Vulkan 1.2+ loader.

Run:
    python examples/integrations/dlpack/dlpack_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe import dlpack


def main() -> None:
    with pahoe.Device(0) as dev_a:
        # 1. Default CPU-staged DLPack works with any DLPack consumer (e.g. NumPy or torch.from_dlpack).
        src = np.arange(8, dtype=np.float32)
        arr_a = pahoe.from_dlpack(src, device=dev_a)
        np_back = np.from_dlpack(arr_a)
        np.testing.assert_array_equal(np_back, src)

        # 2. Zero-copy kDLVulkan (device_type = 7) across two Vulkan device contexts.
        caps = dlpack.capabilities(dev_a)
        if caps.vulkan_external_memory:
            with pahoe.Device(0) as dev_b:
                shared_a = dlpack.empty_shareable((8,), np.float32, device=dev_a)
                shared_a.buffer.upload(src)
                dev_a.reset_stats()
                dev_b.reset_stats()

                cap = shared_a.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev_a.index), copy=False)
                shared_b = dlpack.import_vulkan_dlpack(cap, device=dev_b)
                assert dev_a.stats().downloads == 0 and dev_b.stats().uploads == 0
                np.testing.assert_array_equal(shared_b.to_numpy(), src)

                # 3. Direct vkinterop FD handoff (useful for cross-process / external runtimes).
                with dlpack.export_external_buffer(shared_a) as ext:
                    imported = dlpack.import_external_buffer(ext, device=dev_b)
                    np.testing.assert_array_equal(imported.to_numpy(), src)
        else:
            print(f"Skipping kDLVulkan section (external memory unavailable on {dev_a.name})")

    print("dlpack_example.py OK")


if __name__ == "__main__":
    main()

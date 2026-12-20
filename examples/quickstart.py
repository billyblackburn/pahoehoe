"""Bridge-first quickstart: keep plain NumPy code; `pahoe` routes it to Vulkan.

Only ``pahoe.asarray`` moves data to the GPU. Everything else is standard NumPy API:
ufuncs (``np.exp``), array functions (``np.cumsum``, ``np.argsort``, ``np.quantile``),
and FFT (``np.fft.rfft2``) dispatch through ``pahoe.Array`` to Slang kernels.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    dev = pahoe.default_device()
    info = dev.info()
    print(f"Device: {info.name} (Vulkan {info.api_version}, subgroup={info.subgroup_size}, {info.memory_mode})")

    rng = np.random.default_rng(0)
    x_np = rng.normal(size=(256, 256)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    # NEP-13 ufunc dispatch
    e_gpu = np.exp(x)
    np.testing.assert_allclose(e_gpu.to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)

    # NEP-18 array-function dispatch: scans, sort/argsort, order statistics
    s_gpu = np.cumsum(x, axis=1)
    np.testing.assert_allclose(s_gpu.to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-4, atol=2e-3)

    idx_gpu = np.argsort(x, axis=1)
    np.testing.assert_array_equal(idx_gpu.to_numpy(), np.argsort(x_np, axis=1, kind="stable"))

    q_gpu = np.quantile(x, [0.25, 0.5, 0.75], axis=1)
    np.testing.assert_allclose(
        q_gpu.to_numpy(), np.quantile(x_np, [0.25, 0.5, 0.75], axis=1), rtol=2e-5, atol=2e-5
    )

    # np.fft bridge (complex64 GPU FFT; compare with CPU NumPy reference)
    X_gpu = np.fft.rfft2(x)
    np.testing.assert_allclose(X_gpu.to_numpy(), np.fft.rfft2(x_np), rtol=1e-3, atol=1e-3)

    print("quickstart.py OK (np.exp, np.cumsum, np.argsort, np.quantile, np.fft.rfft2 on Vulkan)")


if __name__ == "__main__":
    main()

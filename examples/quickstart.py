"""Bridge-first quickstart: keep plain NumPy code; `pahoe` routes it to Vulkan.

Only ``pahoe.asarray`` moves data to the GPU. Everything else is standard NumPy API:
ufuncs (``np.exp``), array functions (``np.cumsum``, ``np.argsort``, ``np.quantile``),
and FFT (``np.fft.rfft2``) dispatch through ``pahoe.Array`` to Slang kernels.

Stepping in for: NumPy's CPU implementations of ``np.exp``, ``np.cumsum``, ``np.argsort``,
``np.quantile``, and ``np.fft.rfft2`` — the call sites remain standard NumPy functions.

Each computed result remains in Vulkan memory; ``.to_numpy()`` is called only to copy a
result back for comparisons against CPU NumPy references.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    # Pick the first available Vulkan device and reuse it for every operation in this script.
    dev = pahoe.default_device()
    info = dev.info()
    print(f"Device: {info.name} (Vulkan {info.api_version}, subgroup={info.subgroup_size}, {info.memory_mode})")

    # Deterministic 256x256 float32 input on the host; upload once into a pahoe.Array.
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=(256, 256)).astype(np.float32)
    x = pahoe.asarray(x_np, device=dev)

    # NEP-13 ufunc dispatch: ``np.exp`` calls ``pahoe.Array.__array_ufunc__`` and runs a Slang kernel.
    # ``.to_numpy()`` copies the result back to host memory only for the assertion against NumPy.
    e_gpu = np.exp(x)
    np.testing.assert_allclose(e_gpu.to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)

    # NEP-18 array-function dispatch: cumsum scans every row (axis=1) in parallel on the GPU.
    # Parallel prefix addition reorders float32 operations slightly, hence the relaxed tolerance.
    s_gpu = np.cumsum(x, axis=1)
    np.testing.assert_allclose(s_gpu.to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-4, atol=2e-3)

    # Row-wise argsort returns int indices and keeps NumPy's stable ordering for equal values.
    idx_gpu = np.argsort(x, axis=1)
    np.testing.assert_array_equal(idx_gpu.to_numpy(), np.argsort(x_np, axis=1, kind="stable"))

    # Three order statistics per row in one GPU call (NumPy default linear interpolation).
    q_gpu = np.quantile(x, [0.25, 0.5, 0.75], axis=1)
    np.testing.assert_allclose(
        q_gpu.to_numpy(), np.quantile(x_np, [0.25, 0.5, 0.75], axis=1), rtol=2e-5, atol=2e-5
    )

    # 2D real FFT -> complex64 half-spectrum on the GPU (half-spectrum because the input is real).
    # Float32 FFT rounding explains the looser 1e-3 tolerance against CPU NumPy.
    X_gpu = np.fft.rfft2(x)
    np.testing.assert_allclose(X_gpu.to_numpy(), np.fft.rfft2(x_np), rtol=1e-3, atol=1e-3)

    print("quickstart.py OK (np.exp, np.cumsum, np.argsort, np.quantile, np.fft.rfft2 on Vulkan)")


if __name__ == "__main__":
    main()

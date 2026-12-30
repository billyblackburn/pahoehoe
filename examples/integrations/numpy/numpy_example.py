"""NumPy plugin: keep using np.* functions on a pahoe.Array backed by Vulkan/Slang.

Only ``pahoe.asarray`` / ``.to_numpy()`` transfer data between host NumPy and Vulkan;
ufuncs (NEP-13) and array functions (NEP-18) dispatch through ``pahoe.Array`` protocols.
CPU NumPy is used below only to build the input and verify returned results.

Stepping in for: the CPU implementations behind ``np.exp``, ``np.cumsum``, ``np.argsort``,
``np.quantile``, and ``np.fft.rfft2``. Call sites stay standard NumPy through the NEP-13 ufunc
and NEP-18 array-function protocols implemented by ``pahoe.Array``.

Run:
    python examples/integrations/numpy/numpy_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    dev = pahoe.default_device()

    # Deterministic 4x4 float32 matrix on the host; upload once to the Vulkan device.
    x_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = pahoe.asarray(x_np, device=dev)

    # NEP-13 ufunc dispatch: np.exp runs elementwise on the GPU; copies the result back to
    # NumPy only for comparison with the CPU reference.
    np.testing.assert_allclose(np.exp(x).to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)

    # NEP-18 array-function dispatch: inclusive prefix sum along each row (axis=1), run as
    # a parallel GPU scan and returned as another pahoe.Array.
    np.testing.assert_allclose(np.cumsum(x, axis=1).to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-5)

    # Stable row-wise argsort returns integer indices matching NumPy's stable tie ordering.
    np.testing.assert_array_equal(
        np.argsort(x, axis=1).to_numpy(), np.argsort(x_np, axis=1, kind="stable")
    )

    # Per-row median (q=0.5) using the default linear interpolation order statistic.
    np.testing.assert_allclose(
        np.quantile(x, 0.5, axis=1).to_numpy(),
        np.quantile(x_np, 0.5, axis=1),
        rtol=2e-5,
        atol=2e-5,
    )

    # 2D real FFT: GPU output is the complex64 half-spectrum (last axis has n//2 + 1 bins).
    # Float32 FFT arithmetic needs the looser 1e-3 tolerance versus CPU NumPy.
    np.testing.assert_allclose(np.fft.rfft2(x).to_numpy(), np.fft.rfft2(x_np), rtol=1e-3, atol=1e-3)
    print("numpy_example.py OK")


if __name__ == "__main__":
    main()

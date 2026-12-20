"""NumPy plugin: keep using np.* functions on a pahoe.Array backed by Vulkan/Slang.

Run:
    python examples/plugins/numpy_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    dev = pahoe.default_device()
    x_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = pahoe.asarray(x_np, device=dev)

    np.testing.assert_allclose(np.exp(x).to_numpy(), np.exp(x_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.cumsum(x, axis=1).to_numpy(), np.cumsum(x_np, axis=1), rtol=1e-5)
    np.testing.assert_array_equal(
        np.argsort(x, axis=1).to_numpy(), np.argsort(x_np, axis=1, kind="stable")
    )
    np.testing.assert_allclose(
        np.quantile(x, 0.5, axis=1).to_numpy(),
        np.quantile(x_np, 0.5, axis=1),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(np.fft.rfft2(x).to_numpy(), np.fft.rfft2(x_np), rtol=1e-3, atol=1e-3)
    print("numpy_example.py OK")


if __name__ == "__main__":
    main()

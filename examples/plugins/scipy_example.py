"""SciPy plugin: standard scipy.optimize.minimize over a GPU-backed objective.

Requires optional SciPy:
    pip install scipy

Run:
    python examples/plugins/scipy_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("scipy_example.py requires SciPy: pip install scipy") from exc

    dev = pahoe.default_device()
    x0 = np.array([3.0, -2.0, 0.5, 1.5], dtype=np.float64)

    # Minimize sum((x - 1)^2) on the GPU. Return (loss, grad) for jac=True.
    def loss_and_grad(x_gpu: pahoe.Array):
        diff = x_gpu - 1.0
        loss = float((diff * diff).sum().to_numpy())
        return loss, diff * 2.0

    obj = pahoe.scipy_objective(loss_and_grad, shape=x0.shape, device=dev)
    res = minimize(obj, x0, method="L-BFGS-B", jac=True)
    np.testing.assert_allclose(res.x, np.ones_like(x0), atol=1e-2)
    print(f"scipy_example.py OK (loss={res.fun:.3e}, evals={obj.n_evals})")


if __name__ == "__main__":
    main()

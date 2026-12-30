"""SciPy plugin: standard scipy.optimize.minimize over a GPU-backed objective.

Stepping in for: the CPU NumPy/autodiff objective and gradient function you would normally
pass to ``scipy.optimize.minimize(fun, x0, method="L-BFGS-B", jac=True)``. SciPy still owns
the optimizer, line search, and stopping criteria; the objective's elementwise math and
reduction run on Vulkan, and ``pahoe.scipy_objective`` adapts the GPU callback to SciPy's
``(loss, grad)`` callable protocol (flat host vector in/out + one-entry evaluation cache).

This toy objective is ``sum((x - 1)**2)`` with minimum 0 at ``x = [1, 1, 1, 1]``.

Requires optional SciPy:
    pip install scipy

Run:
    python examples/integrations/array_api/scipy_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    # Check optional dependency before opening the GPU device.
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("scipy_example.py requires SciPy: pip install scipy") from exc

    dev = pahoe.default_device()
    # Start away from the minimizer at x=1 so L-BFGS-B takes several iterations.
    x0 = np.array([3.0, -2.0, 0.5, 1.5], dtype=np.float64)

    # Objective callback receives the GPU copy that scipy_objective uploads for each trial x.
    def loss_and_grad(x_gpu: pahoe.Array):
        # Elementwise ops and the sum reduction run on Vulkan; only the scalar loss is copied host.
        diff = x_gpu - 1.0
        loss = float((diff * diff).sum().to_numpy())
        # jac=True expects (loss, gradient) from a single call; d/dx sum((x-1)^2) = 2*(x-1).
        return loss, diff * 2.0

    # Adapt the GPU callback to SciPy's flat-vector objective protocol (uploads trial x,
    # downloads loss/gradient, and caches one evaluation for fun/jac probes at the same x).
    obj = pahoe.scipy_objective(loss_and_grad, shape=x0.shape, device=dev)
    res = minimize(obj, x0, method="L-BFGS-B", jac=True)

    # The minimizer is x = ones(4) with loss 0; allow solver/float32 tolerance.
    np.testing.assert_allclose(res.x, np.ones_like(x0), atol=1e-2)
    print(f"scipy_example.py OK (loss={res.fun:.3e}, evals={obj.n_evals})")


if __name__ == "__main__":
    main()

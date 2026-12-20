"""Minimal SciPy drop-in: standard ``scipy.optimize.minimize`` with a Slang ``bwd_diff`` objective.

Requires optional SciPy:
    pip install scipy

Run:
    python examples/scipy_quickstart.py
"""

from __future__ import annotations

import numpy as np
import pahoe

SLANG = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> loss_terms;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grad_x;
struct P { uint n_pairs; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[Differentiable]
float rosen_pair(float a, float b) {
    float t1 = 1.0f - a;
    float t2 = b - a * a;
    return t1 * t1 + 10.0f * t2 * t2;
}

[shader("compute")] [numthreads(64, 1, 1)]
void rosen_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n_pairs) return;
    float a = x[2 * i];
    float b = x[2 * i + 1];
    loss_terms[i] = rosen_pair(a, b);
    var da = diffPair(a);
    var db = diffPair(b);
    bwd_diff(rosen_pair)(da, db, 1.0f);
    grad_x[2 * i] = da.d;
    grad_x[2 * i + 1] = db.d;
}
"""


def main() -> None:
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("This example requires SciPy: pip install scipy") from exc

    dev = pahoe.default_device()
    kernel = pahoe.compile_kernel(SLANG, entry="rosen_bwd", device=dev)

    def loss_and_grad(x_gpu: pahoe.Array):
        n_pairs = x_gpu.size // 2
        loss = pahoe.zeros((n_pairs,), dtype=np.float32, device=dev)
        grad = pahoe.zeros(x_gpu.shape, dtype=np.float32, device=dev)
        kernel(x=x_gpu, loss_terms=loss, grad_x=grad, n_pairs=n_pairs, grid=(n_pairs, 1, 1))
        return float(loss.sum().to_numpy()), grad

    x0 = np.array([-1.2, 1.0, 0.2, -0.5], dtype=np.float64)
    obj = pahoe.scipy_objective(loss_and_grad, shape=x0.shape, device=dev)
    res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 80})

    print(f"SciPy L-BFGS-B converged in {res.nit} iterations / {obj.n_evals} GPU evals: fun={res.fun:.3e}")
    np.testing.assert_allclose(res.x, np.ones_like(x0), atol=2e-2)
    print("scipy_quickstart.py OK")


if __name__ == "__main__":
    main()

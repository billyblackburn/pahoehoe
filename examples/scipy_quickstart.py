"""Minimal SciPy drop-in: standard ``scipy.optimize.minimize`` with a Slang ``bwd_diff`` objective.

Minimizes a 2D Rosenbrock objective written as a Slang ``[Differentiable]`` function, using
Slang's ``bwd_diff()`` to produce gradients on Vulkan. SciPy keeps ownership of the L-BFGS-B
optimization loop and sees a normal ``(loss, grad)`` jac=True objective via
``pahoe.scipy_objective``. Four scalar variables form two independent Rosenbrock pairs
with the global minimum at (1, 1).

Stepping in for: the objective-and-gradient function you would normally pass to
``scipy.optimize.minimize(fun, x0, jac=True)`` (for example a NumPy or autodiff implementation).
SciPy keeps ownership of L-BFGS-B, line search, and convergence; ``pahoe.scipy_objective`` is
only the adapter between SciPy's flat host vector and the GPU callback below.

Requires optional SciPy:
    pip install scipy

Run:
    python examples/scipy_quickstart.py
"""

from __future__ import annotations

import numpy as np
import pahoe

SLANG = r"""
// One pair of Rosenbrock coordinates per input pair: x = [a0, b0, a1, b1, ...].
[[vk::binding(0, 0)]] StructuredBuffer<float> x;              // packed input coordinates
[[vk::binding(1, 0)]] RWStructuredBuffer<float> loss_terms;   // per-pair loss values
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grad_x;       // d(total loss)/dx, x's layout
struct P { uint n_pairs; };                                   // push constant: pair count
[[vk::push_constant]] ConstantBuffer<P> pc;

// Scalar Rosenbrock function; its minimum is 0 at (a, b) = (1, 1).
// [Differentiable] lets Slang synthesize derivative code for diffPair() / bwd_diff().
[Differentiable]
float rosen_pair(float a, float b) {
    float t1 = 1.0f - a;
    float t2 = b - a * a;
    return t1 * t1 + 10.0f * t2 * t2;
}

// One invocation computes both the primal loss and reverse-mode gradient for one pair.
[shader("compute")] [numthreads(64, 1, 1)]
void rosen_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n_pairs) return;  // tail guard: ignore over-launched threads

    float a = x[2 * i];
    float b = x[2 * i + 1];
    loss_terms[i] = rosen_pair(a, b);  // primal objective value for this pair

    // Wrap pair coordinates as differentiable variables, seed dL/dL = 1.0, and backprop
    // to obtain dL/da and dL/db for the pair.
    var da = diffPair(a);
    var db = diffPair(b);
    bwd_diff(rosen_pair)(da, db, 1.0f);
    grad_x[2 * i] = da.d;
    grad_x[2 * i + 1] = db.d;
}
"""


def main() -> None:
    # SciPy is optional; fail early with an actionable install command.
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise SystemExit("scipy_quickstart.py requires SciPy: pip install scipy") from exc

    dev = pahoe.default_device()
    # Compile the Slang module once; the returned Kernel reflects bindings and push fields.
    kernel = pahoe.compile_kernel(SLANG, entry="rosen_bwd", device=dev)

    # Callback receives the GPU copy of SciPy's current trial vector and returns
    # (loss as a Python float, gradient as a GPU Array).
    def loss_and_grad(x_gpu: pahoe.Array):
        n_pairs = x_gpu.size // 2
        # Allocate per-pair losses and a full-size gradient buffer in Vulkan memory.
        loss = pahoe.zeros((n_pairs,), dtype=np.float32, device=dev)
        grad = pahoe.zeros(x_gpu.shape, dtype=np.float32, device=dev)
        # Keyword arguments match reflected Slang names; n_pairs is the push-constant field.
        # grid=(n_pairs, 1, 1) launches one 64-thread group per pair (more than needed); the
        # shader tail guard ignores threads whose global index is >= n_pairs.
        kernel(x=x_gpu, loss_terms=loss, grad_x=grad, n_pairs=n_pairs, grid=(n_pairs, 1, 1))
        # Sum the pair losses on the GPU and copy only the scalar result to the host.
        return float(loss.sum().to_numpy()), grad

    # Start away from the minimizer to exercise several L-BFGS-B iterations.
    x0 = np.array([-1.2, 1.0, 0.2, -0.5], dtype=np.float64)
    # Adapt the GPU callback to SciPy's jac=True protocol: flat host x in, flat host
    # (loss, grad) out, plus a one-entry cache so fun/jac probes at the same x share a dispatch.
    obj = pahoe.scipy_objective(loss_and_grad, shape=x0.shape, device=dev)
    res = minimize(obj, x0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 80})

    # Both Rosenbrock pairs should converge to (a, b) = (1, 1) within solver/float32 tolerance.
    print(f"SciPy L-BFGS-B converged in {res.nit} iterations / {obj.n_evals} GPU evals: fun={res.fun:.3e}")
    np.testing.assert_allclose(res.x, np.ones_like(x0), atol=2e-2)
    print("scipy_quickstart.py OK")


if __name__ == "__main__":
    main()

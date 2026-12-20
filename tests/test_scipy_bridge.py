"""Tests for zero-dependency `pahoe.scipy_objective` & `pahoe.minimize_slang` bridge."""

from __future__ import annotations

import importlib.util

import numpy as np
import pahoe
import pytest

SLANG_ROSENBROCK_BWD = """
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> loss_terms;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grad_x;
struct P { uint n_pairs; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[Differentiable]
float rosen_pair(float a, float b) {
    float t1 = 1.0 - a;
    float t2 = b - a * a;
    return t1 * t1 + 10.0 * t2 * t2;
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
    bwd_diff(rosen_pair)(da, db, 1.0);
    grad_x[2 * i] = da.d;
    grad_x[2 * i + 1] = db.d;
}
"""


@pytest.mark.vulkan
def test_scipy_objective_bwd_diff_cache_and_grad_check():
    dev = pahoe.default_device()
    kern = pahoe.compile_kernel(SLANG_ROSENBROCK_BWD, entry="rosen_bwd", device=dev)

    def rosen_loss_and_grad(x_gpu: pahoe.Array):
        n_pairs = x_gpu.size // 2
        loss_terms = pahoe.zeros((n_pairs,), dtype=np.float32, device=dev)
        grad_x = pahoe.zeros(x_gpu.shape, dtype=np.float32, device=dev)
        kern(x=x_gpu, loss_terms=loss_terms, grad_x=grad_x, n_pairs=n_pairs, grid=(n_pairs, 1, 1))
        return float(loss_terms.to_numpy().sum()), grad_x

    x0 = np.array([[-1.2, 1.0], [0.2, -0.5], [-0.4, 0.8]], dtype=np.float64)
    obj = pahoe.scipy_objective(rosen_loss_and_grad, shape=x0.shape, device=dev)

    # Direct (loss, grad) call for minimize(..., jac=True)
    loss0, grad0 = obj(x0.ravel())
    assert isinstance(loss0, float)
    assert grad0.dtype == np.float64
    assert grad0.flags["C_CONTIGUOUS"]
    assert grad0.shape == (x0.size,)
    assert obj.n_evals == 1

    # 1-entry cache: fun(x) + jac(x) at the same point must NOT re-dispatch GPU
    assert obj.fun(x0.ravel()) == pytest.approx(loss0)
    np.testing.assert_array_equal(obj.jac(x0.ravel()), grad0)
    assert obj.n_evals == 1

    # Built-in central finite-difference gradient verifier (zero SciPy required)
    chk = obj.check_grad(x0.ravel(), eps=1e-3)
    assert chk["checked_dims"] == x0.size
    assert chk["max_rel_err"] < 5e-3, f"Grad mismatch: {chk}"

    # Verify reset_stats clears history & cache
    obj.reset_stats()
    assert obj.n_evals == 0
    assert obj.loss_history == []
    assert obj.best_x is None


@pytest.mark.vulkan
def test_scipy_objective_convergence_and_optional_scipy():
    dev = pahoe.default_device()
    kern = pahoe.compile_kernel(SLANG_ROSENBROCK_BWD, entry="rosen_bwd", device=dev)

    def rosen_loss_and_grad(x_gpu: pahoe.Array):
        n_pairs = x_gpu.size // 2
        loss_terms = pahoe.zeros((n_pairs,), dtype=np.float32, device=dev)
        grad_x = pahoe.zeros(x_gpu.shape, dtype=np.float32, device=dev)
        kern(x=x_gpu, loss_terms=loss_terms, grad_x=grad_x, n_pairs=n_pairs, grid=(n_pairs, 1, 1))
        return float(loss_terms.to_numpy().sum()), grad_x

    x0 = np.array([-0.8, 1.2, 0.3, -0.4], dtype=np.float64)
    if importlib.util.find_spec("scipy") is not None:
        res = pahoe.minimize_slang(rosen_loss_and_grad, x0, method="L-BFGS-B", options={"maxiter": 80}, device=dev)
        assert res.fun < 1e-4
        np.testing.assert_allclose(res.x_shaped, np.ones_like(x0), atol=2e-2)
        assert res.objective.n_evals > 0
    else:
        with pytest.raises(ImportError, match="pip install scipy"):
            pahoe.minimize_slang(rosen_loss_and_grad, x0, device=dev)

        # Verify the (loss, grad) protocol directly with a minimal NumPy BFGS loop
        obj = pahoe.scipy_objective(rosen_loss_and_grad, shape=x0.shape, device=dev)
        x = x0.copy()
        f, g = obj(x)
        h_inv = np.eye(x.size, dtype=np.float64)
        for _ in range(40):
            p = -h_inv @ g
            alpha = 1.0
            while alpha > 1e-5:
                f_new, g_new = obj(x + alpha * p)
                if f_new <= f + 1e-4 * alpha * float(g @ p):
                    break
                alpha *= 0.5
            s = alpha * p
            y = g_new - g
            sy = float(s @ y)
            x, f, g = x + s, f_new, g_new
            if sy > 1e-12:
                rho = 1.0 / sy
                i_mat = np.eye(x.size)
                h_inv = (i_mat - rho * np.outer(s, y)) @ h_inv @ (i_mat - rho * np.outer(y, s)) + rho * np.outer(s, s)
            if f < 1e-6:
                break
        assert f < 1e-4
        np.testing.assert_allclose(x, np.ones_like(x0), atol=2e-2)
        assert obj.best_loss == pytest.approx(f)


@pytest.mark.vulkan
def test_scipy_objective_validation_errors():
    dev = pahoe.default_device()

    bad_nan = pahoe.scipy_objective(lambda x: (float("nan"), np.zeros(x.size, np.float32)), shape=(4,), device=dev)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        bad_nan(np.ones(4, np.float64))

    bad_grad = pahoe.scipy_objective(lambda x: (1.0, np.zeros(2, np.float32)), shape=(4,), device=dev)
    with pytest.raises(ValueError, match="Gradient size"):
        bad_grad(np.ones(4, np.float64))

    bad_ret = pahoe.scipy_objective(lambda x: 1.0, shape=(4,), device=dev)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError, match="2-tuple"):
        bad_ret(np.ones(4, np.float64))

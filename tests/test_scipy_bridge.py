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


SLANG_POISSON_2D = """
[[vk::binding(0, 0)]] StructuredBuffer<float> u;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint w; uint h; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")] [numthreads(16, 16, 1)]
void poisson_matvec(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.w || y >= pc.h) return;
    uint idx = y * pc.w + x;
    float c = 4.0 * u[idx];
    if (x > 0) c -= u[idx - 1];
    if (x + 1 < pc.w) c -= u[idx + 1];
    if (y > 0) c -= u[idx - pc.w];
    if (y + 1 < pc.h) c -= u[idx + pc.w];
    out[idx] = c;
}
"""


@pytest.mark.vulkan
def test_linear_operator_poisson_cg_and_stats():
    dev = pahoe.default_device()
    kern = pahoe.compile_kernel(SLANG_POISSON_2D, entry="poisson_matvec", device=dev)
    H, W = 16, 16
    N = H * W

    def poisson_mv(v_gpu: pahoe.Array) -> pahoe.Array:
        out = pahoe.zeros((H, W), dtype=np.float32, device=dev)
        kern(u=v_gpu, out=out, w=W, h=H, grid=(W, H, 1))
        return out

    op = pahoe.linear_operator(poisson_mv, shape=(N, N), grid_shape=(H, W), symmetric=True, device=dev)
    rng = np.random.default_rng(7)
    v = rng.standard_normal(N)
    mv = op.matvec(v)
    rmv = op.rmatvec(v)
    np.testing.assert_allclose(rmv, mv, atol=1e-6)
    np.testing.assert_allclose(op @ v, mv, atol=1e-6)

    V = rng.standard_normal((N, 3))
    M = op.matmat(V)
    assert M.shape == (N, 3)
    for j in range(3):
        np.testing.assert_allclose(M[:, j], op @ V[:, j], atol=1e-6)

    assert op.n_matvecs >= 5
    assert op.n_rmatvecs == 1
    assert op.total_ms >= 0.0
    op.reset_stats()
    assert op.n_matvecs == 0
    assert op.n_rmatvecs == 0

    # Manufactured exact solution: first Dirichlet eigenmode of 2D 5-point Laplacian
    yy, xx = np.mgrid[0:H, 0:W]
    u_true = (np.sin(np.pi * (xx + 1) / (W + 1)) * np.sin(np.pi * (yy + 1) / (H + 1))).reshape(-1)
    eig_true = 4.0 - 2.0 * np.cos(np.pi / (W + 1)) - 2.0 * np.cos(np.pi / (H + 1))
    b = op @ u_true

    if importlib.util.find_spec("scipy") is not None:
        from scipy.sparse.linalg import LinearOperator, cg, eigsh

        assert isinstance(op, LinearOperator)
        u_sol, info = cg(op, b, rtol=1e-4)
        assert info == 0
        np.testing.assert_allclose(u_sol, u_true, atol=2e-3)

        vals, _ = eigsh(op, k=1, which="SM", tol=1e-4)
        assert abs(float(vals[0]) - eig_true) < 5e-3
    else:
        # Minimal NumPy CG verifying zero-dep protocol compatibility
        u_sol = np.zeros(N, dtype=np.float64)
        r = b - (op @ u_sol)
        p = r.copy()
        rs_old = float(r @ r)
        for _ in range(100):
            Ap = op @ p
            alpha = rs_old / float(p @ Ap)
            u_sol = u_sol + alpha * p
            r = r - alpha * Ap
            rs_new = float(r @ r)
            if np.sqrt(rs_new) < 1e-4 * np.linalg.norm(b):
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        np.testing.assert_allclose(u_sol, u_true, atol=2e-3)


@pytest.mark.vulkan
def test_linear_operator_validation_errors():
    dev = pahoe.default_device()
    ident = lambda x: x  # noqa: E731

    with pytest.raises(ValueError, match="2-tuple"):
        pahoe.linear_operator(ident, shape=(4,), device=dev)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="grid_shape"):
        pahoe.linear_operator(ident, shape=(6, 6), grid_shape=(2, 2), device=dev)

    with pytest.raises(ValueError, match="square shape"):
        pahoe.linear_operator(ident, shape=(4, 6), symmetric=True, device=dev)

    op = pahoe.linear_operator(ident, shape=(4, 4), device=dev, as_scipy=False)
    with pytest.raises(NotImplementedError, match="rmatvec"):
        op.rmatvec(np.ones(4))

    with pytest.raises(ValueError, match="Vector size"):
        op.matvec(np.ones(3))


SLANG_HEAT_2D = """
[[vk::binding(0, 0)]] StructuredBuffer<float> u;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dudt;
struct P { uint w; uint h; float alpha; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")] [numthreads(16, 16, 1)]
void heat_rhs(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.w || y >= pc.h) return;
    uint idx = y * pc.w + x;
    float lap = -4.0 * u[idx];
    if (x > 0) lap += u[idx - 1];
    if (x + 1 < pc.w) lap += u[idx + 1];
    if (y > 0) lap += u[idx - pc.w];
    if (y + 1 < pc.h) lap += u[idx + pc.w];
    dudt[idx] = pc.alpha * lap;
}
"""


@pytest.mark.vulkan
def test_ode_rhs_heat_pde_and_optional_scipy():
    dev = pahoe.default_device()
    kern = pahoe.compile_kernel(SLANG_HEAT_2D, entry="heat_rhs", device=dev)
    H, W = 16, 16
    alpha = 1.0
    t_end = 2.0

    yy, xx = np.mgrid[0:H, 0:W]
    u0 = np.sin(np.pi * (xx + 1) / (W + 1)) * np.sin(np.pi * (yy + 1) / (H + 1))
    eig = 4.0 - 2.0 * np.cos(np.pi / (W + 1)) - 2.0 * np.cos(np.pi / (H + 1))
    u_exact = np.exp(-alpha * eig * t_end) * u0

    def heat_rhs(t: float, y_gpu: pahoe.Array) -> pahoe.Array:
        _ = t
        out = pahoe.zeros((H, W), dtype=np.float32, device=dev)
        kern(u=y_gpu, dudt=out, w=W, h=H, alpha=alpha, grid=(W, H, 1))
        return out

    rhs = pahoe.ode_rhs(heat_rhs, shape=(H, W), device=dev)
    dy0 = rhs(0.0, u0.ravel())
    assert dy0.dtype == np.float64
    assert dy0.flags["C_CONTIGUOUS"]
    assert dy0.shape == (H * W,)
    np.testing.assert_allclose(dy0, -alpha * eig * u0.ravel(), atol=1e-4)
    assert rhs.n_evals == 1
    assert rhs.last_t == 0.0
    rhs.reset_stats()
    assert rhs.n_evals == 0
    assert rhs.last_t is None

    if importlib.util.find_spec("scipy") is not None:
        res = pahoe.solve_ivp_slang(
            heat_rhs,
            (0.0, t_end),
            u0,
            method="RK45",
            rtol=1e-4,
            atol=1e-6,
            device=dev,
        )
        assert res.success
        assert res.y_shaped.shape == (H, W, len(res.t))
        assert res.rhs.n_evals > 0
        np.testing.assert_allclose(res.y_shaped[:, :, -1], u_exact, atol=2e-3)
    else:
        with pytest.raises(ImportError, match="pip install scipy"):
            pahoe.solve_ivp_slang(heat_rhs, (0.0, t_end), u0, device=dev)

        # Classical RK4 verifying zero-dep protocol compatibility
        u = u0.ravel().astype(np.float64)
        n_steps = 40
        dt = t_end / n_steps
        t = 0.0
        for _ in range(n_steps):
            k1 = rhs(t, u)
            k2 = rhs(t + 0.5 * dt, u + 0.5 * dt * k1)
            k3 = rhs(t + 0.5 * dt, u + 0.5 * dt * k2)
            k4 = rhs(t + dt, u + dt * k3)
            u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += dt
        np.testing.assert_allclose(u, u_exact.ravel(), atol=2e-3)


@pytest.mark.vulkan
def test_ode_rhs_validation_errors():
    dev = pahoe.default_device()

    rhs_ok = pahoe.ode_rhs(lambda t, y: y, shape=(4,), device=dev)
    with pytest.raises(ValueError, match="State size"):
        rhs_ok(0.0, np.ones(3, np.float64))

    rhs_bad_out = pahoe.ode_rhs(lambda t, y: np.zeros(2, np.float32), shape=(4,), device=dev)
    with pytest.raises(ValueError, match="RHS output size"):
        rhs_bad_out(0.0, np.ones(4, np.float64))

    rhs_nan = pahoe.ode_rhs(lambda t, y: np.full(y.size, np.nan, np.float32), shape=(4,), device=dev)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        rhs_nan(0.0, np.ones(4, np.float64))


SLANG_EXP_DECAY_FWD_DIFF = """
[[vk::binding(0, 0)]] StructuredBuffer<float> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> ts;
[[vk::binding(2, 0)]] StructuredBuffer<float> ys;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> residuals;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> jac;
struct P { uint m; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[Differentiable]
float exp_residual(float A, float k, float c, no_diff float t, no_diff float y) {
    return (A * exp(-k * t) + c) - y;
}

[shader("compute")] [numthreads(64, 1, 1)]
void exp_res_and_jac(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.m) return;
    float A = params[0];
    float k = params[1];
    float c = params[2];
    float t = ts[i];
    float y = ys[i];
    residuals[i] = exp_residual(A, k, c, t, y);
    jac[3 * i + 0] = fwd_diff(exp_residual)(diffPair(A, 1.0), diffPair(k, 0.0), diffPair(c, 0.0), t, y).d;
    jac[3 * i + 1] = fwd_diff(exp_residual)(diffPair(A, 0.0), diffPair(k, 1.0), diffPair(c, 0.0), t, y).d;
    jac[3 * i + 2] = fwd_diff(exp_residual)(diffPair(A, 0.0), diffPair(k, 0.0), diffPair(c, 1.0), t, y).d;
}
"""


@pytest.mark.vulkan
def test_scipy_residuals_exp_fit_and_optional_scipy():
    dev = pahoe.default_device()
    kern = pahoe.compile_kernel(SLANG_EXP_DECAY_FWD_DIFF, entry="exp_res_and_jac", device=dev)
    m = 64
    ts_np = np.linspace(0.0, 3.0, m, dtype=np.float32)
    true_params = np.array([2.5, 1.2, 0.4], dtype=np.float64)
    ys_np = (true_params[0] * np.exp(-true_params[1] * ts_np) + true_params[2]).astype(np.float32)
    ts_gpu = pahoe.asarray(ts_np, device=dev)
    ys_gpu = pahoe.asarray(ys_np, device=dev)

    def exp_res_and_jac(p_gpu: pahoe.Array):
        r_gpu = pahoe.zeros((m,), dtype=np.float32, device=dev)
        j_gpu = pahoe.zeros((m, 3), dtype=np.float32, device=dev)
        kern(params=p_gpu, ts=ts_gpu, ys=ys_gpu, residuals=r_gpu, jac=j_gpu, m=m, grid=(m, 1, 1))
        return r_gpu, j_gpu

    x0 = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    obj = pahoe.scipy_residuals(exp_res_and_jac, shape=x0.shape, device=dev)

    r0 = obj.fun(x0)
    j0 = obj.jac(x0)
    assert r0.dtype == np.float64 and r0.flags["C_CONTIGUOUS"] and r0.shape == (m,)
    assert j0.dtype == np.float64 and j0.flags["C_CONTIGUOUS"] and j0.shape == (m, 3)
    assert obj.n_evals == 1

    chk = obj.check_jac(x0, eps=1e-3)
    assert chk["checked_dims"] == 3
    assert chk["max_rel_err"] < 5e-3, f"Jacobian mismatch: {chk}"
    obj.reset_stats()
    assert obj.n_evals == 0
    assert obj.cost_history == []
    assert obj.best_x is None

    if importlib.util.find_spec("scipy") is not None:
        res = pahoe.least_squares_slang(
            exp_res_and_jac,
            x0,
            method="trf",
            bounds=([0.0, 0.0, -5.0], [10.0, 10.0, 5.0]),
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5,
            device=dev,
        )
        assert res.success
        assert res.cost < 1e-6
        assert res.residuals.n_evals > 0
        np.testing.assert_allclose(res.x_shaped, true_params, atol=2e-3)
    else:
        with pytest.raises(ImportError, match="pip install scipy"):
            pahoe.least_squares_slang(exp_res_and_jac, x0, device=dev)

        # Minimal Levenberg-Marquardt loop verifying zero-dep protocol compatibility
        x = x0.copy()
        lam = 1e-2
        r, j = obj(x)
        cost = 0.5 * float(np.dot(r, r))
        for _ in range(40):
            jtj = j.T @ j
            step = np.linalg.solve(jtj + lam * np.eye(x.size), -(j.T @ r))
            x_cand = x + step
            r_cand, j_cand = obj(x_cand)
            cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
            if cost_cand < cost:
                x, r, j, cost = x_cand, r_cand, j_cand, cost_cand
                lam = max(lam * 0.3, 1e-9)
                if np.linalg.norm(step) < 1e-6:
                    break
            else:
                lam *= 5.0
        assert cost < 1e-6
        np.testing.assert_allclose(x, true_params, atol=2e-3)


@pytest.mark.vulkan
def test_scipy_residuals_validation_errors():
    dev = pahoe.default_device()

    bad_ret = pahoe.scipy_residuals(lambda x: np.zeros(4, np.float32), shape=(3,), device=dev)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError, match="2-tuple"):
        bad_ret(np.ones(3, np.float64))

    bad_jac = pahoe.scipy_residuals(
        lambda x: (np.zeros(4, np.float32), np.zeros((4, 2), np.float32)),
        shape=(3,),
        device=dev,
    )
    with pytest.raises(ValueError, match="Jacobian shape"):
        bad_jac(np.ones(3, np.float64))

    with pytest.raises(ValueError, match="Input size"):
        bad_jac(np.ones(2, np.float64))

    bad_nan = pahoe.scipy_residuals(
        lambda x: (np.full(4, np.nan, np.float32), np.zeros((4, 3), np.float32)),
        shape=(3,),
        device=dev,
    )
    with pytest.raises(FloatingPointError, match="Non-finite"):
        bad_nan(np.ones(3, np.float64))

"""Tests for repo-only zero-dependency GPU estimators (pahoe_workloads.sklearn)."""

from __future__ import annotations

import itertools
import subprocess
import sys

import numpy as np
import pahoe
import pytest

psk = pytest.importorskip("pahoe_workloads.sklearn")


def _has_f64(device) -> bool:
    return bool(device.info().has_float64)


def _best_perm_accuracy(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    best = 0.0
    for perm in itertools.permutations(range(k)):
        mapped = np.array([perm[int(c)] for c in y_pred])
        best = max(best, float(np.mean(mapped == y_true)))
    return best


def _r2_np(y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    yt = y_true[:, None] if y_true.ndim == 1 else y_true
    yp = y_pred[:, None] if y_pred.ndim == 1 else y_pred
    if sample_weight is None:
        ss_res = np.sum((yt - yp) ** 2, axis=0)
        ss_tot = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2, axis=0)
    else:
        w = sample_weight[:, None]
        mu = np.sum(w * yt, axis=0, keepdims=True) / np.sum(w)
        ss_res = np.sum(w * (yt - yp) ** 2, axis=0)
        ss_tot = np.sum(w * (yt - mu) ** 2, axis=0)
    return float(np.mean(1.0 - ss_res / ss_tot))


# ---------------------------------------------------------------------------
# Lazy import, params protocol & re-exports
# ---------------------------------------------------------------------------


def test_lazy_import_and_zero_deps():
    code = (
        "import sys, pahoe; "
        "assert 'sklearn' not in sys.modules; "
        "assert 'pahoe_workloads.sklearn' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "import pahoe_workloads.sklearn as s; "
        "assert 'sklearn' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "ok"


def test_get_set_params_and_reexports():
    for name in ("KMeans", "NearestNeighbors", "pairwise_distances", "pairwise_distances_argmin_min"):
        assert hasattr(psk, name)

    est = psk.PCA(n_components=3, whiten=True, svd_solver="full")
    params = est.get_params()
    assert params["n_components"] == 3
    assert params["whiten"] is True
    assert params["svd_solver"] == "full"
    est.set_params(n_components=5, whiten=False)
    assert est.n_components == 5
    assert est.whiten is False
    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(nonexistent=123)

    for cls in (
        psk.StandardScaler,
        psk.PCA,
        psk.TruncatedSVD,
        psk.LinearRegression,
        psk.Ridge,
        psk.LogisticRegression,
        psk.GaussianMixture,
        psk.DBSCAN,
    ):
        obj = cls()
        p = obj.get_params()
        assert isinstance(p, dict)


def test_unfitted_and_invalid_hyperparams():
    X = np.ones((5, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.StandardScaler().transform(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.PCA().transform(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.TruncatedSVD().transform(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.LinearRegression().predict(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.Ridge().predict(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.LogisticRegression().predict(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        psk.GaussianMixture().predict(X)

    with pytest.raises(ValueError, match="svd_solver"):
        psk.PCA(svd_solver="bogus").fit(X)
    with pytest.raises(ValueError, match="randomized"):
        psk.PCA(n_components=0.95, svd_solver="randomized").fit(X)
    with pytest.raises(ValueError, match="alpha"):
        psk.Ridge(alpha=-1.0).fit(X, np.ones(5, dtype=np.float32))
    with pytest.raises(ValueError, match="C must"):
        psk.LogisticRegression(C=0.0).fit(X, np.array([0, 1, 0, 1, 0]))
    with pytest.raises(ValueError, match="at least 2 classes"):
        psk.LogisticRegression().fit(X, np.zeros(5, dtype=np.int32))
    with pytest.raises(ValueError, match="covariance_type"):
        psk.GaussianMixture(covariance_type="bad").fit(X)
    with pytest.raises(ValueError, match="eps"):
        psk.DBSCAN(eps=-0.1).fit(X)
    with pytest.raises(NotImplementedError, match="positive=True"):
        psk.LinearRegression(positive=True).fit(X, np.ones(5, dtype=np.float32))


# ---------------------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_standard_scaler(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(0)
    X = rng.normal(loc=[5.0, -3.0, 0.0, 10.0], scale=[2.0, 0.5, 1.0, 4.0], size=(64, 4)).astype(dtype)
    X[:, 2] = 7.0  # constant column

    tol = 1e-11 if dtype == np.float64 else 1e-5
    scaler = psk.StandardScaler(device=device)
    Z = scaler.fit_transform(X)
    assert isinstance(Z, np.ndarray)
    expected_mean = X.mean(axis=0)
    expected_var = X.var(axis=0)
    expected_scale = np.where(np.sqrt(expected_var) == 0.0, 1.0, np.sqrt(expected_var))
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=tol, atol=tol)
    np.testing.assert_allclose(scaler.var_, expected_var, rtol=tol, atol=tol)
    np.testing.assert_allclose(scaler.scale_, expected_scale, rtol=tol, atol=tol)
    np.testing.assert_allclose(Z, (X - expected_mean) / expected_scale, rtol=tol, atol=tol)
    np.testing.assert_allclose(scaler.inverse_transform(Z), X, rtol=tol, atol=tol)

    # with_mean=False / with_std=False
    s_nomean = psk.StandardScaler(with_mean=False, device=device).fit(X)
    assert s_nomean.mean_ is None
    np.testing.assert_allclose(s_nomean.transform(X), X / expected_scale, rtol=tol, atol=tol)

    s_nostd = psk.StandardScaler(with_std=False, device=device).fit(X)
    assert s_nostd.scale_ is None
    np.testing.assert_allclose(s_nostd.transform(X), X - expected_mean, rtol=tol, atol=tol)

    # GPU residency
    X_gpu = pahoe.asarray(X, dtype=dtype, device=device)
    device.reset_stats()
    Z_gpu = scaler.transform(X_gpu)
    stats = device.stats()
    assert isinstance(Z_gpu, pahoe.Array)
    assert stats.uploads == 0
    assert stats.downloads == 0
    np.testing.assert_allclose(Z_gpu.to_numpy(), Z, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# PCA & TruncatedSVD
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(50, 8), (12, 30)])
def test_pca_solvers_and_options(device, dtype, shape):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(1)
    N, D = shape
    A = rng.normal(size=(N, 5)).astype(dtype)
    B = rng.normal(size=(5, D)).astype(dtype)
    X = (A @ B + 0.05 * rng.normal(size=(N, D))).astype(dtype)
    Xc = X - X.mean(axis=0)
    _, s_ref, vt_ref = np.linalg.svd(Xc, full_matrices=False)
    ev_ref = (s_ref**2) / max(N - 1, 1)
    evr_ref = ev_ref / ev_ref.sum()

    tol = 1e-10 if dtype == np.float64 else 2e-4
    pca_full = psk.PCA(n_components=4, svd_solver="full", device=device).fit(X)
    np.testing.assert_allclose(pca_full.singular_values_, s_ref[:4], rtol=tol, atol=tol)
    np.testing.assert_allclose(pca_full.explained_variance_, ev_ref[:4], rtol=tol, atol=tol)
    np.testing.assert_allclose(pca_full.explained_variance_ratio_, evr_ref[:4], rtol=tol, atol=tol)
    # Deterministic sign convention matches sklearn u_based_decision=False
    vt_signed = vt_ref[:4].copy()
    for i in range(4):
        if vt_signed[i, np.argmax(np.abs(vt_signed[i]))] < 0:
            vt_signed[i] *= -1
    np.testing.assert_allclose(pca_full.components_, vt_signed, rtol=tol, atol=tol)

    # covariance_eigh agrees with full
    pca_eigh = psk.PCA(n_components=4, svd_solver="covariance_eigh", device=device).fit(X)
    np.testing.assert_allclose(pca_eigh.explained_variance_ratio_, pca_full.explained_variance_ratio_, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(pca_eigh.singular_values_, pca_full.singular_values_, rtol=5e-3, atol=5e-3)

    # randomized agrees with full
    pca_rand = psk.PCA(n_components=4, svd_solver="randomized", random_state=7, device=device).fit(X)
    np.testing.assert_allclose(pca_rand.singular_values_, s_ref[:4], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(pca_rand.explained_variance_ratio_, evr_ref[:4], rtol=1e-2, atol=1e-2)

    # auto solver & float variance threshold
    pca_var = psk.PCA(n_components=0.95, svd_solver="auto", device=device).fit(X)
    k_expected = int(np.searchsorted(np.cumsum(evr_ref), 0.95, side="right") + 1)
    assert pca_var.n_components_ == k_expected
    assert pca_var.explained_variance_ratio_.sum() >= 0.95 - 1e-6

    # Full reconstruction & get_covariance
    pca_all = psk.PCA(n_components=None, svd_solver="full", device=device).fit(X)
    Z = pca_all.transform(X)
    np.testing.assert_allclose(pca_all.inverse_transform(Z), X, rtol=tol * 10, atol=tol * 10)
    cov_est = pca_all.get_covariance()
    cov_ref = np.cov(X, rowvar=False)
    np.testing.assert_allclose(cov_est, cov_ref, rtol=tol * 20, atol=tol * 20)

    # whiten=True -> unit covariance in transformed space
    pca_w = psk.PCA(n_components=4, whiten=True, svd_solver="full", device=device).fit(X)
    Zw = pca_w.transform(X)
    cov_z = np.cov(Zw, rowvar=False)
    np.testing.assert_allclose(cov_z, np.eye(4), atol=1e-4 if dtype == np.float32 else 1e-10)
    # inverse_transform undoes whitening
    rec_w = pca_w.inverse_transform(Zw)
    rec_nw = pca_full.inverse_transform(pca_full.transform(X))
    np.testing.assert_allclose(rec_w, rec_nw, rtol=tol * 10, atol=tol * 10)


@pytest.mark.vulkan
@pytest.mark.parametrize("algorithm", ["exact", "randomized"])
def test_truncated_svd(device, algorithm):
    rng = np.random.default_rng(2)
    X = (rng.normal(size=(40, 12)) + 3.0).astype(np.float32)  # deliberately uncentered
    u_ref, s_ref, vt_ref = np.linalg.svd(X, full_matrices=False)
    k = 4

    svd = psk.TruncatedSVD(n_components=k, algorithm=algorithm, n_iter=6, random_state=42, device=device)
    X_gpu = pahoe.asarray(X, device=device)
    Z_gpu = svd.fit_transform(X_gpu)
    assert isinstance(Z_gpu, pahoe.Array)
    Z = Z_gpu.to_numpy()

    rtol = 1e-4 if algorithm == "exact" else 1e-2
    np.testing.assert_allclose(svd.singular_values_, s_ref[:k], rtol=rtol, atol=rtol)
    rec_gpu = svd.inverse_transform(Z_gpu)
    assert isinstance(rec_gpu, pahoe.Array)
    rec_ref = (u_ref[:, :k] * s_ref[:k]) @ vt_ref[:k]
    np.testing.assert_allclose(rec_gpu.to_numpy(), rec_ref, rtol=1e-3 if algorithm == "exact" else 5e-2, atol=1e-2)
    Z_ref = X @ svd.components_.T
    np.testing.assert_allclose(Z, Z_ref, rtol=1e-3, atol=1e-3)
    exp_var_ref = np.var(Z_ref, axis=0)
    np.testing.assert_allclose(svd.explained_variance_, exp_var_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        svd.explained_variance_ratio_, exp_var_ref / np.var(X, axis=0).sum(), rtol=1e-3, atol=1e-3
    )


# ---------------------------------------------------------------------------
# LinearRegression & Ridge
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linear_regression(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(3)
    N, D = 80, 6
    X = rng.normal(size=(N, D)).astype(dtype)
    w_true = np.array([1.5, -2.0, 0.3, 4.1, -0.7, 2.2], dtype=dtype)
    b_true = dtype(3.5)
    y = (X @ w_true + b_true).astype(dtype)
    tol = 1e-11 if dtype == np.float64 else 5e-4

    reg = psk.LinearRegression(fit_intercept=True, device=device).fit(X, y)
    assert reg.coef_.shape == (D,)
    assert isinstance(reg.intercept_, float)
    assert reg.rank_ == D
    np.testing.assert_allclose(reg.coef_, w_true, rtol=tol, atol=tol)
    np.testing.assert_allclose(reg.intercept_, b_true, rtol=tol, atol=tol)
    assert reg.score(X, y) > 1.0 - 1e-5

    # No intercept
    y0 = (X @ w_true).astype(dtype)
    reg0 = psk.LinearRegression(fit_intercept=False, device=device).fit(X, y0)
    assert reg0.intercept_ == 0.0
    np.testing.assert_allclose(reg0.coef_, w_true, rtol=tol, atol=tol)

    # Multi-output 2D y + sample_weight
    W2 = rng.normal(size=(D, 3)).astype(dtype)
    b2 = np.array([1.0, -2.0, 0.5], dtype=dtype)
    y2 = (X @ W2 + b2 + 0.1 * rng.normal(size=(N, 3))).astype(dtype)
    sw = rng.uniform(0.5, 3.0, size=N).astype(dtype)
    reg2 = psk.LinearRegression(fit_intercept=True, device=device).fit(X, y2, sample_weight=sw)
    assert reg2.coef_.shape == (3, D)
    assert reg2.intercept_.shape == (3,)

    # Reference weighted lstsq
    x_off = np.average(X, axis=0, weights=sw)
    y_off = np.average(y2, axis=0, weights=sw)
    sw_s = np.sqrt(sw)[:, None]
    w_ref, _, _, _ = np.linalg.lstsq((X - x_off) * sw_s, (y2 - y_off) * sw_s, rcond=None)
    b_ref = y_off - w_ref.T @ x_off
    np.testing.assert_allclose(reg2.coef_, w_ref.T, rtol=tol * 10, atol=tol * 10)
    np.testing.assert_allclose(reg2.intercept_, b_ref, rtol=tol * 10, atol=tol * 10)
    np.testing.assert_allclose(
        reg2.score(X, y2, sample_weight=sw),
        _r2_np(y2, reg2.predict(X), sample_weight=sw),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(60, 8), (16, 40)])
def test_ridge_solvers_and_options(device, dtype, shape):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(4)
    N, D = shape
    X = rng.normal(size=(N, D)).astype(dtype)
    y = rng.normal(size=(N,)).astype(dtype)
    alpha = 2.5
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    w_ref = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(D, dtype=dtype), Xc.T @ yc)
    b_ref = float(y.mean() - X.mean(axis=0) @ w_ref)

    tol = 1e-10 if dtype == np.float64 else 1e-3
    for solver in ("auto", "cholesky", "svd", "cg"):
        est = psk.Ridge(alpha=alpha, solver=solver, tol=1e-7 if dtype == np.float64 else 1e-5, device=device)
        est.fit(X, y)
        np.testing.assert_allclose(est.coef_, w_ref, rtol=tol, atol=tol, err_msg=f"solver={solver}")
        np.testing.assert_allclose(est.intercept_, b_ref, rtol=tol, atol=tol, err_msg=f"solver={solver}")
        if solver == "cg":
            assert est.n_iter_ is not None and est.n_iter_.shape == (1,)

    # alpha=0 matches LinearRegression
    if N >= D:
        lr = psk.LinearRegression(device=device).fit(X, y)
        r0 = psk.Ridge(alpha=0.0, solver="svd", device=device).fit(X, y)
        np.testing.assert_allclose(r0.coef_, lr.coef_, rtol=tol, atol=tol)

    # Multi-output with per-target alpha array + sample_weight
    y2 = rng.normal(size=(N, 3)).astype(dtype)
    alphas = np.array([0.5, 2.0, 10.0], dtype=dtype)
    sw = rng.uniform(0.5, 2.0, size=N).astype(dtype)
    x_off = np.average(X, axis=0, weights=sw)
    y_off = np.average(y2, axis=0, weights=sw)
    sw_s = np.sqrt(sw)[:, None]
    Xw = (X - x_off) * sw_s
    yw = (y2 - y_off) * sw_s
    W_ref = np.column_stack(
        [np.linalg.solve(Xw.T @ Xw + alphas[t] * np.eye(D, dtype=dtype), Xw.T @ yw[:, t]) for t in range(3)]
    ).T
    for solver in ("svd", "cholesky", "cg"):
        est2 = psk.Ridge(alpha=alphas, solver=solver, tol=1e-7 if dtype == np.float64 else 1e-5, device=device)
        est2.fit(X, y2, sample_weight=sw)
        assert est2.coef_.shape == (3, D)
        np.testing.assert_allclose(est2.coef_, W_ref, rtol=tol, atol=tol, err_msg=f"multi solver={solver}")


# ---------------------------------------------------------------------------
# LogisticRegression
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_logistic_regression_binary(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    rng = np.random.default_rng(5)
    c0 = rng.normal(loc=[-2.0, -2.0], scale=0.8, size=(60, 2)).astype(dtype)
    c1 = rng.normal(loc=[2.0, 2.0], scale=0.8, size=(60, 2)).astype(dtype)
    X = np.vstack([c0, c1])
    y01 = np.concatenate([np.zeros(60, dtype=np.int32), np.ones(60, dtype=np.int32)])

    clf = psk.LogisticRegression(C=1.0, tol=1e-6, max_iter=200, device=device).fit(X, y01)
    assert clf.coef_.shape == (1, 2)
    assert clf.intercept_.shape == (1,)
    assert clf.score(X, y01) >= 0.98

    probs = clf.predict_proba(X)
    log_probs = clf.predict_log_proba(X)
    assert probs.shape == (120, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.exp(log_probs), probs, rtol=1e-5, atol=1e-5)

    # Optimality check: gradient of L2-regularized binary cross-entropy ≈ 0
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])
    z = X.astype(np.float64) @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    grad_w = X.astype(np.float64).T @ (p - y01) + w / clf.C
    grad_b = np.sum(p - y01)
    assert max(float(np.max(np.abs(grad_w))), abs(float(grad_b))) < 1e-3

    # Non-{0, 1} labels: [-1, 1] and strings
    y_pm = np.where(y01 == 0, -1, 1)
    clf_pm = psk.LogisticRegression(C=1.0, device=device).fit(X, y_pm)
    np.testing.assert_array_equal(clf_pm.classes_, np.array([-1, 1]))
    assert clf_pm.score(X, y_pm) >= 0.98
    pred_gpu = clf_pm.predict(pahoe.asarray(X, device=device))
    assert isinstance(pred_gpu, pahoe.Array)
    np.testing.assert_array_equal(pred_gpu.to_numpy(), clf_pm.predict(X))

    y_str = np.where(y01 == 0, "cat", "dog")
    clf_str = psk.LogisticRegression(C=1.0, device=device).fit(X, y_str)
    np.testing.assert_array_equal(clf_str.classes_, np.array(["cat", "dog"]))
    assert clf_str.score(X, y_str) >= 0.98

    # penalty=None and sample_weight
    sw = np.ones(120, dtype=dtype)
    clf_none = psk.LogisticRegression(penalty=None, max_iter=100, device=device).fit(X, y01, sample_weight=sw)
    assert clf_none.score(X, y01) >= 0.98


@pytest.mark.vulkan
def test_logistic_regression_multiclass(device):
    rng = np.random.default_rng(6)
    centers = np.array([[-3.0, -3.0], [3.0, -3.0], [-3.0, 3.0], [3.0, 3.0]], dtype=np.float32)
    X = np.vstack([rng.normal(loc=c, scale=0.7, size=(40, 2)) for c in centers]).astype(np.float32)
    y = np.repeat(np.arange(4, dtype=np.int32), 40)

    clf = psk.LogisticRegression(C=1.0, tol=1e-5, max_iter=200, device=device).fit(X, y)
    assert clf.coef_.shape == (4, 2)
    assert clf.intercept_.shape == (4,)
    assert clf.score(X, y) >= 0.98

    X_gpu = pahoe.asarray(X, device=device)
    probs_gpu = clf.predict_proba(X_gpu)
    pred_gpu = clf.predict(X_gpu)
    assert isinstance(probs_gpu, pahoe.Array)
    assert isinstance(pred_gpu, pahoe.Array)
    np.testing.assert_allclose(probs_gpu.to_numpy().sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(pred_gpu.to_numpy(), clf.predict(X))


# ---------------------------------------------------------------------------
# GaussianMixture
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
@pytest.mark.parametrize("cov_type", ["full", "tied", "diag", "spherical"])
def test_gaussian_mixture_cov_types(device, cov_type):
    rng = np.random.default_rng(7)
    centers = np.array([[-4.0, -4.0], [4.0, -2.0], [0.0, 5.0]], dtype=np.float32)
    X = np.vstack([rng.normal(loc=c, scale=0.6, size=(60, 2)) for c in centers]).astype(np.float32)
    y_true = np.repeat(np.arange(3), 60)

    gmm = psk.GaussianMixture(
        n_components=3,
        covariance_type=cov_type,
        n_init=2,
        max_iter=100,
        random_state=42,
        device=device,
    )
    labels = gmm.fit_predict(X)
    assert gmm.converged_ is True
    assert _best_perm_accuracy(y_true, labels, 3) >= 0.98
    assert gmm.weights_.shape == (3,)
    np.testing.assert_allclose(gmm.weights_.sum(), 1.0, rtol=1e-4, atol=1e-4)
    assert gmm.means_.shape == (3, 2)

    probs = gmm.predict_proba(X)
    assert probs.shape == (180, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-4, atol=1e-4)

    ss = gmm.score_samples(X)
    assert ss.shape == (180,)
    np.testing.assert_allclose(gmm.score(X), float(np.mean(ss)), rtol=1e-5, atol=1e-5)

    # True K=3 beats K=1 on BIC and AIC
    gmm1 = psk.GaussianMixture(n_components=1, covariance_type=cov_type, random_state=42, device=device).fit(X)
    assert gmm.bic(X) < gmm1.bic(X)
    assert gmm.aic(X) < gmm1.aic(X)

    Xs, ys = gmm.sample(50)
    assert Xs.shape == (50, 2)
    assert ys.shape == (50,)
    assert np.all(np.isfinite(Xs))


@pytest.mark.vulkan
@pytest.mark.parametrize("init_params", ["kmeans", "random", "random_from_data"])
def test_gaussian_mixture_inits_and_f64(device, init_params):
    rng = np.random.default_rng(8)
    centers = np.array([[-3.5, 0.0], [3.5, 0.0]], dtype=np.float32)
    X = np.vstack([rng.normal(loc=c, scale=0.5, size=(50, 2)) for c in centers]).astype(np.float32)
    y_true = np.repeat(np.arange(2), 50)
    gmm = psk.GaussianMixture(
        n_components=2,
        covariance_type="full",
        init_params=init_params,
        tol=1e-6 if init_params == "random" else 1e-3,
        max_iter=200,
        random_state=11,
        device=device,
    ).fit(X)
    assert _best_perm_accuracy(y_true, gmm.predict(X), 2) >= 0.98

    if _has_f64(device) and init_params == "kmeans":
        X64 = X.astype(np.float64)
        gmm64 = psk.GaussianMixture(n_components=2, covariance_type="full", random_state=11, device=device).fit(X64)
        assert gmm64.converged_ is True
        assert _best_perm_accuracy(y_true, gmm64.predict(X64), 2) >= 0.98
        assert gmm64.means_.dtype == np.float64


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
def test_dbscan_chunked_and_metrics(device):
    rng = np.random.default_rng(9)
    c0 = rng.normal(loc=[-5.0, 0.0], scale=0.2, size=(25, 2)).astype(np.float32)
    c1 = rng.normal(loc=[0.0, 0.0], scale=0.2, size=(25, 2)).astype(np.float32)
    c2 = rng.normal(loc=[5.0, 0.0], scale=0.2, size=(25, 2)).astype(np.float32)
    noise = np.array([[0.0, 10.0], [-10.0, 8.0], [12.0, -7.0]], dtype=np.float32)
    X = np.vstack([c0, c1, c2, noise])

    db_full = psk.DBSCAN(eps=0.8, min_samples=4, device=device).fit(X)
    labels = db_full.labels_
    assert len(set(labels[labels >= 0])) == 3
    assert np.all(labels[-3:] == -1)
    assert db_full.core_sample_indices_.size > 0
    assert db_full.components_.shape == (db_full.core_sample_indices_.size, 2)

    # Chunked execution gives identical labels
    db_chunk = psk.DBSCAN(eps=0.8, min_samples=4, max_chunk_bytes=2048, device=device).fit(X)
    np.testing.assert_array_equal(db_chunk.labels_, labels)
    np.testing.assert_array_equal(db_chunk.core_sample_indices_, db_full.core_sample_indices_)

    # Precomputed distance matrix gives identical labels
    Dmat = psk.pairwise_distances(X, metric="euclidean", device=device)
    db_pre = psk.DBSCAN(eps=0.8, min_samples=4, metric="precomputed", device=device).fit(Dmat)
    np.testing.assert_array_equal(db_pre.labels_, labels)
    assert db_pre.components_.shape == (0, 0)

    # Non-Euclidean metric (cityblock)
    db_l1 = psk.DBSCAN(eps=1.1, min_samples=4, metric="cityblock", device=device)
    X_gpu = pahoe.asarray(X, device=device)
    lbl_gpu = db_l1.fit_predict(X_gpu)
    assert isinstance(lbl_gpu, pahoe.Array)
    assert len(set(lbl_gpu.to_numpy()[lbl_gpu.to_numpy() >= 0])) == 3
    assert np.all(lbl_gpu.to_numpy()[-3:] == -1)


# ---------------------------------------------------------------------------
# End-to-end GPU residency chain
# ---------------------------------------------------------------------------


@pytest.mark.vulkan
def test_gpu_pipeline_zero_transfer_inference(device):
    rng = np.random.default_rng(10)
    X = rng.normal(loc=2.0, scale=1.5, size=(80, 6)).astype(np.float32)
    y_reg = (X @ np.array([1.0, -0.5, 0.2, 2.0, -1.0, 0.3], dtype=np.float32) + 0.5).astype(np.float32)
    y_cls = (y_reg > float(np.median(y_reg))).astype(np.int32)

    X_gpu = pahoe.asarray(X, device=device)
    scaler = psk.StandardScaler(device=device).fit(X_gpu)
    Xs = scaler.transform(X_gpu)
    pca = psk.PCA(n_components=4, svd_solver="full", device=device).fit(Xs)
    Xp = pca.transform(Xs)
    ridge = psk.Ridge(alpha=1.0, device=device).fit(Xp, y_reg)
    clf = psk.LogisticRegression(C=1.0, device=device).fit(Xp, y_cls)

    device.reset_stats()
    z1 = scaler.transform(X_gpu)
    z2 = pca.transform(z1)
    pred_r = ridge.predict(z2)
    pred_c = clf.predict(z2)
    stats = device.stats()

    assert isinstance(z1, pahoe.Array)
    assert isinstance(z2, pahoe.Array)
    assert isinstance(pred_r, pahoe.Array)
    assert isinstance(pred_c, pahoe.Array)
    assert stats.uploads == 0
    assert stats.downloads == 0

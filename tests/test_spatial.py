"""Tests for GPU pairwise distances, squareform, VQ, kNN, NearestNeighbors, and KMeans."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import spatial

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _ref_cdist(XA: np.ndarray, XB: np.ndarray, metric: str, p: float = 2.0) -> np.ndarray:
    diff = XA[:, None, :] - XB[None, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=-1))
    if metric == "sqeuclidean":
        return np.sum(diff * diff, axis=-1)
    if metric in ("cityblock", "manhattan"):
        return np.sum(np.abs(diff), axis=-1)
    if metric == "chebyshev":
        return np.max(np.abs(diff), axis=-1)
    if metric == "minkowski":
        return np.power(np.sum(np.power(np.abs(diff), p), axis=-1), 1.0 / p)
    if metric == "cosine":
        nx = np.linalg.norm(XA, axis=1, keepdims=True)
        ny = np.linalg.norm(XB, axis=1, keepdims=True)
        dots = XA @ XB.T
        denom = nx * ny.T
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.clip(1.0 - dots / denom, 0.0, 2.0)
        return np.where(denom == 0.0, np.nan, out)
    if metric == "haversine":
        dlat = XB[None, :, 0] - XA[:, None, 0]
        dlon = XB[None, :, 1] - XA[:, None, 1]
        a = np.sin(0.5 * dlat) ** 2 + np.cos(XA[:, None, 0]) * np.cos(XB[None, :, 0]) * np.sin(0.5 * dlon) ** 2
        return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    raise ValueError(metric)


def _ref_squareform_to_vec(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def test_cdist_metrics_shapes_and_stability_f32(dev):
    rng = np.random.default_rng(5101)
    for M, N, D in ((7, 13, 17), (130, 70, 35), (5, 4, 1), (3, 3, 2)):
        xa_np = rng.normal(size=(M, D)).astype(np.float32)
        xb_np = rng.normal(size=(N, D)).astype(np.float32)
        xa = pahoe.asarray(xa_np, device=dev)
        xb = pahoe.asarray(xb_np, device=dev)
        for metric, kw in (
            ("euclidean", {}),
            ("sqeuclidean", {}),
            ("cityblock", {}),
            ("manhattan", {}),
            ("chebyshev", {}),
            ("minkowski", {"p": 1.0}),
            ("minkowski", {"p": 2.0}),
            ("minkowski", {"p": 3.0}),
            ("minkowski", {"p": np.inf}),
            ("cosine", {}),
        ):
            got = spatial.cdist(xa, xb, metric=metric, **kw)
            assert got.dtype == pahoe.float32 and got.shape == (M, N)
            ref_m = "cityblock" if kw.get("p") == 1.0 else (
                "euclidean" if kw.get("p") == 2.0 else (
                    "chebyshev" if np.isinf(kw.get("p", 2.0)) else metric
                )
            )
            ref = _ref_cdist(xa_np.astype(np.float64), xb_np.astype(np.float64), ref_m, p=kw.get("p", 2.0))
            np.testing.assert_allclose(got.to_numpy(), ref, rtol=1e-4, atol=1e-4, equal_nan=True)

    # Cosine with zero rows produces NaN matching SciPy.
    zc_np = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [-1.0, 0.0, -2.0]], dtype=np.float32)
    zc = pahoe.asarray(zc_np, device=dev)
    got_c = spatial.cdist(zc, zc, metric="cosine").to_numpy()
    np.testing.assert_allclose(got_c, _ref_cdist(zc_np, zc_np, "cosine"), rtol=1e-5, atol=1e-5, equal_nan=True)

    # Haversine (lat, lon in radians).
    la = rng.uniform(-1.0, 1.0, size=(9, 2)).astype(np.float32)
    lb = rng.uniform(-1.0, 1.0, size=(11, 2)).astype(np.float32)
    got_h = spatial.cdist(pahoe.asarray(la, device=dev), pahoe.asarray(lb, device=dev), metric="haversine")
    np.testing.assert_allclose(got_h.to_numpy(), _ref_cdist(la.astype(np.float64), lb.astype(np.float64), "haversine"), rtol=2e-4, atol=2e-4)
    with pytest.raises(ValueError, match="2 features"):
        spatial.cdist(np.ones((2, 3), np.float32), np.ones((2, 3), np.float32), metric="haversine", device=dev)

    # Large-offset stability: (a - b)^2 avoids catastrophic cancellation of ||a||^2 + ||b||^2 - 2 a.b.
    eps = rng.normal(scale=0.1, size=(6, 8)).astype(np.float32)
    off_np = (1e4 + eps).astype(np.float32)
    off = pahoe.asarray(off_np, device=dev)
    ref_sq = _ref_cdist(off_np.astype(np.float64), off_np.astype(np.float64), "sqeuclidean")
    np.testing.assert_allclose(spatial.cdist(off, off, metric="sqeuclidean").to_numpy(), ref_sq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(spatial.cdist(off, off, metric="euclidean").to_numpy(), np.sqrt(ref_sq), rtol=1e-4, atol=1e-4)

    # Empty inputs.
    assert spatial.cdist(np.empty((0, 5), np.float32), np.ones((3, 5), np.float32), device=dev).shape == (0, 3)
    assert spatial.cdist(np.ones((3, 5), np.float32), np.empty((0, 5), np.float32), device=dev).shape == (3, 0)
    with pytest.raises(ValueError, match="positive"):
        spatial.cdist(np.ones((2, 2), np.float32), np.ones((2, 2), np.float32), metric="minkowski", p=0.0, device=dev)


def test_cdist_pdist_squareform_f64(dev):
    if not dev.info().has_float64:
        return
    rng = np.random.default_rng(5102)
    xa_np = rng.normal(size=(35, 19)).astype(np.float64)
    xb_np = rng.normal(size=(37, 19)).astype(np.float64)
    xa = pahoe.asarray(xa_np, dtype=pahoe.float64, device=dev)
    xb = pahoe.asarray(xb_np, dtype=pahoe.float64, device=dev)

    for metric in ("euclidean", "sqeuclidean", "cityblock", "chebyshev", "cosine"):
        got = spatial.cdist(xa, xb, metric=metric)
        assert got.dtype == pahoe.float64
        np.testing.assert_allclose(got.to_numpy(), _ref_cdist(xa_np, xb_np, metric), rtol=1e-12, atol=1e-12, equal_nan=True)

    # pdist & squareform roundtrip on float64.
    d_mat = spatial.cdist(xa, xa, metric="euclidean")
    p_vec = spatial.pdist(xa, metric="euclidean")
    assert p_vec.dtype == pahoe.float64
    np.testing.assert_allclose(p_vec.to_numpy(), _ref_squareform_to_vec(d_mat.to_numpy()), rtol=1e-13, atol=1e-13)
    rt_mat = spatial.squareform(p_vec)
    assert rt_mat.dtype == pahoe.float64 and rt_mat.shape == (35, 35)
    np.testing.assert_allclose(rt_mat.to_numpy(), d_mat.to_numpy(), rtol=1e-13, atol=1e-13)
    assert pahoe.scipy.cdist is spatial.cdist
    assert pahoe.scipy.pdist is spatial.pdist
    assert pahoe.scipy.squareform is spatial.squareform
    assert pahoe.scipy.vq is spatial.vq


def test_pdist_and_squareform_edge_cases(dev):
    rng = np.random.default_rng(5103)
    for n in (0, 1, 2, 3, 19):
        x_np = rng.normal(size=(n, 5)).astype(np.float32)
        x = pahoe.asarray(x_np, device=dev)
        pv = spatial.pdist(x)
        expected_len = n * (n - 1) // 2
        assert pv.shape == (expected_len,)
        if n >= 2:
            dmat = spatial.cdist(x, x)
            np.testing.assert_allclose(pv.to_numpy(), _ref_squareform_to_vec(dmat.to_numpy()), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(spatial.squareform(pv).to_numpy(), dmat.to_numpy(), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(spatial.squareform(dmat).to_numpy(), pv.to_numpy(), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="Incompatible vector length"):
        spatial.squareform(np.ones((4,), np.float32), device=dev)


def test_argmin_min_vq_and_chunked_knn(dev):
    rng = np.random.default_rng(5104)
    x_np = rng.normal(size=(73, 21)).astype(np.float32)
    c_np = rng.normal(size=(41, 21)).astype(np.float32)  # K > 32 exercises multi-tile nearest_centroid_f32
    x = pahoe.asarray(x_np, device=dev)
    c = pahoe.asarray(c_np, device=dev)

    for metric in ("euclidean", "sqeuclidean", "cityblock", "cosine"):
        ref_d = _ref_cdist(x_np.astype(np.float64), c_np.astype(np.float64), metric)
        idx, dist = spatial.pairwise_distances_argmin_min(x, c, metric=metric)
        assert idx.dtype == pahoe.int32 and dist.dtype == pahoe.float32
        np.testing.assert_array_equal(idx.to_numpy(), np.argmin(ref_d, axis=1).astype(np.int32))
        np.testing.assert_allclose(dist.to_numpy(), np.min(ref_d, axis=1), rtol=1e-4, atol=1e-4)

    vq_idx, vq_dist = spatial.vq(x, c)
    ref_e = _ref_cdist(x_np.astype(np.float64), c_np.astype(np.float64), "euclidean")
    np.testing.assert_array_equal(vq_idx.to_numpy(), np.argmin(ref_e, axis=1).astype(np.int32))
    np.testing.assert_allclose(vq_dist.to_numpy(), np.min(ref_e, axis=1), rtol=1e-4, atol=1e-4)

    # Exact kNN: unchunked vs forced double-chunking (max_chunk_bytes=1024).
    q_np = rng.normal(size=(29, 21)).astype(np.float32)
    q = pahoe.asarray(q_np, device=dev)
    for metric in ("euclidean", "cityblock", "cosine"):
        ref_d = _ref_cdist(q_np.astype(np.float64), x_np.astype(np.float64), metric)
        for k in (1, 5, 11):
            d_full, i_full = spatial.knn(x, q, k=k, metric=metric)
            d_chk, i_chk = spatial.knn(x, q, k=k, metric=metric, max_chunk_bytes=1024)
            ref_order = np.argsort(ref_d, axis=1)[:, :k]
            ref_vals = np.take_along_axis(ref_d, ref_order, axis=1)
            np.testing.assert_allclose(d_full.to_numpy(), ref_vals, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(i_full.to_numpy(), ref_order.astype(np.int32))
            np.testing.assert_allclose(d_chk.to_numpy(), d_full.to_numpy(), rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(i_chk.to_numpy(), i_full.to_numpy())

    # NearestNeighbors sklearn protocol (NumPy in -> NumPy out; GPU in -> GPU out; self-exclusion).
    nn = spatial.NearestNeighbors(n_neighbors=4, metric="euclidean", device=dev)
    assert nn.get_params()["n_neighbors"] == 4
    nn.set_params(n_neighbors=5)
    nn.fit(x_np)
    d_self, i_self = nn.kneighbors()
    assert isinstance(d_self, np.ndarray) and isinstance(i_self, np.ndarray)
    assert d_self.shape == (73, 5) and i_self.shape == (73, 5)
    for row in range(73):
        assert row not in i_self[row]
    d_q, i_q = nn.kneighbors(q)
    assert isinstance(d_q, pahoe.Array) and isinstance(i_q, pahoe.Array)
    assert d_q.shape == (29, 5) and i_q.shape == (29, 5)


def test_kmeans_convergence_and_empty_cluster_recovery(dev):
    rng = np.random.default_rng(5105)
    true_centers = np.array(
        [
            [-10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 12.0, -12.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    parts = [c + rng.normal(scale=0.5, size=(120, 8)).astype(np.float32) for c in true_centers]
    X_np = np.vstack(parts)
    y_true = np.repeat(np.arange(5, dtype=np.int32), 120)

    for init_mode in ("k-means++", "random"):
        km = spatial.KMeans(n_clusters=5, init=init_mode, n_init=3, random_state=42, device=dev)
        assert km.get_params()["n_clusters"] == 5
        km.set_params(max_iter=100)
        labels = km.fit_predict(X_np)
        assert km.cluster_centers_.shape == (5, 8)
        assert labels.shape == (600,)
        # Verify exact inertia definition.
        ref_inertia = float(np.sum((X_np - km.cluster_centers_[labels]) ** 2))
        np.testing.assert_allclose(km.inertia_, ref_inertia, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(km.score(X_np), -km.inertia_, rtol=1e-4, atol=1e-3)
        assert np.array_equal(km.predict(X_np), labels)
        assert km.transform(X_np).shape == (600, 5)
        # Check cluster purity (near-100% recovery of separated blobs).
        purity = sum(
            int(np.bincount(y_true[labels == cid], minlength=5).max())
            for cid in range(5)
            if np.any(labels == cid)
        ) / len(y_true)
        assert purity > 0.99

    # Empty-cluster recovery: put one initial center far away from all points.
    bad_init = true_centers.copy()
    bad_init[4] = np.array([1000.0, 1000.0, 1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    km_empty = spatial.KMeans(n_clusters=5, init=bad_init, max_iter=20, device=dev).fit(X_np)
    counts = np.bincount(km_empty.labels_, minlength=5)
    assert np.all(counts > 0)


def test_spatial_zero_transfer_residency(dev):
    rng = np.random.default_rng(5106)
    x = pahoe.asarray(rng.normal(size=(48, 12)).astype(np.float32), device=dev)
    y = pahoe.asarray(rng.normal(size=(36, 12)).astype(np.float32), device=dev)

    dev.reset_stats()
    d = spatial.cdist(x, y, metric="euclidean")
    p = spatial.pdist(x, metric="cityblock")
    m = spatial.squareform(p)
    idx_v, dist_v = spatial.vq(x, y)
    idx_a, dist_a = spatial.pairwise_distances_argmin_min(x, y, metric="cosine")
    kd, ki = spatial.knn(x, y, k=5, max_chunk_bytes=2048)
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
    assert d.shape == (48, 36) and m.shape == (48, 48)
    assert idx_v.shape == (48,) and dist_v.shape == (48,)
    assert idx_a.shape == (48,) and dist_a.shape == (48,)
    assert kd.shape == (36, 5) and ki.shape == (36, 5)

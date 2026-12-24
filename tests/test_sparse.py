"""Tests for CSR sparse matrices and native GPU iterative solvers (pahoe.sparse)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import sparse

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _dtypes(dev) -> list[np.dtype]:
    return [np.float32, np.float64] if dev.info().has_float64 else [np.float32]


def _poisson_2d(
    nx: int,
    ny: int,
    dtype: np.dtype,
    *,
    device: pahoe.Device | None = None,
    diag_jitter: np.ndarray | None = None,
) -> tuple[sparse.CSRMatrix, np.ndarray]:
    n = nx * ny
    rows, cols, vals = [], [], []
    for iy in range(ny):
        for ix in range(nx):
            r = iy * nx + ix
            rows.append(r)
            cols.append(r)
            vals.append(4.0 + (float(diag_jitter[r]) if diag_jitter is not None else 0.0))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    rows.append(r)
                    cols.append(jy * nx + jx)
                    vals.append(-1.0)
    csr = sparse.CSRMatrix.from_coo(
        np.array(vals, dtype=dtype),
        np.array(rows, dtype=np.int32),
        np.array(cols, dtype=np.int32),
        (n, n),
        dtype=dtype,
        device=device,
    )
    return csr, csr.toarray().to_numpy()


def test_csr_ops_spmv_spmm_transpose_diag(dev):
    rng = np.random.default_rng(7101)
    for dt in _dtypes(dev):
        rtol = 1e-12 if dt == np.float64 else 1e-5
        atol = 1e-12 if dt == np.float64 else 1e-5

        # Duplicate COO entries must sum canonically.
        d_coo = np.array([1.5, 2.5, -3.0, 4.0], dtype=dt)
        r_coo = np.array([0, 0, 2, 1], dtype=np.int32)
        c_coo = np.array([1, 1, 0, 2], dtype=np.int32)
        m_dup = sparse.CSRMatrix.from_coo(d_coo, r_coo, c_coo, (3, 4), dtype=dt, device=dev)
        ref_dup = np.zeros((3, 4), dtype=dt)
        np.add.at(ref_dup, (r_coo, c_coo), d_coo)
        np.testing.assert_allclose(m_dup.toarray().to_numpy(), ref_dup, rtol=rtol, atol=atol)

        # Short rows (< 12 avg nnz -> scalar SpMV) and long rows (>= 12 avg nnz -> group SpMV).
        for density in (0.15, 0.5):
            dense = (rng.normal(size=(40, 45)) * (rng.random((40, 45)) < density)).astype(dt)
            csr = sparse.CSRMatrix.from_dense(dense, device=dev)
            assert csr.dtype == np.dtype(dt)
            np.testing.assert_allclose(csr.toarray().to_numpy(), dense, rtol=rtol, atol=atol)
            np.testing.assert_allclose(csr.diagonal().to_numpy(), np.diag(dense), rtol=rtol, atol=atol)

            x_np = rng.normal(size=(45,)).astype(dt)
            x = pahoe.asarray(x_np, dtype=dt, device=dev)
            np.testing.assert_allclose((csr @ x).to_numpy(), dense @ x_np, rtol=rtol, atol=atol)
            np.testing.assert_allclose(csr._matvec_impl(x, mode="scalar").to_numpy(), dense @ x_np, rtol=rtol, atol=atol)
            np.testing.assert_allclose(csr._matvec_impl(x, mode="group").to_numpy(), dense @ x_np, rtol=rtol, atol=atol)

            y_np = rng.normal(size=(40,)).astype(dt)
            y = pahoe.asarray(y_np, dtype=dt, device=dev)
            np.testing.assert_allclose(csr.rmatvec(y).to_numpy(), dense.T @ y_np, rtol=rtol, atol=atol)
            np.testing.assert_allclose(csr.T.toarray().to_numpy(), dense.T, rtol=rtol, atol=atol)

            b_np = rng.normal(size=(45, 19)).astype(dt)
            b = pahoe.asarray(b_np, dtype=dt, device=dev)
            np.testing.assert_allclose((csr @ b).to_numpy(), dense @ b_np, rtol=rtol, atol=atol)

        # Empty nnz=0 and single-row CSR.
        empty_csr = sparse.CSRMatrix.from_dense(np.zeros((5, 7), dtype=dt), device=dev)
        assert empty_csr.nnz == 0
        np.testing.assert_array_equal(empty_csr.toarray().to_numpy(), np.zeros((5, 7), dtype=dt))
        np.testing.assert_array_equal(empty_csr.T.toarray().to_numpy(), np.zeros((7, 5), dtype=dt))
        one_row = np.array([[1.0, 0.0, 2.5, 0.0]], dtype=dt)
        one_csr = sparse.CSRMatrix.from_dense(one_row, device=dev)
        np.testing.assert_allclose((one_csr @ pahoe.asarray(np.ones(4, dt), dtype=dt, device=dev)).to_numpy(), [3.5])

        assert pahoe.scipy.CSRMatrix is sparse.CSRMatrix
        assert pahoe.scipy.cg is sparse.cg


def test_cg_poisson_2d(dev):
    rng = np.random.default_rng(7102)
    for dt in _dtypes(dev):
        rtol = 1e-10 if dt == np.float64 else 1e-4
        for grid_n in (10, 15):  # N=100 and N=225
            a_csr, a_np = _poisson_2d(grid_n, grid_n, dt, device=dev)
            b_np = rng.normal(size=(grid_n * grid_n,)).astype(dt)
            b = pahoe.asarray(b_np, dtype=dt, device=dev)
            x_ref = np.linalg.solve(a_np, b_np)
            for pre in (None, "jacobi"):
                x, info = sparse.cg(a_csr, b, rtol=rtol, M=pre)
                assert info == 0
                x_np = x.to_numpy()
                rel_res = np.linalg.norm(a_np @ x_np - b_np) / np.linalg.norm(b_np)
                assert rel_res <= rtol * 10.0
                np.testing.assert_allclose(x_np, x_ref, rtol=rtol * 100.0, atol=rtol * 100.0)


def test_bicgstab_and_gmres_nonsymmetric(dev):
    rng = np.random.default_rng(7103)
    for dt in _dtypes(dev):
        rtol = 1e-10 if dt == np.float64 else 1e-4
        n = 120
        # Diagonally dominant nonsymmetric sparse matrix.
        raw = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.08)
        a_np = (raw + np.diag(np.linspace(6.0, 12.0, n))).astype(dt)
        a_csr = sparse.CSRMatrix.from_dense(a_np, device=dev)
        b_np = rng.normal(size=(n,)).astype(dt)
        b = pahoe.asarray(b_np, dtype=dt, device=dev)
        x_ref = np.linalg.solve(a_np, b_np)

        for pre in (None, "jacobi"):
            xb, ib = sparse.bicgstab(a_csr, b, rtol=rtol, M=pre)
            assert ib == 0
            rel_b = np.linalg.norm(a_np @ xb.to_numpy() - b_np) / np.linalg.norm(b_np)
            assert rel_b <= rtol * 10.0
            np.testing.assert_allclose(xb.to_numpy(), x_ref, rtol=rtol * 50.0, atol=rtol * 50.0)

            xg, ig = sparse.gmres(a_csr, b, rtol=rtol, restart=15, M=pre)
            assert ig == 0
            rel_g = np.linalg.norm(a_np @ xg.to_numpy() - b_np) / np.linalg.norm(b_np)
            assert rel_g <= rtol * 10.0
            np.testing.assert_allclose(xg.to_numpy(), x_ref, rtol=rtol * 50.0, atol=rtol * 50.0)


def test_eigsh_laplacian_2d(dev):
    rng = np.random.default_rng(7105)
    for dt in _dtypes(dev):
        tol = 1e-9 if dt == np.float64 else 1e-3
        # Slight diagonal jitter breaks exact 2D grid eigenvalue multiplicity so
        # single-vector Lanczos spans all top-k distinct modes (matches Krylov theory).
        jitter = rng.uniform(0.0, 0.35, size=(64,))
        a_csr, a_np = _poisson_2d(8, 8, dt, device=dev, diag_jitter=jitter)
        all_w = np.linalg.eigvalsh(a_np)
        k = 4
        for which in ("LA", "SA", "LM", "SM"):
            vals, vecs = sparse.eigsh(a_csr, k=k, which=which)
            w_np, v_np = vals.to_numpy(), vecs.to_numpy()
            if which == "LA":
                ref_w = all_w[-k:]
            elif which == "SA":
                ref_w = all_w[:k]
            elif which == "LM":
                sel = np.argsort(np.abs(all_w))[-k:]
                ref_w = all_w[sel[np.argsort(np.abs(all_w[sel]))]]
            else:
                sel = np.argsort(np.abs(all_w))[:k]
                ref_w = all_w[sel[np.argsort(np.abs(all_w[sel]))]]
            np.testing.assert_allclose(np.sort(w_np), np.sort(ref_w), rtol=tol * 10.0, atol=tol * 10.0)
            np.testing.assert_allclose(v_np.T @ v_np, np.eye(k, dtype=dt), rtol=tol * 10.0, atol=tol * 10.0)
            res = np.linalg.norm(a_np @ v_np - v_np * w_np[None, :])
            assert res <= tol * 50.0 * np.linalg.norm(all_w, ord=np.inf)


def test_csr_zero_transfer_residency(dev):
    rng = np.random.default_rng(7104)
    d_short = (rng.normal(size=(32, 32)) * (rng.random((32, 32)) < 0.15)).astype(np.float32)
    d_long = (rng.normal(size=(32, 32)) * (rng.random((32, 32)) < 0.6)).astype(np.float32)
    cs = sparse.CSRMatrix.from_dense(d_short, device=dev)
    cl = sparse.CSRMatrix.from_dense(d_long, device=dev)
    x = pahoe.asarray(rng.normal(size=(32,)).astype(np.float32), device=dev)
    B = pahoe.asarray(rng.normal(size=(32, 7)).astype(np.float32), device=dev)

    dev.reset_stats()
    y1 = cs @ x
    y2 = cl @ x
    ym = cl @ B
    dg = cl.diagonal()
    tr = cs.T
    dn = tr.toarray()
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
    assert y1.shape == (32,) and y2.shape == (32,) and ym.shape == (32, 7)
    assert dg.shape == (32,) and dn.shape == (32, 32)

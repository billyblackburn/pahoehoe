"""Tests for GPU dense linear algebra (pahoe.linalg), float64 matmul, and NEP-18 np.linalg.*."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import linalg

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _spd(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    a = rng.normal(size=shape).astype(dtype)
    n = shape[-1]
    eye = np.eye(n, dtype=dtype)
    return a @ np.swapaxes(a, -1, -2) + (n * 0.5) * eye


def _dtypes(dev) -> list[np.dtype]:
    return [np.float32, np.float64] if dev.info().has_float64 else [np.float32]


def test_float64_matmul_and_mixed_promotion(dev):
    if not dev.info().has_float64:
        return
    rng = np.random.default_rng(6101)
    a_np = rng.normal(size=(3, 35, 19)).astype(np.float64)
    b_np = rng.normal(size=(3, 19, 37)).astype(np.float64)
    a = pahoe.asarray(a_np, dtype=pahoe.float64, device=dev)
    b = pahoe.asarray(b_np, dtype=pahoe.float64, device=dev)
    got = pahoe.matmul(a, b)
    assert got.dtype == pahoe.float64
    np.testing.assert_allclose(got.to_numpy(), a_np @ b_np, rtol=1e-12, atol=1e-12)

    # 1D-2D and mixed float32 @ float64 promotion.
    v_np = rng.normal(size=(19,)).astype(np.float32)
    m_np = rng.normal(size=(19, 11)).astype(np.float64)
    res = pahoe.asarray(v_np, device=dev) @ pahoe.asarray(m_np, dtype=pahoe.float64, device=dev)
    assert res.dtype == pahoe.float64
    np.testing.assert_allclose(res.to_numpy(), v_np.astype(np.float64) @ m_np, rtol=1e-12, atol=1e-12)

    # Empty K=0.
    z = pahoe.matmul(
        pahoe.asarray(np.empty((4, 0), np.float64), dtype=pahoe.float64, device=dev),
        pahoe.asarray(np.empty((0, 5), np.float64), dtype=pahoe.float64, device=dev),
    )
    assert z.dtype == pahoe.float64 and z.shape == (4, 5)
    np.testing.assert_array_equal(z.to_numpy(), np.zeros((4, 5)))


def test_solve_triangular_and_cholesky(dev):
    rng = np.random.default_rng(6102)
    for dt in _dtypes(dev):
        rtol = 1e-11 if dt == np.float64 else 1e-3
        atol = 1e-11 if dt == np.float64 else 1e-3
        for shape in ((4, 15, 15), (1, 80, 80)):  # 80 > NB exercises blocked path
            m = _spd(rng, shape, dt)
            L_ref = np.linalg.cholesky(m)
            m_gpu = pahoe.asarray(m, dtype=dt, device=dev)
            L_gpu = linalg.cholesky(m_gpu)
            assert L_gpu.dtype == np.dtype(dt)
            np.testing.assert_allclose(L_gpu.to_numpy(), L_ref, rtol=rtol, atol=atol)
            U_gpu = linalg.cholesky(m_gpu, upper=True)
            np.testing.assert_allclose(U_gpu.to_numpy(), np.swapaxes(L_ref, -1, -2), rtol=rtol, atol=atol)

            # solve_triangular combinations + cho_factor/cho_solve.
            n = shape[-1]
            b_np = rng.normal(size=shape[:-1] + (5,)).astype(dt)
            b_gpu = pahoe.asarray(b_np, dtype=dt, device=dev)
            for lower in (True, False):
                tri = np.tril(m) if lower else np.triu(m)
                tri_gpu = pahoe.asarray(tri, dtype=dt, device=dev)
                for trans in ("N", "T"):
                    for unit in (False, True):
                        if unit:
                            off = rng.normal(scale=0.05, size=shape).astype(dt)
                            mat = (np.tril(off, k=-1) if lower else np.triu(off, k=1)) + np.eye(n, dtype=dt)
                            tri_u_gpu = pahoe.asarray(mat, dtype=dt, device=dev)
                        else:
                            mat = tri
                            tri_u_gpu = tri_gpu
                        op_m = np.swapaxes(mat, -1, -2) if trans == "T" else mat
                        ref_x = np.linalg.solve(op_m, b_np)
                        got_x = linalg.solve_triangular(tri_u_gpu, b_gpu, lower=lower, trans=trans, unit_diagonal=unit)
                        np.testing.assert_allclose(got_x.to_numpy(), ref_x, rtol=rtol, atol=atol)

            c_fac = linalg.cho_factor(m_gpu, lower=True)
            x_cho = linalg.cho_solve(c_fac, b_gpu)
            np.testing.assert_allclose(x_cho.to_numpy(), np.linalg.solve(m, b_np), rtol=rtol, atol=atol)
            c_fac_u = linalg.cho_factor(m_gpu, lower=False)
            x_cho_u = linalg.cho_solve(c_fac_u, b_gpu)
            np.testing.assert_allclose(x_cho_u.to_numpy(), np.linalg.solve(m, b_np), rtol=rtol, atol=atol)

        # Non-SPD raises LinAlgError.
        bad = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=dt)
        with pytest.raises(np.linalg.LinAlgError):
            linalg.cholesky(pahoe.asarray(bad, dtype=dt, device=dev))
        assert pahoe.scipy.cho_factor is linalg.cho_factor
        assert pahoe.scipy.solve_triangular is linalg.solve_triangular


def test_lu_solve_inv_det_and_slogdet(dev):
    rng = np.random.default_rng(6103)
    for dt in _dtypes(dev):
        rtol = 1e-10 if dt == np.float64 else 1e-3
        atol = 1e-10 if dt == np.float64 else 1e-3
        # Pivoting stress case.
        piv_a = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [0.0, 1.0, -2.0]], dtype=dt)
        piv_b = np.array([1.0, 2.0, 3.0], dtype=dt)
        got_p = linalg.solve(pahoe.asarray(piv_a, dtype=dt, device=dev), pahoe.asarray(piv_b, dtype=dt, device=dev))
        np.testing.assert_allclose(got_p.to_numpy(), np.linalg.solve(piv_a, piv_b), rtol=rtol, atol=atol)

        for shape in ((17, 17), (3, 15, 15), (80, 80)):  # 80 > NB exercises blocked LU
            a_np = rng.normal(size=shape).astype(dt) + np.eye(shape[-1], dtype=dt) * 2.0
            b_np = rng.normal(size=shape[:-1] + (4,)).astype(dt)
            a = pahoe.asarray(a_np, dtype=dt, device=dev)
            b = pahoe.asarray(b_np, dtype=dt, device=dev)

            lu, piv = linalg.lu_factor(a)
            x = linalg.lu_solve((lu, piv), b)
            np.testing.assert_allclose(x.to_numpy(), np.linalg.solve(a_np, b_np), rtol=rtol, atol=atol)
            xt = linalg.lu_solve((lu, piv), b, trans=1)
            np.testing.assert_allclose(xt.to_numpy(), np.linalg.solve(np.swapaxes(a_np, -1, -2), b_np), rtol=rtol, atol=atol)

            x_sol = linalg.solve(a, b)
            np.testing.assert_allclose(x_sol.to_numpy(), np.linalg.solve(a_np, b_np), rtol=rtol, atol=atol)

            a_inv = linalg.inv(a)
            np.testing.assert_allclose(a_inv.to_numpy(), np.linalg.inv(a_np), rtol=rtol, atol=atol)

            s_got, l_got = linalg.slogdet(a)
            s_ref, l_ref = np.linalg.slogdet(a_np)
            np.testing.assert_allclose(s_got.to_numpy(), s_ref, rtol=rtol, atol=atol)
            np.testing.assert_allclose(l_got.to_numpy(), l_ref, rtol=rtol, atol=atol)
            if shape[-1] <= 20:
                np.testing.assert_allclose(linalg.det(a).to_numpy(), np.linalg.det(a_np), rtol=rtol * 5, atol=atol * 5)

        # Singular matrix behavior.
        sing = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=dt)
        sing_gpu = pahoe.asarray(sing, dtype=dt, device=dev)
        with pytest.raises(np.linalg.LinAlgError):
            linalg.solve(sing_gpu, pahoe.asarray(np.ones(2, dt), dtype=dt, device=dev))
        with pytest.raises(np.linalg.LinAlgError):
            linalg.inv(sing_gpu)
        sg, lg = linalg.slogdet(sing_gpu)
        assert float(sg.to_numpy()) == 0.0 and np.isneginf(float(lg.to_numpy()))
        assert float(linalg.det(sing_gpu).to_numpy()) == 0.0


def test_qr_eigh_svd_pinv_lstsq_and_norms(dev):
    rng = np.random.default_rng(6104)
    for dt in _dtypes(dev):
        rtol = 1e-10 if dt == np.float64 else 1e-3
        atol = 1e-10 if dt == np.float64 else 1e-3

        # QR across square, tall, wide, and batched shapes.
        for shape in ((17, 17), (35, 12), (12, 25), (3, 15, 10)):
            a_np = rng.normal(size=shape).astype(dt)
            a = pahoe.asarray(a_np, dtype=dt, device=dev)
            for mode in ("reduced", "complete"):
                q, r = linalg.qr(a, mode=mode)
                q_np, r_np = q.to_numpy(), r.to_numpy()
                np.testing.assert_allclose(q_np @ r_np, a_np, rtol=rtol, atol=atol)
                qtq = np.swapaxes(q_np, -1, -2) @ q_np
                id_q = np.broadcast_to(np.eye(q_np.shape[-1], dtype=dt), qtq.shape)
                np.testing.assert_allclose(qtq, id_q, rtol=rtol, atol=atol)
            r_only = linalg.qr(a, mode="r")
            np.testing.assert_allclose(r_only.to_numpy(), linalg.qr(a, mode="reduced").R.to_numpy(), rtol=rtol, atol=atol)

        # EIGH: symmetric, negative eigenvalues, repeated eigenvalues, zero matrix, batched, UPLO="L"/"U".
        for shape in ((1, 1), (15, 15), (4, 16, 16)):
            raw = rng.normal(size=shape).astype(dt)
            sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))
            sym_gpu = pahoe.asarray(sym, dtype=dt, device=dev)
            for uplo in ("L", "U"):
                w, v = linalg.eigh(sym_gpu, UPLO=uplo)
                w_np, v_np = w.to_numpy(), v.to_numpy()
                w_ref = np.linalg.eigvalsh(sym, UPLO=uplo)
                np.testing.assert_allclose(w_np, w_ref, rtol=rtol, atol=atol)
                np.testing.assert_allclose(linalg.eigvalsh(sym_gpu, UPLO=uplo).to_numpy(), w_ref, rtol=rtol, atol=atol)
                # Orthonormality and reconstruction A @ V == V * w.
                vtv = np.swapaxes(v_np, -1, -2) @ v_np
                np.testing.assert_allclose(vtv, np.broadcast_to(np.eye(shape[-1], dtype=dt), vtv.shape), rtol=rtol, atol=atol)
                np.testing.assert_allclose(sym @ v_np, v_np * w_np[..., None, :], rtol=rtol, atol=atol)
        rep = np.diag(np.array([2.0, 2.0, -3.0, 0.0, 2.0], dtype=dt))
        w_rep, v_rep = linalg.eigh(pahoe.asarray(rep, dtype=dt, device=dev))
        np.testing.assert_allclose(w_rep.to_numpy(), np.array([-3.0, 0.0, 2.0, 2.0, 2.0], dtype=dt), rtol=rtol, atol=atol)
        np.testing.assert_allclose(v_rep.to_numpy().T @ v_rep.to_numpy(), np.eye(5, dtype=dt), rtol=rtol, atol=atol)

        # SVD across tall, square, wide, rank-deficient, zero, and batched shapes.
        for shape in ((20, 11), (15, 15), (9, 17), (3, 12, 8)):
            a_np = rng.normal(size=shape).astype(dt)
            a = pahoe.asarray(a_np, dtype=dt, device=dev)
            s_ref = np.linalg.svd(a_np, compute_uv=False)
            np.testing.assert_allclose(linalg.svdvals(a).to_numpy(), s_ref, rtol=rtol, atol=atol)
            for full_m in (False, True):
                u, s, vh = linalg.svd(a, full_matrices=full_m)
                u_np, s_np, vh_np = u.to_numpy(), s.to_numpy(), vh.to_numpy()
                np.testing.assert_allclose(s_np, s_ref, rtol=rtol, atol=atol)
                utu = np.swapaxes(u_np, -1, -2) @ u_np
                vvt = vh_np @ np.swapaxes(vh_np, -1, -2)
                np.testing.assert_allclose(utu, np.broadcast_to(np.eye(u_np.shape[-1], dtype=dt), utu.shape), rtol=rtol, atol=atol)
                np.testing.assert_allclose(vvt, np.broadcast_to(np.eye(vh_np.shape[-2], dtype=dt), vvt.shape), rtol=rtol, atol=atol)
                k = min(shape[-2], shape[-1])
                recon = (u_np[..., :, :k] * s_np[..., None, :]) @ vh_np[..., :k, :]
                np.testing.assert_allclose(recon, a_np, rtol=rtol, atol=atol)

        # Rank-deficient SVD + pinv + matrix_rank + cond + lstsq.
        rd_np = (rng.normal(size=(12, 3)) @ rng.normal(size=(3, 8))).astype(dt)
        rd = pahoe.asarray(rd_np, dtype=dt, device=dev)
        u_rd, s_rd, vh_rd = linalg.svd(rd, full_matrices=True)
        np.testing.assert_allclose(u_rd.to_numpy().T @ u_rd.to_numpy(), np.eye(12, dtype=dt), rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            (u_rd.to_numpy()[:, :8] * s_rd.to_numpy()) @ vh_rd.to_numpy(),
            rd_np,
            rtol=rtol,
            atol=atol,
        )
        assert int(linalg.matrix_rank(rd, rtol=1e-4 if dt == np.float32 else 1e-10).to_numpy()) == 3
        np.testing.assert_allclose(
            linalg.pinv(rd, rtol=1e-4 if dt == np.float32 else 1e-10).to_numpy(),
            np.linalg.pinv(rd_np, rtol=1e-4 if dt == np.float32 else 1e-10),
            rtol=rtol * 5,
            atol=atol * 5,
        )
        # Overdetermined & underdetermined lstsq.
        for ls_shape in ((15, 6), (6, 12)):
            la_np = rng.normal(size=ls_shape).astype(dt)
            lb_np = rng.normal(size=(ls_shape[0], 3)).astype(dt)
            la = pahoe.asarray(la_np, dtype=dt, device=dev)
            lb = pahoe.asarray(lb_np, dtype=dt, device=dev)
            gx, gr, grk, gs = linalg.lstsq(la, lb)
            rx, rr, rrk, rs = np.linalg.lstsq(la_np, lb_np, rcond=None)
            np.testing.assert_allclose(gx.to_numpy(), rx, rtol=rtol * 5, atol=atol * 5)
            np.testing.assert_allclose(gr.to_numpy(), rr, rtol=rtol * 5, atol=atol * 5)
            assert int(grk.to_numpy()) == int(rrk)
            np.testing.assert_allclose(gs.to_numpy(), rs, rtol=rtol, atol=atol)

        # cond & norms.
        m_np = rng.normal(size=(10, 10)).astype(dt) + np.eye(10, dtype=dt) * 2.0
        m = pahoe.asarray(m_np, dtype=dt, device=dev)
        np.testing.assert_allclose(linalg.cond(m).to_numpy(), np.linalg.cond(m_np), rtol=rtol * 5, atol=atol * 5)
        for vord in (None, 1, 2, np.inf, -np.inf, 0, 3):
            v_np = rng.normal(size=(13,)).astype(dt)
            np.testing.assert_allclose(
                linalg.norm(pahoe.asarray(v_np, dtype=dt, device=dev), ord=vord).to_numpy(),
                np.linalg.norm(v_np, ord=vord),
                rtol=rtol,
                atol=atol,
            )
        for mord in (None, "fro", 1, -1, np.inf, -np.inf, 2, -2, "nuc"):
            np.testing.assert_allclose(
                linalg.norm(m, ord=mord).to_numpy(),
                np.linalg.norm(m_np, ord=mord),
                rtol=rtol * 5,
                atol=atol * 5,
            )


def test_nep18_linalg_and_zero_transfer_residency(dev):
    rng = np.random.default_rng(6105)
    a_np = _spd(rng, (12, 12), np.float32)
    b_np = rng.normal(size=(12, 4)).astype(np.float32)
    a = pahoe.asarray(a_np, device=dev)
    b = pahoe.asarray(b_np, device=dev)

    # Direct np.linalg.* NEP-18 dispatch stays on GPU.
    assert isinstance(np.linalg.solve(a, b), pahoe.Array)
    assert isinstance(np.linalg.cholesky(a), pahoe.Array)
    assert isinstance(np.linalg.inv(a), pahoe.Array)
    assert isinstance(np.linalg.det(a), pahoe.Array)
    assert isinstance(np.linalg.slogdet(a)[0], pahoe.Array)
    assert isinstance(np.linalg.qr(a)[0], pahoe.Array)
    assert isinstance(np.linalg.eigh(a)[0], pahoe.Array)
    assert isinstance(np.linalg.svd(a)[0], pahoe.Array)
    assert isinstance(np.linalg.pinv(a), pahoe.Array)
    assert isinstance(np.linalg.norm(a), pahoe.Array)
    assert isinstance(np.linalg.matrix_rank(a), pahoe.Array)
    assert isinstance(np.linalg.multi_dot([a, a, b]), pahoe.Array)
    np.testing.assert_allclose(np.linalg.solve(a, b).to_numpy(), np.linalg.solve(a_np, b_np), rtol=1e-3, atol=1e-3)

    # Zero-transfer residency check (ops with no host error check).
    dev.reset_stats()
    tr = linalg.solve_triangular(a, b, lower=True)
    q, r = linalg.qr(a)
    w, v = linalg.eigh(a)
    sv = linalg.svdvals(a)
    nr = linalg.norm(a, ord="fro")
    sg, lg = linalg.slogdet(a)
    dt_v = linalg.det(a)
    md = linalg.multi_dot([a, q, r])
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
    assert tr.shape == b.shape and q.shape == a.shape and r.shape == a.shape
    assert w.shape == (12,) and v.shape == a.shape and sv.shape == (12,)
    assert nr.shape == () and sg.shape == () and lg.shape == () and dt_v.shape == () and md.shape == a.shape

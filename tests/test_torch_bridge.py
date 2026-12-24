"""Tests for expanded pahoe.nn kernels and pahoe.torch / torch_bridge DLPack wrappers."""

from __future__ import annotations

import sys
import types

import numpy as np
import pahoe
import pytest
from pahoe import nn
from pahoe import torch as pt


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)
        self.device = "cpu"
        self.dtype = self._arr.dtype

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def to(self, device=None, dtype=None):
        _ = device
        return _FakeTensor(self._arr.astype(dtype) if dtype is not None else self._arr)

    def __dlpack__(self, **kwargs):
        return self._arr.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._arr.__dlpack_device__()


class _FakeModule:
    def __init__(self):
        pass


def _install_fake_torch(monkeypatch):
    fake = types.ModuleType("torch")
    fake.float32 = np.float32
    fake.zeros = lambda shape, dtype=np.float32: _FakeTensor(np.zeros(shape, dtype=dtype))
    fake.ones = lambda shape, dtype=np.float32: _FakeTensor(np.ones(shape, dtype=dtype))
    fake.from_dlpack = lambda obj: _FakeTensor(np.from_dlpack(obj))
    fake.nn = types.SimpleNamespace(Module=_FakeModule, Parameter=lambda t: t)
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


def _ref_conv1d(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    B, C_in, L_in = x.shape
    C_out, cin_g, K = w.shape
    L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    out = np.zeros((B, C_out, L_out), dtype=np.float32)
    cout_g = C_out // groups
    for bi in range(B):
        for oc in range(C_out):
            g = oc // cout_g
            acc = np.full((L_out,), b[oc] if b is not None else 0.0, dtype=np.float32)
            for ci in range(cin_g):
                for k in range(K):
                    for lo in range(L_out):
                        li = lo * stride - padding + k * dilation
                        if 0 <= li < L_in:
                            acc[lo] += x[bi, g * cin_g + ci, li] * w[oc, ci, k]
            out[bi, oc] = acc
    return out


def _ref_conv2d(x, w, b=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1):
    B, C_in, H_in, W_in = x.shape
    C_out, cin_g, KH, KW = w.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    H_out = (H_in + 2 * ph - dh * (KH - 1) - 1) // sh + 1
    W_out = (W_in + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    out = np.zeros((B, C_out, H_out, W_out), dtype=np.float32)
    cout_g = C_out // groups
    for bi in range(B):
        for oc in range(C_out):
            g = oc // cout_g
            for oh in range(H_out):
                for ow in range(W_out):
                    acc = float(b[oc]) if b is not None else 0.0
                    for ci in range(cin_g):
                        for kh in range(KH):
                            ih = oh * sh - ph + kh * dh
                            if not (0 <= ih < H_in):
                                continue
                            for kw in range(KW):
                                iw = ow * sw - pw + kw * dw
                                if 0 <= iw < W_in:
                                    acc += float(x[bi, g * cin_g + ci, ih, iw]) * float(w[oc, ci, kh, kw])
                    out[bi, oc, oh, ow] = acc
    return out


@pytest.mark.vulkan
def test_conv1d_and_conv2d(device):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=(2, 4, 13)).astype(np.float32)
    w1 = rng.normal(size=(6, 2, 3)).astype(np.float32)
    b1 = rng.normal(size=(6,)).astype(np.float32)
    got1 = nn.conv1d(
        pahoe.asarray(x1, device=device),
        pahoe.asarray(w1, device=device),
        pahoe.asarray(b1, device=device),
        stride=2,
        padding=1,
        dilation=2,
        groups=2,
    )
    ref1 = _ref_conv1d(x1, w1, b1, stride=2, padding=1, dilation=2, groups=2)
    np.testing.assert_allclose(got1.to_numpy(), ref1, rtol=1e-4, atol=1e-4)

    x2 = rng.normal(size=(2, 4, 7, 8)).astype(np.float32)
    w2 = rng.normal(size=(6, 2, 3, 3)).astype(np.float32)
    b2 = rng.normal(size=(6,)).astype(np.float32)
    got2 = nn.conv2d(
        pahoe.asarray(x2, device=device),
        pahoe.asarray(w2, device=device),
        pahoe.asarray(b2, device=device),
        stride=(2, 1),
        padding=(1, 1),
        dilation=(1, 2),
        groups=2,
    )
    ref2 = _ref_conv2d(x2, w2, b2, stride=(2, 1), padding=(1, 1), dilation=(1, 2), groups=2)
    np.testing.assert_allclose(got2.to_numpy(), ref2, rtol=1e-4, atol=1e-4)


@pytest.mark.vulkan
def test_pool2d_and_norms(device):
    rng = np.random.default_rng(1)
    x_np = rng.normal(size=(2, 4, 6, 6)).astype(np.float32)
    x = pahoe.asarray(x_np, device=device)

    mp = nn.max_pool2d(x, 2, stride=2).to_numpy()
    ap = nn.avg_pool2d(x, 2, stride=2).to_numpy()
    ref_mp = x_np.reshape(2, 4, 3, 2, 3, 2).max(axis=(3, 5))
    ref_ap = x_np.reshape(2, 4, 3, 2, 3, 2).mean(axis=(3, 5))
    np.testing.assert_allclose(mp, ref_mp, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ap, ref_ap, rtol=1e-5, atol=1e-5)

    # Padded avg_pool2d count_include_pad False vs True
    ap_no = nn.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False).to_numpy()
    ap_yes = nn.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=True).to_numpy()
    assert abs(float(ap_no[0, 0, 0, 0])) >= abs(float(ap_yes[0, 0, 0, 0])) - 1e-6

    # GroupNorm
    w_np = rng.normal(size=(4,)).astype(np.float32)
    b_np = rng.normal(size=(4,)).astype(np.float32)
    gn = nn.group_norm(
        x, 2, pahoe.asarray(w_np, device=device), pahoe.asarray(b_np, device=device), eps=1e-5
    ).to_numpy()
    xg = x_np.reshape(2, 2, 2, 6, 6)
    mu = xg.mean(axis=(2, 3, 4), keepdims=True)
    var = xg.var(axis=(2, 3, 4), keepdims=True)
    ref_gn = ((xg - mu) / np.sqrt(var + 1e-5)).reshape(2, 4, 6, 6) * w_np[None, :, None, None] + b_np[None, :, None, None]
    np.testing.assert_allclose(gn, ref_gn, rtol=1e-4, atol=1e-4)

    # BatchNorm (both running stats and batch stats)
    rm = rng.normal(size=(4,)).astype(np.float32)
    rv = rng.uniform(0.5, 2.0, size=(4,)).astype(np.float32)
    bn_eval = nn.batch_norm(
        x,
        pahoe.asarray(rm, device=device),
        pahoe.asarray(rv, device=device),
        pahoe.asarray(w_np, device=device),
        pahoe.asarray(b_np, device=device),
    ).to_numpy()
    ref_bn = (x_np - rm[None, :, None, None]) / np.sqrt(rv[None, :, None, None] + 1e-5)
    ref_bn = ref_bn * w_np[None, :, None, None] + b_np[None, :, None, None]
    np.testing.assert_allclose(bn_eval, ref_bn, rtol=1e-4, atol=1e-4)

    bn_train = nn.batch_norm(x).to_numpy()
    np.testing.assert_allclose(bn_train.mean(axis=(0, 2, 3)), 0.0, atol=1e-4)
    np.testing.assert_allclose(bn_train.var(axis=(0, 2, 3)), 1.0, atol=1e-3)


@pytest.mark.vulkan
def test_embedding_rope_swiglu_losses_adamw(device):
    rng = np.random.default_rng(2)
    # Embedding
    w_emb = rng.normal(size=(10, 6)).astype(np.float32)
    ids = np.array([[0, 3, 9], [2, 2, 5]], dtype=np.int32)
    emb_out = nn.embedding(pahoe.asarray(w_emb, device=device), pahoe.asarray(ids, dtype=pahoe.int32, device=device))
    np.testing.assert_allclose(emb_out.to_numpy(), w_emb[ids], atol=1e-6)

    # RoPE preserves vector norms
    xr = pahoe.asarray(rng.normal(size=(2, 4, 8)).astype(np.float32), device=device)
    yr = nn.rope(xr)
    np.testing.assert_allclose(
        np.linalg.norm(yr.to_numpy(), axis=-1),
        np.linalg.norm(xr.to_numpy(), axis=-1),
        rtol=1e-4,
        atol=1e-4,
    )

    # SwiGLU
    g_np = rng.normal(size=(4, 5)).astype(np.float32)
    u_np = rng.normal(size=(4, 5)).astype(np.float32)
    sw = nn.swiglu(pahoe.asarray(g_np, device=device), pahoe.asarray(u_np, device=device)).to_numpy()
    ref_sw = (g_np / (1.0 + np.exp(-g_np))) * u_np
    np.testing.assert_allclose(sw, ref_sw, rtol=1e-4, atol=1e-4)

    # Losses
    logits_np = rng.normal(size=(5, 4)).astype(np.float32)
    tgts_np = np.array([0, 3, -100, 1, 2], dtype=np.int32)
    ce = nn.cross_entropy(
        pahoe.asarray(logits_np, device=device),
        pahoe.asarray(tgts_np, dtype=pahoe.int32, device=device),
        ignore_index=-100,
    ).to_numpy()
    valid_losses = []
    for r in range(5):
        t = int(tgts_np[r])
        if t == -100:
            continue
        row = logits_np[r] - logits_np[r].max()
        valid_losses.append(-(row[t] - np.log(np.exp(row).sum())))
    np.testing.assert_allclose(ce, np.mean(valid_losses), rtol=1e-4, atol=1e-4)

    y_bin = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    z_bin = rng.normal(size=(4,)).astype(np.float32)
    bce = nn.bce_with_logits(pahoe.asarray(z_bin, device=device), pahoe.asarray(y_bin, device=device)).to_numpy()
    ref_bce = np.mean(np.logaddexp(0.0, z_bin) - y_bin * z_bin)
    np.testing.assert_allclose(bce, ref_bce, rtol=1e-4, atol=1e-4)

    a_np = rng.normal(size=(6,)).astype(np.float32)
    b_np = rng.normal(size=(6,)).astype(np.float32)
    a = pahoe.asarray(a_np, device=device)
    b = pahoe.asarray(b_np, device=device)
    np.testing.assert_allclose(nn.mse_loss(a, b).to_numpy(), np.mean((a_np - b_np) ** 2), rtol=1e-4)
    np.testing.assert_allclose(nn.l1_loss(a, b).to_numpy(), np.mean(np.abs(a_np - b_np)), rtol=1e-4)
    diff = np.abs(a_np - b_np)
    ref_sl1 = np.mean(np.where(diff < 1.0, 0.5 * diff**2, diff - 0.5))
    np.testing.assert_allclose(nn.smooth_l1_loss(a, b, beta=1.0).to_numpy(), ref_sl1, rtol=1e-4)

    # Fused AdamW step
    p_np = rng.normal(size=(16,)).astype(np.float32)
    grad_np = rng.normal(size=(16,)).astype(np.float32)
    m_np = np.zeros((16,), dtype=np.float32)
    v_np = np.zeros((16,), dtype=np.float32)
    p_gpu, m_gpu, v_gpu = nn.adamw_step(
        pahoe.asarray(p_np.copy(), device=device),
        pahoe.asarray(grad_np, device=device),
        pahoe.asarray(m_np, device=device),
        pahoe.asarray(v_np, device=device),
        step=1,
        lr=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )
    m_ref = 0.1 * grad_np
    v_ref = 0.001 * (grad_np**2)
    p_ref = p_np * (1.0 - 1e-2 * 0.01) - 1e-2 * ((m_ref / 0.1) / (np.sqrt(v_ref / 0.001) + 1e-8))
    np.testing.assert_allclose(m_gpu.to_numpy(), m_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(v_gpu.to_numpy(), v_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_gpu.to_numpy(), p_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.vulkan
def test_torch_facade_lazy_and_dlpack_wrappers(device, monkeypatch):
    # Missing torch -> actionable ImportError
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="pip install torch"):
        pt.torch_conv2d(None, None, device=device)

    _install_fake_torch(monkeypatch)
    rng = np.random.default_rng(3)

    conv_mod = pt.torch_conv2d_module(2, 3, 3, padding=1, device=device)
    conv_mod.weight = _FakeTensor(rng.normal(size=(3, 2, 3, 3)).astype(np.float32))
    conv_mod.bias = _FakeTensor(rng.normal(size=(3,)).astype(np.float32))
    x = _FakeTensor(rng.normal(size=(1, 2, 5, 5)).astype(np.float32))
    y = conv_mod.forward(x)
    assert y._arr.shape == (1, 3, 5, 5)
    np.testing.assert_allclose(y._arr, _ref_conv2d(x._arr, conv_mod.weight._arr, conv_mod.bias._arr, padding=(1, 1)), rtol=1e-4, atol=1e-4)

    emb_mod = pt.torch_embedding_module(8, 4, device=device)
    emb_mod.weight = _FakeTensor(rng.normal(size=(8, 4)).astype(np.float32))
    out_e = emb_mod.forward(_FakeTensor(np.array([0, 3, 7], dtype=np.int32)))
    np.testing.assert_allclose(out_e._arr, emb_mod.weight._arr[[0, 3, 7]], atol=1e-6)

    # torch_linalg bridge
    A_np = rng.normal(size=(4, 4)).astype(np.float32)
    spd = (A_np @ A_np.T + np.eye(4, dtype=np.float32)).astype(np.float32)
    L_t = pt.torch_linalg("cholesky", _FakeTensor(spd), device=device)
    np.testing.assert_allclose(L_t._arr, np.linalg.cholesky(spd), rtol=1e-4, atol=1e-4)

    # torch_adamw_step wrapper
    p_t = _FakeTensor(np.ones((4,), dtype=np.float32))
    g_t = _FakeTensor(np.full((4,), 0.5, dtype=np.float32))
    m_t = _FakeTensor(np.zeros((4,), dtype=np.float32))
    v_t = _FakeTensor(np.zeros((4,), dtype=np.float32))
    p2, m2, v2 = pt.torch_adamw_step(p_t, g_t, m_t, v_t, step=1, lr=1e-2, device=device)
    assert p2._arr.shape == (4,) and np.all(p2._arr < 1.0)

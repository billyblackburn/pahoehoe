"""Tests for the optional PyTorch <-> Slang autograd bridge."""

from __future__ import annotations

import struct
import subprocess
import sys

import pahoe
import pytest

_SILU_SLANG = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> y_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dx_buf;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dw_buf;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> db_buf;

struct Params { uint n; };
[[vk::push_constant]]
ConstantBuffer<Params> pc;

[Differentiable]
float silu_unit(float x, float w, float b) {
    float z = w * x + b;
    return z / (1.0f + exp(-z));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void silu_fwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    y_buf[i] = silu_unit(x_buf[i], w_buf[i], b_buf[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void silu_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float x = x_buf[i];
    float w = w_buf[i];
    float b = b_buf[i];
    DifferentialPair<float> dx = diffPair(x);
    DifferentialPair<float> dw = diffPair(w);
    DifferentialPair<float> db = diffPair(b);
    bwd_diff(silu_unit)(dx, dw, db, dy_buf[i]);
    dx_buf[i] = dx.d;
    dw_buf[i] = dw.d;
    db_buf[i] = db.d;
}
"""


def _make_silu_op(torch, dev, *, device=None):
    k_fwd = pahoe.compile_kernel(_SILU_SLANG, entry="silu_fwd", device=dev)
    k_bwd = pahoe.compile_kernel(_SILU_SLANG, entry="silu_bwd", device=dev)

    def fwd(x: pahoe.Array, w: pahoe.Array, b: pahoe.Array) -> pahoe.Array:
        y = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
        n = x.size
        k_fwd.dispatch(
            [x, w, b, x, y, y, y, y],
            ((n + 63) // 64, 1, 1),
            push=struct.pack("<I", n),
        )
        return y

    def bwd(
        grad_out: pahoe.Array, x: pahoe.Array, w: pahoe.Array, b: pahoe.Array
    ) -> tuple[pahoe.Array, pahoe.Array, pahoe.Array]:
        dx = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
        dw = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
        db = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
        n = x.size
        k_bwd.dispatch(
            [x, w, b, grad_out, x, dx, dw, db],
            ((n + 63) // 64, 1, 1),
            push=struct.pack("<I", n),
        )
        return dx, dw, db

    target_device = dev if device is None else device
    return pahoe.torch_slang_op(fwd, bwd, device=target_device, name="SlangSiluTest")


def test_missing_torch_raises_actionable_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="pip install torch"):
        pahoe.torch_slang_op(lambda x: x, lambda g, x: g)


def test_torch_facades_do_not_eagerly_import_torch():
    code = (
        "import sys, pahoe; "
        "import pahoe.torch, pahoe.torch_bridge; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert callable(pahoe.torch_slang_op); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "ok"


@pytest.mark.vulkan
def test_torch_slang_op_forward_and_backward_match_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    with pahoe.Device(0) as dev:
        op = _make_silu_op(torch, dev)
        x = torch.linspace(-2.0, 2.0, 19, dtype=torch.float32, requires_grad=True)
        w = torch.linspace(0.7, 1.4, 19, dtype=torch.float32, requires_grad=True)
        b = torch.linspace(-0.5, 0.3, 19, dtype=torch.float32, requires_grad=True)
        dy = torch.linspace(-1.0, 1.0, 19, dtype=torch.float32)

        y = op(x, w, b)
        assert isinstance(y, torch.Tensor)
        assert y.device == x.device and y.dtype == x.dtype
        y.backward(dy)

        xr = x.detach().clone().requires_grad_(True)
        wr = w.detach().clone().requires_grad_(True)
        br = b.detach().clone().requires_grad_(True)
        yr = F.silu(wr * xr + br)
        yr.backward(dy)

        torch.testing.assert_close(y.detach(), yr.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w.grad, wr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.grad, br.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.vulkan
def test_torch_slang_op_noncontiguous_and_no_grad_paths():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    with pahoe.Device(0) as dev:
        op = _make_silu_op(torch, dev)
        base = torch.linspace(-1.5, 1.5, 32, dtype=torch.float32).reshape(4, 8).requires_grad_(True)
        x = base.t()  # non-contiguous (8, 4)
        assert not x.is_contiguous()
        w = torch.full((8, 4), 1.2, dtype=torch.float32, requires_grad=True)
        b = torch.full((8, 4), -0.3, dtype=torch.float32, requires_grad=True)
        y = op(x, w, b)
        dy = torch.ones_like(y)
        y.backward(dy)
        assert base.grad is not None and base.grad.shape == base.shape
        xr = base.detach().clone().requires_grad_(True)
        wr = w.detach().clone().requires_grad_(True)
        br = b.detach().clone().requires_grad_(True)
        F.silu(wr * xr.t() + br).backward(dy)
        torch.testing.assert_close(base.grad, xr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w.grad, wr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.grad, br.grad, rtol=1e-5, atol=1e-5)

        with torch.no_grad():
            out = op(x.detach(), w.detach(), b.detach())
        assert not out.requires_grad
        torch.testing.assert_close(out, F.silu(w.detach() * x.detach() + b.detach()), rtol=1e-5, atol=1e-5)


@pytest.mark.vulkan
def test_torch_slang_op_gradient_accumulation_and_none_grads():
    torch = pytest.importorskip("torch")

    with pahoe.Device(0) as dev:
        op = _make_silu_op(torch, dev)
        x = torch.linspace(-1.0, 1.0, 12, dtype=torch.float32, requires_grad=True)
        w = torch.full((12,), 1.1, dtype=torch.float32, requires_grad=True)
        b = torch.full((12,), 0.2, dtype=torch.float32, requires_grad=True)
        y1 = op(x, w, b)
        y2 = op(x, w, b)
        (y1.sum() + 2.0 * y2.sum()).backward()
        xr = x.detach().clone().requires_grad_(True)
        wr = w.detach().clone().requires_grad_(True)
        br = b.detach().clone().requires_grad_(True)
        yr = torch.nn.functional.silu(wr * xr + br)
        (yr.sum() + 2.0 * yr.sum()).backward()
        torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w.grad, wr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.grad, br.grad, rtol=1e-5, atol=1e-5)

        # backward returning None marks no gradient for inputs.
        op_none = pahoe.torch_slang_op(
            lambda arr: arr * 2.0,
            lambda grad_out, arr: None,
            device=dev,
            name="NoGradOp",
        )
        z = torch.ones(6, dtype=torch.float32, requires_grad=True)
        out = op_none(z)
        out.sum().backward()
        assert z.grad is None


@pytest.mark.vulkan
def test_torch_slang_op_validation_and_use_device_scoping():
    torch = pytest.importorskip("torch")

    with pahoe.use_device(0) as dev:
        bad_fwd = pahoe.torch_slang_op(lambda x: "not an array", lambda g, x: g, device=dev)
        with pytest.raises(TypeError, match="must return a pahoe.Array"):
            bad_fwd(torch.ones(4, dtype=torch.float32))

        op_wrong_count = pahoe.torch_slang_op(
            lambda x, y: x + y,
            lambda grad_out, x, y: (grad_out,),  # wrong: 1 gradient for 2 inputs
            device=dev,
            name="WrongGradCount",
        )
        a = torch.ones(4, dtype=torch.float32, requires_grad=True)
        b = torch.ones(4, dtype=torch.float32, requires_grad=True)
        with pytest.raises(ValueError, match="returned 1 gradients for 2 inputs"):
            op_wrong_count(a, b).sum().backward()

        with pytest.raises(TypeError, match="torch.Tensor"):
            bad_fwd(torch.ones(4, dtype=torch.float32), 3.0)

        # Device resolved via pahoe.use_device() when device=None; backward reuses it.
        op_scoped = pahoe.torch_slang_op(
            lambda x: x * 3.0,
            lambda grad_out, x: grad_out * 3.0,
            name="ScopedOp",
        )
        x = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
        out = op_scoped(x)
        out.sum().backward()
        torch.testing.assert_close(out.detach(), torch.tensor([3.0, 6.0]))
        torch.testing.assert_close(x.grad, torch.tensor([3.0, 3.0]))
        assert dev.stats().dispatches > 0

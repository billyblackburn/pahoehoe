"""PyTorch autograd over a ``[Differentiable]`` Slang kernel via ``bwd_diff()``.

Stepping in for: writing a paired PyTorch ``torch.autograd.Function`` plus manual
derivative code for a custom op. Slang owns the forward + reverse-mode derivative
math (``[Differentiable]`` + ``bwd_diff()``); ``pahoe.torch_slang_op`` exposes the
forward/backward Vulkan callables as a torch.autograd.Function so ordinary
``loss.backward()`` / ``torch.optim`` training loops work unchanged.

Requires optional PyTorch:
    pip install torch

Run:
    python examples/integrations/dlpack/torch_slang_autograd_example.py
"""

from __future__ import annotations

import struct

import pahoe

_SILU_AFFINE_SLANG = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> y_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dx_buf;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dw_buf;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> db_buf;

struct Params {
    uint n;
};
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


def main() -> None:
    # Check optional dependency before creating any Vulkan resources.
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise SystemExit("torch_slang_autograd_example.py requires PyTorch: pip install torch") from exc

    torch.manual_seed(0)

    with pahoe.Device(0) as dev:
        k_fwd = pahoe.compile_kernel(_SILU_AFFINE_SLANG, entry="silu_fwd", device=dev)
        k_bwd = pahoe.compile_kernel(_SILU_AFFINE_SLANG, entry="silu_bwd", device=dev)

        def _flat_f32(name: str, arr: pahoe.Array) -> pahoe.Array:
            if arr.dtype != pahoe.float32:
                raise TypeError(f"{name} must be float32 for this Slang kernel, got {arr.dtype}")
            return arr

        def forward_fn(x: pahoe.Array, w_elem: pahoe.Array, b_elem: pahoe.Array) -> pahoe.Array:
            x = _flat_f32("x", x)
            if w_elem.shape != x.shape or b_elem.shape != x.shape:
                raise ValueError("x, w_elem, and b_elem must have the same shape")
            y = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
            n = x.size
            k_fwd.dispatch(
                [x, w_elem, b_elem, x, y, y, y, y],
                ((n + 63) // 64, 1, 1),
                push=struct.pack("<I", n),
            )
            return y

        def backward_fn(
            grad_out: pahoe.Array, x: pahoe.Array, w_elem: pahoe.Array, b_elem: pahoe.Array
        ) -> tuple[pahoe.Array, pahoe.Array, pahoe.Array]:
            dx = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
            dw = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
            db = pahoe.zeros(x.shape, dtype=pahoe.float32, device=dev)
            n = x.size
            k_bwd.dispatch(
                [x, w_elem, b_elem, grad_out, x, dx, dw, db],
                ((n + 63) // 64, 1, 1),
                push=struct.pack("<I", n),
            )
            return dx, dw, db

        slang_silu = pahoe.torch_slang_op(
            forward_fn, backward_fn, device=dev, name="SlangSiluAffine"
        )

        # 1. One-step gradient parity against PyTorch's native SiLU autograd.
        x_t = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32, requires_grad=True)
        w_t = torch.full((16,), 1.3, dtype=torch.float32, requires_grad=True)
        b_t = torch.full((16,), -0.2, dtype=torch.float32, requires_grad=True)
        dy_t = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
        y_t = slang_silu(x_t, w_t, b_t)
        assert isinstance(y_t, torch.Tensor)
        y_t.backward(dy_t)

        xr = x_t.detach().clone().requires_grad_(True)
        wr = w_t.detach().clone().requires_grad_(True)
        br = b_t.detach().clone().requires_grad_(True)
        yr = F.silu(wr * xr + br)
        yr.backward(dy_t)
        torch.testing.assert_close(y_t.detach(), yr.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_t.grad, xr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w_t.grad, wr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b_t.grad, br.grad, rtol=1e-5, atol=1e-5)

        # 2. Fit scalar parameters (w, b) in y = SiLU(w * x + b) with a torch.optim loop.
        x_fit = torch.linspace(-2.5, 2.5, 128, dtype=torch.float32)
        target = F.silu(1.7 * x_fit - 0.4)
        w_param = torch.nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        b_param = torch.nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        opt = torch.optim.SGD([w_param, b_param], lr=0.35)
        initial_loss = None
        for _ in range(160):
            opt.zero_grad()
            pred = slang_silu(x_fit, w_param.expand_as(x_fit), b_param.expand_as(x_fit))
            loss = torch.mean((pred - target) ** 2)
            if initial_loss is None:
                initial_loss = float(loss.detach())
            loss.backward()
            opt.step()
        final_loss = float(loss.detach())
        assert final_loss < 0.1 * initial_loss, (initial_loss, final_loss)
        assert abs(float(w_param.detach()) - 1.7) < 0.08, float(w_param.detach())
        assert abs(float(b_param.detach()) + 0.4) < 0.08, float(b_param.detach())

        # 3. Inference mode / no-grad path still works without building a graph.
        with torch.no_grad():
            inference = slang_silu(x_fit, w_param.expand_as(x_fit), b_param.expand_as(x_fit))
        assert not inference.requires_grad
        torch.testing.assert_close(
            inference, F.silu(w_param.detach() * x_fit + b_param.detach()), rtol=1e-5, atol=1e-5
        )

        # 4. torch.library.custom_op + torch.compile(..., fullgraph=True) with zero graph breaks.
        custom_silu = pahoe.torch_custom_op(
            "example_silu_affine", forward_fn, backward_fn, device=dev
        )
        compiled_step = pahoe.torch_compile_slang(
            lambda x, w, b: (custom_silu(x, w, b) * 0.5).sum(),
            fullgraph=True,
            backend="aot_eager",
        )
        xc = x_t.detach().clone().requires_grad_(True)
        wc = w_t.detach().clone().requires_grad_(True)
        bc = b_t.detach().clone().requires_grad_(True)
        compiled_loss = compiled_step(xc, wc, bc)
        compiled_loss.backward()
        torch.testing.assert_close(
            compiled_loss.detach(), (F.silu(w_t.detach() * x_t.detach() + b_t.detach()) * 0.5).sum(), rtol=1e-5, atol=1e-5
        )
        assert xc.grad is not None and wc.grad is not None and bc.grad is not None

    print(
        "torch_slang_autograd_example.py OK "
        f"(initial_loss={initial_loss:.4f}, final_loss={final_loss:.5f}, "
        f"w={float(w_param.detach()):.3f}, b={float(b_param.detach()):.3f}, "
        "torch.compile fullgraph=True OK)"
    )


if __name__ == "__main__":
    main()

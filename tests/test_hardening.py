"""Hardening, concurrency, buffer-pool stability, and boundary-condition tests under VVL."""

from __future__ import annotations

import concurrent.futures
import struct

import numpy as np
import pahoe
import pytest


def test_multithreaded_shared_device_dispatch_and_pool(device):
    """4 threads sharing one pahoe.Device run dispatches & buffer pool alloc/free race-free."""
    kern = pahoe.compile_kernel(
        """
        [[vk::binding(0, 0)]] StructuredBuffer<float> x;
        [[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
        struct P { uint n; float scale; };
        [[vk::push_constant]] ConstantBuffer<P> pc;
        [shader("compute")] [numthreads(64, 1, 1)]
        void mul_k(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.scale + 1.0f;
        }
        """,
        device=device,
    )

    def _worker(tid: int) -> None:
        rng = np.random.default_rng(100 + tid)
        for it in range(12):
            n = 128 + ((tid * 37 + it * 19) % 512)
            x_np = rng.normal(size=n).astype(np.float32)
            s = float(tid + 1) * 0.5 + it * 0.1
            x_gpu = pahoe.asarray(x_np, device=device)
            out_gpu = pahoe.zeros((n,), device=device)
            kern(x=x_gpu, out=out_gpu, scale=s)
            got = out_gpu.to_numpy()
            np.testing.assert_allclose(got, x_np * s + 1.0, rtol=1e-4, atol=1e-4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, i) for i in range(4)]
        for f in futs:
            f.result()


def test_batched_elementwise_chain_reuses_intra_batch_buffers(device):
    """Temporary buffers dropped inside one open batch are reused instead of pool-churned."""
    rng = np.random.default_rng(41)
    an = rng.normal(size=1000).astype(np.float32)
    bn = rng.normal(size=1000).astype(np.float32)
    cn = rng.normal(size=1000).astype(np.float32)
    a = pahoe.asarray(an, device=device)
    b = pahoe.asarray(bn, device=device)
    c = pahoe.asarray(cn, device=device)
    device.sync()
    device.trim_pool()
    before = device.memory_info()["total_allocs"]
    for _ in range(50):
        y = a + b * c + pahoe.sin(a)
    got = y.to_numpy()
    info = device.memory_info()
    # 50 iterations x 4 ops would allocate 200 live temporaries without intra-batch reuse.
    assert info["total_allocs"] - before <= 12
    assert info["pending_bytes"] == 0
    np.testing.assert_allclose(got, an + bn * cn + np.sin(an), rtol=1e-5, atol=1e-5)


def test_buffer_pool_churn_and_trim_pool_clean(device):
    """Rapid mixed-size buffer alloc/free churn + trim_pool() stays clean under VVL."""
    sizes = [1, 7, 63, 256, 1003, 4096, 16384, 65536]
    for i in range(120):
        sz = sizes[i % len(sizes)]
        arr = pahoe.full((sz,), float(i % 13), device=device)
        if i % 15 == 0:
            got = arr.to_numpy()
            assert got.shape == (sz,)
            assert float(got[-1]) == float(i % 13)
        del arr
        if i % 40 == 39:
            device.trim_pool()

    device.trim_pool()
    # Device still works cleanly after full pool trim
    check = (pahoe.ones((17,), device=device) * 4.0).to_numpy()
    np.testing.assert_allclose(check, np.full((17,), 4.0, dtype=np.float32))


@pytest.mark.parametrize("n", [1, 7, 31, 63, 65, 255, 257, 1003])
def test_array_and_ml_non_aligned_prime_shapes(device, n):
    """Non-power-of-two / prime shapes pass across Array ops, reductions, softmax, and rmsnorm."""
    rng = np.random.default_rng(n)
    x_np = rng.normal(size=(3, n)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32)

    x = pahoe.asarray(x_np, device=device)
    w = pahoe.asarray(w_np, device=device)

    # Reductions
    np.testing.assert_allclose(x.sum(axis=-1).to_numpy(), x_np.sum(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(x.mean(axis=-1).to_numpy(), x_np.mean(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(x.argmax(axis=-1).to_numpy(), np.argmax(x_np, axis=-1).astype(np.int32))

    # Softmax & RMSNorm
    shifted = x_np - x_np.max(axis=-1, keepdims=True)
    sm_ref = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(pahoe.nn.softmax(x).to_numpy(), sm_ref, rtol=1e-4, atol=1e-4)

    rms_ref = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6) * w_np
    np.testing.assert_allclose(pahoe.nn.rmsnorm(x, w).to_numpy(), rms_ref, rtol=1e-4, atol=1e-4)


def test_matmul_and_fused_attention_odd_dimensions(device):
    """Non-tile-aligned matmul (13x19 @ 19x17) and odd head-dim/seq fused_attention (1x2x13x37)."""
    rng = np.random.default_rng(77)
    a_np = rng.normal(size=(13, 19)).astype(np.float32)
    b_np = rng.normal(size=(19, 17)).astype(np.float32)
    c = (pahoe.asarray(a_np, device=device) @ pahoe.asarray(b_np, device=device)).to_numpy()
    np.testing.assert_allclose(c, a_np @ b_np, rtol=1e-4, atol=1e-4)

    B, H, N_q, M_k, D = 1, 2, 13, 19, 37
    q_np = rng.normal(scale=0.5, size=(B, H, N_q, D)).astype(np.float32)
    k_np = rng.normal(scale=0.5, size=(B, H, M_k, D)).astype(np.float32)
    v_np = rng.normal(scale=0.5, size=(B, H, M_k, D)).astype(np.float32)
    q = pahoe.asarray(q_np, device=device)
    k = pahoe.asarray(k_np, device=device)
    v = pahoe.asarray(v_np, device=device)

    for causal in (False, True):
        out = pahoe.nn.fused_attention(q, k, v, causal=causal).to_numpy()
        sc = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) / np.sqrt(float(D))
        if causal:
            qi = np.arange(N_q)[:, None]
            kj = np.arange(M_k)[None, :]
            sc = np.where(kj > qi, -1e9, sc)
        sc -= sc.max(axis=-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=-1, keepdims=True)
        ref = np.matmul(p, v_np)
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_safetensors_error_handling_and_edge_cases(device, tmp_path):
    """Safetensors validates truncated files, oversized headers, F16 upcast, and 0-element tensors."""
    pahoe_safetensors = pytest.importorskip("pahoe_workloads.safetensors")
    # Truncated file
    bad_trunc = tmp_path / "trunc.safetensors"
    bad_trunc.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="shorter than 8-byte"):
        pahoe_safetensors.load_safetensors(bad_trunc)

    # Oversized header (>100 MiB safety cap)
    bad_big = tmp_path / "huge_hdr.safetensors"
    bad_big.write_bytes(struct.pack("<Q", 200 * 1024 * 1024))
    with pytest.raises(ValueError, match="100 MiB"):
        pahoe_safetensors.load_safetensors(bad_big)

    # F16 upcast + 0-element tensor
    f16_src = np.array([0.5, -1.25, 3.5], dtype=np.float16)
    empty_src = np.zeros((0, 4), dtype=np.float32)
    st_path = pahoe_safetensors.save_safetensors({"half": f16_src, "empty": empty_src}, tmp_path / "edge.safetensors")

    loaded_np = pahoe_safetensors.load_safetensors(st_path, as_numpy=True)
    assert loaded_np["half"].dtype == np.float32
    np.testing.assert_allclose(loaded_np["half"], f16_src.astype(np.float32))
    assert loaded_np["empty"].shape == (0, 4)

    loaded_gpu = pahoe_safetensors.load_safetensors(st_path, device=device)
    np.testing.assert_allclose(loaded_gpu["half"].to_numpy(), f16_src.astype(np.float32))

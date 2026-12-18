"""Gradient parity, training convergence, and checkpoint tests for pahoe.mini_llama."""

from __future__ import annotations

import numpy as np
from pahoe.mini_llama import (
    BUILTIN_CORPORA,
    CharTokenizer,
    MiniLlama,
    MiniLlamaConfig,
)


def _eval_loss_only(model: MiniLlama, x: np.ndarray, y: np.ndarray) -> float:
    logits, _ = model.forward(x, save_cache=False)
    arr = logits.to_numpy().astype(np.float64)
    tgt = y.reshape(-1)
    arr -= np.max(arr, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(arr), axis=-1))
    return float(np.mean(lse - arr[np.arange(len(tgt)), tgt]))


def test_mini_llama_backward_matches_finite_differences(device):
    """Verify every GPU backward kernel (embed, RMSNorm, RoPE, causal softmax, SwiGLU bwd_diff, CE)."""
    tok = CharTokenizer(list("abcdefgh"))
    cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_layers=1, d_ff=24, seq_len=6)
    model = MiniLlama(cfg, tok, seed=7, device=device)

    rng = np.random.default_rng(11)
    x = rng.integers(0, tok.vocab_size, size=(2, cfg.seq_len), dtype=np.int32)
    y = rng.integers(0, tok.vocab_size, size=(2, cfg.seq_len), dtype=np.int32)

    loss_gpu = model.forward_backward(x, y)
    loss_ref = _eval_loss_only(model, x, y)
    assert abs(loss_gpu - loss_ref) < 1e-5

    eps = 2e-3
    # Spot-check finite-difference gradients across every distinct parameter group
    for name in (
        "lm_head",
        "rms_f",
        "l0.w_down",
        "l0.w_gate",
        "l0.w_up",
        "l0.rms2",
        "l0.wo",
        "l0.wq",
        "l0.wk",
        "l0.wv",
        "l0.rms1",
        "tok_emb",
    ):
        g_gpu = model._grads[name].to_numpy()
        p_orig = model.params[name].to_numpy().copy()
        # Pick 3 indices (including one active token for tok_emb)
        if name == "tok_emb":
            idxs = [(int(x[0, 0]), 0), (int(x[0, 1]), 5), (int(x[1, 2]), 11)]
        elif p_orig.ndim == 1:
            idxs = [(0,), (p_orig.shape[0] // 2,), (p_orig.shape[0] - 1,)]
        else:
            idxs = [(0, 0), (p_orig.shape[0] // 2, p_orig.shape[1] // 2), (p_orig.shape[0] - 1, p_orig.shape[1] - 1)]

        for idx in idxs:
            p_plus = p_orig.copy()
            p_plus[idx] += eps
            model.params[name].buffer.upload(p_plus)
            lp = _eval_loss_only(model, x, y)

            p_minus = p_orig.copy()
            p_minus[idx] -= eps
            model.params[name].buffer.upload(p_minus)
            lm = _eval_loss_only(model, x, y)

            model.params[name].buffer.upload(p_orig)
            fd = (lp - lm) / (2.0 * eps)
            got = float(g_gpu[idx])
            assert abs(got - fd) < 2e-3, f"grad mismatch for {name}{idx}: gpu={got:.6f} vs fd={fd:.6f}"


def test_mini_llama_trains_converges_and_checkpoints(device, tmp_path):
    """Train Mini-Llama on Vulkan GPU, verify sharp loss drop, checkpoint round-trip, and sampling."""
    text = BUILTIN_CORPORA["Volcano & Vulkan Lore"]
    tok = CharTokenizer.from_text(text)
    cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=48, n_heads=4, n_layers=1, d_ff=128, seq_len=32)
    model = MiniLlama(cfg, tok, seed=42, device=device)

    res = model.train(text, steps=40, batch_size=8, lr=5e-3, seed=42)
    assert len(res.losses) == 40
    assert res.losses[-1] < res.losses[0] * 0.6, f"Loss did not drop enough: {res.losses[0]:.3f} -> {res.losses[-1]:.3f}"

    sample1 = model.generate("Pahoehoe", max_new_tokens=30, temperature=0.7, top_k=10, seed=99)
    assert sample1.startswith("Pahoehoe")
    assert len(sample1) == len("Pahoehoe") + 30

    ckpt = model.save_checkpoint(tmp_path / "mini_llama.npz")
    reloaded = MiniLlama.load_checkpoint(ckpt, device=device)
    sample2 = reloaded.generate("Pahoehoe", max_new_tokens=30, temperature=0.7, top_k=10, seed=99)
    assert sample1 == sample2
    assert reloaded.step_num == 40

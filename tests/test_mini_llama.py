"""Gradient parity, training convergence, and checkpoint tests for pahoe_workloads.mini_llama."""

from __future__ import annotations

import numpy as np
import pytest

_ml = pytest.importorskip("pahoe_workloads.mini_llama")
BUILTIN_CORPORA = _ml.BUILTIN_CORPORA
CharTokenizer = _ml.CharTokenizer
MiniLlama = _ml.MiniLlama
MiniLlamaConfig = _ml.MiniLlamaConfig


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

    # Pickle-free .safetensors round-trip
    st_ckpt = model.save_safetensors(tmp_path / "mini_llama.safetensors")
    reloaded_st = MiniLlama.load_safetensors(st_ckpt, device=device)
    sample3 = reloaded_st.generate("Pahoehoe", max_new_tokens=30, temperature=0.7, top_k=10, seed=99)
    assert sample3 == sample1
    assert reloaded_st.step_num == 40


def _write_bf16_safetensors(tensors: dict[str, np.ndarray], path) -> None:
    """Write a spec-compliant BF16 .safetensors file (matching HuggingFace Llama checkpoints)."""
    import json
    import struct

    header = {"__metadata__": {"format": "pt"}}
    payloads = []
    offset = 0
    for name in sorted(tensors.keys()):
        f32 = np.ascontiguousarray(tensors[name], dtype="<f4")
        # Truncate float32 upper 16 bits -> bfloat16 little-endian
        u16 = (f32.view("<u4") >> np.uint32(16)).astype("<u2")
        raw = u16.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": [int(d) for d in f32.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hb)) % 8
    if pad:
        hb += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for raw in payloads:
            f.write(raw)


def test_hf_llama_bf16_gqa_safetensors_loader(device, tmp_path):
    """Load a HuggingFace LlamaForCausalLM BF16 + GQA + tied-embeddings checkpoint onto Vulkan."""
    import json

    rng = np.random.default_rng(123)
    V, D, H, KV_H, DFF, L = 32, 32, 4, 2, 64, 2
    HD = D // H
    hf_dir = tmp_path / "hf_tiny_llama"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": V,
                "hidden_size": D,
                "num_hidden_layers": L,
                "num_attention_heads": H,
                "num_key_value_heads": KV_H,
                "intermediate_size": DFF,
            }
        ),
        encoding="utf-8",
    )

    hf_tensors = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.1, size=(V, D)).astype(np.float32),
        "model.norm.weight": np.ones((D,), dtype=np.float32),
    }
    for i in range(L):
        pfx = f"model.layers.{i}"
        hf_tensors[f"{pfx}.input_layernorm.weight"] = np.ones((D,), dtype=np.float32)
        hf_tensors[f"{pfx}.post_attention_layernorm.weight"] = np.ones((D,), dtype=np.float32)
        hf_tensors[f"{pfx}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.1, size=(D, D)).astype(np.float32)
        hf_tensors[f"{pfx}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.1, size=(KV_H * HD, D)).astype(np.float32)
        hf_tensors[f"{pfx}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.1, size=(KV_H * HD, D)).astype(np.float32)
        hf_tensors[f"{pfx}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.1, size=(D, D)).astype(np.float32)
        hf_tensors[f"{pfx}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.1, size=(DFF, D)).astype(np.float32)
        hf_tensors[f"{pfx}.mlp.up_proj.weight"] = rng.normal(0.0, 0.1, size=(DFF, D)).astype(np.float32)
        hf_tensors[f"{pfx}.mlp.down_proj.weight"] = rng.normal(0.0, 0.1, size=(D, DFF)).astype(np.float32)

    _write_bf16_safetensors(hf_tensors, hf_dir / "model.safetensors")

    model = MiniLlama.from_hf_llama_safetensors(hf_dir, seq_len=16, device=device)
    assert model.config.vocab_size == V
    assert model.config.d_model == D
    assert model.config.n_layers == L
    assert model.config.n_heads == H
    assert model.config.d_ff == DFF

    # Verify tied lm_head matches embed^T (after BF16 rounding)
    np.testing.assert_allclose(model.params["lm_head"].to_numpy(), model.params["tok_emb"].to_numpy().T, atol=1e-6)
    # Verify GQA expansion repeated each KV head twice
    wk = model.params["l0.wk"].to_numpy()  # [D, H*HD]
    np.testing.assert_allclose(wk[:, 0:HD], wk[:, HD : 2 * HD], atol=1e-6)
    np.testing.assert_allclose(wk[:, 2 * HD : 3 * HD], wk[:, 3 * HD : 4 * HD], atol=1e-6)

    # Verify forward pass produces finite logits on Vulkan
    tokens = np.array([[1, 5, 12, 3, 7]], dtype=np.int32)
    logits, _ = model.forward(tokens, save_cache=False)
    out = logits.to_numpy()
    assert out.shape == (5, V)
    assert np.isfinite(out).all()

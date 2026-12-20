"""GGUF plugin: zero-dependency GGUF I/O + Slang Q4_0/Q8_0/F16 MiniLlama inference.

Stepping in for: llama.cpp / transformers GGUF checkpoint loading and CPU dequantization for
MiniLlama. ``pahoehoe`` parses GGUF v2/v3 headers, metadata, and tensor infos in pure
Python/NumPy, keeps Q4_0/Q8_0/F16 linear weights packed on Vulkan for fused Slang
dequant+matmul, and dequantizes F16/BF16/Q4_0/Q8_0 embeddings/norms with Slang kernels.
No ``gguf``, ``llama-cpp-python``, ``safetensors``, ``torch``, or ``transformers`` package
is required.

Run:
    python examples/plugins/gguf_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe
from pahoe.mini_llama import MiniLlama


def main() -> None:
    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # Tiny 1-layer Llama config: vocab=16 chars, d_model=32, 2 query heads, 1 KV head (GQA),
    # d_ff=64, context 8. Inner dims are multiples of 32 so Q4_0/Q8_0 packing is valid.
    tokens = list("abcdefghijklmnop")
    vocab, d_model, n_heads, n_kv_heads, d_ff, n_layers = 16, 32, 2, 1, 64, 1
    head_dim = d_model // n_heads

    def rand_weight(out_features: int, in_features: int) -> np.ndarray:
        return rng.normal(0.0, 0.08, size=(out_features, in_features)).astype(np.float32)

    # GGUF stores linear weights in logical (out_features, in_features) row-major layout.
    tensors: dict[str, np.ndarray] = {
        "token_embd.weight": rand_weight(vocab, d_model),
        "output_norm.weight": np.ones((d_model,), dtype=np.float32),
        "output.weight": rand_weight(vocab, d_model),
    }
    tensor_types: dict[str, str] = {
        "token_embd.weight": "Q8_0",
        "output_norm.weight": "F32",
        "output.weight": "Q8_0",
    }
    for i in range(n_layers):
        p = f"blk.{i}"
        tensors[f"{p}.attn_norm.weight"] = np.ones((d_model,), dtype=np.float32)
        tensors[f"{p}.ffn_norm.weight"] = np.ones((d_model,), dtype=np.float32)
        tensor_types[f"{p}.attn_norm.weight"] = "F32"
        tensor_types[f"{p}.ffn_norm.weight"] = "F32"
        tensors[f"{p}.attn_q.weight"] = rand_weight(d_model, d_model)
        tensors[f"{p}.attn_k.weight"] = rand_weight(n_kv_heads * head_dim, d_model)
        tensors[f"{p}.attn_v.weight"] = rand_weight(n_kv_heads * head_dim, d_model)
        tensors[f"{p}.attn_output.weight"] = rand_weight(d_model, d_model)
        tensors[f"{p}.ffn_gate.weight"] = rand_weight(d_ff, d_model)
        tensors[f"{p}.ffn_up.weight"] = rand_weight(d_ff, d_model)
        tensors[f"{p}.ffn_down.weight"] = rand_weight(d_model, d_ff)
        tensor_types.update(
            {
                f"{p}.attn_q.weight": "Q4_0",
                f"{p}.attn_k.weight": "F16",
                f"{p}.attn_v.weight": "F16",
                f"{p}.attn_output.weight": "Q4_0",
                f"{p}.ffn_gate.weight": "Q8_0",
                f"{p}.ffn_up.weight": "F16",
                f"{p}.ffn_down.weight": "Q4_0",
            }
        )

    metadata = {
        "general.architecture": "llama",
        "general.name": "pahoehoe-tiny-gguf-demo",
        "llama.embedding_length": d_model,
        "llama.block_count": n_layers,
        "llama.attention.head_count": n_heads,
        "llama.attention.head_count_kv": n_kv_heads,
        "llama.feed_forward_length": d_ff,
        "llama.context_length": 8,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": 10000.0,
        "tokenizer.ggml.tokens": tokens,
    }

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "mini_llama_q4_q8_f16.gguf"
        pahoe.save_gguf(path, tensors, metadata=metadata, tensor_types=tensor_types)

        reader = pahoe.GGUFReader(path)
        assert reader.version == 3 and reader.metadata["general.architecture"] == "llama"
        info = reader.tensor_info("blk.0.attn_q.weight")
        print(
            f"GGUF v{reader.version}: {len(reader.tensors)} tensors, "
            f"alignment={reader.alignment} — blk.0.attn_q.weight is {info.type_name} {info.shape}"
        )

        # Standalone Slang Q4_0 dequantization + fused quantized matmul.
        dense_w = reader.load_tensor("blk.0.attn_q.weight", device=dev)  # [out, in] float32 on Vulkan
        packed_w = reader.load_quantized("blk.0.attn_q.weight", device=dev)
        assert isinstance(packed_w, pahoe.GGUFWeight)
        x = pahoe.asarray(rng.normal(size=(2, d_model)).astype(np.float32), device=dev)
        y = pahoe.quantized_matmul(x, packed_w)
        np.testing.assert_allclose(
            y.to_numpy(), x.to_numpy() @ dense_w.to_numpy().T, rtol=1e-4, atol=1e-4
        )
        print(f"Slang Q4_0 matmul matches dense dequant: {tuple(x.shape)} @ {tuple(packed_w.shape)}^T -> {tuple(y.shape)}")

        # Load MiniLlama directly from GGUF; quantized linear matrices stay packed on Vulkan.
        model = MiniLlama.from_gguf(path, device=dev, seq_len=8)
        packed_count = sum(isinstance(p, pahoe.GGUFWeight) for p in model.params.values())
        print(f"MiniLlama: {model.num_parameters:,} params, {packed_count} packed quantized matrices")

        token_ids = np.array([[0, 1, 2, 3]], dtype=np.int32)
        logits, _ = model.forward(token_ids)
        assert logits.shape == (4, vocab) and np.isfinite(logits.to_numpy()).all()
        sample = model.generate("abc", max_new_tokens=8, temperature=0.8, top_k=5, seed=7)
        assert sample.startswith("abc") and len(sample) == 11
        print(f"forward logits {tuple(logits.shape)} finite; sample={sample!r}")

        # Dense-only training/saving requires materializing weights via Slang dequant kernels.
        model.dequantize()
        assert not any(isinstance(p, pahoe.GGUFWeight) for p in model.params.values())

    print("gguf_example.py OK")


if __name__ == "__main__":
    main()

"""Train or load a zero-PyTorch Mini-Llama (RMSNorm + RoPE + Causal Attention + SwiGLU + AdamW) on Vulkan.

The tokenizer, embedding, transformer blocks, loss, and AdamW updates are backed by Slang
kernels; no PyTorch/Transformers installation is involved. The default run trains an
intentionally tiny 2-layer model, samples from it, then saves its weights as a mixed
Q4_0/Q8_0/F16 GGUF and reloads them through the zero-dependency GGUF loader so packed
linear weights run on fused Slang dequant+matmul kernels.

Stepping in for: a small PyTorch/Transformers Llama training and generation loop (embedding,
RMSNorm, RoPE, causal attention, SwiGLU, AdamW, and sampling) plus GGUF checkpoint loading
(llama.cpp / transformers). The math is implemented in Slang/Vulkan instead of CUDA PyTorch;
this compact model is a demo rather than a replacement for the full ``transformers`` runtime.
``MiniLlama.from_hf_llama_safetensors`` loads HuggingFace safetensors checkpoints, and
``MiniLlama.from_gguf`` loads llama.cpp GGUF checkpoints (F32/F16/BF16/Q4_0/Q8_0).

Run:
    python examples/mini_llama.py                         # train tiny model + GGUF round-trip
    python examples/mini_llama.py --gguf model.gguf       # packed GGUF inference only
    python examples/mini_llama.py --gguf model.gguf --dequantize  # dense weights for training
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pahoe
from pahoe.mini_llama import BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig


def _packed_count(model: MiniLlama) -> int:
    return sum(isinstance(param, pahoe.GGUFWeight) for param in model.params.values())


def _mixed_quant_types(model: MiniLlama) -> dict[str, str]:
    """Quantize every 2D projection with mixed Q4_0/Q8_0/F16; keep embeddings/norms F32."""
    cfg = model.config
    # Q4_0/Q8_0 pack 32 values per block; require inner dims divisible by 32.
    if cfg.d_model % 32 != 0 or cfg.d_ff % 32 != 0:
        return {}
    tensor_types = {"token_embd.weight": "Q8_0", "output.weight": "Q8_0"}
    for i in range(cfg.n_layers):
        pfx = f"blk.{i}"
        tensor_types.update(
            {
                f"{pfx}.attn_q.weight": "Q4_0",
                f"{pfx}.attn_k.weight": "Q4_0",
                f"{pfx}.attn_v.weight": "Q8_0",
                f"{pfx}.attn_output.weight": "Q4_0",
                f"{pfx}.ffn_gate.weight": "F16",
                f"{pfx}.ffn_up.weight": "Q8_0",
                f"{pfx}.ffn_down.weight": "Q4_0",
            }
        )
    return tensor_types


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf",
        type=Path,
        default=None,
        help="Load a llama-architecture GGUF checkpoint for inference instead of training the tiny model.",
    )
    parser.add_argument(
        "--dequantize",
        action="store_true",
        help="With --gguf, materialize packed Q4_0/Q8_0/F16 weights as dense float32 (enables training).",
    )
    parser.add_argument("--prompt", default="Shall I compare ", help="Generation prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Tokens/chars to sample.")
    args = parser.parse_args(argv)
    if args.dequantize and args.gguf is None:
        parser.error("--dequantize requires --gguf")

    with pahoe.Device(0) as dev:
        info = dev.info()

        # ---- Optional: load an existing GGUF checkpoint directly for inference ----
        if args.gguf is not None:
            reader = pahoe.GGUFReader(args.gguf)
            arch = reader.metadata.get("general.architecture")
            print(
                f"GGUF v{reader.version}: {len(reader.tensors)} tensors, arch={arch!r}, "
                f"alignment={reader.alignment}"
            )
            # Quantized linear weights stay packed on Vulkan unless dequantize=True.
            model = MiniLlama.from_gguf(args.gguf, device=dev, dequantize=args.dequantize)
            packed = _packed_count(model)
            print(
                f"MiniLlama ({model.num_parameters:,} params, vocab={model.tokenizer.vocab_size}, "
                f"{packed} packed quantized matrices) on {info.name} ({info.driver_name})"
            )
            sample = model.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.8,
                top_k=20,
                seed=7,
            )
            print("--- Sampled from GGUF on Vulkan ---")
            print(sample)
            return

        # ---- Default: tiny built-in public-domain text + character tokenizer ----
        text = BUILTIN_CORPORA["Shakespeare Sonnets"]
        tok = CharTokenizer.from_text(text)
        # Small transformer: 2 layers, d_model=96, 4 heads (head_dim=24, even for RoPE),
        # FFN width 256, and a 64-token context window. Vocabulary size matches the tokenizer.
        cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=2, d_ff=256, seq_len=64)
        # Seed initializes parameter tensors deterministically on Vulkan.
        model = MiniLlama(cfg, tok, seed=42, device=dev)
        print(
            f"Mini-Llama ({model.num_parameters:,} params, vocab={tok.vocab_size}) on {info.name} ({info.driver_name})"
        )

        # Log the first step and every 40th step to keep the training trace compact.
        def _log(step: int, loss: float) -> None:
            if step == 1 or step % 40 == 0:
                print(f"  step {step:3d} | loss = {loss:.4f}")

        # 200 optimizer steps over random 12-sequence batches of the corpus, lr=4e-3,
        # all GPU operations (forward, backward, AdamW) stay on the Vulkan device.
        res = model.train(text, steps=200, batch_size=12, lr=4e-3, seed=42, callback=_log)
        print(
            f"Trained {res.step_count} steps in {res.elapsed_s:.2f}s "
            f"({res.tokens_per_sec:,.0f} tok/s) | loss {res.losses[0]:.3f} -> {res.final_loss:.3f}\n"
        )
        # Autoregressive sampling from a short prompt: temperature 0.7, top-k=15 filtering,
        # fixed sampling seed. Output is crude given the tiny model/corpus.
        sample = model.generate(args.prompt, max_new_tokens=args.max_new_tokens, temperature=0.7, top_k=15, seed=7)
        print("--- Sampled on Vulkan ---")
        print(sample)

        # ---- GGUF round-trip: dense -> mixed Q4_0/Q8_0/F16 -> packed fused Slang inference ----
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "mini_llama_q4_q8_f16.gguf"
            # save_gguf writes logical [out, in] linear tensors plus llama metadata/tokenizer.
            model.save_gguf(gguf_path, tensor_types=_mixed_quant_types(model))
            reader = pahoe.GGUFReader(gguf_path)
            # from_gguf keeps Q4_0/Q8_0/F16 projections packed on the GPU; forward()/generate()
            # automatically dispatch them to fused Slang dequant+matmul (no extra custom call).
            packed_model = MiniLlama.from_gguf(gguf_path, device=dev)
            packed = _packed_count(packed_model)
            print(
                f"\nGGUF round-trip: v{reader.version}, {len(reader.tensors)} tensors, "
                f"alignment={reader.alignment}, {packed} packed quantized matrices "
                "(Q4_0/Q8_0/F16)"
            )
            qsample = packed_model.generate(
                args.prompt,
                max_new_tokens=min(args.max_new_tokens, 80),
                temperature=0.7,
                top_k=15,
                seed=7,
            )
            print("--- Sampled from packed GGUF on Vulkan ---")
            print(qsample)


if __name__ == "__main__":
    main()

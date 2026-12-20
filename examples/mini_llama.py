"""Train a zero-PyTorch Mini-Llama (RMSNorm + RoPE + Causal Attention + SwiGLU + AdamW) on Vulkan.

The tokenizer, embedding, transformer blocks, loss, and AdamW updates are backed by Slang
kernels; no PyTorch/Transformers installation is involved. The model is intentionally tiny
(2 layers, 96-dimensional embeddings, 64-token context) so a full training-and-sampling run
finishes quickly and serves as an end-to-end smoke test rather than a quality benchmark.

Stepping in for: a small PyTorch/Transformers Llama training and generation loop (embedding,
RMSNorm, RoPE, causal attention, SwiGLU, AdamW, and sampling). The math is implemented in
Slang/Vulkan instead of CUDA PyTorch; this compact model is a demo rather than a replacement
for the full ``transformers`` runtime. ``MiniLlama.from_hf_llama_safetensors`` can load HF
Llama checkpoints with the zero-dependency safetensors reader.

Run:
    python examples/mini_llama.py
"""

from __future__ import annotations

import pahoe
from pahoe.mini_llama import BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig


def main() -> None:
    # Tiny built-in public-domain text; the character tokenizer learns its vocabulary from it.
    text = BUILTIN_CORPORA["Shakespeare Sonnets"]
    tok = CharTokenizer.from_text(text)

    with pahoe.Device(0) as dev:
        info = dev.info()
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
        # Autoregressive sampling from a short prompt: 160 new characters, temperature 0.7,
        # top-k=15 filtering, fixed sampling seed. Output is crude given the tiny model/corpus.
        sample = model.generate("Shall I compare ", max_new_tokens=160, temperature=0.7, top_k=15, seed=7)
        print("--- Sampled on Vulkan ---")
        print(sample)


if __name__ == "__main__":
    main()

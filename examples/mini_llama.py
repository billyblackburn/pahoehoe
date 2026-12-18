"""Train a zero-PyTorch Mini-Llama (RMSNorm + RoPE + Causal Attention + SwiGLU + AdamW) on Vulkan."""

from __future__ import annotations

import pahoe
from pahoe.mini_llama import BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig


def main() -> None:
    text = BUILTIN_CORPORA["Shakespeare Sonnets"]
    tok = CharTokenizer.from_text(text)
    with pahoe.Device(0) as dev:
        info = dev.info()
        cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=2, d_ff=256, seq_len=64)
        model = MiniLlama(cfg, tok, seed=42, device=dev)
        print(
            f"Mini-Llama ({model.num_parameters:,} params, vocab={tok.vocab_size}) on {info.name} ({info.driver_name})"
        )

        def _log(step: int, loss: float) -> None:
            if step == 1 or step % 40 == 0:
                print(f"  step {step:3d} | loss = {loss:.4f}")

        res = model.train(text, steps=200, batch_size=12, lr=4e-3, seed=42, callback=_log)
        print(
            f"Trained {res.step_count} steps in {res.elapsed_s:.2f}s "
            f"({res.tokens_per_sec:,.0f} tok/s) | loss {res.losses[0]:.3f} -> {res.final_loss:.3f}\n"
        )
        sample = model.generate("Shall I compare ", max_new_tokens=160, temperature=0.7, top_k=15, seed=7)
        print("--- Sampled on Vulkan ---")
        print(sample)


if __name__ == "__main__":
    main()

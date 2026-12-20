"""HuggingFace safetensors compatibility: zero-dependency save/load and HF Llama loader.

No ``safetensors``, ``transformers``, or ``huggingface_hub`` package is required.

Run:
    python examples/plugins/safetensors_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    with pahoe.Device(0) as dev:
        weights = {
            "embed.weight": pahoe.asarray(
                np.arange(12, dtype=np.float32).reshape(3, 4), device=dev
            )
        }
        with tempfile.TemporaryDirectory() as td:
            path = pahoe.save_safetensors(
                weights, Path(td) / "model.safetensors", metadata={"format": "pt"}
            )
            meta = pahoe.read_safetensors_metadata(path)
            assert meta["__metadata__"] == {"format": "pt"}
            loaded = pahoe.load_safetensors(path, device=dev)
            np.testing.assert_array_equal(
                loaded["embed.weight"].to_numpy(), weights["embed.weight"].to_numpy()
            )

    # Reading a HuggingFace LlamaForCausalLM directory works directly from config.json + *.safetensors:
    # from pahoe.mini_llama import MiniLlama
    # model = MiniLlama.from_hf_llama_safetensors("path/to/hf_llama_dir")
    print("safetensors_example.py OK")


if __name__ == "__main__":
    main()

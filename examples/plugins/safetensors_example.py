"""HuggingFace safetensors compatibility: zero-dependency save/load and HF Llama loader.

Stepping in for: checkpoint I/O normally provided by ``safetensors.torch.save_file`` /
``load_file`` / metadata queries, and the weight-loading part of loading a HuggingFace
``LlamaForCausalLM`` checkpoint (as ``transformers`` does) into pahoe's own ``MiniLlama``.
No ``safetensors``, ``transformers``, ``huggingface_hub``, or ``torch`` package is required.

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
        # A small fake embedding matrix (3 tokens x 4 features) living on Vulkan.
        weights = {
            "embed.weight": pahoe.asarray(
                np.arange(12, dtype=np.float32).reshape(3, 4), device=dev
            )
        }
        with tempfile.TemporaryDirectory() as td:
            # save_safetensors writes tensor headers + payload bytes; arbitrary string
            # metadata is stored under "__metadata__" ("format": "pt" is HF's marker
            # convention, not a PyTorch dependency). TemporaryDirectory cleans up on exit.
            path = pahoe.save_safetensors(
                weights, Path(td) / "model.safetensors", metadata={"format": "pt"}
            )

            # Header-only read: parses the JSON header without loading tensor payloads.
            meta = pahoe.read_safetensors_metadata(path)
            assert meta["__metadata__"] == {"format": "pt"}

            # Load payloads directly into new Vulkan Arrays and compare against the source.
            loaded = pahoe.load_safetensors(path, device=dev)
            np.testing.assert_array_equal(
                loaded["embed.weight"].to_numpy(), weights["embed.weight"].to_numpy()
            )

    # Loading a real HuggingFace LlamaForCausalLM directory (config.json + one or more
    # *.safetensors shards, including GQA head expansion and tied embeddings) into pahoe's
    # own MiniLlama works directly; this only replaces the HF weight loader, not the model API:
    # from pahoe.mini_llama import MiniLlama
    # model = MiniLlama.from_hf_llama_safetensors("path/to/hf_llama_dir")
    print("safetensors_example.py OK")


if __name__ == "__main__":
    main()

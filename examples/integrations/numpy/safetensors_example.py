"""HuggingFace safetensors compatibility: zero-dependency .safetensors save/load/metadata.

Stepping in for: checkpoint tensor I/O normally provided by ``safetensors``
(``save_file`` / ``load_file`` / ``safe_open`` header reads). Model, optimizer, and
training runtime ownership stays with NumPy/PyTorch/JAX/etc. No ``safetensors`` package
is required.

Run:
    python examples/integrations/numpy/safetensors_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe
from pahoe_workloads import safetensors as pahoe_safetensors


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
            path = pahoe_safetensors.save_safetensors(
                weights, Path(td) / "model.safetensors", metadata={"format": "pt"}
            )

            # Header-only read: parses the JSON header without loading tensor payloads.
            meta = pahoe_safetensors.read_safetensors_metadata(path)
            assert meta["__metadata__"] == {"format": "pt"}

            # Load payloads directly into new Vulkan Arrays and compare against the source.
            loaded = pahoe_safetensors.load_safetensors(path, device=dev)
            np.testing.assert_array_equal(
                loaded["embed.weight"].to_numpy(), weights["embed.weight"].to_numpy()
            )

    # Tensor payloads round-trip byte-exact and metadata stays JSON-safe; model runtimes
    # (NumPy, PyTorch, JAX, ...) remain owned by the caller.
    print("safetensors_example.py OK")


if __name__ == "__main__":
    main()

"""Zarr plugin: stream a chunked N-D store through Vulkan compute chunk by chunk.

Stepping in for: the CPU NumPy per-chunk transform that normally runs between ``zarr``
reads and writes (here ``tanh((kelvin - 273.15) / 20.0)``). Zarr keeps ownership of
chunked storage, compression, attributes, and the directory-store layout; ``pahoe.Array``
receives one decoded chunk at a time, runs the elementwise Vulkan kernels, and copies
that chunk back. Working VRAM stays bounded by the chunk shape, not the full array.

Requires optional Zarr:
    pip install zarr

Run:
    python examples/integrations/zarr_example.py
"""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import numpy as np
import pahoe


def _iter_chunks(shape: tuple[int, ...], chunks: tuple[int, ...]):
    starts = [range(0, n, c) for n, c in zip(shape, chunks)]
    for begin in itertools.product(*starts):
        yield tuple(slice(b, min(b + c, n)) for b, c, n in zip(begin, chunks, shape))


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import zarr
    except ImportError as exc:
        raise SystemExit("zarr_example.py requires Zarr: pip install zarr") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # Synthetic temperature field in Kelvin (chunk grid == array chunks: 4 x 2 x 2 = 16).
    shape = (8, 96, 128)
    chunks = (2, 48, 64)
    raw = rng.normal(285.0, 12.0, size=shape).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "temperature.zarr"
        dst_path = Path(td) / "warmth.zarr"

        # Create a chunked source store with compression preserved by Zarr's defaults.
        src = zarr.open(str(src_path), mode="w", shape=shape, chunks=chunks, dtype="float32")
        src.attrs["units"] = "K"
        src[:] = raw

        # Mirror chunk shape/dtype, copy metadata, and process one chunk at a time:
        # decode chunk -> upload to Vulkan -> elementwise Slang kernels -> write chunk back.
        dst = zarr.open(str(dst_path), mode="w", shape=shape, chunks=chunks, dtype="float32")
        dst.attrs["units"] = "1"
        dst.attrs["transform"] = "tanh((T[K] - 273.15) / 20)"
        n_chunks = 0
        for sl in _iter_chunks(shape, chunks):
            block = src[sl]
            block_gpu = pahoe.asarray(block, device=dev)
            warm_gpu = pahoe.tanh((block_gpu - 273.15) / 20.0)
            dst[sl] = warm_gpu.to_numpy()
            n_chunks += 1

        # Reopen the output store: chunking, dtype, attributes, and GPU math all persisted.
        reopened = zarr.open(str(dst_path), mode="r")
        assert reopened.shape == shape
        assert reopened.chunks == chunks
        assert reopened.dtype == np.float32
        assert reopened.attrs["units"] == "1"
        assert reopened.attrs["transform"] == "tanh((T[K] - 273.15) / 20)"

        expected = np.tanh((raw - np.float32(273.15)) / np.float32(20.0)).astype(np.float32)
        np.testing.assert_allclose(reopened[:], expected, rtol=1e-5, atol=1e-5)
        assert n_chunks == 16

    print("zarr_example.py OK")


if __name__ == "__main__":
    main()

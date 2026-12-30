"""Dask plugin: map_blocks over chunked arrays with pahoe.Array compute per block.

Stepping in for: a NumPy CPU function inside ``dask.array.map_blocks``. Dask owns graph
construction, chunking, task scheduling, and result concatenation; each block is uploaded to
``pahoe.Array``, transformed by a Vulkan kernel, and returned as float32 NumPy data. Device
memory stays bounded by one chunk, so arrays larger than VRAM stream block-by-block.

Requires optional Dask array support:
    pip install "dask[array]"

Run:
    python examples/integrations/array_api/dask_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import dask
        import dask.array as da
    except ImportError as exc:
        raise SystemExit('dask_example.py requires Dask: pip install "dask[array]"') from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    # Synthetic 3-D field split into chunks; each chunk is a normal NumPy block when computed.
    shape = (16, 96, 128)
    chunks = (4, 48, 64)
    raw = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    grid = da.from_array(raw, chunks=chunks)

    def gpu_block(block: np.ndarray) -> np.ndarray:
        x_gpu = pahoe.asarray(block, device=dev)
        return pahoe.tanh(x_gpu * np.float32(0.5)).to_numpy()

    # map_blocks keeps the Dask graph lazy; only .compute() uploads one chunk at a time.
    result = grid.map_blocks(gpu_block, dtype=np.float32)
    assert result.shape == shape and result.chunks == grid.chunks
    # Synchronous scheduler keeps device memory strictly chunk-by-chunk for this headless example.
    with dask.config.set(scheduler="synchronous"):
        out = result.compute()

    assert out.shape == shape and out.dtype == np.float32
    ref = np.tanh(raw * np.float32(0.5)).astype(np.float32)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
    n_chunks = int(np.prod([len(axis) for axis in result.chunks]))
    print(f"dask_example.py OK (chunks={n_chunks}, shape={shape})")


if __name__ == "__main__":
    main()

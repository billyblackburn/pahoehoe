"""VRAM-budgeted chunked reduction: stream a NumPy array through bounded GPU chunks.

Instead of requiring the whole working set to fit in VRAM, choose a chunk size from
``Device.memory_info()`` (with headroom for intermediates), upload one chunk at a
time, accumulate the reduction on the GPU, and download only the final scalar.
``pahoe.advised`` reports dispatches/transfers and hints so hidden round-trips stand out.

Run:
    python examples/chunked_budget.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def choose_chunk_elems(
    dev: pahoe.Device,
    *,
    bytes_per_elem: int = 4,
    max_chunk_bytes: int = 16 << 20,
    headroom: float = 0.25,
    copies: int = 2,
) -> tuple[int, dict[str, object]]:
    """Pick chunk length from live Vulkan memory info, leaving headroom for intermediates."""
    mem = dev.memory_info()
    available = mem.get("free_bytes")
    if available is None:
        # No VK_EXT_memory_budget: fall back to a conservative slice of the heap.
        available = int(mem.get("total_bytes", 0)) // 4
    usable = min(int(max_chunk_bytes), max(1 << 20, int(int(available) * headroom)))
    elems = max(1024, usable // (max(1, int(bytes_per_elem)) * max(1, int(copies))))
    return elems, mem


def chunked_sum(
    x_np: np.ndarray,
    dev: pahoe.Device,
    *,
    max_chunk_bytes: int = 16 << 20,
    quiet: bool = True,
) -> tuple[pahoe.Array, pahoe.AdvisedReport, int, int, dict[str, object]]:
    """Sum a 1-D float32 host array in VRAM-bounded chunks, keeping the accumulator on GPU."""
    chunk_elems, sizing_mem = choose_chunk_elems(
        dev, bytes_per_elem=x_np.dtype.itemsize, max_chunk_bytes=max_chunk_bytes
    )
    total = pahoe.zeros((), dtype=pahoe.float32, device=dev)
    chunks = 0
    with pahoe.advised("chunked-sum", device=dev, quiet=quiet) as rep:
        for start in range(0, x_np.size, chunk_elems):
            stop = min(x_np.size, start + chunk_elems)
            chunk = pahoe.asarray(x_np[start:stop], dtype=pahoe.float32, device=dev)
            total = total + pahoe.sum(chunk)
            chunks += 1
            del chunk
    return total, rep, chunk_elems, chunks, sizing_mem


def main() -> None:
    dev = pahoe.default_device()
    info = dev.info()
    n = 8_000_000
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=n).astype(np.float32)

    dev.reset_peak_memory()
    before = dev.memory_info()
    total, rep, chunk_elems, chunks, sizing_mem = chunked_sum(x_np, dev, quiet=True)
    # The only host<->device copy after the streamed chunk uploads is this final scalar.
    got = float(total.to_numpy())
    ref = float(np.sum(x_np.astype(np.float64)))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=0.05)
    after = dev.memory_info()

    free_mb = sizing_mem.get("free_mb")
    free_text = f"{free_mb:.1f} MB free" if isinstance(free_mb, (int, float)) else "free budget n/a"
    print(
        f"Device: {info.name} ({info.memory_mode}, {sizing_mem['total_mb']:.1f} MB heap, {free_text})\n"
        f"Streamed {n:,} float32 values in {chunks} chunk(s) of <= {chunk_elems:,} elements "
        f"(<= {chunk_elems * x_np.dtype.itemsize / (1 << 20):.2f} MB input per chunk)"
    )
    print(rep.summary())
    print(
        f"Accumulator on GPU; final scalar downloaded once: {got:.6f} "
        f"(NumPy ref {ref:.6f}, |diff| {abs(got - ref):.2e})"
    )
    print(
        f"Live buffer memory {before['allocated_mb']:.2f} -> {after['allocated_mb']:.2f} MB; "
        f"peak reserved {after['peak_mb']:.2f} MB (bounded by chunk budget, not input size)"
    )
    print("chunked_budget.py OK")


if __name__ == "__main__":
    main()

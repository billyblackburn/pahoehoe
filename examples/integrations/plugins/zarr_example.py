"""Zarr v3 plugin: GPU codecs (``pahoe.zarr_codecs``) + chunk-streaming Vulkan compute.

Stepping in for:
1. CPU Zarr v3 array/bytes codecs (bitround, fixed-scale-offset quantization,
   modular integer delta coding, and byte-plane shuffling) via the official
   ``zarr.codecs`` entry-point group (``pahoe.bitround``,
   ``pahoe.fixed_scale_offset``, ``pahoe.delta``, ``pahoe.byte_shuffle``).
2. The CPU NumPy per-chunk transform that normally runs between ``zarr`` reads
   and writes (here ``tanh((kelvin - 273.15) / 20.0)``).

Zarr keeps ownership of chunked storage, metadata (``zarr.json``), Zstd
compression, and directory-store layout; ``pahoehoe`` executes the codecs and
per-chunk math on Vulkan.

Requires optional Zarr v3:
    pip install 'zarr>=3.0'

Run:
    python examples/integrations/plugins/zarr_example.py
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
    try:
        import zarr
        from zarr import codecs as zarr_codecs
    except ImportError as exc:
        raise SystemExit("zarr_example.py requires Zarr v3: pip install 'zarr>=3.0'") from exc

    from pahoe import zarr_codecs as pahoe_codecs

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)

    shape = (8, 96, 128)
    chunks = (2, 48, 64)
    raw = rng.normal(285.0, 12.0, size=shape).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "temperature.zarr"
        dst_path = Path(td) / "warmth.zarr"

        # 1. Official Zarr v3 GPU codec pipeline persisted to zarr.json.
        dev.reset_stats()
        src = zarr.create_array(
            src_path,
            shape=shape,
            chunks=chunks,
            dtype="float32",
            attributes={"units": "K"},
            filters=[
                pahoe_codecs.BitroundCodec(keepbits=14),
                pahoe_codecs.FixedScaleOffsetCodec(offset=273.15, scale=100.0, dtype="float32", astype="int16"),
                pahoe_codecs.DeltaCodec(dtype="int16", axis=-1),
            ],
            serializer=zarr_codecs.BytesCodec(endian="little"),
            compressors=[pahoe_codecs.ByteShuffleCodec(elementsize=2), zarr_codecs.ZstdCodec(level=3)],
        )
        src[:] = raw
        assert dev.stats().dispatches > 0

        # Reopen purely through zarr.json + zarr.codecs entry points and stream
        # one decoded chunk at a time through Vulkan compute.
        reopened_src = zarr.open_array(src_path, mode="r")
        dst = zarr.create_array(
            dst_path,
            shape=shape,
            chunks=chunks,
            dtype="float32",
            attributes={"units": "1", "transform": "tanh((T[K] - 273.15) / 20)"},
            filters=[pahoe_codecs.BitroundCodec(keepbits=16)],
            compressors=[zarr_codecs.ZstdCodec(level=3)],
        )
        n_chunks = 0
        for sl in _iter_chunks(shape, chunks):
            block = reopened_src[sl]
            block_gpu = pahoe.asarray(block, device=dev)
            warm_gpu = pahoe.tanh((block_gpu - 273.15) / 20.0)
            dst[sl] = warm_gpu.to_numpy()
            n_chunks += 1

        reopened = zarr.open_array(dst_path, mode="r")
        assert reopened.shape == shape
        assert reopened.chunks == chunks
        assert reopened.dtype == np.float32
        assert reopened.attrs["units"] == "1"
        assert reopened.attrs["transform"] == "tanh((T[K] - 273.15) / 20)"

        expected = np.tanh((raw - np.float32(273.15)) / np.float32(20.0)).astype(np.float32)
        np.testing.assert_allclose(reopened[:], expected, rtol=1e-2, atol=1e-2)
        assert n_chunks == 16

    print("zarr_example.py OK")


if __name__ == "__main__":
    main()

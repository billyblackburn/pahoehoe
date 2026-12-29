"""Zarr v3 GPU codec plugin tests (``pahoe.zarr_codecs`` / ``zarr.codecs`` entry points)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

zarr = pytest.importorskip("zarr")
if int(str(zarr.__version__).split(".", 1)[0]) < 3:
    pytest.skip("requires Zarr v3", allow_module_level=True)

from pahoe import zarr_codecs as pzc  # noqa: E402
from zarr.codecs import BytesCodec, ShardingCodec, ZstdCodec  # noqa: E402
from zarr.registry import get_codec_class  # noqa: E402


def _ref_bitround_f32(arr: np.ndarray, keepbits: int) -> np.ndarray:
    shift = 23 - keepbits
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32).copy()
    if shift == 0:
        return bits.view(np.float32)
    exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
    special = (exp == np.uint32(0xFF)) | ((bits & np.uint32(0x7FFFFFFF)) == np.uint32(0))
    half = np.uint32(1) << np.uint32(shift - 1)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    mask = ~((np.uint32(1) << np.uint32(shift)) - np.uint32(1))
    rounded = (bits + (half - np.uint32(1)) + lsb) & mask
    return np.where(special, bits, rounded).astype(np.uint32).view(np.float32)


def _ref_bitround_f64(arr: np.ndarray, keepbits: int) -> np.ndarray:
    shift = 52 - keepbits
    bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64).copy()
    if shift == 0:
        return bits.view(np.float64)
    exp = (bits >> np.uint64(52)) & np.uint64(0x7FF)
    special = (exp == np.uint64(0x7FF)) | ((bits & np.uint64(0x7FFFFFFFFFFFFFFF)) == np.uint64(0))
    half = np.uint64(1) << np.uint64(shift - 1)
    lsb = (bits >> np.uint64(shift)) & np.uint64(1)
    mask = ~((np.uint64(1) << np.uint64(shift)) - np.uint64(1))
    rounded = (bits + (half - np.uint64(1)) + lsb) & mask
    return np.where(special, bits, rounded).astype(np.uint64).view(np.float64)


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and p.name != "zarr.json")


def _require_entrypoints() -> None:
    try:
        for name in pzc.CODEC_NAMES:
            get_codec_class(name)
    except Exception as exc:
        pytest.skip(f"zarr.codecs entry points not installed (run `pixi run install-editable`): {exc}")


def test_bidirectional_lazy_imports_and_entry_points() -> None:
    _require_entrypoints()
    # 1. Importing pahoe and pahoe.zarr_codecs must never import zarr.
    c1 = (
        "import sys, pahoe, pahoe.zarr_codecs\n"
        "assert 'zarr' not in sys.modules, 'importing pahoe.zarr_codecs eagerly imported zarr'\n"
        "print('pahoe-lazy-ok')\n"
    )
    r1 = subprocess.run([sys.executable, "-c", c1], capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stderr or r1.stdout
    assert "pahoe-lazy-ok" in r1.stdout

    # 2. Importing zarr must never import pahoe until a pahoe.* codec is resolved.
    c2 = (
        "import sys, zarr\n"
        "from zarr.registry import get_codec_class\n"
        "assert 'pahoe' not in sys.modules, 'importing zarr eagerly imported pahoe'\n"
        "cls = get_codec_class('pahoe.bitround')\n"
        "assert cls.__module__ == 'pahoe.zarr_codecs'\n"
        "assert cls.__qualname__ == 'BitroundCodec'\n"
        "print('zarr-lazy-ok')\n"
    )
    r2 = subprocess.run([sys.executable, "-c", c2], capture_output=True, text=True, check=False)
    assert r2.returncode == 0, r2.stderr or r2.stdout
    assert "zarr-lazy-ok" in r2.stdout

    for name in pzc.CODEC_NAMES:
        cls = get_codec_class(name)
        assert cls.__module__ == "pahoe.zarr_codecs"


@pytest.mark.parametrize("keepbits", [0, 1, 8, 12, 23])
def test_bitround_f32_bit_exact_and_compression(tmp_path: Path, keepbits: int) -> None:
    _require_entrypoints()
    rng = np.random.default_rng(42 + keepbits)
    special = np.array(
        [0.0, -0.0, 1.0, -1.0, 1.5, 2.5, -1.5, -2.5, np.inf, -np.inf, np.nan, 1e-40, -1e-40, 3.4028235e38],
        dtype=np.float32,
    )
    body = rng.normal(0.0, 10.0, size=2048 - special.size).astype(np.float32)
    data = np.concatenate([special, body]).reshape(32, 64)
    expected = _ref_bitround_f32(data, keepbits)

    store_path = tmp_path / f"br32_{keepbits}.zarr"
    dev = pahoe.default_device()
    dev.reset_stats()
    arr = zarr.create_array(
        store_path,
        shape=data.shape,
        chunks=(16, 32),
        dtype="float32",
        filters=[pzc.BitroundCodec(keepbits=keepbits)],
        compressors=[ZstdCodec(level=3)],
    )
    arr[:] = data
    if keepbits < 23:
        assert dev.stats().dispatches > 0

    meta = json.loads((store_path / "zarr.json").read_text())
    assert any(c.get("name") == "pahoe.bitround" for c in meta["codecs"])

    reopened = zarr.open_array(store_path, mode="r")
    got = reopened[:]
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    if keepbits == 8:
        raw_path = tmp_path / "raw32.zarr"
        raw_arr = zarr.create_array(
            raw_path,
            shape=data.shape,
            chunks=(16, 32),
            dtype="float32",
            compressors=[ZstdCodec(level=3)],
        )
        raw_arr[:] = data
        assert _dir_size(store_path) < _dir_size(raw_path)


@pytest.mark.parametrize("keepbits", [0, 1, 10, 20, 32, 40, 52])
def test_bitround_f64_bit_exact(tmp_path: Path, keepbits: int) -> None:
    _require_entrypoints()
    rng = np.random.default_rng(100 + keepbits)
    special = np.array(
        [0.0, -0.0, 1.0, -1.0, 1.5, 2.5, -1.5, -2.5, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 1.7976931348623157e308],
        dtype=np.float64,
    )
    body = rng.normal(0.0, 100.0, size=1024 - special.size).astype(np.float64)
    data = np.concatenate([special, body]).reshape(16, 64)
    expected = _ref_bitround_f64(data, keepbits)

    store_path = tmp_path / f"br64_{keepbits}.zarr"
    dev = pahoe.default_device()
    dev.reset_stats()
    arr = zarr.create_array(
        store_path,
        shape=data.shape,
        chunks=(8, 32),
        dtype="float64",
        filters=[pzc.BitroundCodec(keepbits=keepbits)],
        compressors=[ZstdCodec(level=1)],
    )
    arr[:] = data
    if keepbits < 52:
        assert dev.stats().dispatches > 0

    reopened = zarr.open_array(store_path, mode="r")
    got = reopened[:]
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("src_dtype", ["float32", "float64"])
@pytest.mark.parametrize("dst_dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32"])
def test_fixed_scale_offset_all_dtypes(tmp_path: Path, src_dtype: str, dst_dtype: str) -> None:
    _require_entrypoints()
    dev = pahoe.default_device()
    if src_dtype == "float64" and not dev.info().has_float64:
        pytest.skip("device lacks shaderFloat64")
    rng = np.random.default_rng(7)
    if dst_dtype == "uint8":
        offset, scale = 0.0, 10.0
        data = np.array([-5.0, 0.0, 1.25, 12.75, 25.5, 40.0, np.nan], dtype=src_dtype)
    elif dst_dtype == "int8":
        offset, scale = 5.0, 10.0
        data = np.array([-20.0, -7.8, 0.0, 5.0, 17.7, 30.0, np.nan], dtype=src_dtype)
    else:
        offset, scale = 273.15, 100.0
        data = np.concatenate(
            [
                np.array([np.nan, 273.15, 273.16, 285.42], dtype=src_dtype),
                rng.uniform(273.15, 300.0, size=29).astype(src_dtype),
            ]
        )
    if dst_dtype.startswith("int"):
        data = np.concatenate([data, np.array([250.0, 260.25], dtype=src_dtype)])

    store_path = tmp_path / f"fso_{src_dtype}_{dst_dtype}.zarr"
    dev.reset_stats()
    codec = pzc.FixedScaleOffsetCodec(offset=offset, scale=scale, dtype=src_dtype, astype=dst_dtype)
    arr = zarr.create_array(
        store_path,
        shape=data.shape,
        chunks=(16,),
        dtype=src_dtype,
        fill_value=float("nan"),
        filters=[codec],
        compressors=[ZstdCodec(level=1)],
    )
    arr[:] = data
    dispatches_after_write = dev.stats().dispatches
    assert dispatches_after_write > 0

    reopened = zarr.open_array(store_path, mode="r")
    got = reopened[:]
    assert dev.stats().dispatches > dispatches_after_write

    info = np.iinfo(np.dtype(dst_dtype))
    ref_q = np.where(
        np.isfinite(data),
        np.clip(np.rint((data - np.dtype(src_dtype).type(offset)) * np.dtype(src_dtype).type(scale)), info.min, info.max),
        0.0,
    ).astype(dst_dtype)
    expected = ref_q.astype(src_dtype) / np.dtype(src_dtype).type(scale) + np.dtype(src_dtype).type(offset)
    tol = 1e-5 if src_dtype == "float32" else 1e-12
    np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)

    # Verify compute_encoded_size directly.
    src_bytes = data.size * np.dtype(src_dtype).itemsize
    assert codec.compute_encoded_size(src_bytes, None) == data.size * np.dtype(dst_dtype).itemsize


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32"])
@pytest.mark.parametrize("shape,axis", [((37,), -1), ((9, 17), 0), ((9, 17), 1), ((3, 5, 11), -1), ((3, 5, 11), 1)])
def test_delta_lossless_and_wraparound(tmp_path: Path, dtype: str, shape: tuple[int, ...], axis: int) -> None:
    _require_entrypoints()
    rng = np.random.default_rng(19)
    info = np.iinfo(np.dtype(dtype))
    data = rng.integers(info.min, info.max, size=shape, endpoint=True, dtype=np.dtype(dtype))
    # Inject adversarial min/max wrap-around transitions.
    flat = data.reshape(-1)
    if flat.size >= 4:
        flat[0] = info.min
        flat[1] = info.max
        flat[2] = info.min
        flat[3] = info.max

    store_path = tmp_path / f"delta_{dtype}_{len(shape)}_{axis}.zarr"
    dev = pahoe.default_device()
    dev.reset_stats()
    arr = zarr.create_array(
        store_path,
        shape=shape,
        chunks=shape,
        dtype=dtype,
        filters=[pzc.DeltaCodec(axis=axis)],
        compressors=[ZstdCodec(level=1)],
    )
    arr[:] = data
    enc_dispatches = dev.stats().dispatches
    assert enc_dispatches > 0

    reopened = zarr.open_array(store_path, mode="r")
    got = reopened[:]
    assert dev.stats().dispatches > enc_dispatches
    np.testing.assert_array_equal(got, data)


@pytest.mark.parametrize("elementsize", [None, 1, 2, 3, 4, 8])
def test_byte_shuffle_roundtrip_and_non_aligned_length(tmp_path: Path, elementsize: int | None) -> None:
    _require_entrypoints()
    rng = np.random.default_rng(55)
    if elementsize == 3:
        # Exercise odd byte length (15 bytes: not a multiple of 4) directly via codec pipeline.
        raw = rng.integers(0, 256, size=15, dtype=np.uint8)
        with pahoe.use_device(0) as dev:
            dev.reset_stats()
            enc = pzc._run_byte_shuffle(raw, 3, decode=False)
            assert dev.stats().dispatches > 0
            dec = pzc._run_byte_shuffle(enc, 3, decode=True)
            np.testing.assert_array_equal(dec, raw)
        return

    dt_map = {None: "float32", 1: "uint8", 2: "int16", 4: "float32", 8: "float64"}
    dtype = dt_map[elementsize]
    data = rng.integers(0, 100, size=(13, 19)).astype(dtype)
    store_path = tmp_path / f"shuf_{elementsize}.zarr"
    dev = pahoe.default_device()
    dev.reset_stats()
    arr = zarr.create_array(
        store_path,
        shape=data.shape,
        chunks=(7, 9),
        dtype=dtype,
        serializer=BytesCodec(),
        compressors=[pzc.ByteShuffleCodec(elementsize=elementsize), ZstdCodec(level=3)],
    )
    arr[:] = data
    if (elementsize or np.dtype(dtype).itemsize) > 1:
        assert dev.stats().dispatches > 0
    reopened = zarr.open_array(store_path, mode="r")
    np.testing.assert_array_equal(reopened[:], data)


def test_combined_pipeline_and_sharding_codec(tmp_path: Path) -> None:
    _require_entrypoints()
    rng = np.random.default_rng(77)
    data = (273.15 + np.cumsum(rng.normal(0.0, 0.05, size=(32, 64)), axis=1)).astype(np.float32)

    # Full pipeline: Bitround -> FixedScaleOffset -> Delta -> Bytes -> ByteShuffle -> Zstd
    pipe_path = tmp_path / "pipeline.zarr"
    dev = pahoe.default_device()
    dev.reset_stats()
    arr = zarr.create_array(
        pipe_path,
        shape=data.shape,
        chunks=(16, 32),
        dtype="float32",
        filters=[
            pzc.BitroundCodec(keepbits=14),
            pzc.FixedScaleOffsetCodec(offset=273.15, scale=100.0, dtype="float32", astype="int16"),
            pzc.DeltaCodec(dtype="int16", axis=-1),
        ],
        serializer=BytesCodec(endian="little"),
        compressors=[pzc.ByteShuffleCodec(elementsize=2), ZstdCodec(level=3)],
    )
    arr[:] = data
    assert dev.stats().dispatches >= 4

    meta = json.loads((pipe_path / "zarr.json").read_text())
    names = [c["name"] for c in meta["codecs"]]
    assert names == [
        "pahoe.bitround",
        "pahoe.fixed_scale_offset",
        "pahoe.delta",
        "bytes",
        "pahoe.byte_shuffle",
        "zstd",
    ]
    reopened = zarr.open_array(pipe_path, mode="r")
    np.testing.assert_allclose(reopened[:], data, atol=0.05)

    # ShardingCodec wrapping inner GPU codecs.
    shard_path = tmp_path / "sharded.zarr"
    sharded = zarr.create_array(
        shard_path,
        shape=(32, 64),
        chunks=(32, 64),
        dtype="float32",
        serializer=ShardingCodec(
            chunk_shape=(16, 32),
            codecs=[
                pzc.FixedScaleOffsetCodec(offset=273.15, scale=100.0, dtype="float32", astype="int16"),
                pzc.DeltaCodec(dtype="int16", axis=-1),
                BytesCodec(endian="little"),
                pzc.ByteShuffleCodec(elementsize=2),
                ZstdCodec(level=1),
            ],
        ),
        compressors=None,
    )
    sharded[:] = data
    reopened_sharded = zarr.open_array(shard_path, mode="r")
    np.testing.assert_allclose(reopened_sharded[:], data, atol=0.01)


def test_loud_validation_errors(tmp_path: Path) -> None:
    _require_entrypoints()
    with pytest.raises(ValueError, match="keepbits"):
        pzc.BitroundCodec(-1)
    with pytest.raises(ValueError, match="keepbits"):
        pzc.BitroundCodec(53)
    with pytest.raises(ValueError, match="only 'keepbits'"):
        pzc.BitroundCodec.from_dict({"name": "pahoe.bitround", "configuration": {"keepbits": 8, "extra": 1}})
    with pytest.raises(ValueError, match="mantissa width"):
        zarr.create_array(tmp_path / "bad_br.zarr", shape=(8,), chunks=(8,), dtype="float32", filters=[pzc.BitroundCodec(24)])
    with pytest.raises(ValueError, match="scale"):
        pzc.FixedScaleOffsetCodec(offset=0.0, scale=0.0)
    with pytest.raises(ValueError, match="offset"):
        pzc.FixedScaleOffsetCodec(offset=float("inf"), scale=1.0)
    with pytest.raises(ValueError, match="astype"):
        pzc.FixedScaleOffsetCodec(offset=0.0, scale=1.0, dtype="float32", astype="float16")
    with pytest.raises(ValueError, match="array has dtype"):
        zarr.create_array(
            tmp_path / "bad_fso.zarr",
            shape=(8,),
            chunks=(8,),
            dtype="float64",
            filters=[pzc.FixedScaleOffsetCodec(offset=0.0, scale=1.0, dtype="float32", astype="int16")],
        )
    with pytest.raises(ValueError, match="int8"):
        zarr.create_array(tmp_path / "bad_delta.zarr", shape=(8,), chunks=(8,), dtype="float32", filters=[pzc.DeltaCodec()])
    with pytest.raises(ValueError, match="out of bounds"):
        zarr.create_array(tmp_path / "bad_axis.zarr", shape=(8,), chunks=(8,), dtype="int32", filters=[pzc.DeltaCodec(axis=2)])
    with pytest.raises(ValueError, match="positive integer"):
        pzc.ByteShuffleCodec(elementsize=0)
    with pytest.raises(ValueError, match="not divisible"):
        pzc._run_byte_shuffle(np.zeros(7, dtype=np.uint8), 4, decode=False)

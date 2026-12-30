"""Zero-dependency `.safetensors` reader and writer for `pahoe.Array` and NumPy arrays.

Implements the HuggingFace safetensors binary format (8-byte little-endian header length,
UTF-8 JSON tensor index + optional `__metadata__`, followed by contiguous little-endian
tensor payloads) so `pahoehoe` checkpoints interoperate cleanly with HuggingFace, PyTorch,
JAX, MLX, and Candle without pickle or extra dependencies.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
from pahoe.array import Array, asarray, default_device
from pahoe.runtime import Device

_NP_TO_ST = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
    np.dtype(np.int16): "I16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint32): "U32",
    np.dtype(np.uint64): "U64",
    np.dtype(np.uint16): "U16",
    np.dtype(np.uint8): "U8",
    np.dtype(np.bool_): "BOOL",
}

_ST_TO_NP = {v: np.dtype(k).newbyteorder("<") for k, v in _NP_TO_ST.items()}


def _decode_bf16(raw_file: bytes, offset: int, count: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode IEEE bfloat16 (`BF16`) little-endian bytes to float32."""
    u16 = np.frombuffer(raw_file, dtype="<u2", count=count, offset=offset)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def save_safetensors(
    tensors: Mapping[str, Union[Array, np.ndarray]],
    path: Union[str, Path],
    *,
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    """Save a dict of `pahoe.Array` or `np.ndarray` tensors to a `.safetensors` file."""
    header: Dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payloads = []
    offset = 0
    for name in sorted(tensors.keys()):
        val = tensors[name]
        arr = val.to_numpy() if isinstance(val, Array) else np.asarray(val)
        dt = np.dtype(arr.dtype).newbyteorder("<")
        base_dt = np.dtype(arr.dtype.name)
        if base_dt not in _NP_TO_ST:
            raise TypeError(f"Unsupported safetensors dtype {arr.dtype!r} for tensor {name!r}")
        raw = np.ascontiguousarray(arr, dtype=dt).tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": _NP_TO_ST[base_dt],
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        payloads.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment (standard safetensors convention)
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for raw in payloads:
            f.write(raw)
    return out_path


_MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap per safetensors spec


def _parse_header(raw_file: bytes) -> Tuple[Dict[str, Any], int]:
    if len(raw_file) < 8:
        raise ValueError("Invalid safetensors file: shorter than 8-byte header length prefix")
    (header_len,) = struct.unpack_from("<Q", raw_file, 0)
    if header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid safetensors header length {header_len} exceeds 100 MiB safety limit")
    data_start = 8 + header_len
    if data_start > len(raw_file):
        raise ValueError(
            f"Invalid safetensors header length {header_len} exceeds file size {len(raw_file)}"
        )
    header = json.loads(raw_file[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header: expected JSON object")
    return header, data_start


def read_safetensors_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """Read header metadata (tensor names, dtypes, shapes, `__metadata__`) without loading weights."""
    p = Path(path)
    with p.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise ValueError(f"Invalid safetensors file {p}: truncated header")
        (header_len,) = struct.unpack("<Q", prefix)
        header_bytes = f.read(header_len)
    if len(header_bytes) != header_len:
        raise ValueError(f"Invalid safetensors file {p}: truncated JSON header")
    return json.loads(header_bytes.decode("utf-8"))


def load_safetensors(
    path: Union[str, Path],
    *,
    device: Optional[Device] = None,
    as_numpy: bool = False,
    cast_half_to_f32: bool = True,
) -> Dict[str, Union[Array, np.ndarray]]:
    """Load tensors from a `.safetensors` file directly into Vulkan `pahoe.Array`s (or NumPy).

    Supports `F32`, `F16`, `BF16`, `F64`, `I32`, `I64`, `I16`, `I8`, `U32`, `U64`, `U16`, `U8`, `BOOL`.
    `BF16` is decoded to `float32`; `F16` is upcast to `float32` when `cast_half_to_f32=True` (default)
    or when loading into `pahoe.Array`.
    """
    raw_file = Path(path).read_bytes()
    header, data_start = _parse_header(raw_file)
    data_len = len(raw_file) - data_start
    dev = None if as_numpy else (device or default_device())

    out: Dict[str, Union[Array, np.ndarray]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        st_dtype = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"Invalid safetensors data_offsets [{start}, {end}] for tensor {name!r} (data_len={data_len})"
            )

        if st_dtype == "BF16":
            arr = _decode_bf16(raw_file, data_start + start, (end - start) // 2, shape)
        else:
            if st_dtype not in _ST_TO_NP:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for tensor {name!r}")
            np_dt = _ST_TO_NP[st_dtype]
            arr = np.frombuffer(
                raw_file,
                dtype=np_dt,
                count=(end - start) // np_dt.itemsize,
                offset=data_start + start,
            ).reshape(shape).copy()
            if st_dtype == "F16" and (cast_half_to_f32 or not as_numpy):
                arr = arr.astype(np.float32)

        if as_numpy:
            out[name] = arr
        else:
            out[name] = asarray(arr, device=dev)
    return out

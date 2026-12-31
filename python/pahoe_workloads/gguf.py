"""Zero-dependency GGUF reader/writer + Vulkan/Slang quantized weight kernels.

Parses GGUF v2/v3 headers, metadata key/values, and tensor infos in pure Python/NumPy.
Q4_0, Q8_0, F16, and BF16 tensors are dequantized by Slang kernels on Vulkan; Q4_0,
Q8_0, and F16 2D linear weights can stay packed in GPU byte buffers and run through
fused Slang dequant+matmul kernels without materializing float32 weight matrices.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from pahoe.array import Array, asarray, default_device, zeros
from pahoe.cache import shader_path
from pahoe.runtime import Buffer, Device

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_MAX_STRING_BYTES = 1 << 30
GGUF_MAX_ARRAY_ELEMENTS = 1 << 30
GGUF_MAX_HEADER_ITEMS = 10_000_000

_GGUF_QUANT_SHADER = "nn/gguf_quant.slang"


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# GGUF metadata scalar type -> little-endian NumPy dtype.
_SCALAR_DTYPES: Dict[int, np.dtype] = {
    GGUFValueType.UINT8: np.dtype("<u1"),
    GGUFValueType.INT8: np.dtype("<i1"),
    GGUFValueType.UINT16: np.dtype("<u2"),
    GGUFValueType.INT16: np.dtype("<i2"),
    GGUFValueType.UINT32: np.dtype("<u4"),
    GGUFValueType.INT32: np.dtype("<i4"),
    GGUFValueType.FLOAT32: np.dtype("<f4"),
    GGUFValueType.UINT64: np.dtype("<u8"),
    GGUFValueType.INT64: np.dtype("<i8"),
    GGUFValueType.FLOAT64: np.dtype("<f8"),
}

_DTYPE_TO_GGUF_VALUE = {
    np.dtype("uint8"): GGUFValueType.UINT8,
    np.dtype("int8"): GGUFValueType.INT8,
    np.dtype("uint16"): GGUFValueType.UINT16,
    np.dtype("int16"): GGUFValueType.INT16,
    np.dtype("uint32"): GGUFValueType.UINT32,
    np.dtype("int32"): GGUFValueType.INT32,
    np.dtype("float32"): GGUFValueType.FLOAT32,
    np.dtype("bool"): GGUFValueType.BOOL,
    np.dtype("uint64"): GGUFValueType.UINT64,
    np.dtype("int64"): GGUFValueType.INT64,
    np.dtype("float64"): GGUFValueType.FLOAT64,
}

# Common GGML tensor type names (for clear errors even when a type is unsupported).
_GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

# Supported GGML tensor types: type_id -> (name, block_size, type_size_bytes)
_TENSOR_TYPE_SPECS: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
}
_NAME_TO_TENSOR_TYPE_ID = {spec[0]: tid for tid, spec in _TENSOR_TYPE_SPECS.items()}
_QUANTIZED_TYPES = frozenset({"Q4_0", "Q8_0"})
_GPU_DEQUANT_TYPES = frozenset({"Q4_0", "Q8_0", "F16", "BF16"})
_QUANT_MATMUL_TYPES = frozenset({"Q4_0", "Q8_0", "F16"})


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Tensor entry parsed from a GGUF header.

    ``dims`` are raw GGUF dimensions (fastest/contiguous axis first, i.e. GGML ``ne``).
    ``shape`` is the reversed row-major NumPy shape (for 2D linear weights:
    ``(out_features, in_features)``, matching PyTorch/HuggingFace layout).
    """

    name: str
    dims: Tuple[int, ...]
    shape: Tuple[int, ...]
    type_id: int
    type_name: str
    offset: int  # relative to the start of the aligned tensor-data section
    n_elements: int
    n_bytes: int
    block_size: int
    type_size: int

    @property
    def blocks_per_row(self) -> Optional[int]:
        if self.block_size == 1 or not self.shape:
            return None
        return self.shape[-1] // self.block_size

    @property
    def ggml_type(self) -> int:
        """GGML numeric type id (alias of ``type_id``)."""
        return self.type_id


def _prod(values: Sequence[int]) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return out


def _read_exact(f: Any, n: int, what: str) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"Truncated GGUF file while reading {what}: expected {n} bytes, got {len(data)}")
    return data


def _unpack(f: Any, fmt: str, what: str) -> Tuple[Any, ...]:
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, _read_exact(f, size, what))


def _read_string(f: Any, what: str = "string") -> str:
    (length,) = _unpack(f, "<Q", f"{what} length")
    if length > GGUF_MAX_STRING_BYTES:
        raise ValueError(f"GGUF {what} length {length} exceeds safety limit {GGUF_MAX_STRING_BYTES}")
    raw = _read_exact(f, int(length), what)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in GGUF {what}") from exc


def _read_value(f: Any, value_type: int, what: str = "metadata value") -> Any:
    if value_type in _SCALAR_DTYPES:
        dtype = _SCALAR_DTYPES[value_type]
        raw = _read_exact(f, dtype.itemsize, what)
        return np.frombuffer(raw, dtype=dtype, count=1)[0].item()
    if value_type == GGUFValueType.BOOL:
        raw = _read_exact(f, 1, what)
        return bool(raw[0])
    if value_type == GGUFValueType.STRING:
        return _read_string(f, what)
    if value_type == GGUFValueType.ARRAY:
        elem_type, count = _unpack(f, "<IQ", f"{what} array header")
        if count > GGUF_MAX_ARRAY_ELEMENTS:
            raise ValueError(f"GGUF {what} array count {count} exceeds safety limit")
        count = int(count)
        if elem_type in _SCALAR_DTYPES:
            dtype = _SCALAR_DTYPES[elem_type]
            size = count * dtype.itemsize
            raw = _read_exact(f, size, what)
            return np.frombuffer(raw, dtype=dtype, count=count).copy()
        if elem_type == GGUFValueType.BOOL:
            raw = _read_exact(f, count, what)
            return np.frombuffer(raw, dtype=np.uint8, count=count).astype(np.bool_)
        if elem_type == GGUFValueType.STRING:
            return [_read_string(f, what) for _ in range(count)]
        if elem_type == GGUFValueType.ARRAY:
            return [_read_value(f, GGUFValueType.ARRAY, what) for _ in range(count)]
        raise ValueError(f"Unknown GGUF array element type {elem_type} for {what}")
    raise ValueError(f"Unknown GGUF metadata value type {value_type} for {what}")


class GGUFReader:
    """Pure-NumPy GGUF v2/v3 header parser with lazy tensor reads.

    ``metadata`` maps metadata keys to Python scalars/strings/NumPy arrays/lists;
    ``tensors`` maps tensor names to :class:`GGUFTensorInfo` entries. Tensor payloads
    are not read at construction, so long-lived readers do not hold model weights in RAM.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")
        self.file_size = self.path.stat().st_size
        self.version: int = 0
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        with self.path.open("rb") as f:
            self._parse(f)

    def _parse(self, f: Any) -> None:
        magic = _read_exact(f, 4, "magic")
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}; expected {GGUF_MAGIC!r}")
        (version,) = _unpack(f, "<I", "version")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}; supported versions are 2 and 3")
        self.version = int(version)

        tensor_count, kv_count = _unpack(f, "<QQ", "tensor/metadata counts")
        tensor_count, kv_count = int(tensor_count), int(kv_count)
        if tensor_count > GGUF_MAX_HEADER_ITEMS or kv_count > GGUF_MAX_HEADER_ITEMS:
            raise ValueError(
                f"GGUF header counts too large: tensor_count={tensor_count}, kv_count={kv_count}"
            )

        for idx in range(kv_count):
            key = _read_string(f, f"metadata key #{idx}")
            if key in self.metadata:
                raise ValueError(f"Duplicate GGUF metadata key {key!r}")
            (raw_type,) = _unpack(f, "<I", f"metadata type for {key!r}")
            try:
                type_enum = GGUFValueType(raw_type)
            except ValueError as exc:
                raise ValueError(f"Unknown GGUF metadata type {raw_type} for key {key!r}") from exc
            self.metadata[key] = _read_value(f, int(type_enum), f"metadata {key!r}")

        raw_align = self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        if isinstance(raw_align, bool) or not isinstance(raw_align, (int, np.integer)):
            raise ValueError(f"Invalid general.alignment {raw_align!r}; expected a positive power of two")
        alignment = int(raw_align)
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid general.alignment {alignment}; expected a positive power of two")
        self.alignment = alignment

        for idx in range(tensor_count):
            name = _read_string(f, f"tensor name #{idx}")
            if name in self.tensors:
                raise ValueError(f"Duplicate GGUF tensor name {name!r}")
            (n_dims,) = _unpack(f, "<I", f"tensor rank for {name!r}")
            if n_dims < 1 or n_dims > 4:
                raise ValueError(f"Unsupported GGUF tensor rank {n_dims} for {name!r}; expected 1..4")
            dims = tuple(
                int(v) for v in struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims, f"tensor dims for {name!r}"))
            )
            (type_id,) = _unpack(f, "<I", f"tensor type for {name!r}")
            (offset,) = _unpack(f, "<Q", f"tensor offset for {name!r}")
            if type_id not in _TENSOR_TYPE_SPECS:
                known = _GGML_TYPE_NAMES.get(int(type_id), f"type<{type_id}>")
                supported = ", ".join(spec[0] for spec in _TENSOR_TYPE_SPECS.values())
                raise ValueError(
                    f"Unsupported GGUF tensor type {known} (id {type_id}) for tensor {name!r}; supported: {supported}"
                )
            type_name, block_size, type_size = _TENSOR_TYPE_SPECS[int(type_id)]
            dims0 = int(dims[0])
            if block_size > 1 and dims0 % block_size != 0:
                raise ValueError(
                    f"Tensor {name!r} inner dimension {dims0} is not a multiple of {type_name} block size {block_size}"
                )
            n_elements = _prod(dims)
            n_bytes = (n_elements // block_size) * type_size
            shape = tuple(reversed(dims))
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims=dims,
                shape=shape,
                type_id=int(type_id),
                type_name=type_name,
                offset=int(offset),
                n_elements=n_elements,
                n_bytes=n_bytes,
                block_size=block_size,
                type_size=type_size,
            )

        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
        if self.tensors and data_offset > self.file_size:
            raise ValueError(
                f"GGUF data section offset {data_offset} exceeds file size {self.file_size}"
            )
        self.data_offset = int(data_offset)

        for name, info in self.tensors.items():
            start = self.data_offset + info.offset
            end = start + info.n_bytes
            if end > self.file_size:
                raise ValueError(
                    f"Tensor {name!r} data range [{start}, {end}) exceeds GGUF file size {self.file_size}"
                )

    def tensor_info(self, name: str) -> GGUFTensorInfo:
        try:
            return self.tensors[name]
        except KeyError:
            available = ", ".join(list(self.tensors)[:8])
            suffix = " ..." if len(self.tensors) > 8 else ""
            raise KeyError(f"Unknown GGUF tensor {name!r}; available: [{available}{suffix}]") from None

    def read_tensor_bytes(self, name: str) -> bytes:
        info = self.tensor_info(name)
        with self.path.open("rb") as f:
            f.seek(self.data_offset + info.offset)
            raw = f.read(info.n_bytes)
        if len(raw) != info.n_bytes:
            raise ValueError(
                f"Truncated GGUF tensor {name!r}: expected {info.n_bytes} bytes, got {len(raw)}"
            )
        return raw

    def load_tensor(self, name: str, *, device: Optional[Device] = None) -> Array:
        """Load ``name`` as a float32 ``pahoe.Array`` with its logical NumPy shape.

        F32 is uploaded directly; F16/BF16/Q4_0/Q8_0 are dequantized by Slang kernels on Vulkan.
        """
        info = self.tensor_info(name)
        dev = device or default_device()
        raw = self.read_tensor_bytes(name)
        if info.type_name == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(info.shape).astype(np.float32, copy=True)
            return asarray(arr, device=dev)
        if info.type_name in _GPU_DEQUANT_TYPES:
            raw_buf = dev.from_bytes(raw)
            return _dequantize_buffer(raw_buf, info.type_name, info.shape, dev)
        raise NotImplementedError(f"GGUF tensor {name!r} has unsupported type {info.type_name}")

    def load_quantized(self, name: str, *, device: Optional[Device] = None) -> Union[Array, "GGUFWeight"]:
        """Load a 2D linear weight, keeping Q4_0/Q8_0/F16 packed for fused Slang matmul.

        F32/BF16 are returned as dense float32 ``Array``s in logical ``(out, in)`` layout.
        """
        info = self.tensor_info(name)
        dev = device or default_device()
        if info.type_name in _QUANT_MATMUL_TYPES:
            if len(info.shape) != 2:
                raise ValueError(
                    f"load_quantized({name!r}) requires a 2D tensor, got shape {info.shape}"
                )
            if info.type_name in _QUANTIZED_TYPES and info.shape[1] % 32 != 0:
                raise ValueError(
                    f"{info.type_name} tensor {name!r} in_features={info.shape[1]} must be a multiple of 32"
                )
            raw_buf = dev.from_bytes(self.read_tensor_bytes(name))
            bpr = info.shape[1] // 32 if info.type_name in _QUANTIZED_TYPES else info.shape[1]
            return GGUFWeight(
                name=name,
                qtype=info.type_name,
                shape=info.shape,
                raw=raw_buf,
                blocks_per_row=bpr,
                device=dev,
                n_bytes=info.n_bytes,
            )
        if info.type_name in ("F32", "BF16"):
            return self.load_tensor(name, device=dev)
        raise NotImplementedError(f"Unsupported GGUF linear weight type {info.type_name} for {name!r}")


@dataclass
class GGUFWeight:
    """A packed 2D GGUF linear weight used directly by fused Slang matmul.

    ``shape`` is logical ``(out_features, in_features)`` (GGUF row-major / PyTorch layout).
    For MiniLlama's parameter convention this represents the transposed weight ``[in, out]``.
    """

    name: str
    qtype: str
    shape: Tuple[int, int]
    raw: Buffer
    blocks_per_row: int
    n_bytes: int
    device: Device

    def __post_init__(self) -> None:
        if len(self.shape) != 2:
            raise ValueError(f"GGUFWeight requires a 2D shape, got {self.shape}")
        if self.qtype not in _QUANT_MATMUL_TYPES:
            raise ValueError(
                f"GGUFWeight supports {sorted(_QUANT_MATMUL_TYPES)}, got {self.qtype!r}"
            )
        out_f, in_f = int(self.shape[0]), int(self.shape[1])
        if out_f <= 0 or in_f <= 0:
            raise ValueError(f"GGUFWeight requires positive dimensions, got {self.shape}")
        if self.qtype in _QUANTIZED_TYPES and in_f % 32 != 0:
            raise ValueError(f"{self.qtype} in_features={in_f} must be a multiple of 32")
        expected_blocks = in_f // 32 if self.qtype in _QUANTIZED_TYPES else in_f
        if self.blocks_per_row != expected_blocks:
            raise ValueError(
                f"blocks_per_row={self.blocks_per_row} does not match {self.qtype} shape {self.shape}"
            )
        block_bytes = {"Q4_0": 18, "Q8_0": 34, "F16": 2}[self.qtype]
        expected_n_bytes = self.out_features * expected_blocks * block_bytes
        if self.n_bytes != expected_n_bytes:
            raise ValueError(
                f"n_bytes={self.n_bytes} does not match expected {expected_n_bytes} bytes for {self.qtype} shape {self.shape}"
            )
        if self.raw.nbytes < self.n_bytes:
            raise ValueError(
                f"Packed buffer has {self.raw.nbytes} bytes, fewer than n_bytes={self.n_bytes}"
            )

    @property
    def out_features(self) -> int:
        return int(self.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.shape[1])

    @property
    def size(self) -> int:
        return self.out_features * self.in_features

    def dequantize(self) -> Array:
        """Dequantize to a dense float32 Array of logical shape ``(out_features, in_features)``."""
        return _dequantize_buffer(self.raw, self.qtype, tuple(self.shape), self.device)

    def repeat_rows(self, group_size: int, repeats: int) -> "GGUFWeight":
        """Repeat groups of output rows (for GQA K/V head expansion) in packed form."""
        if repeats == 1:
            return self
        if repeats <= 0 or group_size <= 0 or self.out_features % group_size != 0:
            raise ValueError(
                f"Cannot repeat rows: out_features={self.out_features}, group_size={group_size}, repeats={repeats}"
            )
        raw = np.frombuffer(self.raw.to_bytes(self.n_bytes), dtype=np.uint8)
        row_bytes = len(raw) // self.out_features
        if row_bytes * self.out_features != len(raw):
            raise ValueError(f"Packed weight {self.name!r} byte size {len(raw)} is not divisible by rows")
        rows = raw.reshape(self.out_features // group_size, group_size, row_bytes)
        expanded = np.repeat(rows, repeats, axis=0).reshape(self.out_features * repeats, row_bytes)
        data = np.ascontiguousarray(expanded).tobytes()
        return GGUFWeight(
            name=self.name,
            qtype=self.qtype,
            shape=(self.out_features * repeats, self.in_features),
            raw=self.device.from_bytes(data),
            blocks_per_row=self.blocks_per_row,
            device=self.device,
            n_bytes=len(data),
        )


def _dequantize_buffer(raw_buf: Buffer, qtype: str, shape: Tuple[int, ...], device: Device) -> Array:
    n = _prod(shape) if shape else 1
    out = zeros(shape, dtype=np.float32, device=device)
    if n == 0:
        return out
    entry = {
        "Q4_0": "dequant_q4_0",
        "Q8_0": "dequant_q8_0",
        "F16": "dequant_f16",
        "BF16": "dequant_bf16",
    }.get(qtype)
    if entry is None:
        raise NotImplementedError(f"No Slang dequant kernel for GGUF type {qtype!r}")
    kern = device.cached_kernel(shader_path(_GGUF_QUANT_SHADER), entry=entry, num_buffers=2, push_bytes=16)
    kern.dispatch(
        [raw_buf, out.buffer],
        ((n + 255) // 256, 1, 1),
        push=struct.pack("<4I", n, 0, 0, 0),
    )
    return out


def quantized_matmul(x: Array, weight: GGUFWeight) -> Array:
    """Compute ``x @ weight.T`` via fused Slang dequant + matmul.

    ``x`` is float32 ``(M, K)`` and ``weight`` is packed logical ``(N, K)``; returns float32
    ``(M, N)``. Q4_0/Q8_0 weights are dequantized on the fly inside the dot product; F16 uses
    an IEEE half-to-float decode loop.
    """
    if not isinstance(x, Array):
        x = asarray(x, device=weight.device)
    if x.device is not weight.device:
        raise ValueError("x and GGUFWeight must belong to the same pahoe.Device")
    if x.dtype != np.dtype(np.float32):
        raise TypeError(f"quantized_matmul requires float32 activations, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"quantized_matmul requires 2D activations (M, K), got shape {x.shape}")
    if x.shape[1] != weight.in_features:
        raise ValueError(
            f"Activation in_features {x.shape[1]} does not match weight in_features {weight.in_features}"
        )
    M, K = int(x.shape[0]), int(x.shape[1])
    N = weight.out_features
    out = zeros((M, N), dtype=np.float32, device=weight.device)
    if M == 0 or N == 0 or K == 0:
        return out
    entry = {"Q4_0": "matmul_q4_0", "Q8_0": "matmul_q8_0", "F16": "matmul_f16"}.get(weight.qtype)
    if entry is None:
        raise NotImplementedError(f"No fused GGUF matmul kernel for {weight.qtype!r}")
    kern = weight.device.cached_kernel(
        shader_path(_GGUF_QUANT_SHADER), entry=entry, num_buffers=3, push_bytes=16
    )
    if weight.qtype in ("Q4_0", "Q8_0", "F16"):
        # Tiled kernels: 32x64 output tile per 128-thread workgroup (shader tile layout).
        grid = ((N + 63) // 64, (M + 31) // 32, 1)
    else:
        grid = ((M * N + 255) // 256, 1, 1)
    x = x.contiguous()
    kern.dispatch(
        [x.buffer, weight.raw, out.buffer],
        grid,
        push=struct.pack("<4I", M, N, K, weight.blocks_per_row),
    )
    return out


def load_gguf(path: Union[str, Path], *, device: Optional[Device] = None) -> Dict[str, Array]:
    """Load every tensor in a GGUF file as a dense float32 ``pahoe.Array``."""
    reader = GGUFReader(path)
    dev = device or default_device()
    return {name: reader.load_tensor(name, device=dev) for name in reader.tensors}


# ---------------------------------------------------------------------------
# Minimal pure-NumPy GGUF v3 writer (F32 / F16 / BF16 / Q4_0 / Q8_0)
# ---------------------------------------------------------------------------

def _tensor_payload(arr: np.ndarray, type_name: str) -> bytes:
    if arr.ndim < 1:
        raise ValueError("GGUF tensors must have at least 1 dimension")
    if type_name == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if type_name == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if type_name == "BF16":
        u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
        return (u32 >> np.uint32(16)).astype("<u2").tobytes()
    if type_name in _QUANTIZED_TYPES:
        if arr.shape[-1] % 32 != 0:
            raise ValueError(
                f"{type_name} quantization requires last dimension divisible by 32, got shape {arr.shape}"
            )
        rows = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, arr.shape[-1])
        nblocks = arr.shape[-1] // 32
        parts = []
        for row in rows:
            blocks = row.reshape(nblocks, 32)
            if type_name == "Q4_0":
                amax_idx = np.argmax(np.abs(blocks), axis=1)
                maxv = blocks[np.arange(nblocks), amax_idx]
                d = (maxv / -8.0).astype(np.float32)
                d16 = d.astype(np.float16)
                inv = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
                q = np.trunc(blocks * inv[:, None] + 8.5).astype(np.int32)
                np.clip(q, 0, 15, out=q)
                raw = np.empty((nblocks, 18), dtype=np.uint8)
                raw[:, :2] = d16.view(np.uint8).reshape(nblocks, 2)
                raw[:, 2:] = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
                parts.append(raw.tobytes())
            else:  # Q8_0
                amax = np.max(np.abs(blocks), axis=1).astype(np.float32)
                d = (amax / 127.0).astype(np.float32)
                d16 = d.astype(np.float16)
                inv = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
                y = blocks * inv[:, None]
                q = np.sign(y) * np.floor(np.abs(y) + 0.5)
                q = np.clip(q, -128, 127).astype(np.int8)
                raw = np.empty((nblocks, 34), dtype=np.uint8)
                raw[:, :2] = d16.view(np.uint8).reshape(nblocks, 2)
                raw[:, 2:] = q.view(np.uint8)
                parts.append(raw.tobytes())
        return b"".join(parts)
    raise ValueError(f"Unsupported GGUF tensor type {type_name!r}")


def _infer_metadata_type(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(GGUFValueType.BOOL)
    if isinstance(value, np.generic):
        dt = np.dtype(value.dtype).newbyteorder("=")
        if dt in _DTYPE_TO_GGUF_VALUE:
            return int(_DTYPE_TO_GGUF_VALUE[dt])
        raise TypeError(f"Unsupported NumPy metadata scalar dtype {value.dtype!r}")
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return int(GGUFValueType.UINT32)
        if -(1 << 31) <= value < 0:
            return int(GGUFValueType.INT32)
        return int(GGUFValueType.UINT64 if value >= 0 else GGUFValueType.INT64)
    if isinstance(value, float):
        return int(GGUFValueType.FLOAT32)
    if isinstance(value, str):
        return int(GGUFValueType.STRING)
    if isinstance(value, (list, tuple, np.ndarray)):
        return int(GGUFValueType.ARRAY)
    raise TypeError(f"Unsupported GGUF metadata value type {type(value).__name__}")


def _write_string(f: Any, text: str) -> None:
    raw = text.encode("utf-8")
    f.write(struct.pack("<Q", len(raw)))
    f.write(raw)


def _write_metadata_scalar(f: Any, value: Any, value_type: int) -> None:
    if value_type == GGUFValueType.BOOL:
        f.write(struct.pack("<B", 1 if bool(value) else 0))
    elif value_type == GGUFValueType.STRING:
        _write_string(f, str(value))
    elif value_type in _SCALAR_DTYPES:
        dtype = np.dtype(_SCALAR_DTYPES[value_type]).newbyteorder("=")
        f.write(np.asarray(value, dtype=dtype).tobytes())
    else:
        raise ValueError(f"Not a scalar GGUF metadata type: {value_type}")


def _write_metadata_value(f: Any, value: Any, value_type: Optional[int] = None) -> None:
    value_type = _infer_metadata_type(value) if value_type is None else int(value_type)
    if value_type != GGUFValueType.ARRAY:
        _write_metadata_scalar(f, value, value_type)
        return

    if isinstance(value, np.ndarray):
        arr = value
        if arr.dtype.kind in ("U", "S", "O"):
            items = [str(v) if isinstance(v, (str, np.str_)) else v for v in arr.reshape(-1).tolist()]
            _write_metadata_array(f, items, elem_type=int(GGUFValueType.STRING))
            return
        dt = arr.dtype.newbyteorder("=")
        if dt not in _DTYPE_TO_GGUF_VALUE:
            raise TypeError(f"Unsupported NumPy metadata array dtype {arr.dtype!r}")
        elem_type = int(_DTYPE_TO_GGUF_VALUE[dt])
        flat = arr.reshape(-1)
        f.write(struct.pack("<IQ", elem_type, int(flat.size)))
        if elem_type == GGUFValueType.BOOL:
            f.write(flat.astype(np.uint8).tobytes())
        else:
            np_dt = np.dtype(_SCALAR_DTYPES[elem_type]).newbyteorder("=")
            f.write(flat.astype(np_dt, copy=False).tobytes())
        return

    items = list(value)
    if not items:
        raise ValueError("Cannot infer element type for an empty Python metadata array")
    if all(isinstance(v, (str, np.str_)) for v in items):
        _write_metadata_array(f, items, elem_type=int(GGUFValueType.STRING))
        return
    if all(isinstance(v, (bool, np.bool_)) for v in items):
        _write_metadata_array(f, items, elem_type=int(GGUFValueType.BOOL))
        return
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in items):
        if all(0 <= int(v) <= 0xFFFFFFFF for v in items):
            elem_type = int(GGUFValueType.UINT32)
        elif all(-(1 << 31) <= int(v) < 0 for v in items):
            elem_type = int(GGUFValueType.INT32)
        elif all(int(v) >= 0 for v in items):
            elem_type = int(GGUFValueType.UINT64)
        else:
            elem_type = int(GGUFValueType.INT64)
        _write_metadata_array(f, items, elem_type=elem_type)
        return
    if all(isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in items):
        _write_metadata_array(f, items, elem_type=int(GGUFValueType.FLOAT32))
        return
    raise TypeError("Unsupported mixed-element GGUF metadata array")


def _write_metadata_array(f: Any, items: Sequence[Any], *, elem_type: int) -> None:
    f.write(struct.pack("<IQ", elem_type, len(items)))
    for item in items:
        _write_metadata_scalar(f, item, elem_type)


def save_gguf(
    path: Union[str, Path],
    tensors: Mapping[str, Union[Array, np.ndarray]],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    tensor_types: Optional[Mapping[str, str]] = None,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a GGUF v3 file (pure NumPy; F32/F16/BF16/Q4_0/Q8_0 tensor types).

    Tensor arrays use logical row-major shapes (e.g. linear weights ``(out, in)``);
    GGUF dimensions are written reversed (``ne0 = in``).
    """
    alignment = int(alignment)
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")

    meta: Dict[str, Any] = dict(metadata or {})
    if "general.alignment" in meta:
        align_meta = meta["general.alignment"]
        if isinstance(align_meta, bool) or not isinstance(align_meta, (int, np.integer)):
            raise ValueError(f"Invalid metadata general.alignment {align_meta!r}")
        alignment = int(align_meta)
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid general.alignment {alignment}; expected a positive power of two")
    elif alignment != GGUF_DEFAULT_ALIGNMENT:
        meta["general.alignment"] = int(alignment)

    ttypes = dict(tensor_types or {})
    if tensor_types is not None:
        unknown = set(ttypes) - set(tensors)
        if unknown:
            raise KeyError(f"tensor_types entries do not match tensors: {sorted(unknown)}")

    metadata_blob = io.BytesIO()
    for key, value in meta.items():
        if not isinstance(key, str):
            raise TypeError(f"GGUF metadata key must be str, got {type(key).__name__}")
        vtype = _infer_metadata_type(value)
        _write_string(metadata_blob, key)
        metadata_blob.write(struct.pack("<I", vtype))
        _write_metadata_value(metadata_blob, value, vtype)
    metadata_bytes = metadata_blob.getvalue()

    prepared: list[Tuple[str, GGUFTensorInfo, bytes]] = []
    for name, value in tensors.items():
        if not isinstance(name, str):
            raise TypeError(f"GGUF tensor name must be str, got {type(name).__name__}")
        arr = value.to_numpy() if isinstance(value, Array) else np.asarray(value)
        type_name = ttypes.get(name)
        if type_name is None:
            type_name = "F16" if arr.dtype == np.float16 else "F32"
        type_name = str(type_name).upper()
        if type_name not in _NAME_TO_TENSOR_TYPE_ID:
            raise ValueError(
                f"Unsupported GGUF tensor type {type_name!r} for {name!r}; supported: {sorted(_NAME_TO_TENSOR_TYPE_ID)}"
            )
        if arr.dtype.kind not in ("f", "i", "u"):
            raise TypeError(f"GGUF tensor {name!r} must be numeric, got dtype {arr.dtype}")
        payload = _tensor_payload(arr, type_name)
        type_id = _NAME_TO_TENSOR_TYPE_ID[type_name]
        type_label, block_size, type_size = _TENSOR_TYPE_SPECS[type_id]
        dims = tuple(int(d) for d in reversed(arr.shape))
        n_elements = _prod(dims)
        n_bytes = (n_elements // block_size) * type_size
        if len(payload) != n_bytes:
            raise RuntimeError(
                f"Internal GGUF size mismatch for {name!r}: payload {len(payload)} != {n_bytes}"
            )
        info = GGUFTensorInfo(
            name=name,
            dims=dims,
            shape=tuple(int(d) for d in arr.shape),
            type_id=type_id,
            type_name=type_label,
            offset=0,
            n_elements=n_elements,
            n_bytes=n_bytes,
            block_size=block_size,
            type_size=type_size,
        )
        prepared.append((name, info, payload))

    # Compute aligned payload offsets relative to the data section.
    offsets: list[int] = []
    data_len = 0
    final_infos: list[GGUFTensorInfo] = []
    for name, info, payload in prepared:
        offsets.append(data_len)
        data_len = ((data_len + len(payload) + alignment - 1) // alignment) * alignment
        final_infos.append(
            GGUFTensorInfo(
                name=info.name,
                dims=info.dims,
                shape=info.shape,
                type_id=info.type_id,
                type_name=info.type_name,
                offset=offsets[-1],
                n_elements=info.n_elements,
                n_bytes=info.n_bytes,
                block_size=info.block_size,
                type_size=info.type_size,
            )
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(final_infos), len(meta)))
        f.write(metadata_bytes)
        for info in final_infos:
            _write_string(f, info.name)
            f.write(struct.pack("<I", len(info.dims)))
            f.write(struct.pack(f"<{len(info.dims)}Q", *info.dims))
            f.write(struct.pack("<IQ", info.type_id, info.offset))
        # Pad header to alignment for the start of the data section.
        pos = f.tell()
        pad = (-pos) % alignment
        if pad:
            f.write(b"\x00" * pad)
        data_start = f.tell()
        for (name, info, payload), offset in zip(prepared, offsets):
            target = data_start + offset
            pad = target - f.tell()
            if pad < 0:
                raise RuntimeError(f"Internal GGUF offset regression for {name!r}")
            if pad:
                f.write(b"\x00" * pad)
            f.write(payload)
        # Pad trailing tensor to alignment as conventional GGUF writers do.
        pad = (-f.tell()) % alignment
        if pad:
            f.write(b"\x00" * pad)
    return out_path

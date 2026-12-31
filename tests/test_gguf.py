"""Tests for zero-dependency GGUF I/O, Slang quantized matmul, and MiniLlama GGUF loading."""

from __future__ import annotations

import struct

import numpy as np
import pahoe
import pytest

pahoe_gguf = pytest.importorskip("pahoe_workloads.gguf")
GGUFReader = pahoe_gguf.GGUFReader
GGUFWeight = pahoe_gguf.GGUFWeight
quantized_matmul = pahoe_gguf.quantized_matmul
mini_llama = pytest.importorskip("pahoe_workloads.mini_llama")
CharTokenizer = mini_llama.CharTokenizer
MiniLlama = mini_llama.MiniLlama
MiniLlamaConfig = mini_llama.MiniLlamaConfig


def _bf16_ref(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view("<u4")
    return ((bits >> np.uint32(16)) << np.uint32(16)).view(np.float32)


def _dequant_q4_0_ref(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
    qs = blocks[:, 2:]
    lo = (qs & np.uint8(0x0F)).astype(np.float32) - 8.0
    hi = (qs >> np.uint8(4)).astype(np.float32) - 8.0
    return (np.concatenate([lo, hi], axis=1) * d[:, None]).reshape(shape)


def _dequant_q8_0_ref(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
    q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(shape)


def _write_raw_gguf(
    path,
    *,
    version: int = 3,
    kv_entries: bytes = b"",
    tensor_entries: bytes = b"",
    kv_count: int = 0,
    tensor_count: int = 0,
    data: bytes = b"",
    alignment: int = 32,
) -> None:
    header = b"GGUF" + struct.pack("<IQQ", version, tensor_count, kv_count) + kv_entries + tensor_entries
    pad = (-len(header)) % alignment
    path.write_bytes(header + b"\x00" * pad + data)


def _raw_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def test_gguf_reader_writer_metadata_and_dense_tensors(device, tmp_path):
    rng = np.random.default_rng(42)
    f32 = rng.normal(size=(3, 4)).astype(np.float32)
    f16 = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.5, 65504.0, -65504.0, np.inf, -np.inf, np.nan, 2**-24, 2**-14, 123.5, -7.25, 3.0, 4.0],
        dtype=np.float16,
    ).reshape(2, 8)
    bf16 = rng.normal(size=(2, 4)).astype(np.float32)

    metadata = {
        "general.architecture": "llama",
        "general.name": "gguf-unit-test",
        "count_u32": 7,
        "count_i32": -7,
        "count_u64": 5_000_000_000,
        "count_i64": -5_000_000_000,
        "eps": 1.25,
        "precise": np.float64(1.2345678901234567),
        "flag": True,
        "label": "value",
        "tokens": ["a", "b", "c"],
        "scores": [0.25, -0.5, 1.5],
        "counts": np.array([1, 2, 3], dtype=np.int32),
        "flags": np.array([True, False], dtype=np.bool_),
    }
    path = tmp_path / "tensors.gguf"
    pahoe_gguf.save_gguf(
        path,
        {"f32": f32, "f16": f16, "bf16": bf16},
        metadata=metadata,
        tensor_types={"f16": "F16", "bf16": "BF16"},
    )

    reader = GGUFReader(path)
    assert reader.version == 3
    assert reader.alignment == 32
    assert reader.data_offset % 32 == 0
    assert reader.metadata["general.architecture"] == "llama"
    assert reader.metadata["count_u32"] == 7
    assert reader.metadata["count_i32"] == -7
    assert reader.metadata["count_u64"] == 5_000_000_000
    assert reader.metadata["count_i64"] == -5_000_000_000
    assert reader.metadata["eps"] == 1.25
    assert reader.metadata["precise"] == pytest.approx(1.2345678901234567)
    assert reader.metadata["flag"] is True
    assert reader.metadata["label"] == "value"
    assert reader.metadata["tokens"] == ["a", "b", "c"]
    np.testing.assert_allclose(reader.metadata["scores"], [0.25, -0.5, 1.5])
    np.testing.assert_array_equal(reader.metadata["counts"], [1, 2, 3])
    np.testing.assert_array_equal(reader.metadata["flags"], [True, False])

    info_f32 = reader.tensor_info("f32")
    assert info_f32.type_name == "F32"
    assert info_f32.type_id == 0 and info_f32.ggml_type == 0
    assert pahoe_gguf.GGUFTensorInfo is type(info_f32)
    assert info_f32.shape == (3, 4)
    assert info_f32.dims == (4, 3)
    assert info_f32.n_elements == 12
    assert info_f32.n_bytes == 48
    assert info_f32.offset % 32 == 0
    assert reader.read_tensor_bytes("f32") == f32.astype("<f4").tobytes()

    np.testing.assert_array_equal(reader.load_tensor("f32", device=device).to_numpy(), f32)
    np.testing.assert_allclose(
        reader.load_tensor("f16", device=device).to_numpy(),
        f16.astype(np.float32),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    np.testing.assert_array_equal(reader.load_tensor("bf16", device=device).to_numpy(), _bf16_ref(bf16))

    loaded_all = pahoe_gguf.load_gguf(path, device=device)
    assert set(loaded_all) == {"f32", "f16", "bf16"}
    np.testing.assert_array_equal(loaded_all["f32"].to_numpy(), f32)

    # Non-default alignment gets recorded and honored.
    aligned_path = pahoe_gguf.save_gguf(tmp_path / "aligned.gguf", {"x": f32}, alignment=64)
    aligned = GGUFReader(aligned_path)
    assert aligned.alignment == 64
    assert aligned.metadata["general.alignment"] == 64
    assert aligned.data_offset % 64 == 0
    assert aligned.tensor_info("x").offset == 0


def test_gguf_q4_0_q8_0_slang_dequant_matches_reference(device, tmp_path):
    rng = np.random.default_rng(7)
    q4_src = rng.normal(size=(3, 64)).astype(np.float32)
    q8_src = rng.normal(size=(5, 96)).astype(np.float32)
    f16_src = rng.normal(size=(2, 32)).astype(np.float16)
    path = tmp_path / "quant.gguf"
    pahoe_gguf.save_gguf(
        path,
        {"q4": q4_src, "q8": q8_src, "f16": f16_src},
        tensor_types={"q4": "Q4_0", "q8": "Q8_0", "f16": "F16"},
    )
    reader = GGUFReader(path)
    info4 = reader.tensor_info("q4")
    assert info4.type_name == "Q4_0"
    assert info4.shape == (3, 64)
    assert info4.blocks_per_row == 2
    assert info4.n_bytes == 3 * 2 * 18
    assert reader.tensor_info("q8").n_bytes == 5 * 3 * 34
    assert reader.tensor_info("f16").n_bytes == 2 * 32 * 2

    got4 = reader.load_tensor("q4", device=device).to_numpy()
    exp4 = _dequant_q4_0_ref(reader.read_tensor_bytes("q4"), (3, 64))
    np.testing.assert_allclose(got4, exp4, rtol=1e-6, atol=1e-6)

    got8 = reader.load_tensor("q8", device=device).to_numpy()
    exp8 = _dequant_q8_0_ref(reader.read_tensor_bytes("q8"), (5, 96))
    np.testing.assert_allclose(got8, exp8, rtol=1e-6, atol=1e-6)

    got16 = reader.load_tensor("f16", device=device).to_numpy()
    np.testing.assert_allclose(got16, f16_src.astype(np.float32), rtol=0, atol=0)

    # Quantized files should be reasonably close to the source floats after round-trip.
    assert float(np.mean(np.abs(got4 - q4_src))) < 0.25 * float(np.std(q4_src))
    assert float(np.mean(np.abs(got8 - q8_src))) < 0.05 * float(np.std(q8_src))


def test_gguf_quantized_matmul_and_repeat_rows(device, tmp_path):
    rng = np.random.default_rng(13)
    M, N, K = 4, 6, 64
    x_np = rng.normal(size=(M, K)).astype(np.float32)
    x_gpu = pahoe.asarray(x_np, device=device)

    for qtype, src_dtype in (("Q4_0", np.float32), ("Q8_0", np.float32), ("F16", np.float16)):
        w_np = rng.normal(size=(N, K)).astype(src_dtype)
        path = tmp_path / f"mm_{qtype}.gguf"
        pahoe_gguf.save_gguf(path, {"w": w_np}, tensor_types={"w": qtype})
        reader = GGUFReader(path)
        weight = reader.load_quantized("w", device=device)
        assert isinstance(weight, GGUFWeight)
        assert weight.qtype == qtype
        assert weight.shape == (N, K)
        assert weight.out_features == N and weight.in_features == K and weight.size == N * K

        dense = reader.load_tensor("w", device=device).to_numpy()
        np.testing.assert_array_equal(weight.dequantize().to_numpy(), dense)
        got = quantized_matmul(x_gpu, weight).to_numpy()
        np.testing.assert_allclose(got, x_np @ dense.T, rtol=2e-4, atol=2e-4)

    # GQA-style KV head block expansion in packed form.
    w_kv = rng.normal(size=(8, K)).astype(np.float32)  # 2 KV heads x head_dim 4
    kv_path = tmp_path / "kv.gguf"
    pahoe_gguf.save_gguf(kv_path, {"w": w_kv}, tensor_types={"w": "Q4_0"})
    kv_reader = GGUFReader(kv_path)
    packed = kv_reader.load_quantized("w", device=device)
    assert isinstance(packed, GGUFWeight)
    expanded = packed.repeat_rows(group_size=4, repeats=3)
    assert isinstance(expanded, GGUFWeight)
    assert expanded.shape == (24, K)
    src_dense = kv_reader.load_tensor("w", device=device).to_numpy()
    exp_dense = np.repeat(src_dense.reshape(2, 4, K), 3, axis=0).reshape(24, K)
    np.testing.assert_array_equal(expanded.dequantize().to_numpy(), exp_dense)
    x3 = pahoe.asarray(rng.normal(size=(3, K)).astype(np.float32), device=device)
    np.testing.assert_allclose(
        quantized_matmul(x3, expanded).to_numpy(),
        x3.to_numpy() @ exp_dense.T,
        rtol=2e-4,
        atol=2e-4,
    )

    # Validation and clear failure modes.
    pahoe_gguf.save_gguf(tmp_path / "vec.gguf", {"v": np.ones(32, dtype=np.float16)}, tensor_types={"v": "F16"})
    with pytest.raises(ValueError, match="2D tensor"):
        GGUFReader(tmp_path / "vec.gguf").load_quantized("v", device=device)
    dummy_raw = device.from_bytes(b"\0" * 128)
    with pytest.raises(ValueError, match="multiple of 32"):
        GGUFWeight("bad", "Q4_0", (2, 48), dummy_raw, 1, 128, device)
    with pytest.raises(ValueError, match="n_bytes"):
        GGUFWeight("bad", "F16", (2, 8), dummy_raw, 8, 20, device)


def test_gguf_quantized_matmul_tiled_tail_tiles(device, tmp_path):
    """Tiled Q4_0/Q8_0/F16 kernels handle partial M/N/K tiles and 4k+2 byte buffers."""
    rng = np.random.default_rng(99)
    M, N, K = 35, 70, 96  # >32 rows, >64 cols, 3 quant blocks -> tail tiles on both axes
    x_np = rng.normal(size=(M, K)).astype(np.float32)
    x_gpu = pahoe.asarray(x_np, device=device)
    for qtype in ("Q4_0", "Q8_0"):
        w_np = rng.normal(scale=0.02, size=(N, K)).astype(np.float32)
        path = tmp_path / f"tail_{qtype}.gguf"
        pahoe_gguf.save_gguf(path, {"w": w_np}, tensor_types={"w": qtype})
        reader = GGUFReader(path)
        weight = reader.load_quantized("w", device=device)
        dense = reader.load_tensor("w", device=device).to_numpy()
        got = quantized_matmul(x_gpu, weight).to_numpy()
        np.testing.assert_allclose(got, x_np @ dense.T, rtol=2e-4, atol=2e-4)

    # F16 non-tile-aligned M, N, K (and odd N*K -> n_bytes % 4 == 2).
    for M16, N16, K16 in ((35, 70, 37), (3, 3, 1)):
        x16_np = rng.normal(size=(M16, K16)).astype(np.float32)
        w16_np = rng.normal(scale=0.1, size=(N16, K16)).astype(np.float16)
        path = tmp_path / f"tail_f16_{M16}x{N16}x{K16}.gguf"
        pahoe_gguf.save_gguf(path, {"w": w16_np}, tensor_types={"w": "F16"})
        reader = GGUFReader(path)
        weight = reader.load_quantized("w", device=device)
        dense = reader.load_tensor("w", device=device).to_numpy()
        got = quantized_matmul(pahoe.asarray(x16_np, device=device), weight).to_numpy()
        np.testing.assert_allclose(got, x16_np @ dense.T, rtol=2e-4, atol=2e-4)


def _llama_f32_tensors(model: MiniLlama) -> dict[str, np.ndarray]:
    """Convert MiniLlama dense params into GGUF logical (out, in) tensor names (H == KV_H)."""
    tensors: dict[str, np.ndarray] = {
        "token_embd.weight": model.params["tok_emb"].to_numpy(),
        "output_norm.weight": model.params["rms_f"].to_numpy(),
        "output.weight": model.params["lm_head"].to_numpy().T,
    }
    for i in range(model.config.n_layers):
        p = f"blk.{i}"
        tensors[f"{p}.attn_norm.weight"] = model.params[f"l{i}.rms1"].to_numpy()
        tensors[f"{p}.ffn_norm.weight"] = model.params[f"l{i}.rms2"].to_numpy()
        for gguf_suffix, pname in (
            ("attn_q", "wq"),
            ("attn_k", "wk"),
            ("attn_v", "wv"),
            ("attn_output", "wo"),
            ("ffn_gate", "w_gate"),
            ("ffn_up", "w_up"),
            ("ffn_down", "w_down"),
        ):
            tensors[f"{p}.{gguf_suffix}.weight"] = np.ascontiguousarray(model.params[f"l{i}.{pname}"].to_numpy().T)
    return tensors


def _llama_metadata(cfg: MiniLlamaConfig, tokens: list[str]) -> dict:
    return {
        "general.architecture": "llama",
        "general.name": "synthetic-mini-llama",
        "llama.embedding_length": cfg.d_model,
        "llama.block_count": cfg.n_layers,
        "llama.attention.head_count": cfg.n_heads,
        "llama.attention.head_count_kv": cfg.n_heads,
        "llama.feed_forward_length": cfg.d_ff,
        "llama.context_length": cfg.seq_len,
        "llama.attention.layer_norm_rms_epsilon": cfg.rms_eps,
        "llama.rope.freq_base": cfg.rope_base,
        "llama.vocab_size": cfg.vocab_size,
        "tokenizer.ggml.tokens": tokens,
    }


def test_mini_llama_from_gguf_f32_and_tied_output(device, tmp_path):
    chars = list("abcdefgh")
    tok = CharTokenizer(chars)
    cfg = MiniLlamaConfig(vocab_size=8, d_model=16, n_heads=2, n_layers=1, d_ff=24, seq_len=6)
    model = MiniLlama(cfg, tok, seed=3, device=device)
    tensors = _llama_f32_tensors(model)
    meta = _llama_metadata(cfg, chars)

    path = pahoe_gguf.save_gguf(tmp_path / "llama_f32.gguf", tensors, metadata=meta)
    loaded = MiniLlama.from_gguf(path, device=device)
    assert loaded.config.d_model == cfg.d_model
    assert loaded.config.seq_len == cfg.seq_len
    assert loaded.tokenizer.decode([0, 1, 2]) == "abc"
    assert not any(isinstance(p, GGUFWeight) for p in loaded.params.values())
    assert loaded.num_parameters == model.num_parameters
    loaded_deq = MiniLlama.from_gguf(path, device=device, dequantize=True)
    assert not any(isinstance(p, GGUFWeight) for p in loaded_deq.params.values())

    tokens = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int32)
    ref_logits, _ = model.forward(tokens)
    got_logits, _ = loaded.forward(tokens)
    np.testing.assert_allclose(got_logits.to_numpy(), ref_logits.to_numpy(), rtol=1e-5, atol=1e-5)

    # Tied embeddings: omit output.weight; lm_head is embed^T.
    tied_tensors = {k: v for k, v in tensors.items() if k != "output.weight"}
    tied_path = pahoe_gguf.save_gguf(tmp_path / "llama_tied.gguf", tied_tensors, metadata=meta)
    tied = MiniLlama.from_gguf(tied_path, device=device)
    np.testing.assert_array_equal(
        tied.params["lm_head"].to_numpy(),
        np.ascontiguousarray(model.params["tok_emb"].to_numpy().T),
    )
    tied_ref = MiniLlama._blank(cfg, tok, device=device)
    for name, param in model.params.items():
        if name != "lm_head":
            tied_ref.params[name] = param
    tied_ref.params["lm_head"] = tied.params["lm_head"]
    tied_ref_logits, _ = tied_ref.forward(tokens)
    tied_logits, _ = tied.forward(tokens)
    np.testing.assert_allclose(tied_logits.to_numpy(), tied_ref_logits.to_numpy(), rtol=1e-5, atol=1e-5)


def test_mini_llama_from_gguf_mixed_quantized_gqa_and_dequantize(device, tmp_path):
    chars = list("abcdefghijklmnop")
    tok = CharTokenizer(chars)
    V, D, H, KV, F, L, T = 16, 32, 2, 1, 64, 2, 8
    cfg = MiniLlamaConfig(vocab_size=V, d_model=D, n_heads=H, n_layers=L, d_ff=F, seq_len=T)
    base = MiniLlama(cfg, tok, seed=11, device=device)
    HD = D // H

    tensors: dict[str, np.ndarray] = {
        "token_embd.weight": base.params["tok_emb"].to_numpy(),
        "output_norm.weight": base.params["rms_f"].to_numpy(),
        "output.weight": base.params["lm_head"].to_numpy().T,
    }
    types: dict[str, str] = {
        "token_embd.weight": "Q8_0",
        "output_norm.weight": "F32",
        "output.weight": "Q8_0",
    }
    layer_types = [
        {"wq": "Q4_0", "wk": "Q4_0", "wv": "F16", "wo": "Q8_0", "w_gate": "Q4_0", "w_up": "F16", "w_down": "Q8_0"},
        {"wq": "F16", "wk": "F16", "wv": "Q4_0", "wo": "Q4_0", "w_gate": "Q8_0", "w_up": "Q8_0", "w_down": "F16"},
    ]
    for i in range(L):
        p = f"blk.{i}"
        tensors[f"{p}.attn_norm.weight"] = base.params[f"l{i}.rms1"].to_numpy()
        tensors[f"{p}.ffn_norm.weight"] = base.params[f"l{i}.rms2"].to_numpy()
        types[f"{p}.attn_norm.weight"] = "F32"
        types[f"{p}.ffn_norm.weight"] = "F32"
        tensors[f"{p}.attn_q.weight"] = base.params[f"l{i}.wq"].to_numpy().T
        tensors[f"{p}.attn_k.weight"] = base.params[f"l{i}.wk"].to_numpy().T[:HD, :]
        tensors[f"{p}.attn_v.weight"] = base.params[f"l{i}.wv"].to_numpy().T[:HD, :]
        tensors[f"{p}.attn_output.weight"] = base.params[f"l{i}.wo"].to_numpy().T
        tensors[f"{p}.ffn_gate.weight"] = base.params[f"l{i}.w_gate"].to_numpy().T
        tensors[f"{p}.ffn_up.weight"] = base.params[f"l{i}.w_up"].to_numpy().T
        tensors[f"{p}.ffn_down.weight"] = base.params[f"l{i}.w_down"].to_numpy().T
        for gguf_suffix, pname in (
            ("attn_q", "wq"),
            ("attn_k", "wk"),
            ("attn_v", "wv"),
            ("attn_output", "wo"),
            ("ffn_gate", "w_gate"),
            ("ffn_up", "w_up"),
            ("ffn_down", "w_down"),
        ):
            types[f"{p}.{gguf_suffix}.weight"] = layer_types[i][pname]

    meta = {
        "general.architecture": "llama",
        "general.name": "synthetic-quantized-gqa",
        "llama.embedding_length": D,
        "llama.block_count": L,
        "llama.attention.head_count": H,
        "llama.attention.head_count_kv": KV,
        "llama.feed_forward_length": F,
        "llama.context_length": 16,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": 10000.0,
        "tokenizer.ggml.tokens": chars,
    }
    path = pahoe_gguf.save_gguf(tmp_path / "mini_quant.gguf", tensors, metadata=meta, tensor_types=types)
    reader = GGUFReader(path)
    model = MiniLlama.from_gguf(path, device=device, seq_len=T)
    assert model.config.seq_len == T
    assert model.tokenizer.decode([0, 1, 2]) == "abc"
    wrappers = {name for name, p in model.params.items() if isinstance(p, GGUFWeight)}
    assert {"l0.wq", "l0.wv", "l1.wq", "lm_head"} <= wrappers
    assert "tok_emb" not in wrappers and "rms_f" not in wrappers
    # GQA expansion happened on the packed wrapper: 1 KV head -> 2 heads = D output rows.
    assert model.params["l0.wk"].shape == (D, D)

    # Build a dense reference from the GGUF-dequantized tensors to verify layout/orientation/GQA.
    def _dense_ref() -> MiniLlama:
        ref = MiniLlama._blank(cfg, tok, device=device)
        ref.params["tok_emb"] = reader.load_tensor("token_embd.weight", device=device)
        ref.params["rms_f"] = reader.load_tensor("output_norm.weight", device=device)
        ref.params["lm_head"] = pahoe.asarray(
            np.ascontiguousarray(reader.load_tensor("output.weight", device=device).to_numpy().T),
            device=device,
        )
        for i in range(L):
            p, pre = f"blk.{i}", f"l{i}"
            ref.params[f"{pre}.rms1"] = reader.load_tensor(f"{p}.attn_norm.weight", device=device)
            ref.params[f"{pre}.rms2"] = reader.load_tensor(f"{p}.ffn_norm.weight", device=device)
            for gguf_suffix, pname, is_kv in (
                ("attn_q", "wq", False),
                ("attn_k", "wk", True),
                ("attn_v", "wv", True),
                ("attn_output", "wo", False),
                ("ffn_gate", "w_gate", False),
                ("ffn_up", "w_up", False),
                ("ffn_down", "w_down", False),
            ):
                arr = reader.load_tensor(f"{p}.{gguf_suffix}.weight", device=device).to_numpy()
                if is_kv:
                    arr = np.repeat(arr.reshape(KV, HD, D), H // KV, axis=0).reshape(H * HD, D)
                ref.params[f"{pre}.{pname}"] = pahoe.asarray(np.ascontiguousarray(arr.T), device=device)
        return ref

    dense_ref = _dense_ref()
    tokens = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
    got_logits, _ = model.forward(tokens)
    ref_logits, _ = dense_ref.forward(tokens)
    assert np.isfinite(got_logits.to_numpy()).all()
    np.testing.assert_allclose(got_logits.to_numpy(), ref_logits.to_numpy(), rtol=2e-4, atol=2e-4)

    # GQA packed wrapper dequantizes to the expanded dense weight.
    np.testing.assert_allclose(
        model.params["l0.wk"].dequantize().to_numpy(),
        dense_ref.params["l0.wk"].to_numpy().T,
        rtol=1e-6,
        atol=1e-6,
    )

    # Sampling works while weights stay packed.
    sample = model.generate("abc", max_new_tokens=5, temperature=0.7, top_k=4, seed=1)
    assert sample.startswith("abc") and len(sample) == 8

    # Dense-only operations are guarded with an actionable error.
    with pytest.raises(RuntimeError, match="dequantize"):
        model.forward_backward(tokens, tokens)
    with pytest.raises(RuntimeError, match="dequantize"):
        model.train("abcdefgh", steps=1, batch_size=1)
    with pytest.raises(RuntimeError, match="dequantize"):
        model.save_safetensors(tmp_path / "blocked.safetensors")
    with pytest.raises(RuntimeError, match="dequantize"):
        model.save_checkpoint(tmp_path / "blocked.npz")

    # dequantize() materializes float32 params; forward matches and training/saving resume.
    model.dequantize()
    assert not any(isinstance(p, GGUFWeight) for p in model.params.values())
    for name, ref_param in dense_ref.params.items():
        np.testing.assert_array_equal(model.params[name].to_numpy(), ref_param.to_numpy())
    deq_logits, _ = model.forward(tokens)
    np.testing.assert_allclose(deq_logits.to_numpy(), ref_logits.to_numpy(), rtol=1e-5, atol=1e-5)
    loss = model.forward_backward(tokens, tokens)
    assert np.isfinite(loss)
    model.step_adamw(lr=1e-4)
    saved = model.save_safetensors(tmp_path / "mini.safetensors")
    assert saved.exists()
    reloaded = MiniLlama.load_safetensors(saved, device=device)
    assert reloaded.config.vocab_size == cfg.vocab_size
    assert reloaded.config.d_model == cfg.d_model
    assert reloaded.config.n_layers == cfg.n_layers
    assert reloaded.config.rms_eps == pytest.approx(cfg.rms_eps, rel=1e-6)
    assert reloaded.tokenizer.decode([0, 1, 2]) == "abc"


def test_mini_llama_save_gguf_roundtrip(device, tmp_path):
    chars = list("abcdefgh")
    tok = CharTokenizer(chars)
    cfg = MiniLlamaConfig(vocab_size=8, d_model=32, n_heads=2, n_layers=1, d_ff=64, seq_len=6)
    model = MiniLlama(cfg, tok, seed=5, device=device)
    tensor_types = {
        "token_embd.weight": "Q8_0",
        "output.weight": "Q8_0",
        "blk.0.attn_q.weight": "Q4_0",
        "blk.0.attn_v.weight": "F16",
        "blk.0.ffn_down.weight": "Q8_0",
    }
    path = model.save_gguf(tmp_path / "saved.gguf", tensor_types=tensor_types)
    reader = GGUFReader(path)
    assert reader.metadata["general.architecture"] == "llama"
    assert reader.metadata["tokenizer.ggml.tokens"] == chars
    assert reader.metadata["llama.attention.head_count"] == 2
    assert reader.tensor_info("token_embd.weight").type_name == "Q8_0"
    assert reader.tensor_info("blk.0.attn_q.weight").type_name == "Q4_0"
    assert reader.tensor_info("blk.0.attn_norm.weight").type_name == "F32"
    assert reader.tensor_info("blk.0.attn_k.weight").shape == (32, 32)

    loaded = MiniLlama.from_gguf(path, device=device)
    wrappers = {name for name, p in loaded.params.items() if isinstance(p, GGUFWeight)}
    assert wrappers == {"lm_head", "l0.wq", "l0.wv", "l0.w_down"}
    tokens = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int32)
    packed_logits, _ = loaded.forward(tokens)
    assert packed_logits.shape == (6, 8) and np.isfinite(packed_logits.to_numpy()).all()
    loaded.dequantize()
    dense_logits, _ = loaded.forward(tokens)
    np.testing.assert_allclose(packed_logits.to_numpy(), dense_logits.to_numpy(), rtol=1e-5, atol=1e-5)
    with pytest.raises(RuntimeError, match="dequantize"):
        MiniLlama.from_gguf(path, device=device).save_gguf(tmp_path / "blocked.gguf")

    # Default tensor types are F32 and preserve dense logits exactly.
    f32_path = model.save_gguf(tmp_path / "dense.gguf")
    assert GGUFReader(f32_path).tensor_info("blk.0.attn_q.weight").type_name == "F32"
    dense_loaded = MiniLlama.from_gguf(f32_path, device=device)
    assert not any(isinstance(p, GGUFWeight) for p in dense_loaded.params.values())
    ref_logits, _ = model.forward(tokens)
    roundtrip_logits, _ = dense_loaded.forward(tokens)
    np.testing.assert_allclose(roundtrip_logits.to_numpy(), ref_logits.to_numpy(), rtol=1e-5, atol=1e-5)


def test_gguf_parser_and_loader_error_cases(device, tmp_path):
    with pytest.raises(FileNotFoundError):
        GGUFReader(tmp_path / "missing.gguf")

    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 20)
    with pytest.raises(ValueError, match="magic"):
        GGUFReader(bad_magic)

    bad_version = tmp_path / "bad_version.gguf"
    _write_raw_gguf(bad_version, version=1)
    with pytest.raises(ValueError, match="version"):
        GGUFReader(bad_version)

    # Unsupported tensor type Q4_K (id 12) fails loudly at header parse time.
    bad_type = tmp_path / "bad_type.gguf"
    tensor_entry = (
        _raw_string("t")
        + struct.pack("<I", 1)
        + struct.pack("<Q", 32)
        + struct.pack("<I", 12)
        + struct.pack("<Q", 0)
    )
    _write_raw_gguf(bad_type, tensor_entries=tensor_entry, tensor_count=1)
    with pytest.raises(ValueError, match="Unsupported GGUF tensor type Q4_K"):
        GGUFReader(bad_type)

    # Duplicate metadata keys and duplicate tensor names are rejected.
    kv = _raw_string("dup") + struct.pack("<I", 4) + struct.pack("<I", 1)
    dup_meta = tmp_path / "dup_meta.gguf"
    _write_raw_gguf(dup_meta, kv_entries=kv + kv, kv_count=2)
    with pytest.raises(ValueError, match="Duplicate GGUF metadata key"):
        GGUFReader(dup_meta)

    tensor_entry = (
        _raw_string("same")
        + struct.pack("<I", 1)
        + struct.pack("<Q", 4)
        + struct.pack("<I", 0)
        + struct.pack("<Q", 0)
    )
    dup_tensor = tmp_path / "dup_tensor.gguf"
    _write_raw_gguf(dup_tensor, tensor_entries=tensor_entry + tensor_entry, tensor_count=2)
    with pytest.raises(ValueError, match="Duplicate GGUF tensor name"):
        GGUFReader(dup_tensor)

    # Invalid alignment metadata is rejected.
    align_kv = _raw_string("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 3)
    bad_align = tmp_path / "bad_align.gguf"
    _write_raw_gguf(bad_align, kv_entries=align_kv, kv_count=1)
    with pytest.raises(ValueError, match="general.alignment"):
        GGUFReader(bad_align)

    # Tensor data extending past EOF is caught.
    valid = pahoe_gguf.save_gguf(tmp_path / "trunc.gguf", {"x": np.arange(8, dtype=np.float32)})
    raw = valid.read_bytes()
    valid.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="exceeds|Truncated"):
        GGUFReader(valid)

    # Unknown metadata value type is rejected.
    unknown_kv = _raw_string("weird") + struct.pack("<I", 99)
    unknown = tmp_path / "unknown_type.gguf"
    _write_raw_gguf(unknown, kv_entries=unknown_kv, kv_count=1)
    with pytest.raises(ValueError, match="Unknown GGUF metadata type"):
        GGUFReader(unknown)

    # MiniLlama.from_gguf: unsupported architecture, missing metadata, extra tensors, bad rank.
    wrong_arch = pahoe_gguf.save_gguf(tmp_path / "qwen.gguf", {}, metadata={"general.architecture": "qwen2"})
    with pytest.raises(ValueError, match="Unsupported GGUF architecture"):
        MiniLlama.from_gguf(wrong_arch, device=device)

    missing_meta = pahoe_gguf.save_gguf(tmp_path / "no_keys.gguf", {}, metadata={"general.architecture": "llama"})
    with pytest.raises(ValueError, match="missing required llama keys"):
        MiniLlama.from_gguf(missing_meta, device=device)

    # Minimal valid dense llama file with one extra unsupported tensor.
    chars = list("abcd")
    tok = CharTokenizer(chars)
    cfg = MiniLlamaConfig(vocab_size=4, d_model=8, n_heads=2, n_layers=1, d_ff=16, seq_len=4)
    model = MiniLlama(cfg, tok, seed=1, device=device)
    tensors = _llama_f32_tensors(model)
    meta = _llama_metadata(cfg, chars)
    extra_path = pahoe_gguf.save_gguf(
        tmp_path / "extra.gguf",
        {**tensors, "rope_freqs.weight": np.ones(4, dtype=np.float32)},
        metadata=meta,
    )
    with pytest.raises(ValueError, match="Unsupported GGUF tensors"):
        MiniLlama.from_gguf(extra_path, device=device)

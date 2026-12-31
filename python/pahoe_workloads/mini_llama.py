"""Reference pure-Slang Mini-Llama test workload on Vulkan (not a production runtime).

This compact transformer exists as an end-to-end test/demo for Vulkan training kernels,
autodiff-style forward/backward passes, checkpoint I/O, and GGUF/Safetensors format
loading. For production Llama training or inference, use PyTorch/Transformers,
llama.cpp, or ExecuTorch instead; pahoehoe stays a zero-dependency compute bridge.
Every forward pass, backward pass, and AdamW update runs on Vulkan via Slang
(`shaders/nn/mini_llama.slang` + `pahoe.Array` tiled GEMM). Vulkan + Slang only; no PyTorch required.
"""

from __future__ import annotations

import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from pahoe.array import Array, asarray, default_device, permute_dims, zeros
from pahoe.cache import shader_path
from pahoe.runtime import Device

from .gguf import GGUFReader, GGUFWeight, quantized_matmul, save_gguf
from .safetensors import load_safetensors, read_safetensors_metadata, save_safetensors

_LLAMA_SHADER = "nn/mini_llama.slang"


def _grid1d(n: int, block: int = 256) -> Tuple[int, int, int]:
    return (max(1, (n + block - 1) // block), 1, 1)


def _push(
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    f0: float = 0.0,
    f1: float = 0.0,
    f2: float = 0.0,
    f3: float = 0.0,
) -> bytes:
    return struct.pack("<IIIIffff", int(p0), int(p1), int(p2), int(p3), float(f0), float(f1), float(f2), float(f3))


# ---------------------------------------------------------------------------
# Built-in compact corpora (recognizable structure, fast convergence on Deck)
# ---------------------------------------------------------------------------

BUILTIN_CORPORA: Dict[str, str] = {
    "Shakespeare Sonnets": (
        "From fairest creatures we desire increase,\n"
        "That thereby beauty's rose might never die,\n"
        "But as the riper should by time decease,\n"
        "His tender heir might bear his memory:\n"
        "But thou, contracted to thine own bright eyes,\n"
        "Feed'st thy light's flame with self-substantial fuel,\n"
        "Making a famine where abundance lies,\n"
        "Thyself thy foe, to thy sweet self too cruel.\n\n"
        "Shall I compare thee to a summer's day?\n"
        "Thou art more lovely and more temperate:\n"
        "Rough winds do shake the darling buds of May,\n"
        "And summer's lease hath all too short a date:\n"
        "Sometime too hot the eye of heaven shines,\n"
        "And often is his gold complexion dimm'd;\n"
        "And every fair from fair sometime declines,\n"
        "By chance, or nature's changing course untrimm'd;\n"
        "But thy eternal summer shall not fade,\n"
        "Nor lose possession of that fair thou ow'st,\n"
        "Nor shall Death brag thou wander'st in his shade,\n"
        "When in eternal lines to time thou grow'st:\n"
        "So long as men can breathe, or eyes can see,\n"
        "So long lives this, and this gives life to thee.\n\n"
        "When in disgrace with fortune and men's eyes,\n"
        "I all alone beweep my outcast state,\n"
        "And trouble deaf heaven with my bootless cries,\n"
        "And look upon myself, and curse my fate,\n"
        "Wishing me like to one more rich in hope,\n"
        "Featur'd like him, like him with friends possess'd,\n"
        "Desiring this man's art, and that man's scope,\n"
        "With what I most enjoy contented least;\n"
        "Yet in these thoughts myself almost despising,\n"
        "Haply I think on thee, and then my state,\n"
        "Like to the lark at break of day arising\n"
        "From sullen earth, sings hymns at heaven's gate;\n"
        "For thy sweet love remember'd such wealth brings\n"
        "That then I scorn to change my state with kings.\n\n"
        "Let me not to the marriage of true minds\n"
        "Admit impediments. Love is not love\n"
        "Which alters when it alteration finds,\n"
        "Or bends with the remover to remove:\n"
        "O, no! it is an ever-fixed mark,\n"
        "That looks on tempests and is never shaken;\n"
        "It is the star to every wandering bark,\n"
        "Whose worth's unknown, although his height be taken.\n"
        "Love's not Time's fool, though rosy lips and cheeks\n"
        "Within his bending sickle's compass come;\n"
        "Love alters not with his brief hours and weeks,\n"
        "But bears it out even to the edge of doom.\n"
        "If this be error and upon me prov'd,\n"
        "I never writ, nor no man ever lov'd.\n\n"
    )
    * 4,
    "Volcano & Vulkan Lore": (
        "Pahoehoe is smooth, ropy basaltic lava that flows swiftly across volcanic plains.\n"
        "When magma rises beneath Kilauea, low viscosity lets glowing rivers weave gentle coils.\n"
        "In Vulkan compute, clean Slang kernels flow like pahoehoe across every GPU vendor.\n"
        "Typed buffers, rotary embeddings, and differentiable SwiGLU layers train without CUDA.\n"
        "Each threadgroup reduces rows in shared memory, portable across wave64 and wave8.\n"
        "Arrow columns carry validity bitmaps and extension metadata without silent casts.\n"
        "Plain-Python surface apps turn GPU shaders and data pipelines into live Vulkan streams.\n"
        "From steam vents on the Big Island to SPIR-V pipelines on the Steam Deck, smooth flow wins.\n\n"
    )
    * 10,
    "Slang & Python Code": (
        "def rmsnorm(x, gamma, eps=1e-5):\n"
        "    inv = rsqrt(mean(x * x) + eps)\n"
        "    return x * inv * gamma\n\n"
        "[Differentiable]\n"
        "float swiglu(float g, float u) {\n"
        "    float s = 1.0f / (1.0f + exp(-g));\n"
        "    return (g * s) * u;\n"
        "}\n\n"
        "def attention(q, k, v):\n"
        "    scores = matmul(q, k.T) * inv_sqrt_d\n"
        "    probs = causal_softmax(scores)\n"
        "    return matmul(probs, v)\n\n"
    )
    * 12,
}


# ---------------------------------------------------------------------------
# Tokenizer & Config
# ---------------------------------------------------------------------------

class CharTokenizer:
    """Deterministic character-level tokenizer."""

    def __init__(self, chars: List[str]):
        self.itos: List[str] = list(chars)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        if not chars:
            raise ValueError("Cannot build tokenizer from empty text")
        return cls(chars)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[ch] for ch in text if ch in self.stoi], dtype=np.int32)

    def decode(self, ids: Any) -> str:
        return "".join(self.itos[int(i)] for i in ids if 0 <= int(i) < len(self.itos))

    def to_dict(self) -> Dict[str, Any]:
        return {"chars": self.itos}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CharTokenizer":
        return cls(d["chars"])


class GGUFTokenizer(CharTokenizer):
    """Minimal token-list tokenizer for GGUF checkpoints (greedy longest-match encode)."""

    def __init__(self, tokens: List[str]):
        super().__init__([str(t) for t in tokens])
        self._max_token_len = max((len(t) for t in self.itos if t), default=0)

    def encode(self, text: str) -> np.ndarray:
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for j in range(min(n, i + self._max_token_len), i, -1):
                tok = text[i:j]
                if tok and tok in self.stoi:
                    ids.append(self.stoi[tok])
                    i = j
                    matched = True
                    break
            if not matched:
                i += 1
        return np.array(ids, dtype=np.int32)


@dataclass
class MiniLlamaConfig:
    vocab_size: int
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    seq_len: int = 64
    rope_base: float = 10000.0
    rms_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim (d_model // n_heads) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class TrainResult:
    losses: List[float]
    elapsed_s: float
    tokens_per_sec: float
    step_count: int

    @property
    def final_loss(self) -> float:
        return self.losses[-1] if self.losses else float("nan")


# ---------------------------------------------------------------------------
# Mini-Llama GPU Model
# ---------------------------------------------------------------------------

class MiniLlama:
    """Trainable Llama-style Transformer running 100% on Vulkan via Slang."""

    def __init__(
        self,
        config: MiniLlamaConfig,
        tokenizer: CharTokenizer,
        *,
        seed: int = 42,
        device: Optional[Device] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.device = device or default_device()
        self.step_num = 0
        self.loss_history: List[float] = []

        rng = np.random.default_rng(int(seed))
        D = config.d_model
        F = config.d_ff
        V = config.vocab_size
        scale = 0.06
        proj_scale = scale / math.sqrt(2.0 * config.n_layers)

        def _p(shape: Tuple[int, ...], s: float = scale) -> Array:
            return asarray(rng.normal(0.0, s, size=shape).astype(np.float32), device=self.device)

        def _ones(shape: Tuple[int, ...]) -> Array:
            return asarray(np.ones(shape, dtype=np.float32), device=self.device)

        self.params: Dict[str, Any] = {
            "tok_emb": _p((V, D), 0.08),
            "rms_f": _ones((D,)),
            "lm_head": _p((D, V), scale),
        }
        for i in range(config.n_layers):
            self.params[f"l{i}.rms1"] = _ones((D,))
            self.params[f"l{i}.wq"] = _p((D, D), scale)
            self.params[f"l{i}.wk"] = _p((D, D), scale)
            self.params[f"l{i}.wv"] = _p((D, D), scale)
            self.params[f"l{i}.wo"] = _p((D, D), proj_scale)
            self.params[f"l{i}.rms2"] = _ones((D,))
            self.params[f"l{i}.w_gate"] = _p((D, F), scale)
            self.params[f"l{i}.w_up"] = _p((D, F), scale)
            self.params[f"l{i}.w_down"] = _p((F, D), proj_scale)

        self.opt_m: Dict[str, Array] = {k: zeros(v.shape, device=self.device) for k, v in self.params.items()}
        self.opt_v: Dict[str, Array] = {k: zeros(v.shape, device=self.device) for k, v in self.params.items()}
        self._grads: Dict[str, Array] = {}

    @classmethod
    def _blank(
        cls,
        config: MiniLlamaConfig,
        tokenizer: CharTokenizer,
        *,
        device: Optional[Device] = None,
    ) -> "MiniLlama":
        """Create a model shell without allocating random weights/optimizer state."""
        obj = cls.__new__(cls)
        obj.config = config
        obj.tokenizer = tokenizer
        obj.device = device or default_device()
        obj.step_num = 0
        obj.loss_history = []
        obj.params = {}
        obj.opt_m = {}
        obj.opt_v = {}
        obj._grads = {}
        return obj

    def _has_quantized(self) -> bool:
        return any(isinstance(p, GGUFWeight) for p in self.params.values())

    def _require_dense_params(self, action: str) -> None:
        if self._has_quantized():
            raise RuntimeError(
                f"{action} requires dense float32 weights; call MiniLlama.dequantize() "
                "after loading a quantized GGUF model"
            )

    def _ensure_optimizer_state(self) -> None:
        for name, param in self.params.items():
            if not isinstance(param, Array):
                raise RuntimeError(f"Parameter {name!r} is quantized; call MiniLlama.dequantize() first")
            if name not in self.opt_m:
                self.opt_m[name] = zeros(param.shape, device=self.device)
            if name not in self.opt_v:
                self.opt_v[name] = zeros(param.shape, device=self.device)

    def _linear(self, x: Array, weight: Any) -> Array:
        # GGUFWeight stores logical (out, in) and computes x @ W.T via fused Slang dequant+matmul.
        if isinstance(weight, GGUFWeight):
            return quantized_matmul(x, weight)
        return x @ weight

    @property
    def num_parameters(self) -> int:
        return sum(p.size for p in self.params.values())

    # ---- Low-level Slang kernel helpers ----

    def _k(self, entry: str, num_buffers: int) -> Any:
        return self.device.cached_kernel(
            shader_path(_LLAMA_SHADER), entry=entry, num_buffers=num_buffers, push_bytes=32
        )

    def _embed_fwd(self, tok_buf: Array, emb_w: Array, n_tok: int, D: int) -> Array:
        tok_buf = tok_buf.contiguous()
        emb_w = emb_w.contiguous()
        out = zeros((n_tok, D), device=self.device)
        self._k("embed_fwd", 3).dispatch([tok_buf.buffer, emb_w.buffer, out.buffer], _grid1d(n_tok * D), push=_push(n_tok, D))
        return out

    def _embed_bwd(self, tok_buf: Array, grad_out: Array, n_tok: int, D: int, V: int) -> Array:
        tok_buf = tok_buf.contiguous()
        grad_out = grad_out.contiguous()
        grad_w = zeros((V, D), device=self.device)
        self._k("embed_bwd", 3).dispatch(
            [tok_buf.buffer, grad_out.buffer, grad_w.buffer], _grid1d(V * D), push=_push(n_tok, D, V)
        )
        return grad_w

    def _rmsnorm_fwd(self, x: Array, gamma: Array) -> Tuple[Array, Array]:
        rows, D = x.shape
        x = x.contiguous()
        gamma = gamma.contiguous()
        out = zeros((rows, D), device=self.device)
        inv = zeros((rows,), device=self.device)
        self._k("rmsnorm_fwd", 4).dispatch(
            [x.buffer, gamma.buffer, out.buffer, inv.buffer], (rows, 1, 1), push=_push(rows, D, f0=self.config.rms_eps)
        )
        return out, inv

    def _rmsnorm_bwd(self, x: Array, gamma: Array, dy: Array, inv: Array) -> Tuple[Array, Array]:
        rows, D = x.shape
        x = x.contiguous()
        gamma = gamma.contiguous()
        dy = dy.contiguous()
        inv = inv.contiguous()
        dx = zeros((rows, D), device=self.device)
        dg = zeros((D,), device=self.device)
        self._k("rmsnorm_bwd_dx", 5).dispatch(
            [x.buffer, gamma.buffer, dy.buffer, inv.buffer, dx.buffer], (rows, 1, 1), push=_push(rows, D)
        )
        self._k("rmsnorm_bwd_dg", 4).dispatch(
            [x.buffer, dy.buffer, inv.buffer, dg.buffer], _grid1d(D), push=_push(rows, D)
        )
        return dx, dg

    def _rope(self, x: Array, B: int, H: int, T: int, HD: int, *, backward: bool = False) -> Array:
        x = x.contiguous()
        out = zeros(x.shape, device=self.device)
        total_pairs = B * H * T * (HD // 2)
        self._k("rope_apply", 2).dispatch(
            [x.buffer, out.buffer],
            _grid1d(total_pairs),
            push=_push(B * H, T, HD, 1 if backward else 0, f0=self.config.rope_base),
        )
        return out

    def _swiglu_fwd(self, g: Array, u: Array) -> Array:
        g = g.contiguous()
        u = u.contiguous()
        out = zeros(g.shape, device=self.device)
        self._k("swiglu_fwd", 3).dispatch([g.buffer, u.buffer, out.buffer], _grid1d(g.size), push=_push(g.size))
        return out

    def _swiglu_bwd(self, g: Array, u: Array, dy: Array) -> Tuple[Array, Array]:
        g = g.contiguous()
        u = u.contiguous()
        dy = dy.contiguous()
        dg = zeros(g.shape, device=self.device)
        du = zeros(u.shape, device=self.device)
        self._k("swiglu_bwd", 5).dispatch(
            [g.buffer, u.buffer, dy.buffer, dg.buffer, du.buffer], _grid1d(g.size), push=_push(g.size)
        )
        return dg, du

    def _causal_softmax_fwd(self, scores: Array, BH: int, T: int, scale: float) -> Array:
        scores = scores.contiguous()
        probs = zeros(scores.shape, device=self.device)
        self._k("causal_softmax_fwd", 2).dispatch(
            [scores.buffer, probs.buffer], (BH * T, 1, 1), push=_push(BH, T, f0=scale)
        )
        return probs

    def _causal_softmax_bwd(self, probs: Array, dprobs: Array, BH: int, T: int, scale: float) -> Array:
        probs = probs.contiguous()
        dprobs = dprobs.contiguous()
        dscores = zeros(probs.shape, device=self.device)
        self._k("causal_softmax_bwd", 3).dispatch(
            [probs.buffer, dprobs.buffer, dscores.buffer], (BH * T, 1, 1), push=_push(BH, T, f0=scale)
        )
        return dscores

    # ---- Forward pass (with optional activation cache for backward) ----

    def forward(self, tokens: np.ndarray, *, save_cache: bool = False) -> Tuple[Array, Optional[Dict[str, Any]]]:
        """Forward pass: `tokens` of shape `(B, T)` int32 -> logits `(B*T, V)` float32 on GPU."""
        if save_cache:
            self._require_dense_params("Forward with activation cache")
        B, T = tokens.shape
        N = B * T
        D = self.config.d_model
        H = self.config.n_heads
        HD = self.config.head_dim
        BH = B * H
        scale = 1.0 / math.sqrt(float(HD))

        tok_gpu = asarray(tokens.reshape(N).astype(np.int32), device=self.device)
        x = self._embed_fwd(tok_gpu, self.params["tok_emb"], N, D)

        layer_caches: List[Dict[str, Any]] = []
        for i in range(self.config.n_layers):
            # 1. Pre-RMSNorm + QKV projections
            x_norm1, inv1 = self._rmsnorm_fwd(x, self.params[f"l{i}.rms1"])
            q_flat = self._linear(x_norm1, self.params[f"l{i}.wq"])
            k_flat = self._linear(x_norm1, self.params[f"l{i}.wk"])
            v_flat = self._linear(x_norm1, self.params[f"l{i}.wv"])

            # Reshape [B, T, H, HD] -> [B, H, T, HD] -> [BH, T, HD]
            q_h = permute_dims(q_flat.reshape(B, T, H, HD), (0, 2, 1, 3)).reshape(BH, T, HD)
            k_h = permute_dims(k_flat.reshape(B, T, H, HD), (0, 2, 1, 3)).reshape(BH, T, HD)
            v_h = permute_dims(v_flat.reshape(B, T, H, HD), (0, 2, 1, 3)).reshape(BH, T, HD)

            # RoPE on Q and K
            q_r = self._rope(q_h, B, H, T, HD, backward=False)
            k_r = self._rope(k_h, B, H, T, HD, backward=False)

            # Batched causal attention: scores [BH, T, T] = q_r @ k_r^T
            scores = q_r @ permute_dims(k_r, (0, 2, 1))
            probs = self._causal_softmax_fwd(scores, BH, T, scale)
            attn_h = probs @ v_h  # [BH, T, HD]

            # Merge heads: [B, H, T, HD] -> [B, T, H, HD] -> [N, D]
            attn_cat = permute_dims(attn_h.reshape(B, H, T, HD), (0, 2, 1, 3)).reshape(N, D)
            attn_out = self._linear(attn_cat, self.params[f"l{i}.wo"])
            x1 = x + attn_out

            # 2. Pre-RMSNorm + SwiGLU MLP
            x_norm2, inv2 = self._rmsnorm_fwd(x1, self.params[f"l{i}.rms2"])
            gate = self._linear(x_norm2, self.params[f"l{i}.w_gate"])
            up = self._linear(x_norm2, self.params[f"l{i}.w_up"])
            sw = self._swiglu_fwd(gate, up)
            mlp_out = self._linear(sw, self.params[f"l{i}.w_down"])
            x_next = x1 + mlp_out

            if save_cache:
                layer_caches.append(
                    {
                        "x": x,
                        "x_norm1": x_norm1,
                        "inv1": inv1,
                        "q_r": q_r,
                        "k_r": k_r,
                        "v_h": v_h,
                        "probs": probs,
                        "attn_cat": attn_cat,
                        "x1": x1,
                        "x_norm2": x_norm2,
                        "inv2": inv2,
                        "gate": gate,
                        "up": up,
                        "sw": sw,
                    }
                )
            x = x_next

        x_final, inv_f = self._rmsnorm_fwd(x, self.params["rms_f"])
        logits = self._linear(x_final, self.params["lm_head"])

        cache = None
        if save_cache:
            cache = {
                "B": B,
                "T": T,
                "tok_gpu": tok_gpu,
                "layers": layer_caches,
                "x_pre_final": x,
                "x_final": x_final,
                "inv_f": inv_f,
            }
        return logits, cache

    # ---- Full GPU Forward + Backward ----

    def forward_backward(self, tokens: np.ndarray, targets: np.ndarray) -> float:
        """Compute cross-entropy loss and populate GPU gradients for every parameter."""
        self._require_dense_params("Training/backward")
        logits, cache = self.forward(tokens, save_cache=True)
        assert cache is not None
        B, T = cache["B"], cache["T"]
        N = B * T
        D = self.config.d_model
        H = self.config.n_heads
        HD = self.config.head_dim
        V = self.config.vocab_size
        BH = B * H
        scale = 1.0 / math.sqrt(float(HD))

        tgt_gpu = asarray(targets.reshape(N).astype(np.int32), device=self.device)
        losses = zeros((N,), device=self.device)
        dlogits = zeros((N, V), device=self.device)
        self._k("cross_entropy_fwd_bwd", 4).dispatch(
            [logits.contiguous().buffer, tgt_gpu.buffer, losses.buffer, dlogits.buffer], (N, 1, 1), push=_push(N, V)
        )

        grads: Dict[str, Array] = {}
        # LM head backward
        grads["lm_head"] = cache["x_final"].T @ dlogits
        dx_final = dlogits @ self.params["lm_head"].T
        dx, grads["rms_f"] = self._rmsnorm_bwd(
            cache["x_pre_final"], self.params["rms_f"], dx_final, cache["inv_f"]
        )

        # Backprop through Transformer blocks in reverse
        for i in range(self.config.n_layers - 1, -1, -1):
            lc = cache["layers"][i]

            # MLP backward: x_next = x1 + sw @ w_down
            grads[f"l{i}.w_down"] = lc["sw"].T @ dx
            dsw = dx @ self.params[f"l{i}.w_down"].T
            dgate, dup = self._swiglu_bwd(lc["gate"], lc["up"], dsw)
            grads[f"l{i}.w_gate"] = lc["x_norm2"].T @ dgate
            grads[f"l{i}.w_up"] = lc["x_norm2"].T @ dup
            dx_norm2 = (dgate @ self.params[f"l{i}.w_gate"].T) + (dup @ self.params[f"l{i}.w_up"].T)
            dx1_branch, grads[f"l{i}.rms2"] = self._rmsnorm_bwd(
                lc["x1"], self.params[f"l{i}.rms2"], dx_norm2, lc["inv2"]
            )
            dx1 = dx + dx1_branch

            # Attention backward: x1 = x + attn_cat @ wo
            grads[f"l{i}.wo"] = lc["attn_cat"].T @ dx1
            dattn_cat = dx1 @ self.params[f"l{i}.wo"].T
            dattn_h = permute_dims(dattn_cat.reshape(B, T, H, HD), (0, 2, 1, 3)).reshape(BH, T, HD)

            dprobs = dattn_h @ permute_dims(lc["v_h"], (0, 2, 1))  # [BH, T, T]
            dv_h = permute_dims(lc["probs"], (0, 2, 1)) @ dattn_h  # [BH, T, HD]
            dscores = self._causal_softmax_bwd(lc["probs"], dprobs, BH, T, scale)

            dq_r = dscores @ lc["k_r"]  # [BH, T, HD]
            dk_r = permute_dims(dscores, (0, 2, 1)) @ lc["q_r"]  # [BH, T, HD]

            dq_h = self._rope(dq_r, B, H, T, HD, backward=True)
            dk_h = self._rope(dk_r, B, H, T, HD, backward=True)

            dq_flat = permute_dims(dq_h.reshape(B, H, T, HD), (0, 2, 1, 3)).reshape(N, D)
            dk_flat = permute_dims(dk_h.reshape(B, H, T, HD), (0, 2, 1, 3)).reshape(N, D)
            dv_flat = permute_dims(dv_h.reshape(B, H, T, HD), (0, 2, 1, 3)).reshape(N, D)

            grads[f"l{i}.wq"] = lc["x_norm1"].T @ dq_flat
            grads[f"l{i}.wk"] = lc["x_norm1"].T @ dk_flat
            grads[f"l{i}.wv"] = lc["x_norm1"].T @ dv_flat

            dx_norm1 = (
                (dq_flat @ self.params[f"l{i}.wq"].T)
                + (dk_flat @ self.params[f"l{i}.wk"].T)
                + (dv_flat @ self.params[f"l{i}.wv"].T)
            )
            dx_branch, grads[f"l{i}.rms1"] = self._rmsnorm_bwd(
                lc["x"], self.params[f"l{i}.rms1"], dx_norm1, lc["inv1"]
            )
            dx = dx1 + dx_branch

        # Embedding backward
        grads["tok_emb"] = self._embed_bwd(cache["tok_gpu"], dx, N, D, V)
        self._grads = grads

        return float(np.mean(losses.to_numpy()))

    def step_adamw(
        self,
        lr: float = 3e-3,
        *,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        """Apply fused GPU AdamW update across all parameters."""
        self._require_dense_params("AdamW update")
        self._ensure_optimizer_state()
        self.step_num += 1
        bc1 = 1.0 - (beta1 ** self.step_num)
        bc2 = 1.0 - (beta2 ** self.step_num)
        aux = asarray(np.array([eps, bc1, bc2, 0.0], dtype=np.float32), device=self.device)
        kern = self._k("adamw_step", 5)
        for name, param in self.params.items():
            grad = self._grads[name].contiguous()
            # Do not decay 1D RMSNorm gain vectors
            wd = 0.0 if param.ndim < 2 else weight_decay
            kern.dispatch(
                [param.buffer, grad.buffer, self.opt_m[name].buffer, self.opt_v[name].buffer, aux.buffer],
                _grid1d(param.size),
                push=_push(param.size, f0=lr, f1=beta1, f2=beta2, f3=wd),
            )

    def train(
        self,
        text: str,
        *,
        steps: int = 200,
        batch_size: int = 16,
        lr: float = 3e-3,
        seed: int = 42,
        callback: Optional[Callable[[int, float], None]] = None,
    ) -> TrainResult:
        """Train Mini-Llama on `text` for `steps` optimizer steps with cosine LR decay."""
        self._require_dense_params("Training")
        data = self.tokenizer.encode(text)
        T = self.config.seq_len
        if len(data) <= T + 1:
            raise ValueError(f"Training text too short ({len(data)} tokens) for seq_len={T}")

        rng = np.random.default_rng(int(seed) + self.step_num)
        max_start = len(data) - T - 1
        losses: List[float] = []
        t0 = time.perf_counter()

        for s in range(int(steps)):
            starts = rng.integers(0, max_start, size=int(batch_size))
            x_batch = np.stack([data[i : i + T] for i in starts], axis=0)
            y_batch = np.stack([data[i + 1 : i + T + 1] for i in starts], axis=0)

            loss = self.forward_backward(x_batch, y_batch)
            # Cosine decay down to 15% of peak lr
            frac = s / max(int(steps) - 1, 1)
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            self.step_adamw(lr=cur_lr)

            losses.append(loss)
            self.loss_history.append(loss)
            if callback is not None:
                callback(s + 1, loss)

        elapsed = time.perf_counter() - t0
        total_tokens = int(steps) * int(batch_size) * T
        return TrainResult(
            losses=losses,
            elapsed_s=elapsed,
            tokens_per_sec=total_tokens / max(elapsed, 1e-6),
            step_count=self.step_num,
        )

    def generate(
        self,
        prompt: str = "",
        *,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: int = 20,
        seed: int = 42,
    ) -> str:
        """Autoregressively sample text on Vulkan GPU with temperature + top-k filtering."""
        rng = np.random.default_rng(int(seed))
        ids = self.tokenizer.encode(prompt).tolist() if prompt else []
        if not ids:
            ids = [0]

        T = self.config.seq_len
        for _ in range(int(max_new_tokens)):
            ctx = np.array([ids[-T:]], dtype=np.int32)
            logits_gpu, _ = self.forward(ctx, save_cache=False)
            last_logits = logits_gpu.to_numpy()[-1].astype(np.float64)

            temp = max(float(temperature), 1e-4)
            scaled = last_logits / temp
            if top_k > 0 and top_k < len(scaled):
                top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                mask = np.full_like(scaled, -1e30)
                mask[top_idx] = scaled[top_idx]
                scaled = mask

            scaled -= np.max(scaled)
            probs = np.exp(scaled)
            probs /= np.sum(probs)
            next_id = int(rng.choice(len(probs), p=probs))
            ids.append(next_id)

        return self.tokenizer.decode(ids)

    def dequantize(self) -> "MiniLlama":
        """Materialize any packed GGUF weights as dense float32 Arrays (enables training/saving)."""
        for name, param in list(self.params.items()):
            if isinstance(param, GGUFWeight):
                # GGUFWeight logical layout is (out, in); MiniLlama params use transposed (in, out).
                dense = np.ascontiguousarray(param.dequantize().to_numpy().T)
                self.params[name] = asarray(dense, device=self.device)
        return self

    # ---- Checkpoint Save / Load ----

    def save_checkpoint(self, path: str | Path) -> Path:
        self._require_dense_params("Saving a numpy checkpoint")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "__meta__": np.array(
                [
                    json.dumps(
                        {
                            "config": asdict(self.config),
                            "tokenizer": self.tokenizer.to_dict(),
                            "step_num": self.step_num,
                            "loss_history": self.loss_history,
                        }
                    )
                ]
            )
        }
        for k, v in self.params.items():
            payload[f"p::{k}"] = v.to_numpy()
        np.savez(p, **payload)
        return p

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, device: Optional[Device] = None) -> "MiniLlama":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["__meta__"][0]))
        cfg = MiniLlamaConfig(**meta["config"])
        tok = CharTokenizer.from_dict(meta["tokenizer"])
        model = cls(cfg, tok, device=device)
        model.step_num = int(meta.get("step_num", 0))
        model.loss_history = [float(x) for x in meta.get("loss_history", [])]
        for k in list(model.params.keys()):
            model.params[k] = asarray(z[f"p::{k}"].astype(np.float32), device=model.device)
        return model

    def save_safetensors(self, path: str | Path) -> Path:
        """Save model weights, config, and tokenizer as a pickle-free `.safetensors` file."""
        self._require_dense_params("Saving safetensors")
        meta = {
            "format": "pahoehoe.mini_llama",
            "config_json": json.dumps(asdict(self.config)),
            "tokenizer_json": json.dumps(self.tokenizer.to_dict()),
            "step_num": str(self.step_num),
            "loss_history_json": json.dumps(self.loss_history),
        }
        return save_safetensors(self.params, path, metadata=meta)

    def save_gguf(
        self,
        path: str | Path,
        *,
        tensor_types: Optional[Mapping[str, str]] = None,
    ) -> Path:
        """Save dense MiniLlama weights, config, and tokenizer as a llama GGUF v3 file.

        ``tensor_types`` maps standard GGUF tensor names (e.g. ``blk.0.attn_q.weight``) to
        ``F32``/``F16``/``BF16``/``Q4_0``/``Q8_0``; omitted tensors are written as ``F32``.
        Q4_0/Q8_0 require the inner (logical column) dimension of each tensor to be a
        multiple of 32. Load back with :meth:`MiniLlama.from_gguf`; packed weights run
        inference through fused Slang dequant+matmul until :meth:`dequantize` is called.
        """
        self._require_dense_params("Saving GGUF")
        cfg = self.config
        metadata: Dict[str, Any] = {
            "general.architecture": "llama",
            "general.name": "pahoehoe.mini_llama",
            "llama.embedding_length": cfg.d_model,
            "llama.block_count": cfg.n_layers,
            "llama.attention.head_count": cfg.n_heads,
            "llama.attention.head_count_kv": cfg.n_heads,
            "llama.feed_forward_length": cfg.d_ff,
            "llama.context_length": cfg.seq_len,
            "llama.attention.layer_norm_rms_epsilon": cfg.rms_eps,
            "llama.rope.freq_base": cfg.rope_base,
            "llama.vocab_size": cfg.vocab_size,
            "tokenizer.ggml.tokens": [str(t) for t in self.tokenizer.itos],
        }

        def _logical_linear(name: str) -> np.ndarray:
            # MiniLlama stores linear weights as [in, out]; GGUF uses logical [out, in].
            return np.ascontiguousarray(self.params[name].to_numpy().T)

        tensors: Dict[str, np.ndarray] = {
            "token_embd.weight": self.params["tok_emb"].to_numpy(),
            "output_norm.weight": self.params["rms_f"].to_numpy(),
            "output.weight": _logical_linear("lm_head"),
        }
        for i in range(cfg.n_layers):
            pfx = f"blk.{i}"
            tensors[f"{pfx}.attn_norm.weight"] = self.params[f"l{i}.rms1"].to_numpy()
            tensors[f"{pfx}.ffn_norm.weight"] = self.params[f"l{i}.rms2"].to_numpy()
            for suffix, pname in (
                ("attn_q", "wq"),
                ("attn_k", "wk"),
                ("attn_v", "wv"),
                ("attn_output", "wo"),
                ("ffn_gate", "w_gate"),
                ("ffn_up", "w_up"),
                ("ffn_down", "w_down"),
            ):
                tensors[f"{pfx}.{suffix}.weight"] = _logical_linear(f"l{i}.{pname}")
        return save_gguf(path, tensors, metadata=metadata, tensor_types=tensor_types)

    @classmethod
    def load_safetensors(cls, path: str | Path, *, device: Optional[Device] = None) -> "MiniLlama":
        """Load a `MiniLlama` checkpoint saved via `save_safetensors()`."""
        header = read_safetensors_metadata(path)
        meta = header.get("__metadata__", {})
        if "config_json" not in meta or "tokenizer_json" not in meta:
            raise ValueError(
                f"{path} is missing pahoehoe.mini_llama metadata; "
                "for HuggingFace Llama checkpoints use MiniLlama.from_hf_llama_safetensors()."
            )
        cfg = MiniLlamaConfig(**json.loads(meta["config_json"]))
        tok = CharTokenizer.from_dict(json.loads(meta["tokenizer_json"]))
        model = cls(cfg, tok, device=device)
        model.step_num = int(meta.get("step_num", "0"))
        model.loss_history = [float(x) for x in json.loads(meta.get("loss_history_json", "[]"))]
        loaded = load_safetensors(path, device=model.device)
        for k in list(model.params.keys()):
            if k not in loaded:
                raise KeyError(f"Missing weight {k!r} in safetensors checkpoint {path}")
            model.params[k] = loaded[k]  # type: ignore[assignment]
        return model

    @classmethod
    def from_hf_llama_safetensors(
        cls,
        path_or_dir: str | Path,
        *,
        config: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[CharTokenizer] = None,
        seq_len: int = 128,
        device: Optional[Device] = None,
    ) -> "MiniLlama":
        """Load standard HuggingFace `LlamaForCausalLM` `.safetensors` weights (F32/F16/BF16) onto Vulkan.

        Accepts either a directory containing `config.json` + `model.safetensors` (or sharded
        `*.safetensors`), or a single `.safetensors` file with an explicit `config` dict.
        Supports GQA (`num_key_value_heads < num_attention_heads`) via automatic head expansion
        and tied `embed_tokens`/`lm_head` weights. Zero PyTorch or `transformers` required.
        """
        p = Path(path_or_dir)
        if p.is_dir():
            cfg_path = p / "config.json"
            if config is None:
                if not cfg_path.exists():
                    raise FileNotFoundError(f"Expected HuggingFace config.json in {p}")
                config = json.loads(cfg_path.read_text(encoding="utf-8"))
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in {p}")
        else:
            if config is None:
                sibling_cfg = p.parent / "config.json"
                if sibling_cfg.exists():
                    config = json.loads(sibling_cfg.read_text(encoding="utf-8"))
                else:
                    raise ValueError("Pass `config={...}` or place config.json next to the .safetensors file")
            st_files = [p]

        raw_weights: Dict[str, np.ndarray] = {}
        for sf in st_files:
            raw_weights.update(load_safetensors(sf, as_numpy=True, cast_half_to_f32=True))  # type: ignore[arg-type]

        vocab_size = int(config["vocab_size"])
        d_model = int(config["hidden_size"])
        n_layers = int(config["num_hidden_layers"])
        n_heads = int(config["num_attention_heads"])
        n_kv_heads = int(config.get("num_key_value_heads", n_heads))
        d_ff = int(config["intermediate_size"])
        head_dim = d_model // n_heads
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"num_attention_heads ({n_heads}) must be divisible by num_key_value_heads ({n_kv_heads})")
        kv_repeat = n_heads // n_kv_heads

        cfg = MiniLlamaConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            seq_len=int(seq_len),
        )
        tok = tokenizer or CharTokenizer([chr(i) if i < 128 else f"<{i}>" for i in range(vocab_size)])
        model = cls(cfg, tok, device=device)

        def _req(key: str) -> np.ndarray:
            if key not in raw_weights:
                raise KeyError(f"Missing HuggingFace Llama tensor {key!r} in {[str(f) for f in st_files]}")
            return raw_weights[key].astype(np.float32, copy=False)

        def _expand_kv(w_out_in: np.ndarray) -> np.ndarray:
            # HF Linear stores [n_kv_heads * head_dim, d_model] -> expand to [n_heads * head_dim, d_model]
            if kv_repeat == 1:
                return w_out_in
            reshaped = w_out_in.reshape(n_kv_heads, head_dim, d_model)
            expanded = np.repeat(reshaped, kv_repeat, axis=0)
            return expanded.reshape(n_heads * head_dim, d_model)

        embed_w = _req("model.embed_tokens.weight")
        model.params["tok_emb"] = asarray(embed_w, device=model.device)
        model.params["rms_f"] = asarray(_req("model.norm.weight"), device=model.device)
        if "lm_head.weight" in raw_weights:
            lm_w = raw_weights["lm_head.weight"].astype(np.float32, copy=False).T
        else:
            lm_w = embed_w.T  # tied embeddings
        model.params["lm_head"] = asarray(np.ascontiguousarray(lm_w), device=model.device)

        for i in range(n_layers):
            pfx = f"model.layers.{i}"
            model.params[f"l{i}.rms1"] = asarray(_req(f"{pfx}.input_layernorm.weight"), device=model.device)
            model.params[f"l{i}.rms2"] = asarray(_req(f"{pfx}.post_attention_layernorm.weight"), device=model.device)
            model.params[f"l{i}.wq"] = asarray(np.ascontiguousarray(_req(f"{pfx}.self_attn.q_proj.weight").T), device=model.device)
            model.params[f"l{i}.wk"] = asarray(np.ascontiguousarray(_expand_kv(_req(f"{pfx}.self_attn.k_proj.weight")).T), device=model.device)
            model.params[f"l{i}.wv"] = asarray(np.ascontiguousarray(_expand_kv(_req(f"{pfx}.self_attn.v_proj.weight")).T), device=model.device)
            model.params[f"l{i}.wo"] = asarray(np.ascontiguousarray(_req(f"{pfx}.self_attn.o_proj.weight").T), device=model.device)
            model.params[f"l{i}.w_gate"] = asarray(np.ascontiguousarray(_req(f"{pfx}.mlp.gate_proj.weight").T), device=model.device)
            model.params[f"l{i}.w_up"] = asarray(np.ascontiguousarray(_req(f"{pfx}.mlp.up_proj.weight").T), device=model.device)
            model.params[f"l{i}.w_down"] = asarray(np.ascontiguousarray(_req(f"{pfx}.mlp.down_proj.weight").T), device=model.device)

        return model

    @classmethod
    def from_gguf(
        cls,
        path: str | Path,
        *,
        tokenizer: Optional[CharTokenizer] = None,
        seq_len: Optional[int] = None,
        device: Optional[Device] = None,
        dequantize: bool = False,
    ) -> "MiniLlama":
        """Load a llama.cpp GGUF Llama checkpoint onto Vulkan with zero extra dependencies.

        Supports GGUF v2/v3 files with ``general.architecture == "llama"`` and F32, F16, BF16,
        Q4_0, or Q8_0 tensors. Quantized linear projections stay packed on the GPU and run
        through fused Slang dequant+matmul kernels during inference (``forward`` /
        ``generate``). Embeddings, norms, and dense weights are stored as float32 Arrays.
        Pass ``dequantize=True`` (or call :meth:`dequantize`) to materialize dense weights for
        training or saving checkpoints.
        """
        reader = GGUFReader(path)
        meta = reader.metadata
        arch = meta.get("general.architecture")
        if arch != "llama":
            raise ValueError(f"Unsupported GGUF architecture {arch!r}; MiniLlama.from_gguf supports 'llama' only")

        missing = [
            key
            for key in (
                "llama.embedding_length",
                "llama.block_count",
                "llama.attention.head_count",
                "llama.feed_forward_length",
            )
            if key not in meta
        ]
        if missing:
            raise ValueError(f"GGUF metadata missing required llama keys: {missing}")

        def _meta_int(key: str, default: Optional[int] = None) -> Optional[int]:
            value = meta.get(key, default)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"GGUF metadata {key!r} must be an integer, got {value!r}")
            return int(value)

        def _meta_float(key: str, default: float) -> float:
            value = meta.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"GGUF metadata {key!r} must be numeric, got {value!r}")
            return float(value)

        d_model = int(_meta_int("llama.embedding_length"))
        n_layers = int(_meta_int("llama.block_count"))
        n_heads = int(_meta_int("llama.attention.head_count"))
        d_ff = int(_meta_int("llama.feed_forward_length"))
        n_kv_heads = int(_meta_int("llama.attention.head_count_kv", n_heads))
        if d_model <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv_heads <= 0 or d_ff <= 0:
            raise ValueError(
                f"Invalid GGUF Llama dimensions: d_model={d_model}, n_layers={n_layers}, "
                f"n_heads={n_heads}, n_kv_heads={n_kv_heads}, d_ff={d_ff}"
            )
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        head_dim = d_model // n_heads
        kv_repeat = n_heads // n_kv_heads
        key_len = _meta_int("llama.attention.key_length", head_dim)
        val_len = _meta_int("llama.attention.value_length", head_dim)
        if key_len != head_dim or val_len != head_dim:
            raise ValueError(
                f"Unsupported GGUF attention head dimensions: key_length={key_len}, "
                f"value_length={val_len}, d_model/n_heads={head_dim}"
            )
        rms_eps = _meta_float("llama.attention.layer_norm_rms_epsilon", 1e-5)
        rope_base = _meta_float("llama.rope.freq_base", 10000.0)
        context_length = _meta_int("llama.context_length", 128)
        context_length = 128 if context_length is None else int(context_length)
        if seq_len is None:
            seq_len = context_length
        if int(seq_len) <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        # Resolve vocabulary from token_embd.weight (and optional llama.vocab_size).
        embed_info = reader.tensor_info("token_embd.weight")
        if len(embed_info.shape) != 2 or int(embed_info.shape[1]) != d_model:
            raise ValueError(
                f"GGUF token_embd.weight shape {embed_info.shape} does not match d_model={d_model}"
            )
        vocab_size = int(embed_info.shape[0])
        meta_vocab = _meta_int("llama.vocab_size", vocab_size)
        if meta_vocab != vocab_size:
            raise ValueError(
                f"GGUF llama.vocab_size={meta_vocab} does not match token_embd.weight rows {vocab_size}"
            )

        if tokenizer is None:
            raw_tokens = meta.get("tokenizer.ggml.tokens")
            if isinstance(raw_tokens, list) and len(raw_tokens) >= vocab_size:
                tokenizer = GGUFTokenizer([str(t) for t in raw_tokens[:vocab_size]])
            else:
                tokenizer = CharTokenizer(
                    [chr(i) if i < 128 else f"<{i}>" for i in range(vocab_size)]
                )

        cfg = MiniLlamaConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            seq_len=int(seq_len),
            rope_base=rope_base,
            rms_eps=rms_eps,
        )
        model = cls._blank(cfg, tokenizer, device=device)
        consumed: set[str] = set()

        def _info(name: str) -> Any:
            info = reader.tensor_info(name)
            consumed.add(name)
            return info

        def _expect_1d(name: str, length: int) -> Array:
            info = _info(name)
            if tuple(info.shape) != (length,):
                raise ValueError(f"GGUF tensor {name!r} has shape {info.shape}, expected {(length,)}")
            return reader.load_tensor(name, device=model.device)

        def _expand_kv_dense(arr: np.ndarray) -> np.ndarray:
            if kv_repeat == 1:
                return np.ascontiguousarray(arr)
            reshaped = arr.reshape(n_kv_heads, head_dim, d_model)
            expanded = np.repeat(reshaped, kv_repeat, axis=0)
            return np.ascontiguousarray(expanded.reshape(n_heads * head_dim, d_model))

        def _load_linear(
            name: str, expected_out: int, expected_in: int, *, expand_kv: bool = False
        ) -> Any:
            info = _info(name)
            expected_shape = (expected_out, expected_in)
            if tuple(info.shape) != expected_shape:
                raise ValueError(
                    f"GGUF tensor {name!r} has shape {info.shape}, expected {expected_shape}"
                )
            weight = reader.load_quantized(name, device=model.device)
            if isinstance(weight, GGUFWeight):
                if expand_kv and kv_repeat > 1:
                    weight = weight.repeat_rows(head_dim, kv_repeat)
                return weight
            dense = weight.to_numpy()
            if expand_kv and kv_repeat > 1:
                dense = _expand_kv_dense(dense)
            # MiniLlama stores pahoe linear weights transposed as (in, out).
            return asarray(np.ascontiguousarray(dense.T), device=model.device)

        info = _info("token_embd.weight")
        if tuple(info.shape) != (vocab_size, d_model):
            raise ValueError(
                f"GGUF token_embd.weight shape {info.shape}, expected {(vocab_size, d_model)}"
            )
        model.params["tok_emb"] = reader.load_tensor("token_embd.weight", device=model.device)
        model.params["rms_f"] = _expect_1d("output_norm.weight", d_model)

        if "output.weight" in reader.tensors:
            model.params["lm_head"] = _load_linear("output.weight", vocab_size, d_model)
        else:
            # Tied embeddings: token_embd.weight is dense float32 (V, D) -> (D, V) lm_head.
            embed_np = model.params["tok_emb"].to_numpy()
            model.params["lm_head"] = asarray(np.ascontiguousarray(embed_np.T), device=model.device)

        for i in range(n_layers):
            pfx = f"blk.{i}"
            model.params[f"l{i}.rms1"] = _expect_1d(f"{pfx}.attn_norm.weight", d_model)
            model.params[f"l{i}.rms2"] = _expect_1d(f"{pfx}.ffn_norm.weight", d_model)
            model.params[f"l{i}.wq"] = _load_linear(f"{pfx}.attn_q.weight", d_model, d_model)
            model.params[f"l{i}.wk"] = _load_linear(
                f"{pfx}.attn_k.weight", n_kv_heads * head_dim, d_model, expand_kv=True
            )
            model.params[f"l{i}.wv"] = _load_linear(
                f"{pfx}.attn_v.weight", n_kv_heads * head_dim, d_model, expand_kv=True
            )
            model.params[f"l{i}.wo"] = _load_linear(f"{pfx}.attn_output.weight", d_model, d_model)
            model.params[f"l{i}.w_gate"] = _load_linear(f"{pfx}.ffn_gate.weight", d_ff, d_model)
            model.params[f"l{i}.w_up"] = _load_linear(f"{pfx}.ffn_up.weight", d_ff, d_model)
            model.params[f"l{i}.w_down"] = _load_linear(f"{pfx}.ffn_down.weight", d_model, d_ff)

        extra = sorted(set(reader.tensors) - consumed)
        if extra:
            raise ValueError(f"Unsupported GGUF tensors for MiniLlama: {extra}")

        if dequantize:
            model.dequantize()
        return model

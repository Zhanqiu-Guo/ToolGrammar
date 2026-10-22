"""Inference-only GPT-2 built on MiniTorch tensors.

Derived from the hw4 ``DecoderLM`` (pre-LN decoder, GELU-tanh FFN, causal MHA,
optional fused softmax / layernorm CUDA kernels), generalized to the GPT-2
configuration and extended for autoregressive decoding:

* weights are plain tensors (no ``Parameter``), so no autograd graph is built;
* a per-layer KV cache keeps decode steps O(1) in the number of new tokens;
* ``lm_head`` is applied only to the last position, returning numpy logits that
  the (CPU-side) grammar engine can mask directly.

MiniTorch keeps tensor storage in host numpy arrays and every CUDA op copies to
and from the device, so the KV cache is stored as numpy and concatenated on the
host without adding extra transfers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import minitorch
from minitorch.nn import GELU, softmax
from minitorch.tensor import Tensor
from minitorch.tensor_functions import tensor_from_numpy, zeros
from minitorch.tensor_ops import TensorBackend

datatype = np.float32
NEG_INF = -np.finfo(datatype).max


@dataclass
class GPT2Config:
    n_vocab: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_inner: Optional[int] = None  # defaults to 4 * n_embd
    ln_eps: float = 1e-5

    @property
    def ffn_dim(self) -> int:
        return self.n_inner or 4 * self.n_embd

    @classmethod
    def from_hf(cls, hf_config) -> "GPT2Config":
        return cls(
            n_vocab=hf_config.vocab_size,
            n_positions=hf_config.n_positions,
            n_embd=hf_config.n_embd,
            n_layer=hf_config.n_layer,
            n_head=hf_config.n_head,
            n_inner=hf_config.n_inner,
            ln_eps=hf_config.layer_norm_epsilon,
        )


class KVCache:
    """Host-side (numpy) key/value cache, one entry per layer.

    k[layer], v[layer]: (batch, n_head, seq_len, head_dim)
    """

    def __init__(self, n_layer: int):
        self.k: List[Optional[np.ndarray]] = [None] * n_layer
        self.v: List[Optional[np.ndarray]] = [None] * n_layer

    @property
    def seq_len(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def append(self, layer: int, k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = np.concatenate([self.k[layer], k], axis=2)
            self.v[layer] = np.concatenate([self.v[layer], v], axis=2)
        return self.k[layer], self.v[layer]

    def truncate(self, seq_len: int) -> None:
        """Drop cached positions >= seq_len (e.g. for rollback / jump-forward)."""
        for i in range(len(self.k)):
            if self.k[i] is not None:
                self.k[i] = self.k[i][:, :, :seq_len]
                self.v[i] = self.v[i][:, :, :seq_len]


def _t(arr: np.ndarray, backend: TensorBackend) -> Tensor:
    return tensor_from_numpy(np.ascontiguousarray(arr, dtype=datatype), backend=backend)


class Linear:
    """y = x @ W + b with W stored as (in, out), matching HF GPT-2 ``Conv1D``."""

    def __init__(self, weight: np.ndarray, bias: Optional[np.ndarray], backend: TensorBackend):
        self.in_size, self.out_size = weight.shape
        self.weight = _t(weight, backend)
        self.bias = _t(bias, backend) if bias is not None else None

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class LayerNorm:
    def __init__(self, weight: np.ndarray, bias: np.ndarray, eps: float,
                 backend: TensorBackend, use_fused_kernel: bool):
        self.weight = _t(weight, backend)
        self.bias = _t(bias, backend)
        self.eps = eps
        self.use_fused_kernel = use_fused_kernel

    def __call__(self, x: Tensor) -> Tensor:
        """x: (rows, dim)"""
        if self.use_fused_kernel:
            # NOTE: the hw4 kernel hard-codes LN_EPSILON = 1e-8 (GPT-2 uses 1e-5).
            return x.layernorm(self.weight, self.bias)
        centered = x - x.mean(1)
        variance = (centered * centered).mean(1)
        return centered / ((variance + self.eps) ** 0.5) * self.weight + self.bias


class Block:
    def __init__(self, cfg: GPT2Config, w: Dict[str, np.ndarray], prefix: str,
                 backend: TensorBackend, use_fused_kernel: bool):
        C = cfg.n_embd
        self.cfg = cfg
        self.backend = backend
        self.use_fused_kernel = use_fused_kernel
        self.n_head = cfg.n_head
        self.head_dim = C // cfg.n_head

        ln = lambda name: LayerNorm(w[f"{prefix}{name}.weight"], w[f"{prefix}{name}.bias"],
                                    cfg.ln_eps, backend, use_fused_kernel)
        self.ln_1 = ln("ln_1")
        self.ln_2 = ln("ln_2")
        # HF fuses Q/K/V into c_attn (C, 3C); split so no slicing op is needed.
        qkv_w, qkv_b = w[f"{prefix}attn.c_attn.weight"], w[f"{prefix}attn.c_attn.bias"]
        self.q_proj = Linear(qkv_w[:, 0 * C:1 * C], qkv_b[0 * C:1 * C], backend)
        self.k_proj = Linear(qkv_w[:, 1 * C:2 * C], qkv_b[1 * C:2 * C], backend)
        self.v_proj = Linear(qkv_w[:, 2 * C:3 * C], qkv_b[2 * C:3 * C], backend)
        self.out_proj = Linear(w[f"{prefix}attn.c_proj.weight"], w[f"{prefix}attn.c_proj.bias"], backend)
        self.fc_in = Linear(w[f"{prefix}mlp.c_fc.weight"], w[f"{prefix}mlp.c_fc.bias"], backend)
        self.fc_out = Linear(w[f"{prefix}mlp.c_proj.weight"], w[f"{prefix}mlp.c_proj.bias"], backend)

    def attention(self, h: Tensor, B: int, T: int, layer: int, cache: Optional[KVCache]) -> Tensor:
        """h: (B*T, C) normalized hidden states of the T new positions."""
        nh, hd, C = self.n_head, self.head_dim, self.cfg.n_embd
        shape = (B, T, nh, hd)
        q = self.q_proj(h).view(*shape).permute(0, 2, 1, 3)                  # (B, nh, T, hd)
        k = self.k_proj(h).view(*shape).permute(0, 2, 1, 3).to_numpy()       # (B, nh, T, hd)
        v = self.v_proj(h).view(*shape).permute(0, 2, 1, 3).to_numpy()
        if cache is not None:
            k, v = cache.append(layer, k, v)
        S = k.shape[2]
        past = S - T

        kT = _t(k.transpose(0, 1, 3, 2), self.backend)                       # (B, nh, hd, S)
        vt = _t(v, self.backend)                                             # (B, nh, S, hd)
        scores = (q @ kT) / np.sqrt(hd)                                      # (B, nh, T, S)
        if T > 1:
            # query i (absolute position past + i) may attend to keys j <= past + i
            causal = np.triu(np.ones((T, S), dtype=datatype), k=past + 1) * NEG_INF
            scores = scores + _t(np.broadcast_to(causal, (B, nh, T, S)), self.backend)
        if self.use_fused_kernel:
            probs = scores.contiguous().attn_softmax(zeros((B, S), backend=self.backend))
        else:
            probs = softmax(scores, dim=3)
        out = (probs @ vt).permute(0, 2, 1, 3).contiguous().view(B * T, C)
        return self.out_proj(out)

    def __call__(self, x: Tensor, B: int, T: int, layer: int, cache: Optional[KVCache]) -> Tensor:
        """x: (B*T, C) residual stream."""
        x = x + self.attention(self.ln_1(x), B, T, layer, cache)
        x = x + self.fc_out(GELU(self.fc_in(self.ln_2(x))))
        return x


class GPT2:
    """GPT-2 language model on MiniTorch.

    Use :func:`toolgrammar.model.load_gpt2` to build one from pretrained weights.
    """

    def __init__(self, cfg: GPT2Config, weights: Dict[str, np.ndarray],
                 backend: TensorBackend, use_fused_kernel: bool = False):
        self.cfg = cfg
        self.backend = backend
        self.use_fused_kernel = use_fused_kernel
        # Embedding lookups are gathers on host numpy (hw4's one-hot @ W would be a
        # (T, 50257) x (50257, 768) matmul per step).
        self.wte = np.ascontiguousarray(weights["wte.weight"], dtype=datatype)
        self.wpe = np.ascontiguousarray(weights["wpe.weight"], dtype=datatype)
        self.blocks = [Block(cfg, weights, f"h.{i}.", backend, use_fused_kernel)
                       for i in range(cfg.n_layer)]
        self.ln_f = LayerNorm(weights["ln_f.weight"], weights["ln_f.bias"], cfg.ln_eps,
                              backend, use_fused_kernel)
        # Tied with wte, no bias.
        self.lm_head = Linear(self.wte.T, None, backend)

    def make_resident(self) -> int:
        """Keep every weight on the GPU (CUDA backend only). Returns #bytes uploaded."""
        from minitorch.cuda_kernel_ops import register_persistent

        tensors = [self.lm_head.weight, self.ln_f.weight, self.ln_f.bias]
        for blk in self.blocks:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.out_proj, blk.fc_in, blk.fc_out):
                tensors += [lin.weight] + ([lin.bias] if lin.bias is not None else [])
            tensors += [blk.ln_1.weight, blk.ln_1.bias, blk.ln_2.weight, blk.ln_2.bias]
        for t in tensors:
            register_persistent(t)
        return sum(t._tensor._storage.nbytes for t in tensors)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layer)

    def forward(self, input_ids: np.ndarray, cache: Optional[KVCache] = None,
                all_logits: bool = False) -> np.ndarray:
        """Run the model on ``input_ids`` (B, T), the tokens *after* those in ``cache``.

        Returns numpy logits of shape (B, V) for the last position, or (B, T, V)
        if ``all_logits`` is set (used for parity tests).
        """
        input_ids = np.asarray(input_ids)
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        B, T = input_ids.shape
        past = cache.seq_len if cache is not None else 0
        if past + T > self.cfg.n_positions:
            raise ValueError(f"sequence length {past + T} exceeds n_positions={self.cfg.n_positions}")

        C = self.cfg.n_embd
        emb = self.wte[input_ids] + self.wpe[past:past + T][None]
        x = _t(emb.reshape(B * T, C), self.backend)
        for i, block in enumerate(self.blocks):
            x = block(x, B, T, i, cache)

        if not all_logits:
            x = _t(x.to_numpy().reshape(B, T, C)[:, -1, :], self.backend)    # (B, C)
            return self.lm_head(self.ln_f(x)).to_numpy()
        return self.lm_head(self.ln_f(x)).to_numpy().reshape(B, T, self.cfg.n_vocab)

    __call__ = forward

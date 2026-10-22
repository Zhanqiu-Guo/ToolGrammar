"""Load pretrained GPT-2 weights from the Hugging Face Hub into MiniTorch."""
from __future__ import annotations

import json
from typing import Dict

import numpy as np

from .gpt2 import GPT2, GPT2Config


def make_backend(device: str = "cpu"):
    """Return a MiniTorch TensorBackend: "cpu" (numba FastOps) or "cuda" (hw4 CudaKernelOps)."""
    import minitorch

    if device == "cuda":
        from minitorch.cuda_kernel_ops import CudaKernelOps  # needs a GPU + compiled kernels

        return minitorch.TensorBackend(CudaKernelOps)
    if device == "cpu":
        return minitorch.TensorBackend(minitorch.FastOps)
    raise ValueError(f"unknown device {device!r}")


def load_hf_state_dict(model_name: str = "gpt2") -> tuple[GPT2Config, Dict[str, np.ndarray]]:
    """Download ``model.safetensors`` + ``config.json`` and return numpy weights.

    Keys are normalized to the bare GPT-2 names (``h.0.attn.c_attn.weight``,
    ``wte.weight``, ...). HF ``Conv1D`` weights are already (in, out), which is
    MiniTorch's ``Linear`` layout, so no transposes are needed.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file

    with open(hf_hub_download(model_name, "config.json")) as f:
        raw = json.load(f)
    cfg = GPT2Config(
        n_vocab=raw["vocab_size"],
        n_positions=raw["n_positions"],
        n_embd=raw["n_embd"],
        n_layer=raw["n_layer"],
        n_head=raw["n_head"],
        n_inner=raw.get("n_inner"),
        ln_eps=raw.get("layer_norm_epsilon", 1e-5),
    )
    state = load_file(hf_hub_download(model_name, "model.safetensors"))
    weights = {}
    for k, v in state.items():
        k = k.removeprefix("transformer.")
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias") or k == "lm_head.weight":
            continue  # causal-mask buffers / tied head
        weights[k] = v.astype(np.float32)
    return cfg, weights


def load_gpt2(model_name: str = "gpt2", device: str = "cpu", use_fused_kernel: bool = False,
              resident_weights: bool = True) -> GPT2:
    """``resident_weights`` (CUDA only): upload weights once instead of on every op."""
    cfg, weights = load_hf_state_dict(model_name)
    model = GPT2(cfg, weights, make_backend(device), use_fused_kernel=use_fused_kernel)
    if device == "cuda" and resident_weights:
        model.make_resident()
    return model

"""PyTorch / Hugging Face GPT-2 with the same interface as the MiniTorch model.

Used to (1) check MiniTorch logits for correctness and (2) run the official
XGrammar baseline in an apples-to-apples PyTorch setting.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class HFCache:
    def __init__(self):
        self.past_key_values = None
        self.seq_len = 0


class HFGPT2:
    def __init__(self, model_name: str = "gpt2", device: Optional[str] = None):
        import torch
        from transformers import GPT2LMHeadModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device).eval()
        self.n_vocab = self.model.config.vocab_size

    def new_cache(self) -> HFCache:
        return HFCache()

    def forward(self, input_ids: np.ndarray, cache: Optional[HFCache] = None,
                all_logits: bool = False) -> np.ndarray:
        torch = self.torch
        ids = torch.as_tensor(np.atleast_2d(input_ids), device=self.device)
        with torch.no_grad():
            out = self.model(
                input_ids=ids,
                past_key_values=cache.past_key_values if cache is not None else None,
                use_cache=cache is not None,
            )
        if cache is not None:
            cache.past_key_values = out.past_key_values
            cache.seq_len += ids.shape[1]
        logits = out.logits.float().cpu().numpy()
        return logits if all_logits else logits[:, -1, :]

    __call__ = forward

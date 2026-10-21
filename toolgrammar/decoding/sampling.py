from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def greedy(logits: np.ndarray) -> int:
    return int(np.argmax(logits))


def make_sampler(temperature: float = 1.0, top_k: Optional[int] = None,
                 seed: Optional[int] = None) -> Callable[[np.ndarray], int]:
    """Temperature / top-k sampler; -inf (masked) logits get probability 0."""
    if temperature <= 0:
        return greedy
    rng = np.random.default_rng(seed)

    def sample(logits: np.ndarray) -> int:
        z = logits.astype(np.float64) / temperature
        if top_k is not None and top_k < z.shape[-1]:
            kth = np.partition(z, -top_k)[-top_k]
            z = np.where(z < kth, -np.inf, z)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        return int(rng.choice(p.shape[-1], p=p))

    return sample

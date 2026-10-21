"""Autoregressive decoding with an optional grammar constraint.

Per step::

    logits_t = model(last_token, kv_cache)          # MiniTorch (or HF reference)
    matcher.fill_next_token_bitmask(bitmask)        # grammar engine, CPU
    logits_t[~bitmask] = -inf
    token = sampler(logits_t)
    matcher.accept_token(token)

Each phase is timed separately so engine overhead can be reported relative to
the model forward pass.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from toolgrammar.grammar.base import GrammarMatcher
from toolgrammar.grammar.bitmask import allocate_bitmask, apply_bitmask_inplace

from .sampling import greedy


@dataclass
class StepTiming:
    forward_s: float = 0.0
    mask_fill_s: float = 0.0
    mask_apply_s: float = 0.0
    sample_s: float = 0.0
    accept_s: float = 0.0


@dataclass
class GenerationResult:
    prompt_ids: List[int]
    output_ids: List[int]
    text: str = ""
    finish_reason: str = ""          # "stop" | "length" | "grammar_error"
    prefill_s: float = 0.0
    steps: List[StepTiming] = field(default_factory=list)

    @property
    def decode_s(self) -> float:
        return sum(s.forward_s + s.mask_fill_s + s.mask_apply_s + s.sample_s + s.accept_s for s in self.steps)

    @property
    def mask_s(self) -> float:
        return sum(s.mask_fill_s + s.mask_apply_s + s.accept_s for s in self.steps)

    @property
    def tokens_per_s(self) -> float:
        return len(self.output_ids) / self.decode_s if self.decode_s > 0 else 0.0


def generate(
    model,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    stop_token_ids: Sequence[int] = (50256,),
    matcher: Optional[GrammarMatcher] = None,
    sampler: Callable[[np.ndarray], int] = greedy,
    tokenizer=None,
) -> GenerationResult:
    """Generate up to ``max_new_tokens`` tokens after ``prompt_ids``.

    ``model`` is anything with ``new_cache()`` and ``__call__(ids, cache) -> (1, V)
    logits`` (``toolgrammar.model.GPT2`` or ``HFGPT2``). Stop tokens are not
    included in ``output_ids``. With a matcher, a stop token can only be
    sampled once the grammar allows termination.
    """
    stop = set(stop_token_ids)
    res = GenerationResult(list(prompt_ids), [])
    cache = model.new_cache()

    t = time.perf_counter()
    logits = model(np.asarray(prompt_ids), cache)[0]
    res.prefill_s = time.perf_counter() - t

    bitmask = allocate_bitmask(logits.shape[-1]) if matcher is not None else None
    res.finish_reason = "length"
    for step in range(max_new_tokens):
        st = StepTiming()
        if step > 0:
            t = time.perf_counter()
            logits = model(np.asarray([res.output_ids[-1]]), cache)[0]
            st.forward_s = time.perf_counter() - t

        if matcher is not None:
            t = time.perf_counter()
            matcher.fill_next_token_bitmask(bitmask)
            st.mask_fill_s = time.perf_counter() - t
            t = time.perf_counter()
            apply_bitmask_inplace(logits, bitmask)
            st.mask_apply_s = time.perf_counter() - t

        t = time.perf_counter()
        token = int(sampler(logits))
        st.sample_s = time.perf_counter() - t

        if matcher is not None:
            t = time.perf_counter()
            ok = matcher.accept_token(token)
            st.accept_s = time.perf_counter() - t
            if not ok:
                res.steps.append(st)
                res.finish_reason = "grammar_error"
                break

        res.steps.append(st)
        if token in stop:
            res.finish_reason = "stop"
            break
        res.output_ids.append(token)

    if tokenizer is not None:
        res.text = tokenizer.decode(res.output_ids)
    return res

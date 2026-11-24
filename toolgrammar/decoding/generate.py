"""Autoregressive decoding with an optional grammar constraint.

Per step::

    logits_t = model(last_token, kv_cache)          # MiniTorch (or HF reference)
    matcher.fill_next_token_bitmask(bitmask)        # grammar engine, CPU (optionally overlapped with the forward pass)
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
from toolgrammar.grammar.bitmask import allocate_bitmask, apply_bitmask_inplace, masked_argmax

from .sampling import greedy


@dataclass
class StepTiming:
    forward_s: float = 0.0
    mask_fill_s: float = 0.0         # duration of fill_next_token_bitmask
    mask_wait_s: float = 0.0         # overlap only: time the loop waited for the fill after the forward pass
    mask_apply_s: float = 0.0
    sample_s: float = 0.0
    accept_s: float = 0.0
    overlapped: bool = False

    @property
    def fill_blocking_s(self) -> float:
        """Fill time on the critical path: with overlap, only the part the forward pass did not hide."""
        return self.mask_wait_s if self.overlapped else self.mask_fill_s

    @property
    def total_s(self) -> float:
        return self.forward_s + self.fill_blocking_s + self.mask_apply_s + self.sample_s + self.accept_s

    @property
    def grammar_s(self) -> float:
        return self.fill_blocking_s + self.mask_apply_s + self.accept_s


@dataclass
class GenerationResult:
    prompt_ids: List[int]
    output_ids: List[int]
    text: str = ""
    finish_reason: str = ""          # "stop" | "length" | "grammar_error"
    prefill_s: float = 0.0
    steps: List[StepTiming] = field(default_factory=list)
    prefix_ids: List[int] = field(default_factory=list)   # forced start of the output (not sampled)

    @property
    def decode_s(self) -> float:
        return sum(s.total_s for s in self.steps)

    @property
    def mask_s(self) -> float:
        """Grammar time on the critical path (fill + apply + accept)."""
        return sum(s.grammar_s for s in self.steps)

    @property
    def tokens_per_s(self) -> float:
        return len(self.output_ids) / self.decode_s if self.decode_s > 0 else 0.0

    @property
    def decode_steps(self) -> List[StepTiming]:
        """Steps that ran a forward pass. Step 0 samples from the prefill logits and has none."""
        return self.steps[1:]

    @property
    def decode_tokens_per_s(self) -> float:
        """Sampled tokens per second over the steps that include a forward pass.

        ``tokens_per_s`` also counts the first token, whose logits come from the prefill, so it
        overstates throughput for short outputs. This one divides like by like: every counted
        token (a final stop token included) paid for one forward pass.
        """
        t = sum(s.total_s for s in self.decode_steps)
        return len(self.decode_steps) / t if t > 0 else 0.0


_FILL_POOL = None


def _fill_pool():
    """One worker thread that computes masks while the main thread runs the forward pass."""
    global _FILL_POOL
    if _FILL_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _FILL_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mask-fill")
    return _FILL_POOL


def _timed_fill(matcher: GrammarMatcher, bitmask: np.ndarray) -> float:
    t = time.perf_counter()
    matcher.fill_next_token_bitmask(bitmask)
    return time.perf_counter() - t


def generate(
    model,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    stop_token_ids: Sequence[int] = (50256,),
    matcher: Optional[GrammarMatcher] = None,
    sampler: Callable[[np.ndarray], int] = greedy,
    tokenizer=None,
    apply: str = "auto",
    overlap: bool = False,
    prefix_ids: Sequence[int] = (),
    stop_fn: Optional[Callable[[List[int]], bool]] = None,
) -> GenerationResult:
    """Generate up to ``max_new_tokens`` tokens after ``prompt_ids``.

    ``model`` is anything with ``new_cache()`` and ``__call__(ids, cache) -> (1, V)
    logits`` (``toolgrammar.model.GPT2`` or ``HFGPT2``). Stop tokens are not
    included in ``output_ids``. With a matcher, a stop token can only be
    sampled once the grammar allows termination.

    ``apply`` selects how the mask reaches the logits: ``"numpy"`` (unpack the bits, index),
    ``"cpp"`` (word-level loop in the C++ core), ``"auto"`` (C++ if built), or ``"argmax"``
    (greedy only: take the argmax over the allowed tokens directly, without writing masked
    logits).

    ``overlap=True`` computes the mask of step t in a worker thread while the forward pass of
    step t runs: the mask depends only on the tokens accepted so far, not on the logits. The
    fill then costs wall time only if it outlasts the forward pass (``mask_wait_s``).

    ``prefix_ids`` forces the start of the output, as a chat template does for a required tool
    call (e.g. the tokens of ``<function=``): they are appended to the prompt and fed to the
    matcher, and ``text`` includes them. ``stop_fn(prefix_ids + output_ids)`` ends generation
    early with ``finish_reason == "stop"`` when it returns true (checked after every token).
    """
    stop = set(stop_token_ids)
    res = GenerationResult(list(prompt_ids), [], prefix_ids=list(prefix_ids))
    cache = model.new_cache()
    if matcher is not None:
        for tid in res.prefix_ids:
            if not matcher.accept_token(tid):
                raise ValueError(f"the grammar rejects forced prefix token {tid}")
    use_argmax = apply == "argmax" and sampler is greedy
    backend = "auto" if apply == "argmax" else apply
    overlap = overlap and matcher is not None

    t = time.perf_counter()
    logits = model(np.asarray(list(prompt_ids) + res.prefix_ids), cache)[0]
    res.prefill_s = time.perf_counter() - t

    bitmask = allocate_bitmask(logits.shape[-1]) if matcher is not None else None
    res.finish_reason = "length"
    for step in range(max_new_tokens):
        st = StepTiming()
        pending = None
        if step > 0:
            if overlap:
                pending = _fill_pool().submit(_timed_fill, matcher, bitmask)
            t = time.perf_counter()
            logits = model(np.asarray([res.output_ids[-1]]), cache)[0]
            st.forward_s = time.perf_counter() - t

        if matcher is not None:
            if pending is not None:
                t = time.perf_counter()
                st.mask_fill_s = pending.result()
                st.mask_wait_s = time.perf_counter() - t
                st.overlapped = True
            else:
                st.mask_fill_s = _timed_fill(matcher, bitmask)
            t = time.perf_counter()
            if use_argmax:
                token = masked_argmax(logits, bitmask)
            else:
                apply_bitmask_inplace(logits, bitmask, backend)
            st.mask_apply_s = time.perf_counter() - t

        if not (use_argmax and matcher is not None):
            t = time.perf_counter()
            token = int(sampler(logits))
            st.sample_s = time.perf_counter() - t

        if matcher is not None:
            t = time.perf_counter()
            ok = token >= 0 and matcher.accept_token(token)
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
        if stop_fn is not None and stop_fn(res.prefix_ids + res.output_ids):
            res.finish_reason = "stop"
            break

    if tokenizer is not None:
        res.text = tokenizer.decode(res.prefix_ids + res.output_ids)
    return res

"""Model-free replay of token traces through a grammar matcher.

This is the harness for engine microbenchmarks (per-step mask latency) and for
differential testing (bit-exact mask comparison against a reference engine).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from toolgrammar.grammar.base import CompiledGrammar, GrammarEngine
from toolgrammar.grammar.bitmask import allocate_bitmask, bitmask_to_bool
from toolgrammar.workloads.instances import dumps, random_instance


def make_traces(tokenizer, schema: Dict[str, Any], n: int, stop_token_id: int,
                seed: int = 0) -> List[List[int]]:
    """``n`` token traces of random valid instances of ``schema`` (+ stop token)."""
    rng = random.Random(seed)
    return [tokenizer.encode(dumps(random_instance(schema, rng)), add_special_tokens=False) + [stop_token_id] for _ in range(n)]


@dataclass
class ReplayStats:
    mask_s: List[float] = field(default_factory=list)      # per-step fill_next_token_bitmask
    accept_s: List[float] = field(default_factory=list)
    configs: List[int] = field(default_factory=list)        # parser configurations alive per step
    rejected_at: Optional[int] = None                      # step where a trace token was masked/rejected

    def summary(self) -> Dict[str, float]:
        m = np.asarray(self.mask_s) * 1e6
        return {"steps": len(m), "mask_us_mean": float(m.mean()) if len(m) else 0.0,
                "mask_us_p50": float(np.percentile(m, 50)) if len(m) else 0.0,
                "mask_us_p99": float(np.percentile(m, 99)) if len(m) else 0.0,
                "mask_us_max": float(m.max()) if len(m) else 0.0,
                # percentiles 0, 1, ..., 100 of the per-step mask time (for latency distributions)
                "mask_us_pcts": [round(float(x), 3) for x in np.percentile(m, range(101))] if len(m) else [],
                "accept_us_mean": float(np.mean(self.accept_s) * 1e6) if self.accept_s else 0.0,
                "configs_mean": float(np.mean(self.configs)) if self.configs else float("nan")}


def replay(engine: GrammarEngine, compiled: CompiledGrammar, trace: Sequence[int],
           reference: Optional[GrammarEngine] = None, reference_compiled: Optional[CompiledGrammar] = None,
           stats: Optional[ReplayStats] = None) -> ReplayStats:
    """Feed ``trace`` through a fresh matcher, timing each step.

    With ``reference`` given, also asserts the bitmask equals the reference
    engine's bitmask at every step (differential test).
    """
    stats = stats or ReplayStats()
    matcher = engine.matcher(compiled)
    ref = reference.matcher(reference_compiled) if reference is not None else None
    bm = allocate_bitmask(engine.vocab_size)
    ref_bm = allocate_bitmask(engine.vocab_size) if ref is not None else None
    for step, tok in enumerate(trace):
        if hasattr(matcher, "n_configs"):
            stats.configs.append(matcher.n_configs)
        t = time.perf_counter()
        matcher.fill_next_token_bitmask(bm)
        stats.mask_s.append(time.perf_counter() - t)
        if ref is not None:
            ref.fill_next_token_bitmask(ref_bm)
            # compare the first V bits only (padding bits of the last word are unspecified)
            ours, theirs = bitmask_to_bool(bm, engine.vocab_size), bitmask_to_bool(ref_bm, engine.vocab_size)
            if not np.array_equal(ours, theirs):
                diff = np.flatnonzero(ours != theirs)
                raise AssertionError(f"mask mismatch at step {step}: {len(diff)} tokens differ, e.g. {diff[:10].tolist()}")
        if not bitmask_to_bool(bm, engine.vocab_size)[tok]:
            stats.rejected_at = step
            return stats
        t = time.perf_counter()
        ok = matcher.accept_token(tok)
        stats.accept_s.append(time.perf_counter() - t)
        if ref is not None:
            ref.accept_token(tok)
        if not ok:
            stats.rejected_at = step
            return stats
    assert matcher.is_terminated()
    return stats

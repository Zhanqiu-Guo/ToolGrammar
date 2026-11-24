"""Stage 2 / configuration (3): XGrammar-style adaptive token-mask cache.

For every grammar *position* (rule, alternative, element, offset inside a
literal / pending UTF-8 state), every vocabulary token is matched from that
position with the caller **unknown** (parent = ``CONTEXT``) and classified:

* accepted          - some path consumes the whole token inside the rule (or
                      ends exactly when the rule ends): valid for any stack;
* rejected          - all paths fail before leaving the rule: invalid for any stack;
* context-dependent - the only surviving paths leave the rule (``CTX``) with
                      bytes left; validity depends on the stack below.

Classification walks the vocabulary byte trie (``vocab_trie.py``): shared
prefixes are matched once, and a dead prefix classifies its whole subtree.
Each entry stores whichever of the accepted / rejected id lists is shorter
("adaptive" storage), plus the context-dependent ids.

At runtime the mask is the union over parser configurations of the cached
accepted set, plus the context-dependent tokens re-checked against that
configuration's real stack. The parser is the Stage 1 one, so masks are
bit-identical to ``naive`` (and hence to XGrammar).

**Context expansion** (``context_expansion=True``, as in XGrammar): a path that
leaves the rule can only continue with a byte in FOLLOW(rule) (``ir.first_follow``),
so a token whose next byte after the rule end is not in FOLLOW is rejected at
compile time instead of being re-checked at runtime. FOLLOW over-approximates
every real continuation, so masks stay exact.

Positions are classified at compile time (``precompute=True``, like
XGrammar) or on first use; UTF-8 mid-character positions are always lazy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base import CompiledGrammar, GrammarMatcher
from .bitmask import bitmask_from_bool
from .ir import Dispatch, Lit, Ref, first_follow, reachable
from .naive import NaiveEngine, NaiveMatcher
from .parser import ACCEPT, CONTEXT, CTX, Parser
from .vocab_trie import VocabTrie, get_trie

Position = Tuple[int, int, int, object]   # (rule, alt, pos, sub)


@dataclass
class CacheEntry:
    stores_accepted: bool          # True: ``ids`` = accepted; False: ``ids`` = rejected
    ids: np.ndarray                # int32
    ctx_dep: np.ndarray            # int32, context-dependent token ids
    n_accepted: int

    @property
    def nbytes(self) -> int:
        return self.ids.nbytes + self.ctx_dep.nbytes


class MaskStore:
    """Token-mask cache entries, keyed by (position, FOLLOW set of the position's rule).

    One store can serve many grammars that share a rule table (Stage 3): a
    position's classification depends only on the rule bodies below it (fixed by
    content addressing) and, with context expansion, on FOLLOW(rule) in the
    grammar using it. Keying by FOLLOW makes sharing exact: a fragment used in
    two contexts with different FOLLOW sets gets two entries.
    """

    def __init__(self, stepper: Parser, trie: VocabTrie, vocab_size: int):
        self.stepper = stepper            # any Parser over the shared rule table (root unused)
        self.trie = trie
        self.vocab_size = vocab_size
        self.entries: Dict[tuple, CacheEntry] = {}
        self.build_s = 0.0
        self.built = 0
        self.lookups = 0                  # get() calls from grammar views (hit rate = 1 - built / lookups)

    def get(self, pos: Position, follow: Optional[frozenset]) -> Tuple[CacheEntry, bool]:
        """(entry, was_cached)."""
        self.lookups += 1
        key = (pos, follow)
        e = self.entries.get(key)
        if e is not None:
            return e, True
        t = time.perf_counter()
        e = self.entries[key] = self._classify(pos, follow)
        self.build_s += time.perf_counter() - t
        self.built += 1
        return e, False

    @property
    def nbytes(self) -> int:
        return int(sum(e.nbytes for e in self.entries.values()))

    def _classify(self, pos: Position, follow: Optional[frozenset]) -> CacheEntry:
        step = self.stepper.step
        order = self.trie.order
        accepted: List[int] = []
        ctx_ranges: List[Tuple[int, int]] = []
        start = frozenset({(*pos, CONTEXT)})
        # step() memo: in free text / string bodies the state rarely changes, so most
        # (state, byte) pairs repeat across the trie
        memo: Dict[tuple, frozenset] = {}
        # DFS: (node, state after the node's prefix, a path left the rule with bytes remaining)
        stack = [(self.trie.root, start, False)]
        while stack:
            node, state, ctx_seen = stack.pop()
            accepted.extend(node.tokens)                 # state non-empty here
            has_ctx = CTX in state
            for b, child in node.children.items():
                ctx_child = ctx_seen or (has_ctx and (follow is None or b in follow))
                key = (state, b)
                nxt = memo.get(key)
                if nxt is None:
                    nxt = memo[key] = step(state, b)
                if nxt:
                    stack.append((child, nxt, ctx_child))
                elif ctx_child:
                    ctx_ranges.append((child.lo, child.hi))
        ctx = (np.concatenate([order[lo:hi] for lo, hi in ctx_ranges]) if ctx_ranges
               else np.zeros(0, np.int32)).astype(np.int32)
        acc = np.asarray(accepted, dtype=np.int32)
        n_rej = len(order) - len(acc) - len(ctx)
        if len(acc) <= n_rej:
            return CacheEntry(True, acc, ctx, len(acc))
        rejected = np.ones(self.vocab_size, dtype=bool)
        rejected[~self.trie.universe] = False
        rejected[acc] = False
        rejected[ctx] = False
        return CacheEntry(False, np.flatnonzero(rejected).astype(np.int32), ctx, len(acc))


class MaskCache:
    """One grammar's view of a ``MaskStore``: its root, FOLLOW sets and hit statistics."""

    def __init__(self, parser: Parser, store: MaskStore, context_expansion: bool = True):
        self.parser = parser
        self.store = store
        self.trie = store.trie
        self.vocab_size = store.vocab_size
        self.rules = reachable(parser.g, parser.root)
        follow = first_follow(parser.g, parser.root)[1] if context_expansion else None
        self.follow = ({r: frozenset(follow[r]) for r in self.rules} if follow is not None else None)
        self.hits = self.misses = 0
        self.local: Dict[Position, CacheEntry] = {}     # this grammar's resolved entries

    @property
    def entries(self) -> Dict[Position, CacheEntry]:
        return self.local

    def positions(self, rules=None):
        seqs = self.parser.seqs
        for r in (self.rules if rules is None else rules):
            for a, seq in enumerate(seqs[r]):
                for p, el in enumerate(seq):
                    if type(el) is Lit:
                        for off in range(len(el.data)):
                            yield (r, a, p, off)
                    elif type(el) is Dispatch:
                        ac = el.automaton
                        for st in range(ac.n_states):
                            if ac.final[st] < 0:
                                yield (r, a, p, st)
                    elif type(el) is not Ref:
                        yield (r, a, p, 0)

    def precompute(self, rules=None) -> None:
        for pos in self.positions(rules):
            self.get(pos)
        self.hits = self.misses = 0

    def get(self, pos: Position) -> CacheEntry:
        e = self.local.get(pos)
        if e is not None:
            self.hits += 1
            return e
        self.misses += 1
        e, _ = self.store.get(pos, self.follow[pos[0]] if self.follow is not None else None)
        self.local[pos] = e
        return e

    def lookup(self, config) -> CacheEntry:
        return self.get(config[:4])

    @property
    def build_s(self) -> float:
        return self.store.build_s

    def stats(self) -> Dict[str, float]:
        n_ctx = [len(e.ctx_dep) for e in self.local.values()]
        return {
            "cache_positions": len(self.local),
            "cache_bytes": int(sum(e.nbytes for e in self.local.values())),
            "cache_build_ms": self.store.build_s * 1e3,
            "ctx_dep_mean": float(np.mean(n_ctx)) if n_ctx else 0.0,
            "ctx_dep_max": int(max(n_ctx)) if n_ctx else 0,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
        }


class CachedMatcher(NaiveMatcher):
    def __init__(self, parser: Parser, cache: MaskCache, tokenizer_info):
        self.cache = cache
        self.ctx_checked = 0           # context-dependent tokens re-checked (profiling)
        super().__init__(parser, tokenizer_info)

    def allowed_tokens(self) -> np.ndarray:
        V = len(self.vocab)
        allowed = np.zeros(V, dtype=bool)
        if self.terminated:
            return allowed
        universe = self.cache.trie.universe
        step_bytes = self.parser.step_bytes
        for config in self.state:
            if config is ACCEPT:
                continue
            e = self.cache.lookup(config)
            if e.stores_accepted:
                allowed[e.ids] = True
            else:
                part = universe.copy()
                part[e.ids] = False
                part[e.ctx_dep] = False
                allowed |= part
            if len(e.ctx_dep):
                single = frozenset((config,))
                for t in e.ctx_dep[~allowed[e.ctx_dep]]:
                    self.ctx_checked += 1
                    if step_bytes(single, self.vocab[t]) is not None:
                        allowed[t] = True
        if ACCEPT in self.state:
            allowed[list(self.stop)] = True
        return allowed


class CachedEngine(NaiveEngine):
    name = "cached"

    def __init__(self, tokenizer_info, precompute: bool = True, context_expansion: bool = True,
                 any_whitespace: bool = False, tag_any_whitespace: bool = True):
        super().__init__(tokenizer_info, any_whitespace=any_whitespace, tag_any_whitespace=tag_any_whitespace)
        self.precompute = precompute
        self.context_expansion = context_expansion
        self.trie = get_trie(tokenizer_info)
        self._last_cache: Optional[MaskCache] = None

    def compile_json_schema(self, schema) -> CompiledGrammar:
        t = time.perf_counter()
        parser = super().compile_json_schema(schema).payload
        # Stage 2: a private store per compiled grammar (no sharing; see dispatch.py for Stage 3)
        cache = MaskCache(parser, MaskStore(parser, self.trie, self.vocab_size), self.context_expansion)
        if self.precompute:
            cache.precompute()
        self._last_cache = cache
        return CompiledGrammar((parser, cache), time.perf_counter() - t)

    def compile_tool_tags(self, tools) -> CompiledGrammar:
        t = time.perf_counter()
        parser = super().compile_tool_tags(tools).payload
        cache = MaskCache(parser, MaskStore(parser, self.trie, self.vocab_size), self.context_expansion)
        if self.precompute:
            cache.precompute()
        self._last_cache = cache
        return CompiledGrammar((parser, cache), time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        parser, cache = compiled.payload
        return CachedMatcher(parser, cache, self.tokenizer_info)

    def stats(self):
        s = {"trie_nodes": self.trie.n_nodes}
        if self._last_cache is not None:
            s.update(self._last_cache.stats())
        return s


class LazyCachedEngine(CachedEngine):
    """Ablation: classify positions on first use instead of at compile time."""

    name = "cached_lazy"

    def __init__(self, tokenizer_info):
        super().__init__(tokenizer_info, precompute=False)


class NoExpansionCachedEngine(CachedEngine):
    """Ablation: adaptive cache without context expansion."""

    name = "cached_noexp"

    def __init__(self, tokenizer_info):
        super().__init__(tokenizer_info, context_expansion=False)

"""Engines backed by the C++ core (``toolgrammar/csrc/core.cpp``; build with ``./compile_core.sh``).

The C++ core is a port of the Python hot paths: byte-level parser, Stage 2 trie
classification + token-mask store, and the matcher. Grammar compilation (JSON
Schema -> IR), FIRST/FOLLOW, and Stage 3 bookkeeping (content addressing,
widening, tool maps) stay in Python and are shared with the reference engines.
The Python engines remain the reference: tests require bit-identical masks
from both implementations and from XGrammar.

* ``cached_cpp``      - Stage 2 semantics (private store per compiled grammar)
* ``toolgrammar_cpp`` - Stage 3 semantics (engine-wide store, whole-grammar LRU, per-tool JIT)
"""
from __future__ import annotations

import time
import weakref
from typing import Any, Dict, List

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher
from .bitmask import bitmask_size, bitmask_to_bool
from .cached import CachedEngine
from .dispatch import JSON_VALUE_FOLLOW, ToolGrammarEngine
from .ir import (CharClass, Dispatch, Grammar, Lit, Ref, Repeat, bytes_mask, first_follow_masks, mask_bytes,
                 reachable)
from .tokenizer_info import TokenizerInfo


def _core():
    try:
        from toolgrammar import _core
    except ImportError as e:  # pragma: no cover
        raise ImportError("C++ core not built: run ./compile_core.sh") from e
    return _core


_VOCABS: Dict[int, Any] = {}


def get_vocab(info: TokenizerInfo):
    """One C++ Vocab (bytes + trie) per tokenizer (dropped when ``info`` is freed, as in ``get_trie``)."""
    key = id(info)
    if key not in _VOCABS:
        excluded = sorted(set(info.special_token_ids))
        _VOCABS[key] = _core().Vocab(list(info.decoded_vocab), excluded, list(info.stop_token_ids))
        weakref.finalize(info, _VOCABS.pop, key, None)
    return _VOCABS[key]


def encode_element(e) -> tuple:
    if isinstance(e, Lit):
        return ("L", e.data)
    if isinstance(e, Ref):
        return ("R", e.rule)
    if isinstance(e, Repeat):
        return ("P", e.cls.negated, [tuple(r) for r in e.cls.ranges], False)
    if isinstance(e, Dispatch):
        ac = e.automaton
        return ("D", ac.delta, ac.final, list(e.targets))
    if isinstance(e, CharClass):
        return ("C", e.negated, [tuple(r) for r in e.ranges], e.allows_non_ascii)
    raise TypeError(e)


class GrammarSync:
    """Pushes new / redefined rules of a Python ``Grammar`` into a C++ ``Store``.

    Follows the grammar's change log from a cursor, so a compile costs the rules it added,
    not the size of the engine's whole rule table.
    """

    def __init__(self, grammar: Grammar, store):
        self.g = grammar
        self.store = store
        self.cursor = 0                        # position in grammar.log

    def sync(self) -> int:
        log = self.g.log
        changed = list(dict.fromkeys(log[self.cursor:]))
        self.cursor = len(log)
        for rid in changed:
            self.store.set_rule(rid, [[encode_element(e) for e in alt] for alt in self.g.rules[rid]])
        return len(changed)


_WIDE_MASK = bytes_mask(JSON_VALUE_FOLLOW)


def follow_ids(store, g: Grammar, root: int, rules: List[int], context_expansion: bool, widen: bool,
               interned: Dict[int, int] = None) -> List[int]:
    """FOLLOW id per rule id (-1 = no context expansion / unreachable).

    ``interned`` caches byte set -> store id across calls for one store (a handful of distinct
    FOLLOW sets cover almost every rule).
    """
    ids = [-1] * len(g.rules)
    if not context_expansion:
        return ids
    follow = first_follow_masks(g, root, rules)[1]
    interned = {} if interned is None else interned
    for r in rules:
        f = follow[r]
        if widen and not f & ~_WIDE_MASK:
            f = _WIDE_MASK
        fid = interned.get(f)
        if fid is None:
            fid = interned[f] = store.intern_follow(mask_bytes(f))
        ids[r] = fid
    return ids


class CppMatcher(GrammarMatcher):
    def __init__(self, view, vocab_size: int):
        self._m = _core().Matcher(view)
        self.vocab_size = vocab_size
        self._words = bitmask_size(vocab_size)

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        row = bitmask[0] if bitmask.ndim == 2 else bitmask
        if not (row.flags.c_contiguous and row.dtype == np.int32):
            raise ValueError("bitmask must be a C-contiguous int32 array")
        self._m.fill(row)

    def allowed_tokens(self) -> np.ndarray:
        bm = np.zeros(self._words, dtype=np.int32)
        self._m.fill(bm)
        return bitmask_to_bool(bm, self.vocab_size)

    def accept_token(self, token_id: int) -> bool:
        return self._m.accept(int(token_id))

    def is_terminated(self) -> bool:
        return self._m.terminated()

    def reset(self) -> None:
        self._m.reset()

    def rollback(self, num_tokens: int) -> None:
        self._m.rollback(num_tokens)

    @property
    def ctx_checked(self) -> int:
        return self._m.ctx_checked

    @property
    def n_configs(self) -> int:
        return self._m.n_configs


class CppCachedEngine(CachedEngine):
    """Stage 2 (config 3) on the C++ core: a private store per compiled grammar."""

    name = "cached_cpp"

    def __init__(self, tokenizer_info: TokenizerInfo, precompute: bool = True, context_expansion: bool = True,
                 any_whitespace: bool = False, tag_any_whitespace: bool = True):
        GrammarEngine.__init__(self, tokenizer_info)
        self.any_whitespace = any_whitespace
        self.tag_any_whitespace = tag_any_whitespace
        self.precompute = precompute
        self.context_expansion = context_expansion
        self.vocab = get_vocab(tokenizer_info)
        self._last = None

    def _build(self, g: Grammar, root: int, t0) -> CompiledGrammar:
        core = _core()
        store = core.Store(self.vocab)
        GrammarSync(g, store).sync()
        rules = reachable(g, root)
        view = core.View(store, root, follow_ids(store, g, root, rules, self.context_expansion, widen=False),
                         {}, [], False)
        if self.precompute:
            view.precompute(rules)
        self._last = (store, view)
        return CompiledGrammar(view, time.perf_counter() - t0)

    def compile_json_schema(self, schema) -> CompiledGrammar:
        t = time.perf_counter()
        parser = super(CachedEngine, self).compile_json_schema(schema).payload     # NaiveEngine: Python IR
        return self._build(parser.g, parser.root, t)

    def compile_tool_tags(self, tools) -> CompiledGrammar:
        t = time.perf_counter()
        parser = super(CachedEngine, self).compile_tool_tags(tools).payload
        return self._build(parser.g, parser.root, t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return CppMatcher(compiled.payload, self.vocab_size)

    def stats(self) -> Dict[str, Any]:
        s = {"trie_nodes": self.vocab.n_nodes, "vocab_bytes": self.vocab.memory_bytes}
        if self._last is not None:
            s.update(self._last[0].stats())
            s.update(self._last[1].stats())
            s["cache_bytes"] = s.get("store_bytes")
            # nothing is kept across compiles: what the engine holds is the last grammar
            s["memory_bytes"] = s["store_memory_bytes"] + self._last[1].memory_bytes
        return s


class CppToolGrammarEngine(ToolGrammarEngine):
    """Stage 3 (config 4) on the C++ core: engine-wide store shared across grammars and requests."""

    name = "toolgrammar_cpp"

    def __init__(self, tokenizer_info: TokenizerInfo, prewarm: bool = True, **kw):
        super().__init__(tokenizer_info, **kw)
        self._last_view = None
        self.profile: Dict[str, float] = {}      # cumulative compile time per phase (ms)
        self.prewarm_ms = 0.0
        if prewarm and self.policy != "lazy" and self.widen_follow and self.context_expansion:
            self._prewarm()

    def _prewarm(self) -> None:
        """Classify the JSON string rule once, at construction.

        Almost every tool schema uses it, and its positions are the expensive ones: each walks
        most of the vocabulary trie (2.7 ms for GPT-2, 10 ms for Llama-3, against microseconds
        for a literal position). With the widened FOLLOW set its entries serve every later
        grammar, so without this step the first request that reaches a string value pays for
        them inside one mask. ``prewarm=False`` restores that behaviour (ablation).
        """
        t = time.perf_counter()
        root = self._compiler().value({"type": "string"}).rule
        self.sync.sync()
        rules = reachable(self.grammar, root)
        wide = self._follow_interned.setdefault(_WIDE_MASK, self.cstore.intern_follow(mask_bytes(_WIDE_MASK)))
        fids = [-1] * len(self.grammar.rules)
        for r in rules:
            fids[r] = wide
        _core().View(self.cstore, root, fids, {}, [], False).precompute(rules)
        self.prewarm_ms = (time.perf_counter() - t) * 1e3

    def _init_store(self) -> None:
        # only the C++ vocabulary and store: the Python trie (tens of MB) is not needed here
        self.vocab = get_vocab(self.tokenizer_info)
        self.cstore = _core().Store(self.vocab)
        self.sync = GrammarSync(self.grammar, self.cstore)
        self._follow_interned: Dict[int, int] = {}

    def _finish(self, root: int, tool_of_rule: Dict[int, int], tool_rules: List[List[int]], t0) -> CompiledGrammar:
        t1 = time.perf_counter()                 # schema -> IR (Python) is done
        self.sync.sync()
        t2 = time.perf_counter()
        rules = reachable(self.grammar, root)
        fids = follow_ids(self.cstore, self.grammar, root, rules, self.context_expansion, widen=self.widen_follow,
                          interned=self._follow_interned)
        t3 = time.perf_counter()
        view = _core().View(self.cstore, root, fids, {int(k): int(v) for k, v in tool_of_rule.items()},
                            tool_rules, self.policy == "jit")
        if self.policy == "eager" or (self.policy == "jit" and not tool_rules):
            view.precompute(rules)
        elif self.policy == "jit":
            view.precompute(self._envelope_rules(rules, tool_rules))
        t4 = time.perf_counter()
        self._last_view = view
        self.compiles += 1
        # where compile time goes (profiling): Python schema compiler, rule sync to C++,
        # FIRST/FOLLOW (Python), and classification of the positions not found in the store (C++)
        for key, dt in (("schema_ms", t1 - t0), ("sync_ms", t2 - t1), ("follow_ms", t3 - t2), ("classify_ms", t4 - t3)):
            self.profile[key] = self.profile.get(key, 0.0) + dt * 1e3
        return CompiledGrammar(view, time.perf_counter() - t0)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return CppMatcher(compiled.payload, self.vocab_size)

    def stats(self) -> Dict[str, Any]:
        s = {"trie_nodes": self.vocab.n_nodes, "vocab_bytes": self.vocab.memory_bytes,
             "grammar_rules": len(self.grammar.rules),
             "compiles": self.compiles, "grammar_cache_hits": self.grammar_cache_hits,
             "tool_entry_hits": self.tool_entry_hits}
        s.update(self.cstore.stats())
        if self._last_view is not None:
            s.update(self._last_view.stats())
        # C++ heap the engine holds: the shared store plus every grammar view in the whole-grammar cache
        views = {id(c.payload): c.payload for c in self.grammar_cache.values()}
        if self._last_view is not None:
            views[id(self._last_view)] = self._last_view
        s["memory_bytes"] = s["store_memory_bytes"] + sum(v.memory_bytes for v in views.values())
        s["prewarm_ms"] = self.prewarm_ms
        s.update({"profile_" + k: v for k, v in self.profile.items()})
        return s


class CppEagerToolGrammarEngine(CppToolGrammarEngine):
    name = "toolgrammar_cpp_eager"

    def __init__(self, tokenizer_info: TokenizerInfo, **kw):
        super().__init__(tokenizer_info, policy="eager", **kw)

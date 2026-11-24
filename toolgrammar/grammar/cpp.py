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

import json
import time
import weakref
from typing import Any, Dict, List

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher
from .bitmask import bitmask_size, bitmask_to_bool
from .cached import CachedEngine
from .dispatch import JSON_VALUE_FOLLOW, ToolGrammarEngine
from .json_schema import _digest, json_literal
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
               interned: Dict[int, int] = None) -> Dict[int, int]:
    """FOLLOW id per rule of ``rules`` (the C++ side reads a missing rule as -1 = no context expansion).

    ``interned`` caches byte set -> store id across calls for one store (a handful of distinct
    FOLLOW sets cover almost every rule).
    """
    if not context_expansion:
        return {}
    follow = first_follow_masks(g, root, rules)[1]
    return intern_follow_masks(store, follow, widen, {} if interned is None else interned)


def intern_follow_masks(store, masks: Dict[int, int], widen: bool, interned: Dict[int, int]) -> Dict[int, int]:
    """Byte-set FOLLOW masks -> store FOLLOW ids, widening sets inside the JSON value FOLLOW set."""
    ids = {}
    for r, f in masks.items():
        if widen and not f & ~_WIDE_MASK:
            f = _WIDE_MASK
        fid = interned.get(f)
        if fid is None:
            fid = interned[f] = store.intern_follow(mask_bytes(f))
        ids[r] = fid
    return ids


class CppMatcher(GrammarMatcher):
    """``on_lazy(rule_id)``: called when the parser needs a rule that was declared lazy (the
    argument grammar of a tool that is being called for the first time); it must build the rule,
    after which the interrupted operation is simply repeated."""

    def __init__(self, view, vocab_size: int, on_lazy=None):
        self._lazy_error = _core().LazyRule
        self._on_lazy = on_lazy
        self._m = self._retry(_core().Matcher, view)
        self.vocab_size = vocab_size
        self._words = bitmask_size(vocab_size)

    def _retry(self, fn, *args):
        while True:
            try:
                return fn(*args)
            except self._lazy_error as e:
                if self._on_lazy is None:
                    raise
                self._on_lazy(int(str(e)))

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        row = bitmask[0] if bitmask.ndim == 2 else bitmask
        if not (row.flags.c_contiguous and row.dtype == np.int32):
            raise ValueError("bitmask must be a C-contiguous int32 array")
        try:
            self._m.fill(row)
        except self._lazy_error:
            self._retry(self._m.fill, row)

    def allowed_tokens(self) -> np.ndarray:
        bm = np.zeros(self._words, dtype=np.int32)
        self.fill_next_token_bitmask(bm)
        return bitmask_to_bool(bm, self.vocab_size)

    def accept_token(self, token_id: int) -> bool:
        try:
            return self._m.accept(int(token_id))
        except self._lazy_error:
            return self._retry(self._m.accept, int(token_id))

    def is_terminated(self) -> bool:
        return self._m.terminated()

    def reset(self) -> None:
        self._retry(self._m.reset)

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


class LazyToolEntry:
    """One tool whose argument grammar is built on first use (``lazy_tools``).

    Grammar pieces (``<d>`` = digest of the tool definition text)::

        lazybranch_<d> ::= "\"<name>\"" lazytail_<d>
        lazytail_<d>   ::= ", " "\"arguments\"" ": " lazyargs_<d> "}"
        lazyargs_<d>   ::= <argument grammar>          (declared now, defined when first entered)
    """

    __slots__ = ("key", "tool", "branch", "tail", "lazy", "built_at", "args", "follow")

    def __init__(self, key: str, tool: Dict[str, Any], branch: int, tail: int, lazy: int):
        self.key = key                # digest of the definition text: identity for the whole-grammar cache
        self.tool = tool
        self.branch, self.tail, self.lazy = branch, tail, lazy
        self.built_at = 0             # engine lazy version at which the argument grammar was built (0: not yet)
        self.args: List[int] = []     # rules of the argument grammar once built
        self.follow: Dict[int, int] = {}   # FOLLOW byte sets of those rules inside this tool's call

    @property
    def envelope(self) -> List[int]:
        return [self.branch, self.tail]

    def jit_rules(self) -> List[int]:
        """Rules classified when a call first enters this tool: everything after the name."""
        return [self.tail, self.lazy] + self.args


class LazyGrammar:
    """Compiled tool-call grammar whose tools may still be unbuilt (payload of CompiledGrammar)."""

    __slots__ = ("view", "root", "entries", "version", "masks", "active")

    def __init__(self, view, root: int, entries: List[LazyToolEntry], version: int, masks: Dict[int, int],
                 active: List[bool]):
        self.view, self.root, self.entries, self.version = view, root, entries, version
        self.masks = masks            # rule -> FOLLOW byte set in this grammar, united over the built tools
        self.active = active          # per tool: its argument rules are known to the view


class CppToolGrammarEngine(ToolGrammarEngine):
    """Stage 3 (config 4) on the C++ core: engine-wide store shared across grammars and requests.

    With ``lazy_tools`` (default for the JIT policy) a request only builds, per tool, the name
    literal and a placeholder for its arguments. The argument grammar of a tool is compiled the
    first time a call enters it (the C++ parser raises ``LazyRule``, the matcher wrapper calls
    back here, and the interrupted operation is repeated), so the cost of a request follows the
    tools that are called, not the tools that are offered. The language is the one of
    ``tool_call_schema(tools)``; ``lazy_tools=False`` compiles every tool's grammar up front and
    defers only the mask classification (the earlier JIT).
    """

    name = "toolgrammar_cpp"

    def __init__(self, tokenizer_info: TokenizerInfo, prewarm: bool = True, lazy_tools: bool = True, **kw):
        super().__init__(tokenizer_info, **kw)
        self.lazy_tools = lazy_tools and self.policy == "jit"
        self._lazy_by_rule: Dict[int, LazyToolEntry] = {}
        self.lazy_version = 0                    # bumped whenever an argument grammar is built
        self.lazy_built = 0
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
        fids = intern_follow_masks(self.cstore, dict.fromkeys(rules, _WIDE_MASK), True, self._follow_interned)
        _core().View(self.cstore, root, fids, {}, [], False).precompute(rules)
        self.prewarm_ms = (time.perf_counter() - t) * 1e3

    def _init_store(self) -> None:
        # only the C++ vocabulary and store: the Python trie (tens of MB) is not needed here
        self.vocab = get_vocab(self.tokenizer_info)
        self.cstore = _core().Store(self.vocab)
        self.sync = GrammarSync(self.grammar, self.cstore)
        self._follow_interned: Dict[int, int] = {}

    # ---- lazy per-tool argument grammars ----------------------------------------------------------
    def _tool_entry(self, tool: Dict[str, Any]):
        if not self.lazy_tools:
            return super()._tool_entry(tool)
        raw = json.dumps([tool["name"], tool.get("parameters")], ensure_ascii=False)
        entry = self._tool_entries.get(raw)
        if entry is not None:
            self._tool_entries.move_to_end(raw)
            self.tool_entry_hits += 1
            return entry
        comp, g = self._compiler(), self.grammar
        d = _digest(raw + comp.sfx)
        lazy = g.declare(f"lazyargs_{d}")
        tail = g.define(f"lazytail_{d}", [comp.comma() + (Lit(b'"arguments"'),) + comp.colon() + (Ref(lazy),)
                                          + comp.ws() + (Lit(b"}"),)])
        branch = g.define(f"lazybranch_{d}", [(Lit(json_literal(tool["name"])), Ref(tail))])
        entry = LazyToolEntry(d, tool, branch, tail, lazy)
        if g.rules[lazy]:                        # the same definition was built before it left the LRU
            self._finish_entry(entry)
        else:
            self.cstore.set_lazy(lazy)
        self._lazy_by_rule[lazy] = entry
        self._tool_entries[raw] = entry
        if len(self._tool_entries) > self.tool_entry_limit:
            self._tool_entries.popitem(last=False)
        return entry

    def _finish_entry(self, entry: LazyToolEntry) -> None:
        """The argument grammar of ``entry`` exists: record its rules and their FOLLOW sets.

        Inside a call the argument value is always followed by the closing brace of the call
        (after optional whitespace), so these FOLLOW sets do not depend on the request and are
        computed once per tool, over the tool's own rules.
        """
        g = self.grammar
        rules = reachable(g, entry.lazy)
        seed = bytes_mask(b"} \n\r\t") if self.any_whitespace else bytes_mask(b"}")
        self.lazy_version += 1
        entry.built_at, entry.args = self.lazy_version, rules[1:]
        entry.follow = first_follow_masks(g, entry.lazy, rules, seed)[1] if self.context_expansion else {}

    def _compile_entries(self, entries, t0: float) -> CompiledGrammar:
        if not self.lazy_tools:
            return super()._compile_entries(entries, t0)
        comp, g = self._compiler(), self.grammar
        t1 = time.perf_counter()
        head = g.define("toolhead" + comp.sfx, [(Lit(b"{"),) + comp.ws() + (Lit(b'"name"'),) + comp.colon()])
        d = _digest("\n".join(e.key for e in entries) + comp.sfx)
        choice = g.define(f"lazychoice_{d}", [(Ref(e.branch),) for e in entries])
        root = g.define(f"lazyroot_{d}", [(Ref(head), Ref(choice))])
        self.sync.sync()
        t2 = time.perf_counter()
        # FOLLOW of the envelope, read off its shape (root ::= head choice; choice ::= branch_k;
        # branch_k ::= "\"name\"" tail_k; tail_k ::= ", \"arguments\": " args_k "}"): the head is
        # followed by the opening quote of a name, an argument value by the closing brace, and
        # nothing follows the rest. The FOLLOW sets of built argument grammars are added per tool.
        masks: Dict[int, int] = {}
        if self.context_expansion:
            seed = bytes_mask(b"} \n\r\t") if self.any_whitespace else bytes_mask(b"}")
            masks = {root: 0, choice: 0, head: bytes_mask(b'"')}
            for e in entries:
                masks[e.branch] = masks[e.tail] = 0
                masks[e.lazy] = seed
        lg = LazyGrammar(None, root, list(entries), self.lazy_version, masks, [False] * len(entries))
        for k, e in enumerate(entries):
            if e.built_at:
                lg.active[k] = True
                for r, m in e.follow.items():
                    masks[r] = masks.get(r, 0) | m
        fids = intern_follow_masks(self.cstore, masks, self.widen_follow, self._follow_interned)
        t3 = time.perf_counter()
        tool_of_rule = {r: k for k, e in enumerate(entries) for r in e.envelope}
        lg.view = _core().View(self.cstore, root, fids, tool_of_rule, [e.jit_rules() for e in entries], True)
        # at compile time: the shared head and every tool's name; the rest of a tool when it is called
        lg.view.precompute([root, choice, head] + [e.branch for e in entries])
        t4 = time.perf_counter()
        self._last_view = lg.view
        self.compiles += 1
        for key, dt in (("schema_ms", t1 - t0), ("sync_ms", t2 - t1), ("follow_ms", t3 - t2), ("classify_ms", t4 - t3)):
            self.profile[key] = self.profile.get(key, 0.0) + dt * 1e3
        return CompiledGrammar(lg, time.perf_counter() - t0)

    def _build_lazy(self, lg: LazyGrammar, rule: int) -> None:
        """Build the argument grammar behind lazy rule ``rule`` and tell ``lg`` about it."""
        from toolgrammar.workloads.tool_call import normalize_tool

        t = time.perf_counter()
        entry = self._lazy_by_rule[rule]
        if not entry.built_at:
            g = self.grammar
            args = self._compiler().value(normalize_tool(entry.tool)["parameters"])
            g.define(g.names[entry.lazy], [(args,)])
            self.lazy_built += 1
            self._finish_entry(entry)
            self.sync.sync()
        self._activate(lg)
        self.profile["lazy_ms"] = self.profile.get("lazy_ms", 0.0) + (time.perf_counter() - t) * 1e3

    def _activate(self, lg: LazyGrammar) -> None:
        """Give ``lg``'s view the rules and FOLLOW ids of every tool built since it last looked."""
        for k, e in enumerate(lg.entries):
            if lg.active[k] or not e.built_at:
                continue
            changed = {}
            for r, m in e.follow.items():
                old = lg.masks.get(r)
                new = m if old is None else old | m
                if new != old:
                    lg.masks[r] = changed[r] = new
            fids = intern_follow_masks(self.cstore, changed, self.widen_follow, self._follow_interned)
            lg.view.activate(k, e.jit_rules(), fids)
            lg.active[k] = True
        lg.version = self.lazy_version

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
        lg = compiled.payload
        if not isinstance(lg, LazyGrammar):
            return CppMatcher(lg, self.vocab_size)
        if lg.version != self.lazy_version:                      # a tool may have been built through another grammar
            self._activate(lg)
        return CppMatcher(lg.view, self.vocab_size, on_lazy=lambda rule: self._build_lazy(lg, rule))

    def stats(self) -> Dict[str, Any]:
        s = {"trie_nodes": self.vocab.n_nodes, "vocab_bytes": self.vocab.memory_bytes,
             "grammar_rules": len(self.grammar.rules), "lazy_built": self.lazy_built,
             "compiles": self.compiles, "grammar_cache_hits": self.grammar_cache_hits,
             "tool_entry_hits": self.tool_entry_hits}
        s.update(self.cstore.stats())
        if self._last_view is not None:
            s.update(self._last_view.stats())
        # C++ heap the engine holds: the shared store plus every grammar view in the whole-grammar cache
        views = {}
        for c in self.grammar_cache.values():
            v = c.payload.view if isinstance(c.payload, LazyGrammar) else c.payload
            views[id(v)] = v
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

"""Stage 3 / configuration (4): ToolGrammar engine.

Builds on the Stage 2 adaptive cache with three XGrammar 2-inspired mechanisms:

1. **Cross-schema / cross-request sharing.** All grammars compiled by one engine
   live in one content-addressed rule table (``json_schema.SchemaCompiler`` names
   every rule after a hash of its sub-schema), and all mask-cache entries live in
   one ``MaskStore`` keyed by (position, FOLLOW). A fragment that appears in
   several tools (``location``, ``date``, strings, numbers, ...) or in a later
   request is classified once. FOLLOW sets contained in the standard JSON value
   FOLLOW set (``, } ] :`` + whitespace) are widened to it. Widening keeps the
   cache exact (a superset of the true FOLLOW only leaves a few more tokens
   context-dependent), and it lets string / number positions share one entry
   across every grammar.

2. **Lazy per-tool (JIT) compilation** (``policy="jit"``, default). Compiling a
   tool set precomputes only the *envelope* (``{"name": "<tool>", "arguments": ``
   and the closing brace). A tool's argument positions are classified the first
   time the decoder enters that tool's arguments, all at once. ``policy="eager"``
   precomputes everything (Stage 2 behaviour, but shared); ``policy="lazy"``
   classifies position by position on first use.

3. **Tool dispatch.** Once the decoded name singles out a tool, the parser keeps
   only that tool's configuration (the ``anyOf`` alternatives die), and the
   mask comes from that tool's argument grammar alone. With the structural-tag
   format (``compile_tool_tags``), free text is allowed until a trigger such as
   ``<function=`` appears, then the tool's grammar is dispatched by name.

The output language is identical to Stage 2's, so masks stay bit-identical to
XGrammar (``tests/test_engine_conformance.py``).
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher, Schema
from .cached import CachedMatcher, MaskCache, MaskStore
from .ir import Grammar, reachable
from .json_schema import SchemaCompiler, canonical
from .parser import Parser
from .tokenizer_info import TokenizerInfo
from .vocab_trie import get_trie

# Bytes that can follow a JSON value in any context (separators / closers / key colon / whitespace).
JSON_VALUE_FOLLOW = frozenset(b",}]: \n\r\t")


class SharedMaskCache(MaskCache):
    """Per-grammar view of the engine-wide store, with FOLLOW widening and per-tool JIT."""

    def __init__(self, parser: Parser, store: MaskStore, context_expansion: bool = True,
                 tool_of_rule: Optional[Dict[int, int]] = None,
                 tool_rules: Optional[List[List[int]]] = None, policy: str = "jit", widen_follow: bool = True):
        super().__init__(parser, store, context_expansion)
        if self.follow is not None and widen_follow:
            self.follow = {r: (JSON_VALUE_FOLLOW if f <= JSON_VALUE_FOLLOW else f) for r, f in self.follow.items()}
        self.tool_of_rule = tool_of_rule or {}
        self.tool_rules = tool_rules or []
        self.policy = policy
        self.warmed: Set[int] = set()
        self.new_entries = 0               # entries this grammar had to build (not found in the store)
        self.jit_s = 0.0

    def get(self, pos):
        e = self.local.get(pos)
        if e is not None:
            self.hits += 1
            return e
        self.misses += 1
        e, cached = self.store.get(pos, self.follow[pos[0]] if self.follow is not None else None)
        self.new_entries += not cached
        self.local[pos] = e
        return e

    def lookup(self, config):
        pos = config[:4]
        if pos not in self.local and self.policy == "jit" and self.tool_rules:
            tool = self._tool_of(config)
            if tool is not None and tool not in self.warmed:
                self.warmed.add(tool)
                t = time.perf_counter()
                for p in self.positions(self.tool_rules[tool]):
                    self.get(p)
                self.jit_s += time.perf_counter() - t
        return self.get(pos)

    def _tool_of(self, config) -> Optional[int]:
        """Which tool's call this configuration is in: walk the stack to a tool envelope rule."""
        frame = config
        while frame is not None and len(frame) == 5:
            tool = self.tool_of_rule.get(frame[0])
            if tool is not None:
                return tool
            frame = frame[4]
        return None

    def stats(self):
        s = super().stats()
        s.update({"new_entries": self.new_entries, "tools_warmed": len(self.warmed), "jit_ms": self.jit_s * 1e3})
        return s


class ToolGrammarEngine(GrammarEngine):
    name = "toolgrammar"

    def __init__(self, tokenizer_info: TokenizerInfo, policy: str = "jit", context_expansion: bool = True,
                 any_whitespace: bool = False, grammar_cache_size: int = 128, widen_follow: bool = True,
                 tag_any_whitespace: bool = True):
        """``widen_follow=False`` and ``grammar_cache_size=0`` are ablations: store entries keyed by
        the exact FOLLOW set, and no whole-grammar cache. ``tag_any_whitespace=False`` writes the
        argument JSON inside structural tags with compact separators (XGrammar's tags allow any
        whitespace, which is the default here too)."""
        super().__init__(tokenizer_info)
        self.tag_any_whitespace = tag_any_whitespace
        assert policy in ("jit", "eager", "lazy"), policy
        self.policy = policy
        self.widen_follow = widen_follow
        self.context_expansion = context_expansion
        self.any_whitespace = any_whitespace
        self.grammar = Grammar()                          # shared, content-addressed rule table
        self._init_store()
        self._last: Optional[SharedMaskCache] = None
        self.compiles = 0
        # whole-grammar cache (like XGrammar's compiler cache): identical tool lists / schemas
        # reuse the compiled grammar, including its already-resolved positions and warmed tools
        self.grammar_cache: "OrderedDict[str, CompiledGrammar]" = OrderedDict()
        self.grammar_cache_size = grammar_cache_size
        self.grammar_cache_hits = 0

    def _init_store(self) -> None:
        """Engine-wide vocabulary trie and mask store (the C++ engine builds its own instead)."""
        self.trie = get_trie(self.tokenizer_info)
        self.store = MaskStore(Parser(self.grammar, root=0), self.trie, self.vocab_size)

    def _compiler(self) -> SchemaCompiler:
        return SchemaCompiler(self.grammar, any_whitespace=self.any_whitespace)

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        import json

        t = time.perf_counter()
        schema = json.loads(schema) if isinstance(schema, str) else schema
        root = self._compiler().compile_root(schema)
        return self._finish(root, {}, [], t)

    def _cached(self, key: str) -> Optional[CompiledGrammar]:
        hit = self.grammar_cache.get(key)
        if hit is not None:
            self.grammar_cache.move_to_end(key)
            self.grammar_cache_hits += 1
        return hit

    def _remember(self, key: str, compiled: CompiledGrammar) -> CompiledGrammar:
        self.grammar_cache[key] = compiled
        while len(self.grammar_cache) > self.grammar_cache_size:
            self.grammar_cache.popitem(last=False)          # LRU eviction (the shared store is kept)
        return compiled

    @staticmethod
    def _tools_key(kind: str, tools: List[Dict[str, Any]]) -> str:
        return kind + json.dumps([[t["name"], canonical(t.get("parameters") or {})] for t in tools])

    def compile_tool_calls(self, tools: List[Dict[str, Any]]) -> CompiledGrammar:
        from toolgrammar.workloads.tool_call import normalize_tool, tool_call_schema

        t = time.perf_counter()
        key = self._tools_key("calls", tools)
        hit = self._cached(key)
        if hit is not None:
            return CompiledGrammar(hit.payload, time.perf_counter() - t)
        comp = self._compiler()
        root = comp.compile_root(tool_call_schema(tools))
        # per-tool envelope rules (object + parts + name) and argument-grammar rules
        tool_of_rule: Dict[int, int] = {}
        tool_rules: List[List[int]] = []
        for k, tool in enumerate(tools):
            params = normalize_tool(tool)["parameters"]
            args_root = comp.value(params).rule
            obj_schema = {"type": "object",
                          "properties": {"name": {"const": tool["name"]}, "arguments": params},
                          "required": ["name", "arguments"], "additionalProperties": False}
            obj_root = comp.value(obj_schema).rule
            args = reachable(self.grammar, args_root)
            args_set = set(args)
            for r in reachable(self.grammar, obj_root):
                if r not in args_set:
                    tool_of_rule[r] = k
            tool_rules.append(args)
        return self._remember(key, self._finish(root, tool_of_rule, tool_rules, t))

    def compile_tool_tags(self, tools: List[Dict[str, Any]]) -> CompiledGrammar:
        from .structural_tag import build_tag_grammar

        t = time.perf_counter()
        key = self._tools_key("tags", tools)
        hit = self._cached(key)
        if hit is not None:
            return CompiledGrammar(hit.payload, time.perf_counter() - t)
        root, tag_rules, args_roots = build_tag_grammar(self.grammar, tools, any_whitespace=self.tag_any_whitespace)
        tool_rules = [reachable(self.grammar, a) for a in args_roots]
        tool_of_rule = {r: k for k, r in enumerate(tag_rules)}
        return self._remember(key, self._finish(root, tool_of_rule, tool_rules, t))

    def _envelope_rules(self, rules: List[int], tool_rules: List[List[int]]) -> List[int]:
        in_args = set().union(*map(set, tool_rules)) if tool_rules else set()
        return [r for r in rules if r not in in_args]

    def _finish(self, root: int, tool_of_rule: Dict[int, int], tool_rules: List[List[int]], t0) -> CompiledGrammar:
        """Build this grammar's cache view and precompute per policy (overridden by the C++ engine)."""
        parser = Parser(self.grammar, root)
        cache = SharedMaskCache(parser, self.store, self.context_expansion, tool_of_rule, tool_rules, self.policy,
                                self.widen_follow)
        if self.policy == "eager" or (self.policy == "jit" and not tool_rules):
            cache.precompute()
        elif self.policy == "jit":
            cache.precompute(self._envelope_rules(cache.rules, tool_rules))
        return self._done(parser, cache, t0)

    def _done(self, parser, cache, t0) -> CompiledGrammar:
        self._last = cache
        self.compiles += 1
        cache.new_entries_at_compile = cache.new_entries
        return CompiledGrammar((parser, cache), time.perf_counter() - t0)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        parser, cache = compiled.payload
        return CachedMatcher(parser, cache, self.tokenizer_info)

    def stats(self) -> Dict[str, Any]:
        s = {"trie_nodes": self.trie.n_nodes, "store_entries": len(self.store.entries),
             "store_lookups": self.store.lookups, "store_built": self.store.built,
             "store_bytes": self.store.nbytes, "store_build_ms": self.store.build_s * 1e3,
             "grammar_rules": len(self.grammar.rules), "compiles": self.compiles,
             "grammar_cache_hits": self.grammar_cache_hits}
        if self._last is not None:
            s.update(self._last.stats())
        return s


class EagerToolGrammarEngine(ToolGrammarEngine):
    """Ablation: shared store, but every position precomputed at compile time (no JIT)."""

    name = "toolgrammar_eager"

    def __init__(self, tokenizer_info: TokenizerInfo, **kw):
        super().__init__(tokenizer_info, policy="eager", **kw)
